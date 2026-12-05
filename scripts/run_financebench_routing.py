"""Open-corpus FinanceBench with a filing router (metadata filter) before retrieval. No answer LLM.

The open-corpus check showed that finding the right filing is the main failure (Qwen3 1024: full
coverage 0.473 with the filing known vs 0.347 over all 84 filings). Here a router picks up to k
candidate filings from the catalog (company, type, period), and the retriever searches only their
chunks. Settings:
  open              no filter (all 84 filings)                      lower bound
  rule@1 / rule@3   rule router (company + year/quarter match), top 1 / top 3 filings
  llm@1 / llm@3     LLM router (sees the question and the catalog), top 1 / top 3 filings
  known             the question's own filing (single-document setting)  upper bound
If a router returns nothing (no company named), the search falls back to the open corpus.

Reported per setting, size and group (all / dev / test by company, configs/financebench_split.yaml):
  route@1, route@k   right filing first / among the routed filings
  hit@5, full@B, cov@B, right_share@B   (as in run_financebench_retrieval_extra.py)
The router prompt is fixed in ragbench/routing.py; the rule router's aliases were written before
and corrected for two bugs found on all questions (whitespace, a shared first word); report the
test split for clean numbers.

Outputs: results/financebench_routing.csv, results/financebench_routing_questions.csv
Usage (repo root):
  .venv\\Scripts\\python.exe scripts\\run_financebench_routing.py configs\\financebench_routing.yaml
  --routing-only   only router accuracy (no GPU)        --no-llm   skip the LLM router (no API calls)
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from transformers import AutoTokenizer  # noqa: E402

from ragbench.chunking import (EvidenceLocator, chunk_spans, evidence_coverage, is_relevant,  # noqa: E402
                               split_words, token_lengths)
from ragbench.data import load_financebench  # noqa: E402
from ragbench.filings import document_text  # noqa: E402
from ragbench.llm import llm_from_config  # noqa: E402
from ragbench.retrieval import _corpus_embeddings, load_encoder  # noqa: E402
from ragbench.routing import build_catalog, route_questions  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config", nargs="?", default=str(ROOT / "configs" / "financebench_routing.yaml"))
ap.add_argument("--routing-only", action="store_true")
ap.add_argument("--no-llm", action="store_true")
args = ap.parse_args()
cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
ev = yaml.safe_load((ROOT / cfg["evidence_config"]).read_text(encoding="utf-8"))
split = yaml.safe_load((ROOT / cfg["split"]).read_text(encoding="utf-8"))
dev_companies = set(split["dev"]["companies"])
torch.manual_seed(cfg["seed"])
device = "cuda" if torch.cuda.is_available() else "cpu"
BUDGETS, FULL, K = sorted(cfg["budgets"]), cfg.get("full_coverage", 0.9), cfg["router_k"]

fb = load_financebench().reset_index(drop=True)
doc_names = sorted(fb["doc_name"].unique())
catalog = build_catalog(fb)
split_of = {r.financebench_id: ("dev" if r.company in dev_companies else "test") for r in fb.itertuples()}

# ---- routing ----------------------------------------------------------------------------------
routes = {"rule": route_questions(fb, catalog, "rule", K)}
llm = None
if not args.no_llm:
    llm = llm_from_config(cfg["router_llm"])
    routes["llm"] = route_questions(fb, catalog, "llm", K, llm)
    print(f"LLM router calls: new {llm.calls}, cached {llm.cache_hits}", flush=True)
gold = dict(zip(fb["financebench_id"], fb["doc_name"]))
print(f"\n{'router':6s} {'group':5s} {'n':>4s} {'route@1':>8s} {'route@' + str(K):>8s} {'empty':>6s}")
route_rows = []
for m, R in routes.items():
    for g in ("all", "dev", "test"):
        ids = [q for q in gold if g == "all" or split_of[q] == g]
        r1 = np.mean([bool(R[q]) and R[q][0] == gold[q] for q in ids])
        rk = np.mean([gold[q] in R[q] for q in ids])
        em = np.mean([not R[q] for q in ids])
        route_rows.append((m, g, len(ids), r1, rk, em))
        print(f"{m:6s} {g:5s} {len(ids):4d} {r1:8.3f} {rk:8.3f} {em:6.3f}")
if args.routing_only:
    sys.exit(0)

# ---- questions and evidence (as in the chunking study) ----------------------------------------
docs = {}
for d in doc_names:
    raw, norm = split_words(document_text(d))
    docs[d] = {"raw": raw, "norm": norm}
em_cfg = ev["evidence_match"]
questions = []
for d in doc_names:
    loc = EvidenceLocator(docs[d]["norm"], n=em_cfg["ngram"], min_frac=em_cfg["min_frac"],
                          alt_frac=em_cfg.get("alt_frac"), numeric_fallback=em_cfg.get("numeric_fallback", True))
    for _, r in fb[fb["doc_name"] == d].iterrows():
        pieces = []
        for pi, e in enumerate(r["evidence"]):
            k = f"{r['financebench_id']}:{pi}"
            _, hits = loc.locate(e["evidence_text"], (ev.get("manual_spans") or {}).get(k),
                                 (ev.get("reviewed_copies") or {}).get(k))
            if hits:
                pieces.append([(a, z) for a, z, _ in hits])
        if pieces:
            questions.append({"id": r["financebench_id"], "doc": d, "type": r["doc_type"], "query": r["question"],
                              "spans": pieces, "split": split_of[r["financebench_id"]]})
    del loc
tok = AutoTokenizer.from_pretrained(cfg["chunk_tokenizer"])
tcache = {}
lengths = {d: token_lengths(docs[d]["raw"], tok, tcache) for d in doc_names}

ret = cfg["retriever"]
model, _ = load_encoder(ret["name"], ret.get("max_seq_length"), ret.get("dtype", "fp16"))
settings = ["open"] + [f"{m}@{k}" for m in routes for k in (1, K)] + ["known"]
rows, q_rows = [], []
for size in cfg["sizes"]:
    t0 = time.time()
    spans = {d: chunk_spans(lengths[d], size, 0.0) for d in doc_names}
    flat_doc, flat_span, flat_text, offsets, pos = [], [], [], {}, 0
    for d in doc_names:
        offsets[d] = (pos, pos + len(spans[d]))
        pos += len(spans[d])
        for a, b in spans[d]:
            flat_doc.append(d)
            flat_span.append((a, b))
            flat_text.append(" ".join(docs[d]["raw"][a:b]))
    flat_tok = np.array([int(lengths[d][a:b].sum()) for d, (a, b) in zip(flat_doc, flat_span)])
    ids = [f"{d}|{size}|0.0|{i}" for d in doc_names for i in range(len(spans[d]))]
    bs = (ret.get("batch_sizes") or {}).get(size, 4)
    emb = _corpus_embeddings(model, ret["name"], ids, flat_text, bs).to(device)
    qe = model.encode([ret["query_prefix"] + q["query"] for q in questions], batch_size=16,
                      normalize_embeddings=True, convert_to_tensor=True).to(device=device, dtype=emb.dtype)
    sims_all = (qe @ emb.T).float().cpu().numpy()
    del emb
    torch.cuda.empty_cache()

    for qi, q in enumerate(questions):
        sims = sims_all[qi]
        r_set = {c for c in range(*offsets[q["doc"]])
                 if any(is_relevant(flat_span[c], cp, ev["min_overlap"]) for piece in q["spans"] for cp in piece)}
        for st in settings:
            if st == "open":
                allowed = None
            elif st == "known":
                allowed = [q["doc"]]
            else:
                m, k = st.split("@")
                allowed = routes[m][q["id"]][:int(k)] or None  # empty route -> no filter
            if allowed is None:
                cand = np.arange(len(ids))
            else:
                cand = np.concatenate([np.arange(*offsets[d]) for d in allowed])
            order = cand[np.argsort(-sims[cand], kind="stable")]
            rec = {"setting": st, "chunk_tokens": size, "financebench_id": q["id"], "split": q["split"],
                   "doc_type": q["type"], "hit@5": float(any(c in r_set for c in order[:5]))}
            for B in BUDGETS:
                used, chosen, n_ctx, n_right = 0, [], 0, 0
                for c in order:
                    if used + flat_tok[c] > B:
                        break
                    used += flat_tok[c]
                    n_ctx += 1
                    if flat_doc[c] == q["doc"]:
                        chosen.append(flat_span[c])
                        n_right += 1
                cov = evidence_coverage(chosen, q["spans"]) if chosen else 0.0
                rec[f"cov@{B}"], rec[f"full@{B}"] = cov, float(cov >= FULL)
                rec[f"right_share@{B}"] = n_right / max(1, n_ctx)
            q_rows.append(rec)
    print(f"size {size} done [{time.time() - t0:.0f}s]", flush=True)

for st in settings:
    for size in cfg["sizes"]:
        for g in ("all", "dev", "test"):
            sel = [r for r in q_rows if r["setting"] == st and r["chunk_tokens"] == size and (g == "all" or r["split"] == g)]
            row = {"setting": st, "chunk_tokens": size, "group": g, "n": len(sel),
                   "hit@5": round(float(np.mean([r["hit@5"] for r in sel])), 4)}
            for B in BUDGETS:
                for mm in ("full", "cov", "right_share"):
                    row[f"{mm}@{B}"] = round(float(np.mean([r[f"{mm}@{B}"] for r in sel])), 4)
            rows.append(row)

for key, data in (("output", rows), ("output_questions", q_rows)):
    p = ROOT / cfg[key]
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

print(f"\n{'setting':8s} {'size':>5s} {'group':>5s} {'hit@5':>6s} " + " ".join(f"{'full@' + str(B):>10s}" for B in BUDGETS)
      + f" {'right@' + str(BUDGETS[1]):>11s}")
for r in rows:
    print(f"{r['setting']:8s} {r['chunk_tokens']:5d} {r['group']:>5s} {r['hit@5']:6.3f} "
          + " ".join(f"{r[f'full@{B}']:10.3f}" for B in BUDGETS) + f" {r[f'right_share@{BUDGETS[1]}']:11.3f}")
if llm is not None:
    print(f"\nLLM router calls: new {llm.calls}, cached {llm.cache_hits}")
print(f"written: {ROOT / cfg['output']}\n         {ROOT / cfg['output_questions']}")
