"""FinanceBench retrieval extras (RQ3 / RQ4 support). No LLM, embeddings from the chunking cache.

1. Hybrid: Reciprocal Rank Fusion of a dense retriever (Qwen3, bge-base) and BM25 on the same
   chunks. BM25 was stronger than dense on the short filings in the chunking study, so fusion may
   add coverage. No tuning on FinanceBench (it has no dev split): two RRF settings fixed in
   advance, plain RRF (k=60, equal weights) and the FiQA-dev-tuned one (k=10, BM25 weight 0.2).
2. Open corpus: the search space is ALL chunks of all 84 filings, not just the question's own
   filing (the single-document setting of the main study). The retriever must also find the
   right filing; the question's company and period are the only clue.

Both modes report, per retriever x chunk size:
  hit@1, hit@5, mrr@10   relevant chunk (inside the question's own filing) in the ranking
  budget metrics         chunks taken in rank order until the token budget is full (as in
                         run_chunking_budget.py): mean evidence coverage, full coverage (>= 0.9), hit
  doc_top1, doc_share@5  open mode only: top chunk from the right filing; share of the top 5 that are
Caveat for open mode: another filing of the same company (e.g. the next year's 10-K, which
restates the prior year) can hold the same facts but counts as a miss here.

Outputs
  results/financebench_retrieval_extra.csv            one row per mode x retriever x size x budget x group
  results/financebench_retrieval_extra_questions.csv  one row per question as well (for paired tests)

Usage (repo root, GPU free; minutes, only the 150 queries are encoded):
  .venv\\Scripts\\python.exe scripts\\run_financebench_retrieval_extra.py configs\\financebench_retrieval_extra.yaml
"""
import csv
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import bm25s  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from ragbench.chunking import (EvidenceLocator, chunk_spans, evidence_coverage, is_relevant,  # noqa: E402
                               split_words, token_lengths)
from ragbench.data import load_financebench  # noqa: E402
from ragbench.filings import document_text  # noqa: E402
from ragbench.retrieval import _corpus_embeddings, bm25_index, load_encoder  # noqa: E402

cfg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "configs" / "financebench_retrieval_extra.yaml"
cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
ev = yaml.safe_load((ROOT / cfg["evidence_config"]).read_text(encoding="utf-8"))
random.seed(cfg["seed"])
np.random.seed(cfg["seed"])
torch.manual_seed(cfg["seed"])
device = "cuda" if torch.cuda.is_available() else "cpu"
BUDGETS, FULL, DEPTH = sorted(cfg["budgets"]), cfg.get("full_coverage", 0.9), cfg["open_depth"]
MIN_OV = ev["min_overlap"]

# ---- questions, filings, evidence (same as the chunking study) -------------------------------
fb = load_financebench().reset_index(drop=True)
doc_names = sorted(fb["doc_name"].unique())  # all 84, so chunk ids match the embedding cache
docs = {}
for d in doc_names:
    raw, norm = split_words(document_text(d))
    docs[d] = {"raw": raw, "norm": norm}
em = ev["evidence_match"]
questions = []
for d in doc_names:
    loc = EvidenceLocator(docs[d]["norm"], n=em["ngram"], min_frac=em["min_frac"],
                          alt_frac=em.get("alt_frac"), numeric_fallback=em.get("numeric_fallback", True))
    for _, r in fb[fb["doc_name"] == d].iterrows():
        pieces = []
        for pi, e in enumerate(r["evidence"]):
            k = f"{r['financebench_id']}:{pi}"
            _, hits = loc.locate(e["evidence_text"], (ev.get("manual_spans") or {}).get(k),
                                 (ev.get("reviewed_copies") or {}).get(k))
            if hits:
                pieces.append([(a, z) for a, z, _ in hits])
        if pieces:
            questions.append({"id": r["financebench_id"], "doc": d, "type": r["doc_type"],
                              "query": r["question"], "spans": pieces})
    del loc
print(f"questions with located evidence: {len(questions)}/{len(fb)}", flush=True)

tok = AutoTokenizer.from_pretrained(cfg["chunk_tokenizer"])
tcache = {}
lengths = {d: token_lengths(docs[d]["raw"], tok, tcache) for d in doc_names}

rows, q_rows = [], []


def write():
    for key, data in (("output", rows), ("output_questions", q_rows)):
        p = ROOT / cfg[key]
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", newline="", encoding="utf-8") as fh:
            fields = list(dict.fromkeys(k for r in data for k in r))  # open-mode rows have extra columns
            w = csv.DictWriter(fh, fieldnames=fields, restval="")
            w.writeheader()
            w.writerows(data)


def rrf(rank_lists, weights, k):
    """rank_lists: list of arrays of chunk indices, best first. Returns fused order (best first)."""
    score = {}
    for ranks, w in zip(rank_lists, weights):
        for r, c in enumerate(ranks, start=1):
            score[c] = score.get(c, 0.0) + w / (k + r)
    return sorted(score, key=lambda c: -score[c])


for size in cfg["sizes"]:
    t0 = time.time()
    # chunks exactly as in run_chunking_retrieval.py; flat index over all filings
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
    print(f"\n== size {size}: {len(ids)} chunks", flush=True)

    # relevant chunk indices (global) per question: inside its own filing, overlapping the evidence
    rel = {}
    for q in questions:
        a, b = offsets[q["doc"]]
        rel[q["id"]] = {c for c in range(a, b)
                        if any(is_relevant(flat_span[c], cp, MIN_OV) for piece in q["spans"] for cp in piece)}

    # ---- base rankings: single = within the filing (full order), open = over all chunks (top DEPTH)
    rank = {"single": {}, "open": {}}
    for ret in cfg["dense"]:
        if size not in ret["sizes"]:
            continue
        model, _ = load_encoder(ret["name"], ret.get("max_seq_length"), ret.get("dtype", "fp16"))
        bs = (ret.get("batch_sizes") or {}).get(size, ret.get("batch_size", 8))
        emb = _corpus_embeddings(model, ret["name"], ids, flat_text, bs).to(device)
        qe = model.encode([ret["query_prefix"] + q["query"] for q in questions], batch_size=16,
                          normalize_embeddings=True, convert_to_tensor=True).to(device=device, dtype=emb.dtype)
        rs, ro = {}, {}
        with torch.no_grad():
            for qi, q in enumerate(questions):
                sims = (emb @ qe[qi]).float()
                a, b = offsets[q["doc"]]
                rs[q["id"]] = (a + torch.argsort(sims[a:b], descending=True)).cpu().numpy()
                ro[q["id"]] = torch.topk(sims, min(DEPTH, len(ids))).indices.cpu().numpy()
        rank["single"][ret["label"]], rank["open"][ret["label"]] = rs, ro
        del model, emb
        if device == "cuda":
            torch.cuda.empty_cache()

    bm = cfg["bm25"]
    rs, ro = {}, {}
    by_doc = {}
    for q in questions:
        by_doc.setdefault(q["doc"], []).append(q)
    for d, qs in by_doc.items():  # single: per-filing index (as in the chunking study)
        a, b = offsets[d]
        retr, _ = bm25_index(flat_text[a:b], k1=bm["k1"], b=bm["b"], stemmer=None)
        qt = bm25s.tokenize([q["query"] for q in qs], stopwords="en", stemmer=None, show_progress=False)
        idx, _ = retr.retrieve(qt, k=b - a, show_progress=False)
        for row, q in enumerate(qs):
            rs[q["id"]] = a + np.asarray(idx[row])
    retr, _ = bm25_index(flat_text, k1=bm["k1"], b=bm["b"], stemmer=None)  # open: one global index
    qt = bm25s.tokenize([q["query"] for q in questions], stopwords="en", stemmer=None, show_progress=False)
    idx, _ = retr.retrieve(qt, k=min(DEPTH, len(ids)), show_progress=False)
    for row, q in enumerate(questions):
        ro[q["id"]] = np.asarray(idx[row])
    rank["single"]["BM25"], rank["open"]["BM25"] = rs, ro

    # ---- hybrids: every dense retriever x every RRF setting
    for mode in ("single", "open"):
        for ret in cfg["dense"]:
            if ret["label"] not in rank[mode]:
                continue
            for f in cfg["fusions"]:
                lab = f"{ret['label']} + BM25 ({f['name']})"
                rank[mode][lab] = {q["id"]: np.array(rrf([rank[mode][ret["label"]][q["id"]], rank[mode]["BM25"][q["id"]]],
                                                         [1.0, f["w_bm25"]], f["k"])) for q in questions}

    # ---- score
    for mode in ("single", "open"):
        for lab, rk in rank[mode].items():
            per_q = []
            for q in questions:
                order = rk[q["id"]]
                r_set = rel[q["id"]]
                flags = [c in r_set for c in order[:10]]
                first = next((i for i, v in enumerate(flags) if v), None)
                rec = {"mode": mode, "retriever": lab, "chunk_tokens": size, "financebench_id": q["id"],
                       "doc_type": q["type"], "hit@1": float(any(flags[:1])), "hit@5": float(any(flags[:5])),
                       "mrr@10": 0.0 if first is None else 1.0 / (first + 1)}
                if mode == "open":
                    a, b = offsets[q["doc"]]
                    rec["doc_top1"] = float(a <= order[0] < b)
                    rec["doc_share@5"] = float(np.mean([a <= c < b for c in order[:5]]))
                for B in BUDGETS:
                    if B < size:
                        continue
                    used, chosen, hit = 0, [], False
                    for c in order:
                        if used + flat_tok[c] > B:
                            break
                        used += flat_tok[c]
                        if flat_doc[c] == q["doc"]:
                            chosen.append(flat_span[c])
                        hit |= c in r_set
                    cov = evidence_coverage(chosen, q["spans"]) if chosen else 0.0
                    rec[f"cov@{B}"], rec[f"full@{B}"], rec[f"bhit@{B}"] = cov, float(cov >= FULL), float(hit)
                per_q.append(rec)
            q_rows.extend(per_q)
            for g, keep in (("all", lambda r: True), ("10k", lambda r: r["doc_type"] == "10k"),
                            ("other", lambda r: r["doc_type"] != "10k")):
                sel = [r for r in per_q if keep(r)]
                row = {"mode": mode, "retriever": lab, "chunk_tokens": size, "group": g, "n_questions": len(sel)}
                for m in ("hit@1", "hit@5", "mrr@10", "doc_top1", "doc_share@5"):
                    row[m] = round(float(np.mean([r[m] for r in sel])), 4) if m in sel[0] else ""
                for B in BUDGETS:
                    for m in ("cov", "full", "bhit"):
                        key = f"{m}@{B}"
                        row[key] = round(float(np.mean([r[key] for r in sel])), 4) if key in sel[0] else ""
                rows.append(row)
    write()
    print(f"  done [{time.time() - t0:.0f}s]", flush=True)

# ---- print the main table (all questions)
show = [B for B in BUDGETS]
print(f"\n{'mode':6s} {'retriever':44s} {'size':>5s} {'hit@1':>6s} {'hit@5':>6s} {'mrr':>6s} {'docT1':>6s} "
      + " ".join(f"{'full@' + str(B):>10s}" for B in show))
f = lambda v: f"{v:.3f}" if isinstance(v, float) else ""  # noqa: E731
for r in rows:
    if r["group"] != "all":
        continue
    print(f"{r['mode']:6s} {r['retriever']:44s} {r['chunk_tokens']:5d} {f(r['hit@1']):>6s} {f(r['hit@5']):>6s} "
          f"{f(r['mrr@10']):>6s} {f(r['doc_top1']):>6s} " + " ".join(f"{f(r[f'full@{B}']):>10s}" for B in show))
print("full@B = share of questions with >= 90% of the gold evidence in a context of B tokens; "
      "docT1 = top chunk from the right filing (open mode)")
print(f"\nwritten: {ROOT / cfg['output']}\n         {ROOT / cfg['output_questions']}")
