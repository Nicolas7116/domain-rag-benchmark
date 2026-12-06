"""Long-context re-ranking on FinanceBench (RQ2 on long documents). No answer LLM.

First stage: Qwen3-Embedding ranks the chunks (inside the question's own filing, or over all 84
filings in open mode). Second stage: a re-ranker that reads whole long chunks re-scores the top N;
chunks below N keep their order. The ms-marco cross-encoders used on FiQA read only 512 tokens,
so they cannot judge 1024-token chunks; these two can:
  Qwen3-Reranker-0.6B   LLM-based: score = P("yes") that the chunk meets the query (model-card format,
                        with an instruction; two instructions compared on dev)
  bge-reranker-v2-m3    cross-encoder (XLM-R large), 8k-token input
Depth N, the reranker and the instruction are chosen on the DEV split (configs/financebench_split.yaml);
report TEST. Scores are cached on disk per (model, instruction, size, mode), so changing N is free.

Metrics per setting, size and group (all / dev / test): hit@1, hit@5, mrr@10, full@B, cov@B (as in
run_chunking_budget.py), and re-ranking seconds per question.

Outputs: results/financebench_rerank.csv, results/financebench_rerank_questions.csv
Usage (repo root, GPU free):
  .venv\\Scripts\\python.exe scripts\\run_financebench_rerank.py configs\\financebench_rerank.yaml
  --limit N   only the first N questions (quick check)
"""
import argparse
import csv
import hashlib
import json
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
from ragbench.data import DATA, load_financebench  # noqa: E402
from ragbench.filings import document_text  # noqa: E402
from ragbench.retrieval import _corpus_embeddings, load_encoder  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config", nargs="?", default=str(ROOT / "configs" / "financebench_rerank.yaml"))
ap.add_argument("--limit", type=int, default=None)
args = ap.parse_args()
cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
ev = yaml.safe_load((ROOT / cfg["evidence_config"]).read_text(encoding="utf-8"))
split = yaml.safe_load((ROOT / cfg["split"]).read_text(encoding="utf-8"))
dev_companies = set(split["dev"]["companies"])
torch.manual_seed(cfg["seed"])
device = "cuda" if torch.cuda.is_available() else "cpu"
BUDGETS, FULL, DEPTHS = sorted(cfg["budgets"]), cfg.get("full_coverage", 0.9), sorted(cfg["depths"])
CACHE = DATA / "cache" / "rerank"
CACHE.mkdir(parents=True, exist_ok=True)

# ---- questions and evidence (as in the chunking study) ----------------------------------------
fb = load_financebench().reset_index(drop=True)
doc_names = sorted(fb["doc_name"].unique())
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
            questions.append({"id": r["financebench_id"], "doc": d, "type": r["doc_type"], "query": r["question"],
                              "spans": pieces, "split": "dev" if r["company"] in dev_companies else "test"})
    del loc
questions.sort(key=lambda q: q["id"])
if args.limit:
    questions = questions[:args.limit]
print(f"questions {len(questions)} (dev {sum(q['split'] == 'dev' for q in questions)})", flush=True)
tok = AutoTokenizer.from_pretrained(cfg["chunk_tokenizer"])
tcache = {}
lengths = {d: token_lengths(docs[d]["raw"], tok, tcache) for d in doc_names}


# ---- re-rankers -------------------------------------------------------------------------------
class Qwen3Reranker:
    """Model-card usage of Qwen/Qwen3-Reranker-*: P("yes") from the last-token logits."""
    PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
              "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, name, max_length, batch_size, instruction):
        from transformers import AutoModelForCausalLM
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(device).eval()
        self.yes, self.no = self.tok.convert_tokens_to_ids("yes"), self.tok.convert_tokens_to_ids("no")
        self.pre = self.tok.encode(self.PREFIX, add_special_tokens=False)
        self.suf = self.tok.encode(self.SUFFIX, add_special_tokens=False)
        self.max_length, self.bs, self.instruction = max_length, batch_size, instruction

    @torch.no_grad()
    def score(self, query, passages):
        out = []
        for s in range(0, len(passages), self.bs):
            texts = [f"<Instruct>: {self.instruction}\n<Query>: {query}\n<Document>: {p}" for p in passages[s:s + self.bs]]
            enc = self.tok(texts, padding=False, truncation="longest_first", return_attention_mask=False,
                           max_length=self.max_length - len(self.pre) - len(self.suf))
            enc["input_ids"] = [self.pre + ids + self.suf for ids in enc["input_ids"]]
            enc = self.tok.pad(enc, padding=True, return_tensors="pt").to(device)
            logits = self.model(**enc, logits_to_keep=1).logits[:, -1, :]
            two = torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1).float()
            out += torch.softmax(two, dim=1)[:, 1].cpu().tolist()
        return out


class CrossEncoderReranker:
    def __init__(self, name, max_length, batch_size):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(name, max_length=max_length, device=device,
                                  model_kwargs={"dtype": torch.float16})
        self.bs = batch_size

    def score(self, query, passages):
        return [float(x) for x in self.model.predict([(query, p) for p in passages], batch_size=self.bs,
                                                     show_progress_bar=False)]


def make_reranker(r):
    if r["kind"] == "qwen3":
        return Qwen3Reranker(r["name"], r["max_length"], r["batch_size"], r["instruction"])
    return CrossEncoderReranker(r["name"], r["max_length"], r["batch_size"])


# ---- first stage (Qwen3-Embedding, cached chunk embeddings) ------------------------------------
fs = cfg["first_stage"]
rows, q_rows = [], []
for size in cfg["sizes"]:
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
    enc, _ = load_encoder(fs["name"], fs.get("max_seq_length"), fs.get("dtype", "fp16"))
    emb = _corpus_embeddings(enc, fs["name"], ids, flat_text, (fs.get("batch_sizes") or {}).get(size, 4)).to(device)
    qe = enc.encode([fs["query_prefix"] + q["query"] for q in questions], batch_size=16, normalize_embeddings=True,
                    convert_to_tensor=True).to(device=device, dtype=emb.dtype)
    sims = (qe @ emb.T).float().cpu().numpy()
    del enc, emb, qe
    torch.cuda.empty_cache()
    first = {}  # (mode, qid) -> full order (chunk indices, best first)
    for qi, q in enumerate(questions):
        a, b = offsets[q["doc"]]
        first[("single", q["id"])] = a + np.argsort(-sims[qi, a:b], kind="stable")
        if "open" in cfg["modes"]:
            first[("open", q["id"])] = np.argsort(-sims[qi], kind="stable")[:max(DEPTHS) + 200]
    rel = {q["id"]: {c for c in range(*offsets[q["doc"]])
                     if any(is_relevant(flat_span[c], cp, ev["min_overlap"]) for piece in q["spans"] for cp in piece)}
           for q in questions}

    def scores_of(order, q, rec):
        r_set = rel[q["id"]]
        flags = [c in r_set for c in order[:10]]
        first_hit = next((i for i, v in enumerate(flags) if v), None)
        rec.update({"hit@1": float(any(flags[:1])), "hit@5": float(any(flags[:5])),
                    "mrr@10": 0.0 if first_hit is None else 1 / (first_hit + 1)})
        for B in BUDGETS:
            used, chosen = 0, []
            for c in order:
                if used + flat_tok[c] > B:
                    break
                used += flat_tok[c]
                if flat_doc[c] == q["doc"]:
                    chosen.append(flat_span[c])
            cov = evidence_coverage(chosen, q["spans"]) if chosen else 0.0
            rec[f"cov@{B}"], rec[f"full@{B}"] = cov, float(cov >= FULL)
        return rec

    for mode in cfg["modes"]:
        for q in questions:  # first stage alone
            q_rows.append(scores_of(first[(mode, q["id"])], q, {"mode": mode, "setting": "Qwen3 (no re-ranking)",
                                                               "chunk_tokens": size, "depth": 0, "financebench_id": q["id"],
                                                               "split": q["split"], "doc_type": q["type"], "rerank_s": 0.0}))
    for r in cfg["rerankers"]:
        model = None
        for mode in cfg["modes"]:
            tag = hashlib.sha1(json.dumps([r["name"], r.get("instruction"), r["max_length"], size, mode,
                                           max(DEPTHS)]).encode()).hexdigest()[:12]
            cpath = CACHE / f"{r['label'].replace(' ', '_')}_{size}_{mode}_{tag}.json"
            cache = json.loads(cpath.read_text(encoding="utf-8")) if cpath.exists() else {}
            t_all, n_new, n_fill, n_diff = 0.0, 0, 0, 0
            for qi, q in enumerate(questions):
                top = [int(c) for c in first[(mode, q["id"])][:max(DEPTHS)]]
                if q["id"] in cache:  # store which chunks were scored (read by the generation script)
                    top_ids = [ids[c] for c in top]
                    if "top" not in cache[q["id"]]:
                        cache[q["id"]]["top"] = top_ids
                        n_fill += 1
                    elif cache[q["id"]]["top"] != top_ids:
                        n_diff += 1
                if q["id"] not in cache:
                    if model is None:
                        model = make_reranker(r)
                        print(f"loaded {r['label']}", flush=True)
                    t0 = time.time()
                    sc = model.score(q["query"], [flat_text[c] for c in top])
                    cache[q["id"]] = {"scores": sc, "seconds": time.time() - t0, "top": [ids[c] for c in top]}
                    n_new += 1
                    if n_new % 10 == 0:
                        cpath.write_text(json.dumps(cache), encoding="utf-8")
                        print(f"  {r['label']} {size} {mode}: {qi + 1}/{len(questions)}", flush=True)
                sc, secs = cache[q["id"]]["scores"], cache[q["id"]]["seconds"]
                t_all += secs
                for N in DEPTHS:
                    head = [c for _, c in sorted(zip(sc[:N], top[:N]), key=lambda x: -x[0])]
                    order = np.array(head + [int(c) for c in first[(mode, q["id"])][N:]])
                    q_rows.append(scores_of(order, q, {"mode": mode, "setting": r["label"], "chunk_tokens": size,
                                                       "depth": N, "financebench_id": q["id"], "split": q["split"],
                                                       "doc_type": q["type"], "rerank_s": secs * N / max(DEPTHS)}))
            cpath.write_text(json.dumps(cache), encoding="utf-8")
            if n_fill or n_diff:
                print(f"  {r['label']} {size} {mode}: chunk ids added to {n_fill} cached entries; "
                      f"{n_diff} entries whose first-stage top {max(DEPTHS)} differs from now (should be 0)", flush=True)
            print(f"{r['label']} size {size} {mode}: {n_new} new questions scored, "
                  f"{t_all / len(questions):.1f} s per question at depth {max(DEPTHS)}", flush=True)
        del model
        torch.cuda.empty_cache()

# ---- summary ------------------------------------------------------------------------------------
keys = sorted({(r["mode"], r["setting"], r["chunk_tokens"], r["depth"]) for r in q_rows},
              key=lambda k: (k[0], k[2], k[1] != "Qwen3 (no re-ranking)", k[1], k[3]))
for mode, st, size, N in keys:
    for g in ("all", "dev", "test"):
        sel = [r for r in q_rows if (r["mode"], r["setting"], r["chunk_tokens"], r["depth"]) == (mode, st, size, N)
               and (g == "all" or r["split"] == g)]
        if not sel:
            continue
        row = {"mode": mode, "setting": st, "chunk_tokens": size, "depth": N, "group": g, "n": len(sel)}
        for m in ["hit@1", "hit@5", "mrr@10"] + [f"{x}@{B}" for B in BUDGETS for x in ("full", "cov")] + ["rerank_s"]:
            row[m] = round(float(np.mean([r[m] for r in sel])), 4)
        rows.append(row)

for key, data in (("output", rows), ("output_questions", q_rows)):
    p = ROOT / cfg[key]
    if args.limit:
        p = p.with_name(p.stem + "_limit" + p.suffix)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    print(f"written: {p}")

print(f"\n{'mode':6s} {'setting':24s} {'size':>5s} {'N':>3s} {'group':>5s} {'hit@1':>6s} {'mrr':>6s} "
      + " ".join(f"{'full@' + str(B):>10s}" for B in BUDGETS) + f" {'s/q':>6s}")
for r in rows:
    if r["group"] == "all" and not args.limit:
        continue  # dev and test shown (choices on dev, results on test)
    print(f"{r['mode']:6s} {r['setting'][:24]:24s} {r['chunk_tokens']:5d} {r['depth']:3d} {r['group']:>5s} "
          f"{r['hit@1']:6.3f} {r['mrr@10']:6.3f} " + " ".join(f"{r[f'full@{B}']:10.3f}" for B in BUDGETS)
          + f" {r['rerank_s']:6.2f}")
