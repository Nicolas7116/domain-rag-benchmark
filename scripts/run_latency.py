"""Per-query latency of each retrieval pipeline on the FiQA dev split (dev only, no test labels).

Measures one query at a time (batch size 1), as in an interactive system:
  BM25      tokenise the query and retrieve the top-k
  dense     encode the query and search all passage embeddings (embeddings are precomputed)
  RRF       fuse the BM25 and dense lists
  re-rank   score the top-N candidates with a cross-encoder (N query-passage pairs in one batch)
The GPU is synchronised around every measurement. The first `warmup` queries are run and dropped.
Hybrid latency is the sum BM25 + dense + RRF (run one after the other, not in parallel).

Usage (repo root): .venv\\Scripts\\python.exe scripts\\run_latency.py configs\\fiqa_dev_reranker_latency.yaml
Expect a few minutes. Close other GPU jobs first, or the numbers will be too high.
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
from sentence_transformers import CrossEncoder  # noqa: E402

from ragbench.data import load_fiqa_corpus, load_fiqa_split  # noqa: E402
from ragbench.fusion import rrf_fuse  # noqa: E402
from ragbench.retrieval import bm25_index, dense_index  # noqa: E402

cfg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "configs" / "fiqa_dev_reranker_latency.yaml"
cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

if cfg["split"] == "test":
    raise SystemExit("this script does not run on the test split; test runs are final runs only")

random.seed(cfg["seed"])
np.random.seed(cfg["seed"])
torch.manual_seed(cfg["seed"])

use_cuda = torch.cuda.is_available()
device = "cuda" if use_cuda else "cpu"


def sync():
    if use_cuda:
        torch.cuda.synchronize()


def timed(fn):
    """Run fn() and return (result, milliseconds), with the GPU synchronised around it."""
    sync()
    t0 = time.perf_counter()
    out = fn()
    sync()
    return out, (time.perf_counter() - t0) * 1000.0


def free_gpu():
    if use_cuda:
        torch.cuda.empty_cache()


corpus = load_fiqa_corpus()
doc_ids = corpus["_id"].tolist()
doc_texts = corpus["text"].tolist()
doc_text = dict(zip(doc_ids, doc_texts))

queries_df, _ = load_fiqa_split(cfg["split"])
all_queries = dict(zip(queries_df["_id"], queries_df["text"]))
warmup = cfg["latency"]["warmup"]
n_timed = cfg["latency"]["n_queries"]
qids = list(all_queries)[: warmup + n_timed]
queries = {q: all_queries[q] for q in qids}

k = min(cfg["k"], len(doc_ids))
top_n = cfg["rerank_top_n"]
print(f"device={device}" + (f" ({torch.cuda.get_device_name(0)})" if use_cuda else "")
      + f" queries={len(qids)} (warm-up {warmup}) corpus={len(doc_ids)}", flush=True)

# ---- BM25 ---------------------------------------------------------------------------------
bm = cfg["bm25"]
retriever, stemmer = bm25_index(doc_texts, k1=bm["k1"], b=bm["b"], stemmer=bm["stemmer"])


def bm25_one(text):
    toks = bm25s.tokenize([text], stopwords="en", stemmer=stemmer, show_progress=False)
    idx, sc = retriever.retrieve(toks, k=k, show_progress=False)
    return {doc_ids[int(j)]: float(s) for j, s in zip(idx[0], sc[0])}


bm25_runs, bm25_ms = {}, []
for q in qids:
    run_q, ms = timed(lambda: bm25_one(queries[q]))
    bm25_runs[q] = run_q
    bm25_ms.append(ms)
bm25_ms = np.array(bm25_ms)
print("BM25 done", flush=True)

# ---- dense --------------------------------------------------------------------------------
dense_runs, dense_ms = {}, {}
for m in cfg["dense"]:
    label = m["label"]
    model, doc_emb, dev = dense_index(m["name"], doc_ids, doc_texts)

    def dense_one(text, model=model, doc_emb=doc_emb, dev=dev, prefix=m["query_prefix"]):
        with torch.no_grad():
            q_emb = model.encode([prefix + text], normalize_embeddings=True,
                                 convert_to_tensor=True).to(device=dev, dtype=doc_emb.dtype)
            top_s, top_i = torch.topk((q_emb @ doc_emb.T).float(), k, dim=1)
        top_s, top_i = top_s[0].cpu().numpy(), top_i[0].cpu().numpy()
        return {doc_ids[int(j)]: float(v) for j, v in zip(top_i, top_s)}

    dense_runs[label] = {}
    times = []
    for q in qids:
        run_q, ms = timed(lambda: dense_one(queries[q]))
        dense_runs[label][q] = run_q
        times.append(ms)
    dense_ms[label] = np.array(times)
    del model, doc_emb
    free_gpu()
    print(f"dense {label} done", flush=True)

# ---- RRF ----------------------------------------------------------------------------------
hybrid_runs, rrf_ms = {}, {}
for label in dense_runs:
    hybrid_runs[label] = {}
    times = []
    for q in qids:
        fused, ms = timed(lambda: rrf_fuse([{q: bm25_runs[q]}, {q: dense_runs[label][q]}],
                                           k=cfg["rrf_k"], depth=k)[q])
        hybrid_runs[label][q] = fused
        times.append(ms)
    rrf_ms[label] = np.array(times)
print("RRF done", flush=True)

# ---- re-ranking ---------------------------------------------------------------------------
stages = {"BM25": bm25_runs}
for label in dense_runs:
    stages[label] = dense_runs[label]
    stages[f"Hybrid RRF ({label})"] = hybrid_runs[label]


def rerank_one(ce, q, runs):
    cands = sorted(runs[q].items(), key=lambda kv: -kv[1])[:top_n]
    pairs = [(queries[q], doc_text[d]) for d, _ in cands]
    return ce.predict(pairs, batch_size=top_n, show_progress_bar=False)


rerank_ms = {}
for rr in cfg["rerankers"]:
    ce = CrossEncoder(rr["name"], device=device)
    for stage, runs in stages.items():
        times = []
        for q in qids:
            _, ms = timed(lambda: rerank_one(ce, q, runs))
            times.append(ms)
        rerank_ms[(rr["label"], stage)] = np.array(times)
    del ce
    free_gpu()
    print(f"re-ranker {rr['label']} done", flush=True)


# ---- report -------------------------------------------------------------------------------
def stats(arr):
    a = np.asarray(arr)[warmup:]
    return float(a.mean()), float(np.percentile(a, 95))


first_stage_ms = {"BM25": bm25_ms}
for label in dense_runs:
    first_stage_ms[label] = dense_ms[label]
    first_stage_ms[f"Hybrid RRF ({label})"] = bm25_ms + dense_ms[label] + rrf_ms[label]

rows = []
for stage, base in first_stage_ms.items():
    mean_ms, p95_ms = stats(base)
    rows.append({"pipeline": stage, "reranker": "none", "mean_ms": mean_ms, "p95_ms": p95_ms})
    for rr in cfg["rerankers"]:
        mean_ms, p95_ms = stats(base + rerank_ms[(rr["label"], stage)])
        rows.append({"pipeline": stage, "reranker": rr["label"], "mean_ms": mean_ms, "p95_ms": p95_ms})

print()
print(f"per-query latency in ms ({n_timed} timed queries, batch size 1, re-ranking {top_n} candidates)")
print(f"{'pipeline':26s} {'reranker':20s} {'mean':>9s} {'p95':>9s}")
for r in rows:
    print(f"{r['pipeline']:26s} {r['reranker']:20s} {r['mean_ms']:9.1f} {r['p95_ms']:9.1f}")

out = ROOT / cfg["output_latency"]
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"\nwritten: {out}")
