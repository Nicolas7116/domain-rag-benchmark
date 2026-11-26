"""RRF tuning on the FiQA dev split (dev only, no test labels).

Grid over the RRF constant k and the BM25 weight (dense weight fixed at 1) for each dense model.
Every grid point is scored by nDCG@10 of the fused run. The best point per dense model is then
re-ranked once with the chosen cross-encoder and reported next to the untuned hybrid (k=60, equal
weights) and the dense retriever alone.

Usage (repo root): .venv\\Scripts\\python.exe scripts\\run_rrf_tuning.py configs\\fiqa_dev_rrf_tuning.yaml
Expect about 5-10 minutes (the grid is cheap; the re-ranker runs only twice). Do not run while
another GPU job is running.
"""
import csv
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragbench.data import load_fiqa_corpus, load_fiqa_split  # noqa: E402
from ragbench.evaluation import evaluate_run  # noqa: E402
from ragbench.fusion import rrf_fuse  # noqa: E402
from ragbench.reranking import rerank_run  # noqa: E402
from ragbench.retrieval import bm25_run, dense_run  # noqa: E402

cfg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "configs" / "fiqa_dev_rrf_tuning.yaml"
cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

if cfg["split"] == "test":
    raise SystemExit("this script does not run on the test split; test runs are final runs only")

random.seed(cfg["seed"])
np.random.seed(cfg["seed"])
torch.manual_seed(cfg["seed"])

corpus = load_fiqa_corpus()
doc_ids = corpus["_id"].tolist()
doc_texts = corpus["text"].tolist()
doc_text = dict(zip(doc_ids, doc_texts))

queries_df, qrels = load_fiqa_split(cfg["split"])
queries = dict(zip(queries_df["_id"], queries_df["text"]))
print(f"split={cfg['split']} queries={len(queries)} corpus={len(doc_ids)}", flush=True)

k = cfg["k"]
bm = cfg["bm25"]
bm25 = bm25_run(doc_ids, doc_texts, queries, k=k, k1=bm["k1"], b=bm["b"], stemmer=bm["stemmer"])

dense = {}
for m in cfg["dense"]:
    print(f"dense: {m['label']}", flush=True)
    dense[m["label"]] = dense_run(m["name"], doc_ids, doc_texts, queries,
                                  query_prefix=m["query_prefix"], k=k)

grid_rows = []
best = {}  # label -> (ndcg, rrf_k, weight)
for label, drun in dense.items():
    for rrf_k in cfg["grid"]["rrf_k"]:
        for w in cfg["grid"]["bm25_weight"]:
            fused = rrf_fuse([bm25, drun], k=rrf_k, depth=k, weights=[w, 1.0])
            s = evaluate_run(fused, qrels)
            grid_rows.append({"dense": label, "rrf_k": rrf_k, "bm25_weight": w,
                              "ndcg@10": s["ndcg@10"], "mrr@10": s["mrr@10"],
                              "recall@10": s["recall@10"]})
            # strictly greater: on ties the first (smaller k, smaller weight) point is kept
            if label not in best or s["ndcg@10"] > best[label][0]:
                best[label] = (s["ndcg@10"], rrf_k, w)
    print(f"grid done: {label}", flush=True)

print()
print("nDCG@10 grid (rows: BM25 weight, columns: RRF k)")
for label in dense:
    print(f"\n{label}")
    print(f"{'w_bm25':>8s} " + " ".join(f"k={kk:<5d}" for kk in cfg["grid"]["rrf_k"]))
    for w in cfg["grid"]["bm25_weight"]:
        vals = [r["ndcg@10"] for r in grid_rows
                if r["dense"] == label and r["bm25_weight"] == w]
        print(f"{w:8.2f} " + " ".join(f"{v:7.3f}" for v in vals))

rr = cfg["reranker"]
best_rows = []
for label, drun in dense.items():
    _, best_k, best_w = best[label]
    candidates = {
        f"{label} alone": drun,
        "Hybrid RRF untuned (k=60, w=1)": rrf_fuse([bm25, drun], k=60, depth=k),
        f"Hybrid RRF tuned (k={best_k}, w_bm25={best_w})":
            rrf_fuse([bm25, drun], k=best_k, depth=k, weights=[best_w, 1.0]),
    }
    for name, run in candidates.items():
        s0 = evaluate_run(run, qrels)
        print(f"re-ranking: {label} / {name}", flush=True)
        s1 = evaluate_run(rerank_run(run, queries, doc_text, model_name=rr["name"],
                                     top_n=rr["top_n"]), qrels)
        best_rows.append({"dense": label, "system": name,
                          "ndcg@10": s0["ndcg@10"], "ndcg@10_rerank": s1["ndcg@10"],
                          "mrr@10": s0["mrr@10"], "mrr@10_rerank": s1["mrr@10"],
                          "recall@10": s0["recall@10"], "recall@10_rerank": s1["recall@10"]})

print()
print(f"{'dense':9s} {'system':42s} {'nDCG@10':>8s} {'+L12':>7s} {'MRR@10':>8s} {'R@10':>7s}")
for r in best_rows:
    print(f"{r['dense']:9s} {r['system']:42s} {r['ndcg@10']:8.3f} {r['ndcg@10_rerank']:7.3f} "
          f"{r['mrr@10']:8.3f} {r['recall@10']:7.3f}")

for path_key, rows in (("output_grid", grid_rows), ("output_best", best_rows)):
    out = ROOT / cfg[path_key]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"written: {out}")
