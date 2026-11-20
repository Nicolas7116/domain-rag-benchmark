"""Week 2 dev matrix: BM25, dense (two models), hybrid RRF (two models), each with and without
cross-encoder re-ranking. 10 configurations, dev split only.

Usage (repo root): .venv\\Scripts\\python.exe scripts\\run_matrix_dev.py configs\\fiqa_dev_matrix.yaml

Expect roughly 20-40 minutes on the RTX 3050 Ti: the dense embeddings are cached from the
baseline run, but the re-ranker scores about 125,000 query-passage pairs.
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

cfg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "configs" / "fiqa_dev_matrix.yaml"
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

hybrid = {label: rrf_fuse([bm25, run], k=cfg["rrf_k"], depth=k) for label, run in dense.items()}

first_stage = {"BM25": bm25}
for label in dense:
    first_stage[label] = dense[label]
    first_stage[f"Hybrid RRF ({label})"] = hybrid[label]

rr = cfg["reranker"]
results = []  # (system, reranked?, scores)
for name, run in first_stage.items():
    results.append((name, "no", evaluate_run(run, qrels)))
    print(f"re-ranking: {name}", flush=True)
    reranked = rerank_run(run, queries, doc_text, model_name=rr["name"], top_n=rr["top_n"])
    results.append((name, "yes", evaluate_run(reranked, qrels)))

print()
print(f"{'system':28s} {'rerank':>6s} {'nDCG@10':>8s} {'MRR@10':>8s} {'R@5':>7s} {'R@10':>7s}")
rows = []
for name, rerank, s in results:
    print(f"{name:28s} {rerank:>6s} {s['ndcg@10']:8.3f} {s['mrr@10']:8.3f} "
          f"{s['recall@5']:7.3f} {s['recall@10']:7.3f}")
    rows.append({"system": name, "rerank": rerank, "ndcg@10": s["ndcg@10"],
                 "mrr@10": s["mrr@10"], "recall@5": s["recall@5"], "recall@10": s["recall@10"]})

out = ROOT / cfg["output"]
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"\nwritten: {out}")
