"""Re-ranker check on the FiQA dev split (dev only, no test labels).

The dev matrix showed that bge-reranker-base lowered nDCG@10 for both dense retrievers. This script
re-ranks the top candidates of BM25, MiniLM and bge-base with several cross-encoders and reports,
next to nDCG@10, two diagnostics:
  cand_recall@N  share of relevant passages that are in the top-N candidates (the ceiling for any
                 re-ranker, since it only reorders those N)
  auc            how often a relevant candidate is scored above a non-relevant one within the
                 top-N, averaged over queries. The 'none' row gives the same figure for the
                 first-stage scores, so the re-ranker is better at ordering the candidates only if
                 its auc is higher than the 'none' auc.

Usage (repo root): .venv\\Scripts\\python.exe scripts\\run_reranker_check.py configs\\fiqa_dev_reranker_latency.yaml
Expect roughly 15-30 minutes on the RTX 3050 Ti. Do not run while another GPU job is running.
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
from ragbench.reranking import rerank_run  # noqa: E402
from ragbench.retrieval import bm25_run, dense_run  # noqa: E402

cfg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "configs" / "fiqa_dev_reranker_latency.yaml"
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
top_n = cfg["rerank_top_n"]
bm = cfg["bm25"]

first_stage = {"BM25": bm25_run(doc_ids, doc_texts, queries, k=k, k1=bm["k1"], b=bm["b"],
                                stemmer=bm["stemmer"])}
for m in cfg["dense"]:
    print(f"dense: {m['label']}", flush=True)
    first_stage[m["label"]] = dense_run(m["name"], doc_ids, doc_texts, queries,
                                        query_prefix=m["query_prefix"], k=k)


def relevant(rel):
    return {d for d, s in rel.items() if s > 0}


def candidate_recall(run, n):
    """Mean share of each query's relevant passages found in the top-n of the run."""
    vals = []
    for q, rel in qrels.items():
        rel_docs = relevant(rel)
        if rel_docs:
            top = {d for d, _ in sorted(run[q].items(), key=lambda kv: -kv[1])[:n]}
            vals.append(len(rel_docs & top) / len(rel_docs))
    return float(np.mean(vals))


def candidate_auc(run, n=None):
    """Mean over queries of P(relevant candidate scored above a non-relevant one).

    Only queries with at least one relevant and one non-relevant candidate count.
    """
    vals = []
    for q, rel in qrels.items():
        rel_docs = relevant(rel)
        items = sorted(run[q].items(), key=lambda kv: -kv[1])
        if n is not None:
            items = items[:n]
        pos = [s for d, s in items if d in rel_docs]
        neg = [s for d, s in items if d not in rel_docs]
        if pos and neg:
            wins = sum((p > x) + 0.5 * (p == x) for p in pos for x in neg)
            vals.append(wins / (len(pos) * len(neg)))
    return float(np.mean(vals)) if vals else float("nan")


rows = []
for stage, run in first_stage.items():
    base = evaluate_run(run, qrels)
    rows.append({"first_stage": stage, "reranker": "none", "ndcg@10": base["ndcg@10"],
                 "mrr@10": base["mrr@10"], "recall@10": base["recall@10"],
                 f"cand_recall@{top_n}": candidate_recall(run, top_n),
                 "auc": candidate_auc(run, top_n)})
    for rr in cfg["rerankers"]:
        print(f"re-ranking {stage} with {rr['label']}", flush=True)
        reranked = rerank_run(run, queries, doc_text, model_name=rr["name"], top_n=top_n)
        s = evaluate_run(reranked, qrels)
        rows.append({"first_stage": stage, "reranker": rr["label"], "ndcg@10": s["ndcg@10"],
                     "mrr@10": s["mrr@10"], "recall@10": s["recall@10"],
                     f"cand_recall@{top_n}": candidate_recall(run, top_n),
                     "auc": candidate_auc(reranked)})

print()
print(f"{'first stage':12s} {'reranker':20s} {'nDCG@10':>8s} {'MRR@10':>8s} {'R@10':>7s} "
      f"{'cand_R@' + str(top_n):>10s} {'auc':>6s}")
for r in rows:
    print(f"{r['first_stage']:12s} {r['reranker']:20s} {r['ndcg@10']:8.3f} {r['mrr@10']:8.3f} "
          f"{r['recall@10']:7.3f} {r[f'cand_recall@{top_n}']:10.3f} {r['auc']:6.3f}")

out = ROOT / cfg["output_check"]
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"\nwritten: {out}")
