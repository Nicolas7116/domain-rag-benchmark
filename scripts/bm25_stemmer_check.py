"""Check how BM25 stemming changes nDCG@10 on the FiQA dev split. BM25 only, no dense models.

Compares stemmer=None against stemmer="english" and prints both next to the BEIR reference (0.236).
Dev split only: the test split is reserved for final runs and is not loaded here.

Run from the repo root:  .venv\\Scripts\\python.exe scripts\\bm25_stemmer_check.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragbench.data import load_fiqa_corpus, load_fiqa_split  # noqa: E402
from ragbench.evaluation import evaluate_run  # noqa: E402
from ragbench.retrieval import bm25_run  # noqa: E402

REFERENCE_NDCG10 = 0.236  # BEIR paper, Table 2, FiQA-2018, BM25

corpus = load_fiqa_corpus()
doc_ids = corpus["_id"].tolist()
doc_texts = corpus["text"].tolist()

queries_df, qrels = load_fiqa_split("dev")
queries = dict(zip(queries_df["_id"], queries_df["text"]))

print(f"dev queries: {len(queries)}  corpus: {len(doc_ids)}")
print(f"{'stemmer':12s} {'nDCG@10':>8s} {'MRR@10':>8s} {'R@10':>7s} {'vs BEIR':>9s}")

for stemmer in (None, "english"):
    run = bm25_run(doc_ids, doc_texts, queries, k=100, k1=1.2, b=0.75, stemmer=stemmer)
    scores = evaluate_run(run, qrels)
    ndcg = scores["ndcg@10"]
    print(f"{str(stemmer):12s} {ndcg:8.3f} {scores['mrr@10']:8.3f} {scores['recall@10']:7.3f} "
          f"{ndcg - REFERENCE_NDCG10:+9.3f}")
