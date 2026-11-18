"""Loaders for the local datasets in data/. Nothing here touches the network.

Split discipline (FiQA):
- train: only for the optional fine-tuning stretch goal.
- dev:   all tuning (RRF k, prompts, re-ranker cut-off, etc.).
- test:  final numbers only. Loading it requires allow_test=True, and the
         final-run script is the only place that should pass it.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
FIQA = DATA / "FiQA"
SPLITS = ("train", "dev", "test")


def load_fiqa_corpus() -> pd.DataFrame:
    """All FiQA passages: columns _id, title, text (57,638 rows)."""
    return pd.read_parquet(FIQA / "corpus-00000-of-00001.parquet")


def load_fiqa_queries() -> pd.DataFrame:
    """All FiQA queries across splits: columns _id, title, text (6,648 rows)."""
    return pd.read_parquet(FIQA / "queries-00000-of-00001.parquet")


def load_fiqa_qrels(split: str, allow_test: bool = False) -> dict[str, dict[str, int]]:
    """Relevance labels for one split as {query_id: {doc_id: score}}."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split == "test" and not allow_test:
        raise PermissionError("test labels are for final runs only; pass allow_test=True")
    df = pd.read_csv(FIQA / "qrels" / f"{split}.tsv", sep="\t", dtype=str)
    qrels: dict[str, dict[str, int]] = {}
    for qid, did, score in df[["query-id", "corpus-id", "score"]].itertuples(index=False):
        qrels.setdefault(qid, {})[did] = int(score)
    return qrels


def load_fiqa_split(split: str, allow_test: bool = False) -> tuple[pd.DataFrame, dict]:
    """Queries and qrels restricted to one split.

    Returns (queries_df, qrels) where queries_df only contains queries that have labels.
    """
    qrels = load_fiqa_qrels(split, allow_test=allow_test)
    queries = load_fiqa_queries()
    queries = queries[queries["_id"].isin(qrels.keys())].reset_index(drop=True)
    return queries, qrels


def load_financebench() -> pd.DataFrame:
    """FinanceBench: 150 questions with gold answers and evidence passages."""
    return pd.read_json(DATA / "FinanceBench" / "financebench_merged.jsonl", lines=True)
