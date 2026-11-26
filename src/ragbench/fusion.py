"""Reciprocal Rank Fusion (RRF): merge ranked lists by rank position, not by raw score.

For each document, RRF score = sum over lists of 1 / (k + rank), with rank starting at 1.
Scores from BM25 and cosine similarity are on different scales, so RRF avoids normalising them.
"""
from __future__ import annotations


def rrf_fuse(runs, k=60, depth=100, weights=None):
    """Fuse several runs ({query_id: {doc_id: score}}) into one run of the top `depth` documents.

    `weights` (one number per run, default all 1) scales each run's contribution. With the default
    this is plain RRF.
    """
    if weights is None:
        weights = [1.0] * len(runs)
    if len(weights) != len(runs):
        raise ValueError("weights must have one entry per run")
    qids = set()
    for run in runs:
        qids |= set(run)
    fused = {}
    for qid in qids:
        scores: dict[str, float] = {}
        for run, w in zip(runs, weights):
            ranked = sorted(run.get(qid, {}).items(), key=lambda kv: -kv[1])[:depth]
            for rank, (doc, _) in enumerate(ranked, start=1):
                scores[doc] = scores.get(doc, 0.0) + w / (k + rank)
        top = sorted(scores.items(), key=lambda kv: -kv[1])[:depth]
        fused[qid] = dict(top)
    return fused
