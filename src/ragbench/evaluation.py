"""Retrieval metrics with ranx. Qrels and runs are plain dicts: {query_id: {doc_id: score}}."""
from __future__ import annotations

DEFAULT_METRICS = ("ndcg@10", "mrr@10", "recall@5", "recall@10")


def evaluate_run(run, qrels, metrics=DEFAULT_METRICS):
    """Score a run against qrels for the queries in qrels. Returns {metric: value}.

    Queries in the run but not in qrels are dropped (they have no labels to score against).
    A query in qrels missing from the run is an error, so the run must cover every labelled query.
    """
    import ranx

    missing = set(qrels) - set(run)
    if missing:
        raise ValueError(f"run is missing {len(missing)} labelled queries")
    qrel_dict = {q: {d: int(s) for d, s in docs.items()} for q, docs in qrels.items()}
    run_dict = {q: run[q] for q in qrels}
    result = ranx.evaluate(ranx.Qrels.from_dict(qrel_dict), ranx.Run.from_dict(run_dict),
                           metrics=list(metrics))
    return dict(zip(metrics, result)) if isinstance(result, (list, tuple)) else dict(result)
