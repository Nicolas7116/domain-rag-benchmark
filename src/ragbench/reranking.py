"""Cross-encoder re-ranking of the top-N candidates of a run.

The cross-encoder reads each (query, passage) pair together, so it is more accurate than
embedding similarity but too slow for the whole corpus. Only the top_n candidates per query
are scored; the reordered list is returned as a run.
"""
from __future__ import annotations


def rerank_run(run, queries, doc_text, model_name="BAAI/bge-reranker-base", top_n=50,
               batch_size=64):
    """Re-score the top_n documents of each query with a cross-encoder.

    run:      {query_id: {doc_id: score}} from the first stage
    queries:  {query_id: text}
    doc_text: {doc_id: text}
    Returns {query_id: {doc_id: rerank_score}} for the top_n candidates only.
    """
    import torch
    from sentence_transformers import CrossEncoder

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CrossEncoder(model_name, device=device)

    keys, pairs = [], []
    for qid, cands in run.items():
        top = sorted(cands.items(), key=lambda kv: -kv[1])[:top_n]
        for doc, _ in top:
            keys.append((qid, doc))
            pairs.append((queries[qid], doc_text[doc]))

    scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=True)

    out: dict[str, dict[str, float]] = {}
    for (qid, doc), s in zip(keys, scores):
        out.setdefault(qid, {})[doc] = float(s)

    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return out
