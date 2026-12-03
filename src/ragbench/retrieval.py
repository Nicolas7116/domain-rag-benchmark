"""First-stage retrieval: BM25 (bm25s) and exact dense search (sentence-transformers + torch).

A run is a dict {query_id: {doc_id: score}} holding the top-k documents per query.
Dense search is exact: every query is scored against every passage (57k x dim fits in memory).
Corpus embeddings are cached on disk, keyed by model name and corpus fingerprint.
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import numpy as np
import torch

from .data import DATA

EMB_CACHE = DATA / "cache" / "embeddings"


def _fingerprint(doc_ids: list[str]) -> str:
    return hashlib.sha1("\n".join(doc_ids).encode("utf-8")).hexdigest()[:12]


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def bm25_index(doc_texts, k1=1.2, b=0.75, stemmer=None):
    """Build a BM25 index over the corpus. Returns (retriever, stemmer_object).

    Pass the returned stemmer_object to bm25s.tokenize when tokenising queries.
    """
    import bm25s

    if isinstance(stemmer, str):  # a language name, e.g. "english", needs the PyStemmer package
        try:
            import Stemmer  # PyStemmer
        except ImportError as exc:
            raise ImportError("stemmer: english needs PyStemmer; install it with "
                              "'.venv\\Scripts\\python.exe -m pip install PyStemmer', "
                              "or set stemmer: null in the config") from exc
        stemmer = Stemmer.Stemmer(stemmer)

    corpus_tokens = bm25s.tokenize(doc_texts, stopwords="en", stemmer=stemmer, show_progress=False)
    retriever = bm25s.BM25(k1=k1, b=b)
    retriever.index(corpus_tokens, show_progress=False)
    return retriever, stemmer


def bm25_run(doc_ids, doc_texts, queries, k=100, k1=1.2, b=0.75, stemmer=None):
    """BM25 over the corpus. queries is {query_id: text}. Returns a run."""
    import bm25s

    retriever, stemmer = bm25_index(doc_texts, k1=k1, b=b, stemmer=stemmer)

    qids = list(queries)
    q_tokens = bm25s.tokenize([queries[q] for q in qids], stopwords="en",
                              stemmer=stemmer, show_progress=False)
    kk = min(k, len(doc_ids))
    indices, scores = retriever.retrieve(q_tokens, k=kk, show_progress=False)
    run = {}
    for qi, qid in enumerate(qids):
        run[qid] = {doc_ids[int(j)]: float(s) for j, s in zip(indices[qi], scores[qi])}
    return run


def load_encoder(model_name, max_seq_length=None, dtype="fp16"):
    """Load a sentence-transformers model on the GPU (if any).

    dtype: "fp16" (default, used for MiniLM and bge) or "bf16" (safer for decoder-based embedders
    such as Qwen3-Embedding, whose activations can overflow in fp16). max_seq_length overrides the
    model's input limit (longer inputs are truncated by the model).
    """
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)
    if max_seq_length:
        model.max_seq_length = int(max_seq_length)
    if device == "cuda":
        model.to(torch.bfloat16 if dtype == "bf16" else torch.float16)
    return model, device


def _corpus_embeddings(model, model_name, doc_ids, doc_texts, batch_size, tag=""):
    """Embed the corpus once and cache it to disk (float16 .npy). `tag` separates caches of the
    same model with different settings (e.g. a non-default input limit)."""
    EMB_CACHE.mkdir(parents=True, exist_ok=True)
    path = EMB_CACHE / f"{_safe(model_name)}{tag}_{_fingerprint(doc_ids)}.npy"
    if path.exists():
        arr = np.load(path)
    else:
        arr = model.encode(doc_texts, batch_size=batch_size, normalize_embeddings=True,
                           convert_to_tensor=True, show_progress_bar=True)
        arr = arr.float().cpu().numpy().astype(np.float16)  # via float32: numpy has no bfloat16
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp.npy")
        np.save(tmp, arr)
        os.replace(tmp, path)
    return torch.from_numpy(arr)


def dense_index(model_name, doc_ids, doc_texts, batch_size=64, max_seq_length=None, dtype="fp16"):
    """Load the embedding model and the (cached) corpus embeddings onto the device.

    Returns (model, doc_emb, device). The corpus is embedded on the first call only.
    fp16 fits the 4 GB card comfortably; cosine ranking is unaffected in practice.
    """
    model, device = load_encoder(model_name, max_seq_length, dtype)
    tag = f"_len{int(max_seq_length)}" if max_seq_length else ""
    doc_emb = _corpus_embeddings(model, model_name, doc_ids, doc_texts, batch_size, tag).to(device)
    return model, doc_emb, device


def dense_run(model_name, doc_ids, doc_texts, queries, query_prefix="", k=100,
              batch_size=64, query_batch=256, max_seq_length=None, dtype="fp16"):
    """Exact dense retrieval with cosine similarity (embeddings are normalised).

    query_prefix is prepended to queries only (for example the bge retrieval instruction).
    """
    model, doc_emb, device = dense_index(model_name, doc_ids, doc_texts, batch_size,
                                         max_seq_length, dtype)

    qids = list(queries)
    q_texts = [query_prefix + queries[q] for q in qids]
    q_emb = model.encode(q_texts, batch_size=batch_size, normalize_embeddings=True,
                         convert_to_tensor=True).to(device=device, dtype=doc_emb.dtype)

    kk = min(k, len(doc_ids))
    run = {}
    with torch.no_grad():
        for start in range(0, len(qids), query_batch):
            block = q_emb[start:start + query_batch]
            sims = block @ doc_emb.T
            top_s, top_i = torch.topk(sims.float(), kk, dim=1)
            top_s, top_i = top_s.cpu().numpy(), top_i.cpu().numpy()
            for row, (scores, idx) in enumerate(zip(top_s, top_i)):
                qid = qids[start + row]
                run[qid] = {doc_ids[int(j)]: float(s) for j, s in zip(idx, scores)}
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return run
