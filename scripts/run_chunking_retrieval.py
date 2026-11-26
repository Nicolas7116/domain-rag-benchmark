"""Chunking study, retrieval part (RQ3), on FinanceBench. No LLM, no test-split issue.

Single-document setting: each filing is cut into chunks of a given size (in tokens), and each
question is searched only among the chunks of its own source filing. The gold evidence is located
in the filing text (word range); a retrieved chunk is relevant if it overlaps that range enough
(see ragbench.chunking.is_relevant). Per retriever and chunk size it reports:

  hit@k         share of questions with a relevant chunk in the top k (k from the config)
  mrr@10        mean reciprocal rank of the first relevant chunk
  piece_rec@5   share of a question's evidence pieces that some top-5 chunk covers (questions have
                1-3 pieces; a multi-piece question needs several chunks)
  trunc_share   share of chunks longer than the model's input limit (the model never sees the rest)
  n_chunks      total chunks over all filings

If the same passage appears more than once in a filing (10-Ks repeat text across sections), every
copy counts as gold. Evidence locations are listed per piece in
results/financebench_evidence_location.csv; check them first with scripts/check_chunking_data.py.
Questions whose evidence cannot be located are left out. Results are also split by document type (10-K vs the
rest). The CSV is rewritten after every setting, so a crash loses nothing.

Usage (repo root): .venv\\Scripts\\python.exe scripts\\run_chunking_retrieval.py configs\\financebench_chunking.yaml
Expect roughly 30-60 minutes on the RTX 3050 Ti (the filings hold about 7.7 M tokens, embedded once
per dense setting); chunk embeddings are cached, so a re-run is fast. Do not run while another GPU job is running.
"""
import csv
import random
from collections import Counter
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import bm25s  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from ragbench.chunking import (EvidenceLocator, chunk_spans, is_relevant,  # noqa: E402
                               split_words, token_lengths)
from ragbench.data import load_financebench  # noqa: E402
from ragbench.filings import document_text  # noqa: E402
from ragbench.retrieval import _corpus_embeddings, bm25_index  # noqa: E402

cfg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "configs" / "financebench_chunking.yaml"
cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

random.seed(cfg["seed"])
np.random.seed(cfg["seed"])
torch.manual_seed(cfg["seed"])
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---- questions, filings, evidence locations ---------------------------------------------------
fb = load_financebench()
if cfg["doc_types"] != "all":
    fb = fb[fb["doc_type"].isin(cfg["doc_types"])]
fb = fb.reset_index(drop=True)
doc_names = sorted(fb["doc_name"].unique())
print(f"questions={len(fb)} documents={len(doc_names)} device={device}", flush=True)

em = cfg["evidence_match"]
docs = {}  # doc_name -> {"raw": [...], "norm": [...]}
for d in doc_names:
    raw, norm = split_words(document_text(d))
    docs[d] = {"raw": raw, "norm": norm}

questions = []  # one dict per question that has at least one located evidence piece
location_rows = []  # one row per evidence piece
manual_spans = cfg.get("manual_spans") or {}
reviewed_copies = cfg.get("reviewed_copies") or {}
for d in doc_names:
    loc = EvidenceLocator(docs[d]["norm"], n=em["ngram"], min_frac=em["min_frac"],
                          alt_frac=em.get("alt_frac"), numeric_fallback=em.get("numeric_fallback", True))
    for _, r in fb[fb["doc_name"] == d].iterrows():
        pieces = []  # per evidence piece: list of alternative (start, end) word ranges
        for pi, e in enumerate(r["evidence"]):
            key = f"{r['financebench_id']}:{pi}"
            method, hits = loc.locate(e["evidence_text"], manual_spans.get(key), reviewed_copies.get(key))
            if key in manual_spans and method != "manual":
                print(f"note: {key} has a manual span but was located by {method}", flush=True)
            location_rows.append({"financebench_id": r["financebench_id"], "piece": pi, "doc_name": d,
                                  "doc_type": r["doc_type"], "method": method,
                                  "score": round(hits[0][2], 3) if hits else None,
                                  "copies": len(hits),
                                  "start": hits[0][0] if hits else None,
                                  "end": hits[0][1] if hits else None})
            if hits:
                pieces.append([(a, z) for a, z, _ in hits])
        if pieces:
            questions.append({"id": r["financebench_id"], "doc": d, "type": r["doc_type"],
                              "query": r["question"], "spans": pieces})
    del loc  # free the n-gram index

out_ev = ROOT / cfg["output_evidence"]
out_ev.parent.mkdir(parents=True, exist_ok=True)
with out_ev.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(location_rows[0]))
    w.writeheader()
    w.writerows(location_rows)
methods = Counter(x["method"] for x in location_rows)
n_multi = sum(x["copies"] > 1 for x in location_rows)
print(f"evidence pieces: {len(location_rows)}; located by words {methods['words']}, by words+numbers {methods['words+numbers']}, by numbers "
      f"{methods['numbers']}, by hand {methods['manual']}, not located {methods['none']}; "
      f"pieces with more than one copy in the filing: {n_multi}; "
      f"questions kept: {len(questions)}/{len(fb)} (details: {out_ev})", flush=True)
if methods["none"]:
    print("WARNING: some evidence pieces were not located; see the CSV (method = none)", flush=True)

GROUPS = {"all": lambda t: True, "10k": lambda t: t == "10k", "other": lambda t: t != "10k"}
KS = cfg["ks"]
MRR_K = 10


def score_questions(ranked_chunks, chunk_spans_by_doc):
    """ranked_chunks[q_index] = list of chunk indices (within the question's doc), best first."""
    per_q = []
    for q, ranking in zip(questions, ranked_chunks):
        spans = chunk_spans_by_doc[q["doc"]]
        # rel[i][j]: chunk at rank i is relevant to evidence piece j (any copy of it)
        rel = [[any(is_relevant(spans[c], copy, cfg["min_overlap"]) for copy in piece) for piece in q["spans"]]
               for c in ranking[:MRR_K]]
        any_rel = [any(row) for row in rel]
        first = next((i for i, v in enumerate(any_rel) if v), None)
        rec = {f"hit@{k}": float(any(any_rel[:k])) for k in KS}
        rec["mrr@10"] = 0.0 if first is None else 1.0 / (first + 1)
        covered = [any(rel[i][j] for i in range(min(5, len(rel)))) for j in range(len(q["spans"]))]
        rec["piece_rec@5"] = sum(covered) / len(covered)
        rec["type"] = q["type"]
        per_q.append(rec)
    return per_q


def summarise(per_q, label, size, overlap, n_chunks, trunc_share):
    rows = []
    for g, keep in GROUPS.items():
        sel = [r for r in per_q if keep(r["type"])]
        if not sel:
            continue
        row = {"retriever": label, "chunk_tokens": size, "overlap": overlap, "group": g,
               "n_questions": len(sel), "n_chunks": n_chunks, "trunc_share": round(trunc_share, 4)}
        for k in KS:
            row[f"hit@{k}"] = float(np.mean([r[f"hit@{k}"] for r in sel]))
        row["mrr@10"] = float(np.mean([r["mrr@10"] for r in sel]))
        row["piece_rec@5"] = float(np.mean([r["piece_rec@5"] for r in sel]))
        rows.append(row)
    return rows


def chunk_corpus(lengths_by_doc, size, overlap):
    spans = {d: chunk_spans(lengths_by_doc[d], size, overlap) for d in doc_names}
    texts = {d: [" ".join(docs[d]["raw"][a:b]) for a, b in spans[d]] for d in doc_names}
    return spans, texts


all_rows = []


def write_results():
    out = ROOT / cfg["output"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)


for ret in cfg["retrievers"]:
    label = ret["label"]
    if ret["kind"] == "dense":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(ret["name"], device=device)
        if device == "cuda":
            model.half()
        tokenizer = model.tokenizer
        max_tokens = model.max_seq_length
        print(f"\n{label}: input limit {max_tokens} tokens", flush=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(ret["tokenizer"])
        max_tokens = None
        model = None
        print(f"\n{label}: BM25", flush=True)

    tok_cache = {}
    lengths_by_doc = {d: token_lengths(docs[d]["raw"], tokenizer, tok_cache) for d in doc_names}

    for size in ret["sizes"]:
        for overlap in cfg["overlaps"]:
            t0 = time.time()
            spans, texts = chunk_corpus(lengths_by_doc, size, overlap)
            n_chunks = sum(len(v) for v in spans.values())
            if max_tokens:
                # tokens of a chunk = sum of its words' tokens + 2 special tokens
                over = sum(int(lengths_by_doc[d][a:b].sum()) + 2 > max_tokens
                           for d in doc_names for a, b in spans[d])
                trunc_share = over / n_chunks
            else:
                trunc_share = 0.0
            print(f"{label} size={size} overlap={overlap}: {n_chunks} chunks, "
                  f"truncated by the model: {trunc_share:.1%}", flush=True)

            ranked = [None] * len(questions)
            if ret["kind"] == "dense":
                chunk_ids = [f"{d}|{size}|{overlap}|{i}" for d in doc_names for i in range(len(spans[d]))]
                chunk_texts = [t for d in doc_names for t in texts[d]]
                emb = _corpus_embeddings(model, ret["name"], chunk_ids, chunk_texts,
                                         ret["batch_size"]).to(device)
                offsets, pos = {}, 0
                for d in doc_names:
                    offsets[d] = (pos, pos + len(spans[d]))
                    pos += len(spans[d])
                q_emb = model.encode([ret["query_prefix"] + q["query"] for q in questions],
                                     batch_size=64, normalize_embeddings=True,
                                     convert_to_tensor=True).to(device=device, dtype=emb.dtype)
                with torch.no_grad():
                    for qi, q in enumerate(questions):
                        a, b = offsets[q["doc"]]
                        sims = (emb[a:b] @ q_emb[qi]).float()
                        top = torch.topk(sims, min(MRR_K, b - a)).indices.cpu().tolist()
                        ranked[qi] = top
                del emb
                if device == "cuda":
                    torch.cuda.empty_cache()
            else:
                by_doc = {}
                for qi, q in enumerate(questions):
                    by_doc.setdefault(q["doc"], []).append(qi)
                for d, qis in by_doc.items():
                    retriever, _ = bm25_index(texts[d], k1=ret["k1"], b=ret["b"], stemmer=None)
                    q_tok = bm25s.tokenize([questions[qi]["query"] for qi in qis], stopwords="en",
                                           stemmer=None, show_progress=False)
                    idx, _ = retriever.retrieve(q_tok, k=min(MRR_K, len(texts[d])), show_progress=False)
                    for row, qi in enumerate(qis):
                        ranked[qi] = [int(j) for j in idx[row]]

            rows = summarise(score_questions(ranked, spans), label, size, overlap, n_chunks, trunc_share)
            all_rows.extend(rows)
            write_results()
            r = next(x for x in rows if x["group"] == "all")
            print(f"  all ({r['n_questions']} q): " + " ".join(f"hit@{k} {r[f'hit@{k}']:.3f}" for k in KS)
                  + f"  mrr@10 {r['mrr@10']:.3f}  piece_rec@5 {r['piece_rec@5']:.3f}"
                  + f"  [{time.time() - t0:.0f}s]", flush=True)

    if model is not None:
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

print()
hdr = f"{'retriever':9s} {'tokens':>6s} {'ovl':>4s} {'group':>5s} {'n_q':>4s} " + " ".join(f"{'hit@' + str(k):>6s}" for k in KS) \
      + f" {'mrr@10':>7s} {'pc_rec@5':>8s} {'trunc':>6s} {'chunks':>7s}"
print(hdr)
for r in all_rows:
    print(f"{r['retriever']:9s} {r['chunk_tokens']:6d} {r['overlap']:4.1f} {r['group']:>5s} {r['n_questions']:4d} "
          + " ".join(f"{r[f'hit@{k}']:6.3f}" for k in KS)
          + f" {r['mrr@10']:7.3f} {r['piece_rec@5']:8.3f} {r['trunc_share']:6.1%} {r['n_chunks']:7d}")
print(f"\nwritten: {ROOT / cfg['output']}")
