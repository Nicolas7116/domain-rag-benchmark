"""Chunking study at EQUAL CONTEXT SIZE (RQ3). No LLM.

hit@k compares retrievers at a fixed NUMBER of chunks, so bigger chunks give the LLM more text:
top 5 x 1024 tokens is ~5,000 tokens, top 5 x 128 is ~640. Here every retriever and chunk size
gets the same token BUDGET instead: chunks are taken in rank order (inside the question's own
filing) until the next one would not fit. For each budget it reports how much of the gold
evidence the context holds, which is what predicted answer accuracy in the generation run
(accuracy 0.90-0.94 when >= 90% of the evidence was in the context):
  mean_coverage    mean share of the gold evidence inside the context (ragbench.chunking.evidence_coverage)
  full_coverage    share of questions with >= 90% of their evidence inside the context
  hit              share of questions with at least one relevant chunk (same rule as hit@k)
  n_chunks_used    mean number of chunks that fit
A random ranking (mean over `random_repeats` shuffles) gives the chance level per size and budget.
A size larger than the budget is skipped (not even one chunk fits).

Retrievers, sizes and chunks are read from the chunking configs listed under `sources`, so they
are exactly those of the chunking study, and the chunk embeddings come from its cache (only the
150 queries are encoded; a missing cache would be computed, which takes long, so run the
chunking configs first). Budgets are in bge tokens, the unit of the chunk sizes.

Outputs
  results/financebench_chunking_budget.csv            one row per retriever x size x overlap x budget x group
  results/financebench_chunking_budget_questions.csv  one row per question as well (for paired tests)

Usage (repo root, GPU free; a few minutes):
  .venv\\Scripts\\python.exe scripts\\run_chunking_budget.py configs\\financebench_chunking_budget.yaml
"""
import csv
import random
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

from ragbench.chunking import (EvidenceLocator, chunk_spans, evidence_coverage, is_relevant,  # noqa: E402
                               split_words, token_lengths)
from ragbench.data import load_financebench  # noqa: E402
from ragbench.filings import document_text  # noqa: E402
from ragbench.retrieval import _corpus_embeddings, bm25_index, load_encoder  # noqa: E402

cfg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "configs" / "financebench_chunking_budget.yaml"
cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
ev = yaml.safe_load((ROOT / cfg["evidence_config"]).read_text(encoding="utf-8"))
random.seed(cfg["seed"])
np.random.seed(cfg["seed"])
torch.manual_seed(cfg["seed"])
device = "cuda" if torch.cuda.is_available() else "cpu"
BUDGETS = sorted(cfg["budgets"])
FULL = cfg.get("full_coverage", 0.9)

# ---- settings from the chunking configs (deduplicated by label, size, overlap) -------------
settings, seen = [], set()
for src in cfg["sources"]:
    sc = yaml.safe_load((ROOT / src).read_text(encoding="utf-8"))
    for ret in sc["retrievers"]:
        for size in ret["sizes"]:
            for ov in sc["overlaps"]:
                key = (ret["label"], size, float(ov))
                if key not in seen:
                    seen.add(key)
                    settings.append((ret, size, float(ov)))
print(f"settings: {len(settings)} (retriever x size x overlap), budgets {BUDGETS}", flush=True)

# ---- questions, filings, evidence (same as the chunking study) -------------------------------
fb = load_financebench().reset_index(drop=True)
doc_names = sorted(fb["doc_name"].unique())  # all 84, so chunk ids match the embedding cache
docs = {}
for d in doc_names:
    raw, norm = split_words(document_text(d))
    docs[d] = {"raw": raw, "norm": norm}
em = ev["evidence_match"]
questions = []
for d in doc_names:
    loc = EvidenceLocator(docs[d]["norm"], n=em["ngram"], min_frac=em["min_frac"],
                          alt_frac=em.get("alt_frac"), numeric_fallback=em.get("numeric_fallback", True))
    for _, r in fb[fb["doc_name"] == d].iterrows():
        pieces = []
        for pi, e in enumerate(r["evidence"]):
            k = f"{r['financebench_id']}:{pi}"
            _, hits = loc.locate(e["evidence_text"], (ev.get("manual_spans") or {}).get(k),
                                 (ev.get("reviewed_copies") or {}).get(k))
            if hits:
                pieces.append([(a, z) for a, z, _ in hits])
        if pieces:
            questions.append({"id": r["financebench_id"], "doc": d, "type": r["doc_type"],
                              "query": r["question"], "spans": pieces})
    del loc
print(f"questions with located evidence: {len(questions)}/{len(fb)}", flush=True)

bge_tok = AutoTokenizer.from_pretrained(cfg["budget_tokenizer"])
bge_cache = {}
bge_len = {d: token_lengths(docs[d]["raw"], bge_tok, bge_cache) for d in doc_names}


def context_stats(q, ranking, spans, chunk_tok, budget):
    """Take chunks in rank order while they fit in the budget; return coverage, hit, n used."""
    used, chosen = 0, []
    for c in ranking:
        if used + chunk_tok[c] > budget:
            break
        used += chunk_tok[c]
        chosen.append(spans[c])
    cov = evidence_coverage(chosen, q["spans"]) if chosen else 0.0
    hit = any(is_relevant(c, cp, ev["min_overlap"]) for c in chosen for piece in q["spans"] for cp in piece)
    return cov, hit, len(chosen)


q_rows, rows = [], []


def add(label, size, ov, per_q):
    """per_q: {budget: [(q, cov, hit, n_used), ...]} -> question rows and grouped summary rows."""
    for b, recs in per_q.items():
        for q, cov, hit, n in recs:
            q_rows.append({"retriever": label, "chunk_tokens": size, "overlap": ov, "budget": b,
                           "financebench_id": q["id"], "doc_type": q["type"], "coverage": round(cov, 4),
                           "full": cov >= FULL, "hit": round(float(hit), 4), "n_chunks_used": n})
        for g, keep in (("all", lambda q: True), ("10k", lambda q: q["type"] == "10k"),
                        ("other", lambda q: q["type"] != "10k")):
            sel = [x for x in recs if keep(x[0])]
            rows.append({"retriever": label, "chunk_tokens": size, "overlap": ov, "budget": b, "group": g,
                         "n_questions": len(sel),
                         "mean_coverage": round(float(np.mean([x[1] for x in sel])), 4),
                         "full_coverage": round(float(np.mean([x[1] >= FULL for x in sel])), 4),
                         "hit": round(float(np.mean([x[2] for x in sel])), 4),
                         "n_chunks_used": round(float(np.mean([x[3] for x in sel])), 2)})


def write():
    for key, data in (("output", rows), ("output_questions", q_rows)):
        p = ROOT / cfg[key]
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)


models = {}  # label -> (model, tokenizer for chunking); loaded once per retriever
rng = random.Random(cfg["seed"])
random_done = set()
for ret, size, ov in settings:
    label = ret["label"]
    budgets = [b for b in BUDGETS if b >= size]
    if not budgets:
        continue
    t0 = time.time()
    if label not in models:
        for old in list(models):  # one model on the GPU at a time
            del models[old]
        if device == "cuda":
            torch.cuda.empty_cache()
        if ret["kind"] == "dense":
            model, _ = load_encoder(ret["name"], ret.get("max_seq_length"), ret.get("dtype", "fp16"))
            tok = AutoTokenizer.from_pretrained(ret["chunk_tokenizer"]) if ret.get("chunk_tokenizer") else model.tokenizer
        else:
            model, tok = None, AutoTokenizer.from_pretrained(ret["tokenizer"])
        tcache = {}
        models[label] = (model, tok, {d: token_lengths(docs[d]["raw"], tok, tcache) for d in doc_names})
    model, tok, lengths = models[label]

    # chunks exactly as in run_chunking_retrieval.py (chunk ids must match the embedding cache)
    spans = {d: chunk_spans(lengths[d], size, ov) for d in doc_names}
    texts = {d: [" ".join(docs[d]["raw"][a:b]) for a, b in spans[d]] for d in doc_names}
    chunk_tok = {d: [int(bge_len[d][a:b].sum()) for a, b in spans[d]] for d in doc_names}  # budget unit

    rankings = {}
    if ret["kind"] == "dense":
        ids = [f"{d}|{size}|{ov}|{i}" for d in doc_names for i in range(len(spans[d]))]
        flat = [t for d in doc_names for t in texts[d]]
        bs = (ret.get("batch_sizes") or {}).get(size, ret["batch_size"])
        emb = _corpus_embeddings(model, ret["name"], ids, flat, bs).to(device)
        offsets, pos = {}, 0
        for d in doc_names:
            offsets[d] = (pos, pos + len(spans[d]))
            pos += len(spans[d])
        qe = model.encode([ret["query_prefix"] + q["query"] for q in questions], batch_size=16,
                          normalize_embeddings=True, convert_to_tensor=True).to(device=device, dtype=emb.dtype)
        with torch.no_grad():
            for qi, q in enumerate(questions):
                a, b = offsets[q["doc"]]
                rankings[q["id"]] = torch.argsort((emb[a:b] @ qe[qi]).float(), descending=True).cpu().tolist()
        del emb
        if device == "cuda":
            torch.cuda.empty_cache()
    else:
        by_doc = {}
        for q in questions:
            by_doc.setdefault(q["doc"], []).append(q)
        for d, qs in by_doc.items():
            retriever, _ = bm25_index(texts[d], k1=ret["k1"], b=ret["b"], stemmer=None)
            qt = bm25s.tokenize([q["query"] for q in qs], stopwords="en", stemmer=None, show_progress=False)
            idx, _ = retriever.retrieve(qt, k=len(texts[d]), show_progress=False)
            for row, q in enumerate(qs):
                rankings[q["id"]] = [int(j) for j in idx[row]]

    per_q = {b: [(q, *context_stats(q, rankings[q["id"]], spans[q["doc"]], chunk_tok[q["doc"]], b))
                 for q in questions] for b in budgets}
    add(label, size, ov, per_q)

    # chance level for this chunking (same chunks for every retriever with the same tokenizer);
    # for random, coverage and hit are means over the shuffles
    # only for chunks measured in budget tokens (MiniLM's own-tokenizer chunks differ slightly)
    rkey = (size, ov)
    if (rkey not in random_done and cfg.get("random_repeats")
            and tok.name_or_path == bge_tok.name_or_path):
        random_done.add(rkey)
        per_r = {b: [] for b in budgets}
        for q in questions:
            n = len(spans[q["doc"]])
            reps = [rng.sample(range(n), n) for _ in range(cfg["random_repeats"])]
            for b in budgets:
                st = [context_stats(q, r, spans[q["doc"]], chunk_tok[q["doc"]], b) for r in reps]
                per_r[b].append((q, float(np.mean([s[0] for s in st])), float(np.mean([s[1] for s in st])),
                                 float(np.mean([s[2] for s in st]))))
        add("random", size, ov, per_r)
    write()

    r = {x["budget"]: x for x in rows if x["retriever"] == label and x["chunk_tokens"] == size
         and x["overlap"] == ov and x["group"] == "all"}
    print(f"{label:10s} {size:5d} tok ov {ov:.2f}: " + "  ".join(
        f"B{b}: cov {r[b]['mean_coverage']:.3f} full {r[b]['full_coverage']:.3f}" for b in budgets)
        + f"  [{time.time() - t0:.0f}s]", flush=True)

print(f"\n{'retriever':10s} {'size':>5s} {'ovl':>4s} {'budget':>6s} {'group':>6s} {'cover':>6s} {'full':>6s} "
      f"{'hit':>6s} {'chunks':>6s}")
for x in sorted(rows, key=lambda x: (x["group"], x["budget"], -x["full_coverage"])):
    print(f"{x['retriever']:10s} {x['chunk_tokens']:5d} {x['overlap']:4.2f} {x['budget']:6d} {x['group']:>6s} "
          f"{x['mean_coverage']:6.3f} {x['full_coverage']:6.3f} {x['hit']:6.3f} {x['n_chunks_used']:6.1f}")
print("random: mean over shuffles of the filing's chunks (chance level for that chunking)")
print(f"\nwritten: {ROOT / cfg['output']}\n         {ROOT / cfg['output_questions']}")
