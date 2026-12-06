"""Answer generation and correctness on FinanceBench (RQ4, and the LLM stage of RQ3).

For each setting in the config, every question gets an answer from the LLM:
  closed_book  no context (lower bound: what the model knows without retrieval)
  oracle       the gold evidence passages (upper bound: perfect retrieval)
  retrieval    top-k chunks of the question's own filing (single-document setting), from a dense
               retriever on the same chunks as the chunking study (embeddings come from its cache)
  full_doc     the start of the filing, up to max_context_tokens (no-chunking baseline)
A retrieval setting with `rerank: {cache: <file in data/cache/rerank/>, depth: N}` takes the
first-stage top N scored by scripts/run_financebench_rerank.py (scores and chunk ids from its cache;
no model is loaded), sorts them by re-ranker score and keeps the top_k. With `split:` in the config
the summary also has dev / test groups (FinanceBench split by company).

Scoring (src/ragbench/answers.py): numeric gold answers by numeric match (1% tolerance); other
answers by an LLM judge against the gold answer and justification; "not available" replies are
counted separately. For retrieval settings, `hit` says whether a retrieved chunk held the evidence,
so correctness can be split by retrieval success.

Outputs
  results/financebench_answers.csv     one row per (setting, question): answer, verdict, tokens
  results/financebench_generation.csv  one row per setting (and group): accuracy, not-available
                                       rate, accuracy by retrieval hit/miss, token use
LLM replies are cached in data/cache/llm/, so a re-run (or a crash) costs nothing for calls made.

Usage (repo root):
  .venv\\Scripts\\python.exe scripts\\run_financebench_generation.py configs\\financebench_generation.yaml
  add --limit 5 for a pilot on the first 5 questions (checks the answer format and costs)
  add --only "<text>" to run only settings whose name contains it
  add --contexts-only to build contexts and print coverage without any LLM call (free check)
"""
import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from transformers import AutoTokenizer  # noqa: E402

from ragbench.answers import (ANSWER_SYSTEM, CLOSED_BOOK_SYSTEM, JUDGE_SYSTEM, final_answer,  # noqa: E402
                              is_not_available, is_numeric_gold, judge_prompt, numeric_match,
                              parse_judge, user_prompt)
from ragbench.chunking import (EvidenceLocator, chunk_spans, evidence_coverage, is_relevant,  # noqa: E402
                               split_words, token_lengths)
from ragbench.data import load_financebench  # noqa: E402
from ragbench.filings import document_text  # noqa: E402
from ragbench.llm import llm_from_config  # noqa: E402
from ragbench.retrieval import _corpus_embeddings, load_encoder  # noqa: E402
from ragbench.routing import build_catalog, route_questions  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config", nargs="?", default=str(ROOT / "configs" / "financebench_generation.yaml"))
ap.add_argument("--limit", type=int, default=None, help="only the first N questions (pilot)")
ap.add_argument("--only", default=None, help="only settings whose name contains this text")
ap.add_argument("--contexts-only", action="store_true",
                help="build the contexts and print hit / coverage / context size; no LLM calls")
args = ap.parse_args()
cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
# evidence location settings are read from the chunking config, so both studies use the same gold
ev_cfg = yaml.safe_load((ROOT / cfg["evidence_config"]).read_text(encoding="utf-8"))
for key in ("evidence_match", "manual_spans", "reviewed_copies", "min_overlap"):
    cfg[key] = ev_cfg.get(key)

random.seed(cfg["seed"])
np.random.seed(cfg["seed"])
torch.manual_seed(cfg["seed"])

# ---- questions, filings, evidence (same as the chunking study) --------------------------------
fb = load_financebench().reset_index(drop=True)
doc_names = sorted(fb["doc_name"].unique())  # all 84, so chunk ids match the chunking cache
if args.limit:
    fb = fb.head(args.limit)
print(f"questions={len(fb)} documents={len(doc_names)}", flush=True)
SPLIT_OF = {}
if cfg.get("split"):  # dev / test by company (configs/financebench_split.yaml)
    _dev = set(yaml.safe_load((ROOT / cfg["split"]).read_text(encoding="utf-8"))["dev"]["companies"])
    SPLIT_OF = {r.financebench_id: ("dev" if r.company in _dev else "test") for r in fb.itertuples()}

ctok = AutoTokenizer.from_pretrained(cfg["chunk_tokenizer"])
tok_cache = {}
docs = {}
for d in doc_names:
    raw, norm = split_words(document_text(d))
    docs[d] = {"raw": raw, "norm": norm, "lengths": token_lengths(raw, ctok, tok_cache)}

em = cfg["evidence_match"]
spans_by_q = {}  # question id -> list of pieces, each a list of (start, end) copies
for d in sorted(fb["doc_name"].unique()):
    loc = EvidenceLocator(docs[d]["norm"], n=em["ngram"], min_frac=em["min_frac"],
                          alt_frac=em.get("alt_frac"), numeric_fallback=em.get("numeric_fallback", True))
    for _, r in fb[fb["doc_name"] == d].iterrows():
        pieces = []
        for pi, e in enumerate(r["evidence"]):
            key = f"{r['financebench_id']}:{pi}"
            _, hits = loc.locate(e["evidence_text"], (cfg.get("manual_spans") or {}).get(key),
                                 (cfg.get("reviewed_copies") or {}).get(key))
            if hits:
                pieces.append([(a, z) for a, z, _ in hits])
        spans_by_q[r["financebench_id"]] = pieces
    del loc

# ---- contexts per setting ------------------------------------------------------------------
coverage = evidence_coverage  # shared with run_chunking_budget.py (ragbench.chunking)


DOC_SHARE = {}  # open-corpus settings: (setting, question id) -> share of the context from the right filing


def retrieval_contexts(s):
    """{question id: (list of chunk texts, hit, coverage)} for a retrieval setting."""
    size, overlap, k = s["chunk_tokens"], s.get("overlap", 0.0), s["top_k"]
    spans = {d: chunk_spans(docs[d]["lengths"], size, overlap) for d in doc_names}
    chunk_ids = [f"{d}|{size}|{overlap}|{i}" for d in doc_names for i in range(len(spans[d]))]
    texts = [" ".join(docs[d]["raw"][a:b]) for d in doc_names for a, b in spans[d]]
    offsets, pos = {}, 0
    for d in doc_names:
        offsets[d] = (pos, pos + len(spans[d]))
        pos += len(spans[d])
    if s.get("rerank"):
        return reranked_contexts(s, texts, flat_index={cid: i for i, cid in enumerate(chunk_ids)},
                                 flat_span=[sp for d in doc_names for sp in spans[d]])
    routes = None
    if s.get("router"):  # {"method": rule | llm, "k": N, "llm": {...}} (open corpus only)
        rc = s["router"]
        routes = route_questions(fb, build_catalog(load_financebench()), rc["method"], rc.get("k", 3),
                                 llm_from_config(rc["llm"]) if rc["method"] == "llm" else None)
    model, device = load_encoder(s["retriever"], s.get("max_seq_length"), s.get("dtype", "fp16"))
    emb = _corpus_embeddings(model, s["retriever"], chunk_ids, texts, s.get("batch_size", 16)).to(device)
    q = model.encode([s.get("query_prefix", "") + x for x in fb["question"]], batch_size=16,
                     normalize_embeddings=True, convert_to_tensor=True).to(device=device, dtype=emb.dtype)
    out = {}
    flat_doc = [d for d in doc_names for _ in spans[d]]
    flat_span = [sp for d in doc_names for sp in spans[d]]
    with torch.no_grad():
        for qi, r in enumerate(fb.itertuples()):
            a, b = offsets[r.doc_name]
            if s.get("open_corpus"):
                # open corpus: search all chunks of all 84 filings; each excerpt is labelled with its
                # source filing (as document metadata would be), so the model can see a wrong
                # company or year. hit / coverage count only chunks of the question's own filing.
                sims = (emb @ q[qi]).float()
                routed = routes.get(r.financebench_id) if routes else None
                if routed:  # filing router: search only the routed filings (empty route -> no filter)
                    cand = torch.cat([torch.arange(*offsets[d], device=sims.device) for d in routed])
                    top = cand[torch.topk(sims[cand], min(k, len(cand))).indices].cpu().tolist()
                else:
                    top = torch.topk(sims, k).indices.cpu().tolist()
                chosen = [flat_span[i] for i in top if flat_doc[i] == r.doc_name]
                ctx = [f"(source: {flat_doc[i]}) {texts[i]}" for i in top]
                DOC_SHARE[(s["name"], r.financebench_id)] = round(len(chosen) / len(top), 3)
            else:
                top = [a + i for i in torch.topk((emb[a:b] @ q[qi]).float(), min(k, b - a)).indices.cpu().tolist()]
                chosen = [flat_span[i] for i in top]
                ctx = [texts[i] for i in top]
            hit = any(is_relevant(c, cp, cfg["min_overlap"]) for c in chosen
                      for piece in spans_by_q[r.financebench_id] for cp in piece)
            out[r.financebench_id] = (ctx, hit, coverage(chosen, spans_by_q[r.financebench_id]))
    del model, emb
    if device == "cuda":
        torch.cuda.empty_cache()
    return out


def reranked_contexts(s, texts, flat_index, flat_span):
    """Single-document setting re-ranked with cached scores (see run_financebench_rerank.py)."""
    import json
    rc = s["rerank"]
    path = ROOT / "data" / "cache" / "rerank" / rc["cache"]
    cache = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for r in fb.itertuples():
        e = cache.get(r.financebench_id)
        if e is None or "top" not in e:
            raise SystemExit(f"{path.name}: no scored chunk ids for {r.financebench_id}; "
                             "re-run scripts/run_financebench_rerank.py (it adds them from its cache)")
        n = rc["depth"]
        ranked = [cid for _, cid in sorted(zip(e["scores"][:n], e["top"][:n]), key=lambda x: -x[0])]
        ranked += e["top"][n:]
        top = [flat_index[cid] for cid in ranked[:s["top_k"]]]
        assert all(cid.startswith(r.doc_name + "|") for cid in ranked[:s["top_k"]])
        chosen = [flat_span[i] for i in top]
        hit = any(is_relevant(c, cp, cfg["min_overlap"]) for c in chosen
                  for piece in spans_by_q[r.financebench_id] for cp in piece)
        out[r.financebench_id] = ([texts[i] for i in top], hit, coverage(chosen, spans_by_q[r.financebench_id]))
    return out


def contexts_for(s):
    kind = s["kind"]
    if kind == "closed_book":
        return {r.financebench_id: (None, None, None) for r in fb.itertuples()}
    if kind == "oracle":
        return {r.financebench_id: ([e["evidence_text"] for e in r.evidence], True, 1.0) for r in fb.itertuples()}
    if kind == "full_doc":
        out = {}
        for r in fb.itertuples():
            L = docs[r.doc_name]["lengths"]
            end = int(np.searchsorted(np.cumsum(L), s["max_context_tokens"], side="right"))
            # hit: the evidence lies inside the part of the filing that was given
            hit = any(is_relevant((0, end), cp, cfg["min_overlap"])
                      for piece in spans_by_q[r.financebench_id] for cp in piece)
            out[r.financebench_id] = ([" ".join(docs[r.doc_name]["raw"][:end])], hit,
                                      coverage([(0, end)], spans_by_q[r.financebench_id]))
        return out
    if kind == "retrieval":
        return retrieval_contexts(s)
    raise ValueError(f"unknown setting kind {kind}")


# ---- generation and scoring ----------------------------------------------------------------
gen = llm_from_config(cfg["llm"])
judge = llm_from_config(cfg["judge"]) if cfg.get("judge") else gen
# optional second judge (e.g. the generator itself when the main judge is another model): only for
# judge-scored answers; adds verdict_judge2 / accuracy_judge2. Numeric and "not available" verdicts
# do not involve a judge and are copied.
judge2 = llm_from_config(cfg["judge2"]) if cfg.get("judge2") else None
answer_rows = []


def write(path_key, rows):
    p = ROOT / cfg[path_key]
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarise(rows):
    out = []
    groups = {"all": lambda r: True, **({"dev": lambda r: SPLIT_OF[r["financebench_id"]] == "dev",
                                         "test": lambda r: SPLIT_OF[r["financebench_id"]] == "test"}
                                        if SPLIT_OF else {}),
              "10k": lambda r: r["doc_type"] == "10k",
              "other": lambda r: r["doc_type"] != "10k", "numeric": lambda r: r["numeric_gold"],
              "text": lambda r: not r["numeric_gold"]}
    for name in dict.fromkeys(r["setting"] for r in rows):
        for g, keep in groups.items():
            sel = [r for r in rows if r["setting"] == name and keep(r)]
            if not sel:
                continue
            hits = [r for r in sel if r["hit"] is True]
            miss = [r for r in sel if r["hit"] is False]
            acc = lambda xs: round(float(np.mean([x["correct"] for x in xs])), 4) if xs else ""  # noqa: E731
            out.append({"setting": name, "group": g, "n": len(sel), "accuracy": acc(sel),
                        **({"accuracy_judge2": round(float(np.mean([x["correct_judge2"] for x in sel])), 4)}
                           if judge2 else {}),
                        "wrong": round(float(np.mean([x["verdict"] == "incorrect" for x in sel])), 4),
                        "not_available": round(float(np.mean([x["verdict"] == "not_available" for x in sel])), 4),
                        "hit_rate": round(len(hits) / len(sel), 4) if (hits or miss) else "",
                        "accuracy_if_hit": acc(hits), "accuracy_if_miss": acc(miss),
                        # coverage: share of the gold evidence inside the context (whole evidence = 1)
                        "mean_coverage": round(float(np.mean(covs)), 3) if (covs := [x["evidence_coverage"] for x in sel if x["evidence_coverage"] is not None]) else "",
                        "full_coverage_rate": round(float(np.mean([c >= 0.9 for c in covs])), 4) if covs else "",
                        "accuracy_if_full_coverage": acc([x for x in sel if (x["evidence_coverage"] or 0) >= 0.9]) if covs else "",
                        "mean_input_tokens": round(float(np.mean([x["input_tokens"] or 0 for x in sel])), 1),
                        "total_input_tokens": int(sum(x["input_tokens"] or 0 for x in sel)),
                        "total_output_tokens": int(sum(x["output_tokens"] or 0 for x in sel)),
                        "median_latency_s": round(float(np.median([x["latency_s"] for x in sel if x["latency_s"] is not None])), 2)
                        if any(x["latency_s"] is not None for x in sel) else ""})
    return out


for s in cfg["settings"]:
    if s.get("skip") or (args.only and args.only not in s["name"]):
        continue
    name = s["name"]
    print(f"\n== {name} ({s['kind']})", flush=True)
    ctx = contexts_for(s)
    if args.contexts_only:
        v = [x for x in ctx.values() if x[0] is not None]
        covs = [c for _, _, c in v if c is not None]
        ntok = [len(ctok(" ".join(c), add_special_tokens=False)["input_ids"]) for c, _, _ in v]
        if v:
            print(f"  questions {len(v)}  hit {np.mean([bool(h) for _, h, _ in v]):.3f}  mean coverage "
                  f"{np.mean(covs):.3f}  full (>=0.9) {np.mean([c >= 0.9 for c in covs]):.3f}  "
                  f"context bge tokens mean {np.mean(ntok):,.0f} max {max(ntok):,}", flush=True)
        for g in (("dev", "test") if SPLIT_OF and covs else ()):
            cg = [c for k, (_, _, c) in ctx.items() if SPLIT_OF[k] == g and c is not None]
            print(f"    {g}: n {len(cg)}  mean coverage {np.mean(cg):.3f}  full {np.mean([c >= 0.9 for c in cg]):.3f}")
        continue
    system = CLOSED_BOOK_SYSTEM if s["kind"] == "closed_book" else ANSWER_SYSTEM
    for i, r in enumerate(fb.itertuples(), 1):
        contexts, hit, cov = ctx[r.financebench_id]
        # open corpus: the filing is not named in the prompt (each excerpt carries its own source)
        doc_label = None if (contexts is None or s.get("open_corpus")) else r.doc_name
        res = gen.complete_full(system, user_prompt(r.question, contexts, doc_label))
        text = res["text"]
        numeric = is_numeric_gold(r.answer)
        if is_not_available(text):
            verdict, reason = "not_available", "declined"
        elif numeric:
            verdict = "correct" if numeric_match(text, r.answer) else "incorrect"
            reason = "numeric match" if verdict == "correct" else "numeric mismatch"
        else:
            j = judge.complete_full(JUDGE_SYSTEM, judge_prompt(r.question, r.answer, r.justification,
                                                                final_answer(text) if len(text) > 1500 else text))
            verdict, reason = parse_judge(j["text"]), "llm judge"
        verdict2 = verdict
        if judge2 is not None and reason == "llm judge":
            verdict2 = parse_judge(judge2.complete_full(JUDGE_SYSTEM, judge_prompt(
                r.question, r.answer, r.justification, final_answer(text) if len(text) > 1500 else text))["text"])
        answer_rows.append({"setting": name, "financebench_id": r.financebench_id, "doc_type": r.doc_type,
                            "question_type": r.question_type, "numeric_gold": numeric, "hit": hit,
                            "evidence_coverage": cov,
                            "right_filing_share": DOC_SHARE.get((name, r.financebench_id), ""),
                            "verdict": verdict, "correct": verdict == "correct", "scored_by": reason,
                            "gold": r.answer, "final_answer": final_answer(text), "answer": text,
                            "input_tokens": res.get("input_tokens"), "output_tokens": res.get("output_tokens"),
                            "latency_s": res.get("latency_s"),
                            **({"verdict_judge2": verdict2, "correct_judge2": verdict2 == "correct"} if judge2 else {})})
        if i % 25 == 0:
            print(f"  {i}/{len(fb)} (new calls {gen.calls}, cached {gen.cache_hits})", flush=True)
    write("output_answers", answer_rows)
    write("output", summarise(answer_rows))
    a = [x for x in answer_rows if x["setting"] == name]
    print(f"  accuracy {np.mean([x['correct'] for x in a]):.3f}  not available "
          f"{np.mean([x['verdict'] == 'not_available' for x in a]):.3f}  "
          f"input tokens {sum(x['input_tokens'] or 0 for x in a):,}", flush=True)

if args.contexts_only:
    sys.exit(0)
print()
print(f"{'setting':46s} {'group':>7s} {'n':>4s} {'acc':>6s} {'n/a':>6s} {'hit':>6s} {'cover':>6s} "
      f"{'full':>6s} {'acc|full':>8s} {'in_tok':>10s}")
for r in summarise(answer_rows):
    f = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
    print(f"{r['setting']:46s} {r['group']:>7s} {r['n']:4d} {f(r['accuracy']):>6s} {f(r['not_available']):>6s} "
          f"{f(r['hit_rate']):>6s} {f(r['mean_coverage']):>6s} {f(r['full_coverage_rate']):>6s} "
          f"{f(r['accuracy_if_full_coverage']):>8s} {r['total_input_tokens']:10,d}")
print("cover = mean share of the gold evidence inside the context; full = share of questions with "
      ">= 90% of it; acc|full = accuracy on those questions")
print(f"\nLLM calls: new {gen.calls}, from cache {gen.cache_hits}")
print(f"written: {ROOT / cfg['output']}\n         {ROOT / cfg['output_answers']}")
