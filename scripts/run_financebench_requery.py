"""Agentic re-query loop on FinanceBench (extension 2c), single-document setting.

Starting point: the best retrieval setting ("Qwen3 512 tok + Qwen3-Reranker, top 10", ~5,120
tokens). Its main failure is "not available" (17% of questions). When the first answer says the
information is not available, the model writes up to 3 new search queries in the filing's own
wording; each query is run through the same retriever (Qwen3-Embedding top 50 inside the filing,
re-scored by Qwen3-Reranker), the new chunks are added to the first context up to `extra_tokens`,
and the model answers again. One extra round, triggered only by the model's own reply (gold
answers are never used to decide).

Three arms per question (the same first answer for all; they differ only when it is "not available"):
  single round       the first answer (= the generation run's setting, read from the LLM cache)
  re-query           first context + chunks found by the rewritten queries
  more of the same   first context + the next chunks of the ORIGINAL ranking (ranks 11, 12, ...),
                     same extra budget: the control for "is it the new queries or just more text?"

Reported per arm and group (all / dev / test by company; report test for clean numbers):
accuracy, not available, wrong, evidence coverage, and the same on the triggered questions.
Paired exact McNemar tests: re-query vs single round, re-query vs more of the same.

Outputs: results/financebench_requery.csv (summary), results/financebench_requery_answers.csv
(one row per arm and question, with the queries). LLM replies cached in data/cache/llm/; scores
for the new queries cached in data/cache/rerank/requery_*.json.
Usage (repo root, GPU for the new queries):
  .venv\\Scripts\\python.exe scripts\\run_financebench_requery.py configs\\financebench_requery.yaml
  --limit N        first N questions only (pilot)
  --plan-only      first round only (from cache) and the number of triggered questions; no new LLM call
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from transformers import AutoTokenizer  # noqa: E402

from ragbench.answers import (ANSWER_SYSTEM, JUDGE_SYSTEM, REQUERY_SYSTEM, final_answer,  # noqa: E402
                              is_not_available, is_numeric_gold, judge_prompt, numeric_match,
                              parse_judge, parse_queries, requery_prompt, user_prompt)
from ragbench.chunking import (EvidenceLocator, chunk_spans, evidence_coverage, split_words,  # noqa: E402
                               token_lengths)
from ragbench.data import load_financebench  # noqa: E402
from ragbench.filings import document_text  # noqa: E402
from ragbench.llm import llm_from_config  # noqa: E402
from ragbench.reranking import Qwen3Reranker  # noqa: E402
from ragbench.retrieval import _corpus_embeddings, load_encoder  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config", nargs="?", default=str(ROOT / "configs" / "financebench_requery.yaml"))
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--plan-only", action="store_true")
args = ap.parse_args()
cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
ev = yaml.safe_load((ROOT / cfg["evidence_config"]).read_text(encoding="utf-8"))
dev_companies = set(yaml.safe_load((ROOT / cfg["split"]).read_text(encoding="utf-8"))["dev"]["companies"])
torch.manual_seed(cfg["seed"])
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---- questions, filings, chunks, evidence (as in run_financebench_generation.py) ---------------
fb = load_financebench().reset_index(drop=True)
doc_names = sorted(fb["doc_name"].unique())
if args.limit:
    fb = fb.head(args.limit)
split_of = {r.financebench_id: ("dev" if r.company in dev_companies else "test") for r in fb.itertuples()}
ctok = AutoTokenizer.from_pretrained(cfg["chunk_tokenizer"])
tcache, docs = {}, {}
for d in doc_names:
    raw, norm = split_words(document_text(d))
    docs[d] = {"raw": raw, "norm": norm, "lengths": token_lengths(raw, ctok, tcache)}
em = ev["evidence_match"]
spans_by_q = {}
for d in sorted(fb["doc_name"].unique()):
    loc = EvidenceLocator(docs[d]["norm"], n=em["ngram"], min_frac=em["min_frac"], alt_frac=em.get("alt_frac"),
                          numeric_fallback=em.get("numeric_fallback", True))
    for _, r in fb[fb["doc_name"] == d].iterrows():
        pieces = []
        for pi, e in enumerate(r["evidence"]):
            k = f"{r['financebench_id']}:{pi}"
            _, hits = loc.locate(e["evidence_text"], (ev.get("manual_spans") or {}).get(k),
                                 (ev.get("reviewed_copies") or {}).get(k))
            if hits:
                pieces.append([(a, z) for a, z, _ in hits])
        spans_by_q[r["financebench_id"]] = pieces
    del loc

size = cfg["chunk_tokens"]
spans = {d: chunk_spans(docs[d]["lengths"], size, 0.0) for d in doc_names}
chunk_ids = [f"{d}|{size}|0.0|{i}" for d in doc_names for i in range(len(spans[d]))]
texts = [" ".join(docs[d]["raw"][a:b]) for d in doc_names for a, b in spans[d]]
flat_span = [sp for d in doc_names for sp in spans[d]]
flat_tok = [int(docs[d]["lengths"][a:b].sum()) for d in doc_names for a, b in spans[d]]
index_of = {cid: i for i, cid in enumerate(chunk_ids)}
offsets, pos = {}, 0
for d in doc_names:
    offsets[d] = (pos, pos + len(spans[d]))
    pos += len(spans[d])

# first-round ranking: cached re-ranker scores and chunk ids (same as the generation setting)
base = cfg["base"]
rcache = json.loads((ROOT / "data" / "cache" / "rerank" / base["rerank_cache"]).read_text(encoding="utf-8"))


def reranked(scores, top, depth):
    head = [c for _, c in sorted(zip(scores[:depth], top[:depth]), key=lambda x: -x[0])]
    return [index_of[c] for c in head + top[depth:]]


first_order = {r.financebench_id: reranked(rcache[r.financebench_id]["scores"], rcache[r.financebench_id]["top"],
                                           base["depth"]) for r in fb.itertuples()}

gen = llm_from_config(cfg["llm"])
judge = llm_from_config(cfg["judge"]) if cfg.get("judge") else gen
if args.plan_only:  # free check: every first-round reply must already be cached
    gen.cache_only = judge.cache_only = True


def score(r, text):
    if is_not_available(text):
        return "not_available"
    if is_numeric_gold(r.answer):
        return "correct" if numeric_match(text, r.answer) else "incorrect"
    j = judge.complete_full(JUDGE_SYSTEM, judge_prompt(r.question, r.answer, r.justification,
                                                        final_answer(text) if len(text) > 1500 else text))
    return parse_judge(j["text"])


def answer(r, ctx_idx):
    res = gen.complete_full(ANSWER_SYSTEM, user_prompt(r.question, [texts[i] for i in ctx_idx], r.doc_name))
    return res


def fill(extra_lists, exclude, budget):
    """Round-robin over ranked lists, skipping chunks already used, until the token budget is full."""
    out, used, seen = [], 0, set(exclude)
    iters = [iter(x) for x in extra_lists]
    while iters:
        for it in list(iters):
            c = next(it, None)
            while c is not None and c in seen:
                c = next(it, None)
            if c is None:
                iters.remove(it)
                continue
            if used + flat_tok[c] > budget:
                return out
            out.append(c)
            seen.add(c)
            used += flat_tok[c]
    return out


# ---- round 1 (cached) ------------------------------------------------------------------------
first = {}
for r in fb.itertuples():
    ctx = first_order[r.financebench_id][:base["top_k"]]
    res = answer(r, ctx)
    first[r.financebench_id] = (ctx, res)
triggered = [r for r in fb.itertuples() if is_not_available(first[r.financebench_id][1]["text"])]
print(f"round 1: {len(fb)} answers (new LLM calls {gen.calls}, cached {gen.cache_hits}; new calls should be 0 "
      f"if the generation run covered this setting); triggered ('not available'): {len(triggered)}", flush=True)
if args.plan_only:
    sys.exit(0)

# ---- round 2: rewritten queries -> retrieval -> answer; control: more of the original ranking ---
fs, rr = cfg["first_stage"], cfg["reranker"]
enc, _ = load_encoder(fs["name"], fs.get("max_seq_length"), fs.get("dtype", "fp16"))
emb = _corpus_embeddings(enc, fs["name"], chunk_ids, texts, fs.get("batch_size", 8)).to(device)
reranker = None
tag = hashlib.sha1(json.dumps([rr["name"], rr["instruction"], rr["max_length"], size, cfg["depth"]]).encode()).hexdigest()[:12]
qpath = ROOT / "data" / "cache" / "rerank" / f"requery_{tag}.json"
qcache = json.loads(qpath.read_text(encoding="utf-8")) if qpath.exists() else {}

second = {}  # qid -> {"queries", "agent_ctx", "agent_res", "ctrl_ctx", "ctrl_res"}
for n, r in enumerate(triggered, 1):
    qid = r.financebench_id
    ctx1, res1 = first[qid]
    rw = gen.complete_full(REQUERY_SYSTEM, requery_prompt(r.question, r.doc_name, res1["text"]))
    queries = parse_queries(rw["text"], cfg["max_queries"])
    lists = []
    a, b = offsets[r.doc_name]
    for q in queries:
        key = f"{r.doc_name}||{q}"
        if key not in qcache:
            qe = enc.encode([fs["query_prefix"] + q], normalize_embeddings=True, convert_to_tensor=True)
            sims = (emb[a:b] @ qe.to(device=device, dtype=emb.dtype)[0]).float()
            top = (a + torch.topk(sims, min(cfg["depth"], b - a)).indices).cpu().tolist()
            if reranker is None:
                reranker = Qwen3Reranker(rr["name"], rr["max_length"], rr["batch_size"], rr["instruction"], device)
            sc = reranker.score(q, [texts[i] for i in top])
            qcache[key] = {"top": [chunk_ids[i] for i in top], "scores": sc}
            qpath.write_text(json.dumps(qcache), encoding="utf-8")
        e = qcache[key]
        lists.append(reranked(e["scores"], e["top"], cfg["depth"]))
    new = fill(lists, ctx1, cfg["extra_tokens"]) if lists else []
    agent_ctx = ctx1 + new
    ctrl_ctx = ctx1 + fill([first_order[qid][base["top_k"]:]], ctx1, cfg["extra_tokens"])
    second[qid] = {"queries": queries, "agent_ctx": agent_ctx, "agent_res": answer(r, agent_ctx) if new else res1,
                   "ctrl_ctx": ctrl_ctx, "ctrl_res": answer(r, ctrl_ctx)}
    if n % 5 == 0:
        print(f"  round 2: {n}/{len(triggered)} (new LLM calls {gen.calls})", flush=True)

# ---- scoring and outputs -----------------------------------------------------------------------
rows = []
for r in fb.itertuples():
    qid = r.financebench_id
    ctx1, res1 = first[qid]
    s2 = second.get(qid)
    arms = {"single round": (ctx1, res1, ""),
            "re-query": (s2["agent_ctx"], s2["agent_res"], " | ".join(s2["queries"])) if s2 else (ctx1, res1, ""),
            "more of the same": (s2["ctrl_ctx"], s2["ctrl_res"], "") if s2 else (ctx1, res1, "")}
    for arm, (ctx, res, qs) in arms.items():
        v = score(r, res["text"])
        rows.append({"arm": arm, "financebench_id": qid, "split": split_of[qid], "doc_type": r.doc_type,
                     "triggered": s2 is not None, "verdict": v, "correct": v == "correct",
                     "coverage": evidence_coverage([flat_span[i] for i in ctx], spans_by_q[qid]),
                     "context_tokens": int(sum(flat_tok[i] for i in ctx)), "n_chunks": len(ctx), "queries": qs,
                     "gold": r.answer, "final_answer": final_answer(res["text"]), "answer": res["text"],
                     "input_tokens": res.get("input_tokens"), "output_tokens": res.get("output_tokens")})

summary = []
for arm in ("single round", "re-query", "more of the same"):
    for g in ("all", "dev", "test", "triggered", "triggered_test"):
        sel = [x for x in rows if x["arm"] == arm and (
            g == "all" or (g in ("dev", "test") and x["split"] == g) or (g == "triggered" and x["triggered"])
            or (g == "triggered_test" and x["triggered"] and x["split"] == "test"))]
        if not sel:
            continue
        cov = [x["coverage"] for x in sel if x["coverage"] is not None]
        summary.append({"arm": arm, "group": g, "n": len(sel),
                        "accuracy": round(float(np.mean([x["correct"] for x in sel])), 4),
                        "not_available": round(float(np.mean([x["verdict"] == "not_available" for x in sel])), 4),
                        "wrong": round(float(np.mean([x["verdict"] == "incorrect" for x in sel])), 4),
                        "mean_coverage": round(float(np.mean(cov)), 4) if cov else "",
                        "full_coverage": round(float(np.mean([c >= 0.9 for c in cov])), 4) if cov else "",
                        "mean_context_tokens": round(float(np.mean([x["context_tokens"] for x in sel])), 1)})

for key, data in (("output", summary), ("output_answers", rows)):
    p = ROOT / cfg[key]
    if args.limit:
        p = p.with_name(p.stem + "_limit" + p.suffix)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

print(f"\n{'arm':17s} {'group':>14s} {'n':>4s} {'acc':>6s} {'n/a':>6s} {'wrong':>6s} {'cover':>6s} {'full':>6s} {'ctx_tok':>8s}")
for s in summary:
    print(f"{s['arm']:17s} {s['group']:>14s} {s['n']:4d} {s['accuracy']:6.3f} {s['not_available']:6.3f} "
          f"{s['wrong']:6.3f} {s['mean_coverage']:6.3f} {s['full_coverage']:6.3f} {s['mean_context_tokens']:8.0f}")


def mcnemar(a_arm, b_arm, group):
    pick = lambda arm: {x["financebench_id"]: x["correct"] for x in rows if x["arm"] == arm  # noqa: E731
                        and (group == "all" or x["split"] == group)}
    A, B = pick(a_arm), pick(b_arm)
    up = sum(A[q] and not B[q] for q in A)
    dn = sum(B[q] and not A[q] for q in A)
    p = binomtest(up, up + dn).pvalue if up + dn else 1.0
    print(f"  {a_arm} vs {b_arm} ({group}): +{up}/-{dn}  exact McNemar p {p:.4f}")


print("\npaired tests (correct):")
for g in ("test", "all"):
    mcnemar("re-query", "single round", g)
    mcnemar("re-query", "more of the same", g)
    mcnemar("more of the same", "single round", g)
print(f"\nLLM calls: new {gen.calls}, cached {gen.cache_hits}")
print(f"written: {ROOT / cfg['output']}\n         {ROOT / cfg['output_answers']}")
