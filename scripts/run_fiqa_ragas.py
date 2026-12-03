"""RAGAS on FiQA (RQ4): do retrieval gains carry over to the generated answers?

For a fixed sample of test queries (seeded), each retrieval setup's saved test run
(runs/fiqa_test/*.json, from run_fiqa_test.py) gives the top-k passages; the LLM answers from
them; RAGAS scores each answer:
  faithfulness       share of the answer's claims supported by the retrieved passages
  answer_relevancy   how well the answer addresses the question (RAGAS ResponseRelevancy)
FiQA has no gold answers, so neither metric is correctness. Retrieval quality on the same queries
(nDCG@10) is reported next to them, so the two can be compared.

All LLM calls (answers and RAGAS judging) go through the cached client: a re-run costs nothing.
The prompt and settings are fixed in the config before running; nothing is tuned on these queries.

Outputs
  results/fiqa_ragas.csv          one row per setup: means, not-answered rate, nDCG@10, tokens
  results/fiqa_ragas_answers.csv  one row per (setup, query): answer and scores

Usage (repo root):
  .venv\\Scripts\\python.exe scripts\\run_fiqa_ragas.py configs\\fiqa_ragas.yaml --limit 5   (pilot)
  .venv\\Scripts\\python.exe scripts\\run_fiqa_ragas.py configs\\fiqa_ragas.yaml
"""
import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragbench.data import load_fiqa_corpus, load_fiqa_split  # noqa: E402
from ragbench.evaluation import evaluate_run  # noqa: E402
from ragbench.llm import llm_from_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config", nargs="?", default=str(ROOT / "configs" / "fiqa_ragas.yaml"))
ap.add_argument("--limit", type=int, default=None, help="only the first N sampled queries (pilot)")
args = ap.parse_args()
cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
random.seed(cfg["seed"])
np.random.seed(cfg["seed"])

# ---- queries, passages, runs ---------------------------------------------------------------
corpus = load_fiqa_corpus()
doc_text = dict(zip(corpus["_id"], corpus["text"]))
queries_df, qrels = load_fiqa_split("test", allow_test=True)
queries = dict(zip(queries_df["_id"], queries_df["text"]))
qids = sorted(qrels)
sample = random.Random(cfg["seed"]).sample(qids, cfg["n_queries"])
if args.limit:
    sample = sample[:args.limit]
print(f"test queries sampled: {len(sample)} (seed {cfg['seed']})", flush=True)

runs_dir = ROOT / cfg["runs_dir"]
setups = {}
for s in cfg["setups"]:
    run = json.loads((runs_dir / s["run_file"]).read_text(encoding="utf-8"))
    setups[s["name"]] = {q: [d for d, _ in sorted(run[q].items(), key=lambda kv: -kv[1])[:cfg["top_k"]]]
                         for q in sample}

# ---- answers -------------------------------------------------------------------------------
gen = llm_from_config(cfg["llm"])
SYSTEM = cfg["answer_prompt"]
_A = "(?:'|’)"  # straight or curly apostrophe
# "declined": the answer says the passages do not answer the question (approximate, regex-based)
_DECLINE = re.compile(
    rf"\b(?:can{_A}?not|can{_A}t|unable to|not able to) (?:reliably )?"
    rf"(?:determine|identify|answer|tell|say|name|confirm|recommend)"
    rf"|\b(?:do|does)(?:n{_A}t| not) (?:really |directly |clearly )?"
    rf"(?:contain|provide|address|answer|help|mention|name|identify|compare|say|specify)"
    r"|\bnot (?:enough|sufficient) information", re.I)


def user_msg(q, passages):
    return "Passages:\n\n" + "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1)) + f"\n\nQuestion: {q}"


rows = []
for name, top in setups.items():
    print(f"\n== answers: {name}", flush=True)
    for q in sample:
        ctx = [doc_text[d] for d in top[q]]
        res = gen.complete_full(SYSTEM, user_msg(queries[q], ctx))
        rows.append({"setup": name, "query_id": q, "question": queries[q], "contexts": ctx,
                     "answer": res["text"], "declined_regex": bool(_DECLINE.search(res["text"])),
                     "input_tokens": res.get("input_tokens"), "output_tokens": res.get("output_tokens")})
    print(f"  done (new calls so far {gen.calls}, cached {gen.cache_hits})", flush=True)

# ---- RAGAS -----------------------------------------------------------------------------------
from langchain_community.embeddings import HuggingFaceEmbeddings  # noqa: E402
from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate  # noqa: E402
from ragas.embeddings import LangchainEmbeddingsWrapper  # noqa: E402
from ragas.metrics import Faithfulness, ResponseRelevancy  # noqa: E402

from ragbench.ragas_llm import CachedRagasLLM  # noqa: E402

judge = llm_from_config(cfg["judge"] or cfg["llm"])
ragas_llm = CachedRagasLLM(judge)
import torch  # noqa: E402

emb = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(
    model_name=cfg["ragas_embeddings"], model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu"},
    encode_kwargs={"normalize_embeddings": True}))
metrics = [Faithfulness(), ResponseRelevancy()]
run_cfg = RunConfig(max_workers=cfg.get("max_workers", 8), timeout=cfg.get("timeout_s", 300), seed=cfg["seed"])

for name in setups:
    sel = [r for r in rows if r["setup"] == name]
    print(f"\n== RAGAS: {name} ({len(sel)} answers)", flush=True)
    ds = EvaluationDataset(samples=[SingleTurnSample(user_input=r["question"], retrieved_contexts=r["contexts"],
                                                     response=r["answer"]) for r in sel])
    res = evaluate(ds, metrics=metrics, llm=ragas_llm, embeddings=emb, run_config=run_cfg,
                   raise_exceptions=False, show_progress=True).to_pandas()
    for r, (_, sr) in zip(sel, res.iterrows()):
        r["faithfulness"] = sr.get("faithfulness")
        r["answer_relevancy"] = sr.get("answer_relevancy")
        # declined = RAGAS's own judge found the answer non-committal: ResponseRelevancy is then
        # exactly 0 (otherwise it is a mean cosine similarity, practically never 0)
        r["declined"] = r["answer_relevancy"] == 0

# ---- retrieval quality on the same queries, summary, outputs ---------------------------------
summary = []
sub_qrels = {q: qrels[q] for q in sample}
for s in cfg["setups"]:
    name = s["name"]
    run = json.loads((runs_dir / s["run_file"]).read_text(encoding="utf-8"))
    nd = evaluate_run({q: run[q] for q in sample}, sub_qrels)["ndcg@10"]
    sel = [r for r in rows if r["setup"] == name]
    f = np.array([r["faithfulness"] for r in sel], dtype=float)
    a = np.array([r["answer_relevancy"] for r in sel], dtype=float)
    d = np.array([r["declined"] for r in sel], dtype=bool)
    summary.append({"setup": name, "n": len(sel), "ndcg@10_sample": round(float(nd), 4),
                    "faithfulness": round(float(np.nanmean(f)), 4), "faithfulness_failed": int(np.isnan(f).sum()),
                    "answer_relevancy": round(float(np.nanmean(a)), 4), "relevancy_failed": int(np.isnan(a).sum()),
                    "declined_rate": round(float(np.mean([r["declined"] for r in sel])), 4),
                    "declined_regex_rate": round(float(np.mean([r["declined_regex"] for r in sel])), 4),
                    # RAGAS gives answer relevancy 0 to non-committal answers, so relevancy partly
                    # measures the decline rate; these two are on the answered questions only
                    "faithfulness_answered": round(float(np.nanmean(f[~d])), 4) if (~d).any() else "",
                    "relevancy_answered": round(float(np.nanmean(a[~d])), 4) if (~d).any() else "",
                    "answer_input_tokens": int(sum(r["input_tokens"] or 0 for r in sel))})

for key, data in (("output", summary), ("output_answers", rows)):
    p = ROOT / cfg[key]
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as fh:
        flat = [{k: (" ||| ".join(v) if isinstance(v, list) else v) for k, v in r.items() if k != "contexts"}
                for r in data]
        w = csv.DictWriter(fh, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)

fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else "-"  # noqa: E731
print(f"\n{'setup':16s} {'nDCG@10':>8s} {'faithful':>9s} {'relevancy':>10s} {'declined':>9s} "
      f"{'faith|ans':>10s} {'rel|ans':>8s} {'failed f/r':>11s}")
for s in summary:
    print(f"{s['setup']:16s} {s['ndcg@10_sample']:8.3f} {s['faithfulness']:9.3f} {s['answer_relevancy']:10.3f} "
          f"{s['declined_rate']:9.3f} {fmt(s['faithfulness_answered']):>10s} {fmt(s['relevancy_answered']):>8s} "
          f"{s['faithfulness_failed']:>5d}/{s['relevancy_failed']}")
print("faith|ans, rel|ans: on answered questions only (RAGAS scores a declined answer's relevancy as 0)")
print(f"\nLLM calls: answers new {gen.calls} / cached {gen.cache_hits}; "
      f"RAGAS new {judge.calls if judge is not gen else 'incl.'} / cached {judge.cache_hits if judge is not gen else ''}")
print(f"written: {ROOT / cfg['output']}\n         {ROOT / cfg['output_answers']}")
