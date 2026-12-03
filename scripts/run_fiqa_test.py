"""FINAL runs on the FiQA test split: one run per configuration, logged, then significance tests.

All settings come from the config and were chosen on dev. The script refuses to run when the output
already exists, so test results cannot be produced twice and then picked from. To run again on
purpose (for example after a crash), delete the output file and say why in the log.

Systems: BM25, MiniLM, bge-base, tuned hybrid RRF with each dense model (each with and without
cross-encoder re-ranking), and the untuned hybrids (k=60, equal weights) as a reference.

Outputs
  results/fiqa_test_final.csv          nDCG@10, MRR@10, Recall@5, Recall@10 per system
  results/fiqa_test_significance.csv   planned comparisons: difference, p (paired t-test), Bonferroni
  results/fiqa_test_pvalues_all.csv    p-values for every pair (exploratory, uncorrected)
  results/fiqa_test_log.txt            when it ran, with which config
  runs/fiqa_test/*.json                the runs themselves (gitignored)

Usage (repo root): .venv\\Scripts\\python.exe scripts\\run_fiqa_test.py configs\\fiqa_test_final.yaml
Expect about 15-30 minutes (corpus embeddings are cached from the dev runs; the re-ranker runs 5
times on 648 queries x 50 passages). Do not run while another GPU job is running.
"""
import csv
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ranx  # noqa: E402

from ragbench.data import load_fiqa_corpus, load_fiqa_split  # noqa: E402
from ragbench.evaluation import evaluate_run  # noqa: E402
from ragbench.fusion import rrf_fuse  # noqa: E402
from ragbench.reranking import rerank_run  # noqa: E402
from ragbench.retrieval import bm25_run, dense_run  # noqa: E402

cfg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "configs" / "fiqa_test_final.yaml"
cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
if cfg["split"] != "test":
    raise SystemExit("this script is for the final test runs only")

out = ROOT / cfg["output"]
if out.exists():
    raise SystemExit(f"{out} already exists: test runs are done once. Delete it only on purpose "
                     f"(e.g. after a crash) and note the reason in {cfg['log']}.")

random.seed(cfg["seed"])
np.random.seed(cfg["seed"])
torch.manual_seed(cfg["seed"])
t_start = time.time()

corpus = load_fiqa_corpus()
doc_ids = corpus["_id"].tolist()
doc_texts = corpus["text"].tolist()
doc_text = dict(zip(doc_ids, doc_texts))

queries_df, qrels = load_fiqa_split("test", allow_test=True)
queries = dict(zip(queries_df["_id"], queries_df["text"]))
print(f"split=test queries={len(queries)} labelled={len(qrels)} corpus={len(doc_ids)}", flush=True)

k = cfg["k"]
bm = cfg["bm25"]
runs = {}  # system name -> run
runs["BM25"] = bm25_run(doc_ids, doc_texts, queries, k=k, k1=bm["k1"], b=bm["b"], stemmer=bm["stemmer"])
for m in cfg["dense"]:
    print(f"dense: {m['label']}", flush=True)
    runs[m["label"]] = dense_run(m["name"], doc_ids, doc_texts, queries,
                                 query_prefix=m["query_prefix"], k=k)

ut = cfg["hybrid_untuned"]
for label in [m["label"] for m in cfg["dense"]]:
    tu = cfg["hybrid_tuned"][label]
    runs[f"Hybrid {label} (tuned)"] = rrf_fuse([runs["BM25"], runs[label]], k=tu["rrf_k"], depth=k,
                                               weights=[tu["bm25_weight"], 1.0])
    runs[f"Hybrid {label} (untuned)"] = rrf_fuse([runs["BM25"], runs[label]], k=ut["rrf_k"], depth=k,
                                                 weights=[ut["bm25_weight"], 1.0])

rr = cfg["reranker"]
to_rerank = ["BM25"] + [m["label"] for m in cfg["dense"]] + \
            [f"Hybrid {m['label']} (tuned)" for m in cfg["dense"]]
for name in to_rerank:
    print(f"re-ranking: {name}", flush=True)
    runs[f"{name} + L12"] = rerank_run(runs[name], queries, doc_text, model_name=rr["name"],
                                       top_n=rr["top_n"])

# ---- scores and run files -------------------------------------------------------------------
runs_dir = ROOT / cfg["runs_dir"]
runs_dir.mkdir(parents=True, exist_ok=True)
rows = []
for name, run in runs.items():
    s = evaluate_run(run, qrels)
    rows.append({"system": name, **{m: float(v) for m, v in s.items()}})
    safe = name.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "plus")
    (runs_dir / f"{safe}.json").write_text(json.dumps({q: run[q] for q in qrels}), encoding="utf-8")

# ---- significance ---------------------------------------------------------------------------
sig = cfg["significance"]
metric = sig["metric"]
qrels_rx = ranx.Qrels.from_dict({q: {d: int(v) for d, v in docs.items()} for q, docs in qrels.items()})
rx_runs = [ranx.Run.from_dict({q: runs[n][q] for q in qrels}, name=n) for n in runs]
report = ranx.compare(qrels_rx, rx_runs, metrics=[metric], stat_test=sig["test"],
                      max_p=sig["alpha"], random_seed=cfg["seed"]).to_dict()


def pval(a, b):
    return float(report[a]["comparisons"][b][metric])


score = {r["system"]: r[metric] for r in rows}
planned = sig["planned"]
n_tests = len(planned)
sig_rows = []
for a, b in planned:
    p = pval(a, b)
    wtl = report[a]["win_tie_loss"][b][metric]
    sig_rows.append({"system_a": a, "system_b": b, f"{metric}_a": score[a], f"{metric}_b": score[b],
                     "diff": score[a] - score[b], "p": p, "p_bonferroni": min(1.0, p * n_tests),
                     "significant": min(1.0, p * n_tests) < sig["alpha"],
                     "wins": wtl["W"], "ties": wtl["T"], "losses": wtl["L"]})

names = list(runs)
p_rows = [{"system": a, **{b: (pval(a, b) if a != b else "") for b in names}} for a in names]


def write_csv(path_key, data):
    p = ROOT / cfg[path_key]
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    print(f"written: {p}")


write_csv("output", rows)
write_csv("output_significance", sig_rows)
write_csv("output_pvalues", p_rows)
with (ROOT / cfg["log"]).open("a", encoding="utf-8") as f:
    f.write(f"{datetime.now().isoformat(timespec='seconds')} final test run, config {cfg_path.name}, "
            f"{len(qrels)} queries, {len(runs)} systems, {time.time() - t_start:.0f}s\n")

print()
print(f"{'system':36s} {'nDCG@10':>8s} {'MRR@10':>8s} {'R@5':>7s} {'R@10':>7s}")
for r in rows:
    print(f"{r['system']:36s} {r['ndcg@10']:8.3f} {r['mrr@10']:8.3f} {r['recall@5']:7.3f} {r['recall@10']:7.3f}")
print(f"\nplanned comparisons ({metric}, paired t-test, Bonferroni x{n_tests}, alpha {sig['alpha']})")
print(f"{'A':32s} {'B':32s} {'diff':>7s} {'p':>8s} {'p_bonf':>8s} {'W/T/L':>12s}")
for r in sig_rows:
    star = " *" if r["significant"] else ""
    print(f"{r['system_a']:32s} {r['system_b']:32s} {r['diff']:+7.3f} {r['p']:8.4f} "
          f"{r['p_bonferroni']:8.4f} {r['wins']:>4d}/{r['ties']}/{r['losses']}{star}")
