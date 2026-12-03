"""Run the first-stage baselines (BM25, dense models) on a FiQA split and compare with reference values.

Usage (repo root): .venv\\Scripts\\python.exe scripts\\run_baselines.py configs\\fiqa_dev_baselines.yaml

Only the split named in the config is loaded. The test split needs allow_test=True and is
reserved for final runs, so this script refuses to run on it.
"""
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragbench.data import DATA, load_fiqa_corpus, load_fiqa_split  # noqa: E402
from ragbench.evaluation import evaluate_run  # noqa: E402
from ragbench.retrieval import bm25_run, dense_run  # noqa: E402

cfg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "configs" / "fiqa_dev_baselines.yaml"
cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

if cfg["split"] == "test":
    raise SystemExit("this script does not run on the test split; test runs are final runs only")

random.seed(cfg["seed"])
np.random.seed(cfg["seed"])
torch.manual_seed(cfg["seed"])

corpus = load_fiqa_corpus()
doc_ids = corpus["_id"].tolist()
doc_texts = corpus["text"].tolist()  # FiQA passages have empty titles; text only

queries_df, qrels = load_fiqa_split(cfg["split"])
queries = dict(zip(queries_df["_id"], queries_df["text"]))
print(f"split={cfg['split']} queries={len(queries)} corpus={len(doc_ids)}")

RUNS = DATA / "cache" / "runs"
RUNS.mkdir(parents=True, exist_ok=True)


def cached(name, params, fn):
    """Runs are cached by a hash of their configuration."""
    key = hashlib.sha1(json.dumps({"name": name, **params}, sort_keys=True).encode()).hexdigest()[:12]
    path = RUNS / f"{name.replace('/', '_')}_{key}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    run = fn()
    path.write_text(json.dumps(run), encoding="utf-8")
    return run


results = []

bm = cfg["bm25"]
bm_run = cached("bm25", {"split": cfg["split"], "k": cfg["k"], **bm}, lambda: bm25_run(
    doc_ids, doc_texts, queries, k=cfg["k"], k1=bm["k1"], b=bm["b"], stemmer=bm.get("stemmer")))
results.append(("BM25", evaluate_run(bm_run, qrels), cfg.get("reference_ndcg10_bm25")))

for m in cfg["dense"]:
    # optional per-model settings (e.g. Qwen3-Embedding): input limit, precision, batch size
    extra = {key: m[key] for key in ("max_seq_length", "dtype", "batch_size") if key in m}
    run = cached(m["name"], {"split": cfg["split"], "k": cfg["k"], "prefix": m["query_prefix"], **extra},
                 lambda m=m, extra=extra: dense_run(m["name"], doc_ids, doc_texts, queries,
                                                    query_prefix=m["query_prefix"], k=cfg["k"], **extra))
    results.append((m["name"], evaluate_run(run, qrels), m.get("reference_ndcg10")))

print()
print(f"{'system':42s} {'nDCG@10':>8s} {'MRR@10':>8s} {'R@5':>7s} {'R@10':>7s} {'reference':>10s} {'diff':>7s}")
rows = []
for name, scores, ref in results:
    ndcg = scores["ndcg@10"]
    diff = "" if ref is None else f"{ndcg - ref:+.3f}"
    ref_s = "" if ref is None else f"{ref:.3f}"
    print(f"{name:42s} {ndcg:8.3f} {scores['mrr@10']:8.3f} {scores['recall@5']:7.3f} "
          f"{scores['recall@10']:7.3f} {ref_s:>10s} {diff:>7s}")
    rows.append({"system": name, "ndcg@10": ndcg, "mrr@10": scores["mrr@10"],
                 "recall@5": scores["recall@5"], "recall@10": scores["recall@10"],
                 "reference_ndcg@10": ref, "diff": None if ref is None else ndcg - ref})

out = ROOT / cfg["output"]
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"\nwritten: {out}")
