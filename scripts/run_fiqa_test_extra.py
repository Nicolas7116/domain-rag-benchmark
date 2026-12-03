"""FINAL test run for an extra dense model added after the main test runs (e.g. Qwen3-Embedding).

Runs the model once on the FiQA test split, then compares it with runs already saved by
run_fiqa_test.py (runs/fiqa_test/*.json) using the same paired t-test. Settings come from the dev
run; nothing is tuned here. Like run_fiqa_test.py it refuses to run when its output exists, and it
appends to the same test log.

Usage (repo root): .venv\\Scripts\\python.exe scripts\\run_fiqa_test_extra.py configs\\fiqa_test_qwen3.yaml
"""
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ranx  # noqa: E402

from ragbench.data import load_fiqa_corpus, load_fiqa_split  # noqa: E402
from ragbench.evaluation import evaluate_run  # noqa: E402
from ragbench.retrieval import dense_run  # noqa: E402

cfg_path = Path(sys.argv[1])
cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
out = ROOT / cfg["output"]
if out.exists():
    raise SystemExit(f"{out} already exists: test runs are done once.")
t0 = time.time()

corpus = load_fiqa_corpus()
doc_ids, doc_texts = corpus["_id"].tolist(), corpus["text"].tolist()
queries_df, qrels = load_fiqa_split("test", allow_test=True)
queries = dict(zip(queries_df["_id"], queries_df["text"]))
print(f"split=test queries={len(queries)}", flush=True)

m = cfg["model"]
extra = {k: m[k] for k in ("max_seq_length", "dtype", "batch_size") if k in m}
run = dense_run(m["name"], doc_ids, doc_texts, queries, query_prefix=m["query_prefix"], k=cfg["k"], **extra)
run = {q: run[q] for q in qrels}
runs_dir = ROOT / cfg["runs_dir"]
(runs_dir / f"{m['label'].replace(' ', '_')}.json").write_text(json.dumps(run), encoding="utf-8")

metric = cfg["metric"]
qrels_rx = ranx.Qrels.from_dict({q: {d: int(v) for d, v in docs.items()} for q, docs in qrels.items()})
rx = [ranx.Run.from_dict(run, name=m["label"])]
for name, fname in cfg["compare_with"].items():
    rx.append(ranx.Run.from_dict(json.loads((runs_dir / fname).read_text(encoding="utf-8")), name=name))
report = ranx.compare(qrels_rx, rx, metrics=[metric], stat_test="student", max_p=cfg["alpha"]).to_dict()

s = evaluate_run(run, qrels)
rows = []
n_tests = len(cfg["compare_with"])
for name in cfg["compare_with"]:
    p = float(report[m["label"]]["comparisons"][name][metric])
    wtl = report[m["label"]]["win_tie_loss"][name][metric]
    other = report[name]["scores"][metric]
    rows.append({"system_a": m["label"], "system_b": name, f"{metric}_a": s[metric], f"{metric}_b": other,
                 "diff": s[metric] - other, "p": p, "p_bonferroni": min(1.0, p * n_tests),
                 "significant": min(1.0, p * n_tests) < cfg["alpha"],
                 "wins": wtl["W"], "ties": wtl["T"], "losses": wtl["L"]})

out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["system", *s.keys(), *[k for k in rows[0] if k not in ("system_a",)]])
    w.writeheader()
    for r in rows:
        w.writerow({"system": m["label"], **s, **{k: v for k, v in r.items() if k != "system_a"}})
with (ROOT / cfg["log"]).open("a", encoding="utf-8") as f:
    f.write(f"{datetime.now().isoformat(timespec='seconds')} final test run (extra), config {cfg_path.name}, "
            f"{len(qrels)} queries, {m['label']}, {time.time() - t0:.0f}s\n")

print(f"\n{m['label']}: " + "  ".join(f"{k} {v:.3f}" for k, v in s.items()))
for r in rows:
    print(f"vs {r['system_b']:26s} diff {r['diff']:+.3f}  p {r['p']:.4f}  p_bonf {r['p_bonferroni']:.4f}  "
          f"W/T/L {r['wins']}/{r['ties']}/{r['losses']}{'  *' if r['significant'] else ''}")
print(f"written: {out}")
