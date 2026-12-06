"""Robustness of the FinanceBench answer results (extension 4), no LLM calls.

1. Bootstrap 95% confidence intervals (resampling questions, 10,000 draws, percentile) for the
   correct / not-available / wrong rates of every setting, on all 150 questions and on the test
   split; and paired-bootstrap intervals for the differences in the main comparisons.
2. Numeric-tolerance sensitivity: the 52 numeric gold answers are re-scored at relative
   tolerances 0 (equal after rounding to the gold's decimals only), 0.5%, 1% (used in the study),
   2% and 5%; accuracy per setting at each tolerance. The 1% column must reproduce the study.

Inputs: results/financebench_answers.csv (generation settings) and
results/financebench_requery_answers.csv (re-query arms; "single round" equals the re-ranked
setting and is not repeated).
Outputs: results/robustness_bootstrap.csv, results/robustness_bootstrap_diffs.csv,
results/robustness_numeric_tolerance.csv
Usage: .venv\\Scripts\\python.exe scripts\\robustness_stats.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragbench.answers import is_not_available, is_numeric_gold, numeric_match  # noqa: E402
from ragbench.data import load_financebench  # noqa: E402

B, SEED = 10_000, 42
rng = np.random.default_rng(SEED)

gen = pd.read_csv(ROOT / "results" / "financebench_answers.csv")
rq = pd.read_csv(ROOT / "results" / "financebench_requery_answers.csv")
rq = rq[rq["arm"] != "single round"].copy()
rq["setting"] = "Qwen3 512 + re-ranker, top 10, " + rq["arm"]
rq["numeric_gold"] = rq["gold"].astype(str).map(is_numeric_gold)
cols = ["setting", "financebench_id", "numeric_gold", "verdict", "correct", "gold", "answer"]
df = pd.concat([gen[cols], rq[cols]], ignore_index=True)
df["correct"] = df["correct"].astype(bool)
df["na"] = df["verdict"] == "not_available"
df["wrong"] = df["verdict"] == "incorrect"

fb = load_financebench()
dev = set(yaml.safe_load((ROOT / "configs" / "financebench_split.yaml").read_text(encoding="utf-8"))["dev"]["companies"])
split = {r.financebench_id: ("dev" if r.company in dev else "test") for r in fb.itertuples()}
df["split"] = df["financebench_id"].map(split)
settings = list(dict.fromkeys(df["setting"]))
qids = sorted(df["financebench_id"].unique())

# ---- 1. bootstrap ----------------------------------------------------------------------------
def matrix(col, ids):
    return df.pivot(index="financebench_id", columns="setting", values=col).loc[ids, settings].to_numpy(float)


rows, diff_rows = [], []
draws = {}
for group in ("all", "test"):
    ids = [q for q in qids if group == "all" or split[q] == group]
    idx = rng.integers(0, len(ids), size=(B, len(ids)))
    draws[group] = (ids, idx)
    for col in ("correct", "na", "wrong"):
        M = matrix(col, ids)
        boot = M[idx].mean(axis=1)  # B x settings
        for j, s in enumerate(settings):
            lo, hi = np.percentile(boot[:, j], [2.5, 97.5])
            rows.append({"setting": s, "group": group, "n": len(ids), "metric": col,
                         "value": round(M[:, j].mean(), 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)})

COMPARE = [
    ("Qwen3 512 + re-ranker, top 10, re-query", "no chunking (whole filing, up to 200k tokens)"),
    ("Qwen3 512 + re-ranker, top 10, re-query", "oracle (gold evidence)"),
    ("Qwen3 512 + re-ranker, top 10, re-query", "Qwen3 512 tok + Qwen3-Reranker, top 10"),
    ("Qwen3 512 + re-ranker, top 10, re-query", "Qwen3 512 + re-ranker, top 10, more of the same"),
    ("Qwen3 512 tok + Qwen3-Reranker, top 10", "Qwen3 1024 tok, top 5"),
    ("Qwen3 1024 tok, top 5", "bge-base 512 tok, top 5"),
    ("Qwen3 1024 tok, top 5", "Qwen3 1024 tok, top 5, open corpus"),
    ("Qwen3 512 tok + Qwen3-Reranker, top 10", "closed-book"),
    ("no chunking (whole filing, up to 200k tokens)", "oracle (gold evidence)"),
]
for group, (ids, idx) in draws.items():
    M = matrix("correct", ids)
    for a, b in COMPARE:
        d = M[:, settings.index(a)] - M[:, settings.index(b)]
        boot = d[idx].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        diff_rows.append({"a": a, "b": b, "group": group, "n": len(ids), "diff_correct": round(d.mean(), 4),
                          "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                          "share_boot_le_0": round(float((boot <= 0).mean()), 4)})

# ---- 2. numeric tolerance ----------------------------------------------------------------------
TOLS = [0.0, 0.005, 0.01, 0.02, 0.05]
num = df[df["numeric_gold"]].copy()
for t in TOLS:
    num[f"ok_{t}"] = [(not is_not_available(a)) and numeric_match(a, g, rel_tol=t)
                      for a, g in zip(num["answer"].astype(str), num["gold"].astype(str))]
repro = (num["ok_0.01"] == num["correct"]).mean()
tol_rows = []
for s in settings:
    for group in ("all", "test"):
        sub_all = df[(df["setting"] == s) & ((df["split"] == group) | (group == "all"))]
        sub = num[(num["setting"] == s) & ((num["split"] == group) | (group == "all"))]
        text_correct = int(sub_all[~sub_all["numeric_gold"]]["correct"].sum())
        row = {"setting": s, "group": group, "n_numeric": len(sub)}
        for t in TOLS:
            row[f"numeric_acc_tol_{t}"] = round(sub[f"ok_{t}"].mean(), 4)
            row[f"overall_acc_tol_{t}"] = round((text_correct + int(sub[f"ok_{t}"].sum())) / len(sub_all), 4)
        tol_rows.append(row)

out = ROOT / "results"
pd.DataFrame(rows).to_csv(out / "robustness_bootstrap.csv", index=False)
pd.DataFrame(diff_rows).to_csv(out / "robustness_bootstrap_diffs.csv", index=False)
pd.DataFrame(tol_rows).to_csv(out / "robustness_numeric_tolerance.csv", index=False)

pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 48)
r = pd.DataFrame(rows)
r = r[r.metric == "correct"].assign(ci=lambda x: x.ci_low.map("{:.3f}".format) + "-" + x.ci_high.map("{:.3f}".format))
print("accuracy with bootstrap 95% CI")
print(r.pivot(index="setting", columns="group", values=["value", "ci"]).loc[settings].to_string())
print("\npaired bootstrap differences (accuracy)")
print(pd.DataFrame(diff_rows).to_string(index=False))
print(f"\nnumeric tolerance: the 1% re-score reproduces the study's numeric verdicts for {repro:.1%} of rows")
t = pd.DataFrame(tol_rows)
print(t[t.group == "all"][["setting"] + [f"numeric_acc_tol_{x}" for x in TOLS] + ["overall_acc_tol_0.0", "overall_acc_tol_0.05"]]
      .to_string(index=False))
print(f"\nwritten: {out / 'robustness_bootstrap.csv'}, robustness_bootstrap_diffs.csv, robustness_numeric_tolerance.csv")
