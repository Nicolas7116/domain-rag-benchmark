"""Agreement between hand grades and the automatic scoring (LLM judge + numeric scorer).

Reads results/judge_validation_sheet.csv (human_verdict filled in) and the key; prints and writes
agreement, Cohen's kappa and the confusion table, overall and for judge-scored rows only.
Output: results/judge_validation.csv (one row per answer, human vs automatic).

Usage: .venv\\Scripts\\python.exe scripts\\score_judge_validation.py
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
# sep=None: accepts comma or semicolon (Excel with Italian regional settings saves with ";")
SHEET = ROOT / "results" / "judge_validation_sheet.csv"
sheet = pd.read_csv(SHEET, encoding="utf-8-sig", sep=None, engine="python")
if "row_id" not in sheet.columns:  # Excel's "From Text/CSV" can add a Column1;Column2;... line on top
    sheet = pd.read_csv(SHEET, encoding="utf-8-sig", sep=None, engine="python", skiprows=1)
key = pd.read_csv(ROOT / "results" / "judge_validation_key.csv")
df = sheet[["row_id", "human_verdict", "notes"]].merge(key, on="row_id")
df["human_verdict"] = df["human_verdict"].astype(str).str.strip().str.lower().str.replace(" ", "_")
VALID = {"correct", "incorrect", "not_available"}
bad = df[~df["human_verdict"].isin(VALID)]
if len(bad):
    sys.exit(f"rows without a valid human_verdict ({sorted(VALID)}): {bad['row_id'].tolist()}")
df["agree"] = df["human_verdict"] == df["verdict"]
df["judge_scored"] = ~df["scored_by"].astype(str).str.startswith("numeric")


def report(d, label):
    if d.empty:
        return
    labels = sorted(VALID)
    kappa = cohen_kappa_score(d["human_verdict"], d["verdict"], labels=labels)
    print(f"\n== {label}: n={len(d)}  agreement {d['agree'].mean():.3f}  Cohen's kappa {kappa:.3f}")
    print(pd.crosstab(d["human_verdict"].rename("human"), d["verdict"].rename("automatic")).to_string())
    # the decision that matters for accuracy: correct vs not correct
    hc, ac = d["human_verdict"] == "correct", d["verdict"] == "correct"
    print(f"correct vs not: agreement {(hc == ac).mean():.3f}; automatic too lenient {int((ac & ~hc).sum())}, "
          f"too strict {int((~ac & hc).sum())}")


report(df, "all")
report(df[df["judge_scored"]], "LLM judge only")
report(df[~df["judge_scored"]], "numeric scorer only")
dis = df[~df["agree"]]
if len(dis):
    print("\ndisagreements:\n" + dis[["row_id", "setting", "financebench_id", "human_verdict", "verdict", "notes"]]
          .to_string(index=False))
out = ROOT / "results" / "judge_validation.csv"
df.to_csv(out, index=False)
print(f"\nwritten: {out}")
