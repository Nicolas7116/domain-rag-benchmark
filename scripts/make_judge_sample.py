"""Blind sample of FinanceBench answers for checking the LLM judge by hand (RQ4).

Samples answers from results/financebench_answers.csv (seed 42):
  - judge-scored text answers, stratified over setting x judge verdict (correct / incorrect /
    not_available), so every setting and verdict appears;
  - a few numeric-scored answers, to spot-check the numeric scorer too.
Writes two files:
  results/judge_validation_sheet.csv  BLIND: question, gold, justification, model answer and an
                                      empty human_verdict column (no setting, no judge verdict)
  results/judge_validation_key.csv    row_id -> setting, financebench_id, verdict, scored_by
Fill human_verdict with correct / incorrect / not_available (same rules as the judge prompt),
then run scripts/score_judge_validation.py. Refuses to overwrite a sheet that has grades in it.

Usage: .venv\\Scripts\\python.exe scripts\\make_judge_sample.py [--n-text 25] [--n-numeric 5]
"""
import argparse
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ragbench.data import load_financebench  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n-text", type=int, default=25)
ap.add_argument("--n-numeric", type=int, default=5)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

SHEET = ROOT / "results" / "judge_validation_sheet.csv"
KEY = ROOT / "results" / "judge_validation_key.csv"
if SHEET.exists():
    old = pd.read_csv(SHEET, encoding="utf-8-sig")
    if old["human_verdict"].notna().any():
        sys.exit(f"{SHEET} already has grades; move it away first if you really want a new sample")

ans = pd.read_csv(ROOT / "results" / "financebench_answers.csv")
fb = load_financebench().set_index("financebench_id")
rng = random.Random(args.seed)

text = ans[~ans["numeric_gold"].astype(bool)]
num = ans[ans["numeric_gold"].astype(bool) & (ans["verdict"] != "not_available")]

# text answers: round-robin over (setting, verdict) cells so every cell is represented
cells = {k: list(g.index) for k, g in text.groupby(["setting", "verdict"])}
for v in cells.values():
    rng.shuffle(v)
order = sorted(cells)
picked = []
while len(picked) < args.n_text and any(cells.values()):
    for k in order:
        if cells[k] and len(picked) < args.n_text:
            picked.append(cells[k].pop())
num_idx = list(num.index)
rng.shuffle(num_idx)
picked += num_idx[:args.n_numeric]
rng.shuffle(picked)  # blind: no grouping by setting or verdict

sheet, key = [], []
for i, idx in enumerate(picked, 1):
    r = ans.loc[idx]
    q = fb.loc[r["financebench_id"]]
    sheet.append({"row_id": i, "question": q["question"], "gold_answer": r["gold"],
                  "gold_justification": q.get("justification", ""), "model_answer": r["answer"],
                  "final_answer": r["final_answer"], "human_verdict": "", "notes": ""})
    key.append({"row_id": i, "setting": r["setting"], "financebench_id": r["financebench_id"],
                "question_type": r["question_type"], "verdict": r["verdict"], "scored_by": r["scored_by"]})

pd.DataFrame(sheet).to_csv(SHEET, index=False, encoding="utf-8-sig")  # utf-8-sig: opens cleanly in Excel
pd.DataFrame(key).to_csv(KEY, index=False)
k = pd.DataFrame(key)
print(f"{len(sheet)} answers sampled -> {SHEET}\nkey -> {KEY}")
print(pd.crosstab(k["setting"], k["verdict"]).to_string())
