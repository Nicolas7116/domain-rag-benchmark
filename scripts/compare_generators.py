"""Generator comparison (extension 5): gpt-5.4-mini vs GPT-6.2 Sol on the same settings, no LLM calls.

Pairs the answers of the two generators by (setting, question): same contexts, same main judge
(gpt-5.4-mini). For each setting and group (all / test): correct / not available / wrong rates for
both generators and exact McNemar p for the difference in correct; for Sol also the accuracy under
the second judge (Sol grading itself) where available. The re-query loop is included when both
re-query runs exist.

Inputs: results/financebench_answers.csv, results/financebench_answers_sol.csv,
results/financebench_requery_answers.csv, results/financebench_requery_answers_sol.csv (optional)
Output: results/financebench_generator_comparison.csv
Usage: .venv\\Scripts\\python.exe scripts\\compare_generators.py
"""
import sys
from pathlib import Path

import pandas as pd
import yaml
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
R = ROOT / "results"

from ragbench.data import load_financebench  # noqa: E402


def load(answers, requery):
    a = pd.read_csv(R / answers)
    keep = ["setting", "financebench_id", "verdict", "correct"] + (["correct_judge2"] if "correct_judge2" in a else [])
    a = a[keep]
    if (R / requery).exists():
        q = pd.read_csv(R / requery)
        q = q[q["arm"] == "re-query"].assign(setting="Qwen3 512 + re-ranker, top 10, re-query")
        a = pd.concat([a, q[["setting", "financebench_id", "verdict", "correct"]]], ignore_index=True)
    a["correct"] = a["correct"].astype(bool)
    return a


mini = load("financebench_answers.csv", "financebench_requery_answers.csv")
sol = load("financebench_answers_sol.csv", "financebench_requery_answers_sol.csv")
dev = set(yaml.safe_load((ROOT / "configs" / "financebench_split.yaml").read_text(encoding="utf-8"))["dev"]["companies"])
split = {r.financebench_id: ("dev" if r.company in dev else "test") for r in load_financebench().itertuples()}
rows = []
for s in dict.fromkeys(sol["setting"]):
    m = mini[mini.setting == s].set_index("financebench_id")
    o = sol[sol.setting == s].set_index("financebench_id")
    ids = o.index.intersection(m.index)
    for g in ("all", "test"):
        idx = [q for q in ids if g == "all" or split[q] == g]
        if not idx:
            continue
        cm, co = m.loc[idx, "correct"], o.loc[idx, "correct"]
        up, dn = int((co & ~cm).sum()), int((~co & cm).sum())
        row = {"setting": s, "group": g, "n": len(idx),
               "mini_correct": round(cm.mean(), 4), "sol_correct": round(co.mean(), 4),
               "diff": round(co.mean() - cm.mean(), 4), "sol_better": up, "mini_better": dn,
               "mcnemar_p": round(binomtest(up, up + dn).pvalue, 4) if up + dn else 1.0}
        for name, df in (("mini", m), ("sol", o)):
            row[f"{name}_not_available"] = round(float((df.loc[idx, "verdict"] == "not_available").mean()), 4)
            row[f"{name}_wrong"] = round(float((df.loc[idx, "verdict"] == "incorrect").mean()), 4)
        if "correct_judge2" in o:
            v = o.loc[idx, "correct_judge2"].dropna()
            row["sol_correct_judge2_sol"] = round(float(v.astype(bool).mean()), 4) if len(v) else ""
        rows.append(row)

out = pd.DataFrame(rows)
out.to_csv(R / "financebench_generator_comparison.csv", index=False)
pd.set_option("display.width", 220)
print(out.to_string(index=False))
print(f"written: {R / 'financebench_generator_comparison.csv'}")
