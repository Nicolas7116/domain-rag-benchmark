"""Re-judge with a stronger model (extension 4): are the FinanceBench accuracies an artefact of
the gpt-5.4-mini judge?

Every answer that the study scored with the LLM judge (non-numeric gold, not "not available") is
graded again by a stronger judge with the same prompt (JUDGE_SYSTEM, judge_prompt). Numeric and
"not available" verdicts do not involve a judge and are kept. Reported:
  - agreement and Cohen's kappa between the two judges (all judged answers);
  - accuracy per setting under each judge (all 150 and test), and the change;
  - on the 30 hand-graded answers (results/judge_validation.csv): agreement of each judge with the
    human grades.
Inputs: results/financebench_answers.csv, results/financebench_requery_answers.csv (re-query arms,
triggered questions only; the others repeat the re-ranked setting's answers).
Outputs: results/rejudge_answers.csv, results/rejudge_summary.csv
Usage (repo root):
  .venv\\Scripts\\python.exe scripts\\run_rejudge.py configs\\rejudge.yaml --dry-run   (counts, no calls)
  .venv\\Scripts\\python.exe scripts\\run_rejudge.py configs\\rejudge.yaml
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragbench.answers import JUDGE_SYSTEM, final_answer, judge_prompt, parse_judge  # noqa: E402
from ragbench.data import load_financebench  # noqa: E402
from ragbench.llm import llm_from_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config", nargs="?", default=str(ROOT / "configs" / "rejudge.yaml"))
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--limit", type=int, default=None, help="re-judge only the first N answers (pilot; no files written)")
args = ap.parse_args()
cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

fb = load_financebench().set_index("financebench_id")
dev = set(yaml.safe_load((ROOT / cfg["split"]).read_text(encoding="utf-8"))["dev"]["companies"])
split = {q: ("dev" if c in dev else "test") for q, c in fb["company"].items()}

gen = pd.read_csv(ROOT / "results" / "financebench_answers.csv")
gen["scored_by_judge"] = gen["scored_by"] == "llm judge"
rq = pd.read_csv(ROOT / "results" / "financebench_requery_answers.csv")
rq = rq[(rq["arm"] != "single round")].copy()
rq["setting"] = "Qwen3 512 + re-ranker, top 10, " + rq["arm"]
base = gen[gen["setting"] == "Qwen3 512 tok + Qwen3-Reranker, top 10"].set_index("financebench_id")
# untriggered questions: same answer and verdict as the re-ranked setting
rq["scored_by_judge"] = [bool(base.loc[q, "scored_by"] == "llm judge") if not t else None
                         for q, t in zip(rq["financebench_id"], rq["triggered"])]
num_gold = base["numeric_gold"].to_dict()
mask = rq["triggered"] & (rq["verdict"] != "not_available") & ~rq["financebench_id"].map(num_gold).astype(bool)
rq.loc[rq["triggered"], "scored_by_judge"] = mask[rq["triggered"]]
cols = ["setting", "financebench_id", "verdict", "answer", "scored_by_judge"]
df = pd.concat([gen[cols], rq[cols]], ignore_index=True)
df["scored_by_judge"] = df["scored_by_judge"].astype(bool)
df["split"] = df["financebench_id"].map(split)

judged = df[df["scored_by_judge"]]
if args.limit:
    judged = judged.head(args.limit)
strong = llm_from_config(cfg["judge"])
if args.dry_run:
    strong.cache_only = True
print(f"answers to re-judge: {len(judged)} (of {len(df)} rows); judge {cfg['judge']['model']}", flush=True)

new_verdict, missing, tok_in, tok_out = [], 0, 0, 0
for i, r in enumerate(judged.itertuples(), 1):
    q = fb.loc[r.financebench_id]
    text = str(r.answer)
    prompt = judge_prompt(q["question"], q["answer"], q["justification"], final_answer(text) if len(text) > 1500 else text)
    try:
        res = strong.complete_full(JUDGE_SYSTEM, prompt)
        tok_in += res.get("input_tokens") or 0
        tok_out += res.get("output_tokens") or 0
        new_verdict.append(parse_judge(res["text"]))
    except RuntimeError:  # dry run: not cached
        new_verdict.append(None)
        missing += 1
    if i % 100 == 0:
        print(f"  {i}/{len(judged)} (new calls {strong.calls}, cached {strong.cache_hits})", flush=True)
if args.dry_run:
    n_in = sum(len(JUDGE_SYSTEM) + 600 + min(len(str(a)), 1500) for a in judged["answer"]) / 4
    print(f"dry run: {missing} not cached; roughly {n_in / 1e6:.2f}M input tokens for the uncached calls "
          f"(+ output incl. reasoning). Set the price per 1M tokens of {cfg['judge']['model']} to get the cost.")
    sys.exit(0)

if args.limit:  # pilot: show the replies, write nothing
    for r, v in zip(judged.itertuples(), new_verdict):
        print(f"  {r.setting[:40]:40s} {r.financebench_id}  mini: {r.verdict:13s} strong: {v}")
    n = max(1, len(judged))
    print(f"pilot: new calls {strong.calls}, cached {strong.cache_hits}; tokens in {tok_in:,} out {tok_out:,} "
          f"(per answer {tok_in / n:,.0f} / {tok_out / n:,.0f})")
    sys.exit(0)
df["verdict_strong"] = df["verdict"]
df.loc[judged.index, "verdict_strong"] = new_verdict
df["correct_mini"] = df["verdict"] == "correct"
df["correct_strong"] = df["verdict_strong"] == "correct"


def kappa(a, b):
    a, b = list(a), list(b)
    labels = sorted(set(a) | set(b))
    po = np.mean([x == y for x, y in zip(a, b)])
    pe = sum((a.count(l) / len(a)) * (b.count(l) / len(b)) for l in labels)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


J = df.loc[judged.index]
summary = [{"setting": "ALL judged answers", "group": "all", "n": len(J),
            "agreement": round(float((J.verdict == J.verdict_strong).mean()), 4),
            "kappa": round(kappa(J.verdict, J.verdict_strong), 4),
            "mini_correct_strong_not": int((J.correct_mini & ~J.correct_strong).sum()),
            "strong_correct_mini_not": int((~J.correct_mini & J.correct_strong).sum())}]
for s in dict.fromkeys(df["setting"]):
    for g in ("all", "test"):
        sub = df[(df.setting == s) & ((df.split == g) | (g == "all"))]
        summary.append({"setting": s, "group": g, "n": len(sub),
                        "accuracy_mini_judge": round(float(sub.correct_mini.mean()), 4),
                        "accuracy_strong_judge": round(float(sub.correct_strong.mean()), 4),
                        "change": round(float(sub.correct_strong.mean() - sub.correct_mini.mean()), 4)})

hv = pd.read_csv(ROOT / "results" / "judge_validation.csv")
hv = hv[hv["judge_scored"].astype(bool)]
m = hv.merge(df[["setting", "financebench_id", "verdict", "verdict_strong"]], on=["setting", "financebench_id"],
             how="left", suffixes=("_key", ""))
hum = m["human_verdict"].str.strip().str.lower().str.replace(" ", "_")
summary.append({"setting": "HUMAN-GRADED subset", "group": "all", "n": len(m),
                "agreement_mini_vs_human": round(float((m.verdict == hum).mean()), 4),
                "agreement_strong_vs_human": round(float((m.verdict_strong == hum).mean()), 4),
                "kappa_mini_vs_human": round(kappa(m.verdict, hum), 4),
                "kappa_strong_vs_human": round(kappa(m.verdict_strong, hum), 4)})

out = ROOT / "results"
df.drop(columns=["answer"]).to_csv(out / "rejudge_answers.csv", index=False)
S = pd.DataFrame(summary)
S.to_csv(out / "rejudge_summary.csv", index=False)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 50)
print(S.to_string(index=False))
print(f"\nnew judge calls {strong.calls}, cached {strong.cache_hits}; tokens in {tok_in:,} out {tok_out:,}")
print(f"written: {out / 'rejudge_answers.csv'}, {out / 'rejudge_summary.csv'}")
