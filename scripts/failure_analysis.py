"""Failure analysis of the best FinanceBench system on the test split (free: reads saved answers only).

System: Qwen3-Embedding 512 + Qwen3-Reranker top 10 + re-query loop, generator gpt-5.4-mini
(arm "re-query" in results/financebench_requery_answers.csv), test split (99 questions).
Numeric answers are re-scored with the current scorer (ragbench.answers.numeric_match), so the
analysis is correct also before the result CSVs are regenerated after the 10 Dec scorer fix.

Every remaining failure (wrong or "not available") was read by hand (Claude, 10 Dec 2026) and given
one cause; the labels below are judgement calls, with the reason in the note. Causes, grouped:
  retrieval      miss: evidence absent from the context (coverage <= 0.05)
                 partial: part of the evidence present, the answer uses the wrong row/region/year
  generator      reasoning: full evidence, wrong line item or wrong reading of the question
  question/gold  definition: the metric has several accepted definitions (oracle also fails)
                 subjective: judgement question, gold is one opinion
                 gold: gold answer questionable (precision or content)
                 fiscal-year: FinanceBench's FY label differs from the company's fiscal year
  scoring        absence: content right ("none found") but the final line says "Not available"
                 judge: answer states the gold point, judge marked it wrong

Also reported per failure: the whole-filing and oracle verdicts on the same question (re-scored).
Outputs: results/failure_analysis.csv (one row per failure), results/failure_analysis_summary.csv
Usage (repo root): .venv\\Scripts\\python.exe scripts\\failure_analysis.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ragbench.answers import is_not_available, is_numeric_gold, numeric_match  # noqa: E402

GROUP = {"miss": "retrieval", "partial": "retrieval", "reasoning": "generator",
         "definition": "question/gold", "subjective": "question/gold", "gold": "question/gold",
         "fiscal-year": "question/gold", "absence": "scoring", "judge": "scoring"}

LABELS = {  # financebench_id: (cause, note)
    "financebench_id_00757": ("miss", "AMD FY22 customer concentration: the 16% customer figure not retrieved; "
                                      "answer says concentration exists but gives no figure"),
    "financebench_id_01028": ("miss", "AMEX geographies: segment list (US, EMEA, APAC, LACC) not retrieved; "
                                      "answered from a country list elsewhere in the filing"),
    "financebench_id_02119": ("miss", "JPM liquidation value per share: gold uses tangible book value 66.56; "
                                      "context had book value per share 82.31"),
    "financebench_id_02416": ("miss", "Pfizer acquisitions: recent deals (Trillium, Array, Therachon) not retrieved; "
                                      "answered legacy entities (Warner-Lambert, Pharmacia, Wyeth)"),
    "financebench_id_00724": ("partial", "Pfizer Q2 2023 region drop: partial revenue table; picked Developed Europe "
                                         "instead of Developed Rest of World"),
    "financebench_id_04412": ("partial", "Lockheed FY2020 asset turnover: used 53,762 as revenue (not total net sales "
                                         "65,398); 1.09 vs 1.33"),
    "financebench_id_02981": ("partial", "Corning 3-year operating margin: operating income line not in context; "
                                         "rebuilt it from pre-tax items (8.2% vs 10.3%)"),
    "financebench_id_04458": ("reasoning", "Netflix FY2015 EBITDA margin: added content amortization (3.5bn) as D&A; "
                                           "56.9% vs 5.4%"),
    "financebench_id_01328": ("reasoning", "PepsiCo restructuring: answered 0 (not a separate line) although the "
                                           "income statement shows 411m in restructuring and impairment charges"),
    "financebench_id_01902": ("reasoning", "Best Buy best category: read 'best by top line' as largest revenue "
                                           "(Computing) instead of highest growth (Entertainment)"),
    "financebench_id_00807": ("definition", "3M quick ratio: 0.85 vs gold 0.96, different quick-asset items; "
                                            "whole filing and oracle also fail"),
    "financebench_id_00540": ("definition", "AES inventory turnover: 12.1x (cost of sales) vs gold 9.5x; "
                                            "whole filing and oracle also fail"),
    "financebench_id_00005": ("definition", "Corning working capital: 2,278m (all current items) vs gold 831m "
                                            "(operating items only); both positive, final line gives only the number"),
    "financebench_id_00499": ("subjective", "3M capital-intensive: 'yes' from PP&E and capex vs gold 'no' from ratios; "
                                            "whole filing and oracle also say yes"),
    "financebench_id_05718": ("gold", "American Water dividends FY2020: answer 0.389bn (389m in the cash flow "
                                      "statement), gold $0.40 (rounded to one decimal, written with two)"),
    "financebench_id_00283": ("gold", "Pfizer Upjohn separation cost: answer 700m (stated in the filing), gold 77.78; "
                                      "oracle and whole filing also 700m"),
    "financebench_id_02419": ("gold", "Pfizer spin-off as of Q2 2023: answer 'no' (Upjohn spin-off completed in 2020), "
                                      "gold 'yes, Upjohn'"),
    "financebench_id_00603": ("fiscal-year", "Ulta FY2023 inventories: gold's FY2023 is the company's fiscal 2022; "
                                             "model gave the right driver for fiscal 2022 but declined FY2023"),
    "financebench_id_00606": ("fiscal-year", "Ulta FY2023 wages: same fiscal-year naming mismatch; declined"),
    "financebench_id_00476": ("absence", "AMEX registered debt securities: correctly says none are listed, "
                                         "final line 'Not available' (gold: none)"),
    "financebench_id_00521": ("absence", "Ulta acquisitions FY2022-23: correctly says none identified, "
                                         "final line 'Not available' (gold: none)"),
    "financebench_id_00723": ("judge", "AMEX operating margin: answer says operating margin is not the best metric "
                                       "for this business (the gold point) but also computes it; judged incorrect"),
}


def rescore(df):
    """Verdict with the current numeric scorer (judge verdicts are kept as they are)."""
    out = df.verdict.copy()
    for i, r in df.iterrows():
        if r.verdict != "not_available" and is_numeric_gold(str(r.gold)):
            out[i] = "correct" if numeric_match(str(r.answer), str(r.gold)) else "incorrect"
    return out


a = pd.read_csv(ROOT / "results" / "financebench_requery_answers.csv")
best = a[(a.arm == "re-query") & (a.split == "test")].copy()
best["verdict"] = rescore(best)
gen = pd.read_csv(ROOT / "results" / "financebench_answers.csv")
gen["verdict"] = rescore(gen)
whole = gen[gen.setting.str.startswith("no chunking")].set_index("financebench_id").verdict
oracle = gen[gen.setting.str.startswith("oracle")].set_index("financebench_id").verdict

fail = best[best.verdict != "correct"].copy()
missing = set(fail.financebench_id) - set(LABELS)
extra = set(LABELS) - set(fail.financebench_id)
assert not missing and not extra, f"labels out of date: missing {missing}, extra {extra}"
fail["cause"] = fail.financebench_id.map(lambda q: LABELS[q][0])
fail["group"] = fail.cause.map(GROUP)
fail["note"] = fail.financebench_id.map(lambda q: LABELS[q][1])
fail["whole_filing"] = fail.financebench_id.map(whole)
fail["oracle"] = fail.financebench_id.map(oracle)
fail["full_coverage"] = fail.coverage >= 0.9
cols = ["financebench_id", "doc_type", "group", "cause", "verdict", "coverage", "full_coverage", "triggered",
        "whole_filing", "oracle", "gold", "final_answer", "note"]
fail = fail.sort_values(["group", "cause", "financebench_id"])
fail[cols].to_csv(ROOT / "results" / "failure_analysis.csv", index=False)

n = len(best)
summ = (fail.groupby(["group", "cause"])
        .agg(n=("financebench_id", "size"),
             wrong=("verdict", lambda v: int((v == "incorrect").sum())),
             not_available=("verdict", lambda v: int((v == "not_available").sum())),
             whole_filing_correct=("whole_filing", lambda v: int((v == "correct").sum())),
             oracle_correct=("oracle", lambda v: int((v == "correct").sum())))
        .reset_index())
summ["share_of_failures"] = (summ.n / len(fail)).round(3)
summ.to_csv(ROOT / "results" / "failure_analysis_summary.csv", index=False)

print(f"best system, test: {n} questions, correct {int((best.verdict == 'correct').sum())} "
      f"({(best.verdict == 'correct').mean():.3f}), failures {len(fail)}")
print(summ.to_string(index=False))
print("\nby group:")
print(fail.groupby("group").size().to_string())
both = int(((fail.whole_filing != "correct")).sum())
print(f"\nfailures where the whole filing also fails: {both} of {len(fail)}; "
      f"where the oracle also fails: {int((fail.oracle != 'correct').sum())} of {len(fail)}")
