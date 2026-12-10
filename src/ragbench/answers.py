"""Answer generation prompts and scoring for FinanceBench (RQ3 LLM stage, RQ4).

Scoring:
  numeric gold answers (52 of 150, e.g. "$1577.00", "24.26", "1.9%"): numeric match on the model's
      final "Answer:" line, within NUM_REL_TOL relative tolerance or equal after rounding to the
      gold answer's decimals. Dollar golds are in millions (FinanceBench metric questions say so),
      so "$1.58 billion" is also compared as 1580. A percentage gold also accepts the fraction
      (0.019 for 1.9%), and a fraction gold accepts the percentage (54.04% for 0.54).
  other gold answers (sentences, yes/no with reasons): an LLM judge compares the model answer with
      the gold answer and FinanceBench's justification.
  "not available" answers are counted separately from wrong answers: declining to answer and
      inventing a wrong number are different failures.
"""
from __future__ import annotations

import json
import re

NUM_REL_TOL = 0.01  # 1% relative tolerance (stated in the report)

ANSWER_SYSTEM = (
    "You are a financial analyst answering questions about a company's SEC filings and earnings "
    "documents. Use only the provided excerpts. If the excerpts do not contain the information "
    "needed, for example because the period or figure asked about is not covered, say that it is "
    "not available in the provided text instead of guessing. Do the arithmetic when the question "
    "needs a calculation. Keep the reasoning short (at most three sentences), then end with one "
    "final line of the form 'Answer: <answer>', giving the number with its unit "
    "(e.g. 'Answer: $1,577 million' or 'Answer: 12.5%'), or a short sentence for non-numeric "
    "questions, or 'Answer: Not available'.")

CLOSED_BOOK_SYSTEM = (
    "You are a financial analyst answering questions about companies' SEC filings and earnings "
    "documents. No excerpts are provided: answer from your own knowledge. If you do not know, say "
    "that it is not available instead of guessing. Do the arithmetic when the question needs a "
    "calculation. Keep the reasoning short (at most three sentences), then end with one final line "
    "of the form 'Answer: <answer>', giving the number with its unit, or a short sentence for "
    "non-numeric questions, or 'Answer: Not available'.")

REQUERY_SYSTEM = (
    "You help search one company filing (an SEC 10-K, 10-Q, 8-K or an earnings release). A first "
    "search of the filing did not find the information needed to answer the question. Write up to "
    "three new search queries that could find it in this filing. Use the wording the filing itself "
    "would use: names of financial statements, line items, notes or sections (for example "
    "'consolidated statements of cash flows purchases of property, plant and equipment'). If the "
    "question needs several figures, write one query per figure. Reply with the queries only, one "
    "per line, without numbering.")


def requery_prompt(question: str, doc_name: str, first_answer: str) -> str:
    return (f"Filing: {doc_name}\nQuestion: {question}\n\n"
            f"The analyst's reply after the first search:\n{first_answer}")


def parse_queries(text: str, max_queries: int = 3) -> list[str]:
    out = []
    for line in (text or "").splitlines():
        q = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"').strip()
        if len(q) >= 3 and q.lower() not in {x.lower() for x in out}:
            out.append(q)
    return out[:max_queries]


JUDGE_SYSTEM = (
    "You grade answers to financial questions against a gold answer. Reply with JSON only: "
    '{"verdict": "correct" | "incorrect" | "not_available", "reason": "<one short sentence>"}. '
    "Grade what the question asks for. correct: the answer gives the same conclusion as the gold "
    "answer and, where the question asks for a figure, the same figure (differences from rounding, "
    "about 1%, or from units and formatting are fine). Supporting figures or reasons in the gold "
    "answer that the question does not ask for are not required, and extra correct detail is fine; "
    "but a figure the answer does state must not contradict the gold answer. incorrect: a different "
    "conclusion, a wrong or contradicting figure, or a missing part that the question asks for. "
    "not_available: the answer says the information is not available or declines to answer.")


def user_prompt(question: str, contexts: list[str] | None, doc_name: str | None = None) -> str:
    if not contexts:
        return f"Question: {question}"
    parts = [f"[{i}] {c}" for i, c in enumerate(contexts, 1)]
    head = f"Excerpts from {doc_name}:" if doc_name else "Excerpts:"
    return head + "\n\n" + "\n\n".join(parts) + f"\n\nQuestion: {question}"


def judge_prompt(question: str, gold: str, justification: str | None, answer: str) -> str:
    j = f"\nGold justification: {justification}" if justification else ""
    return f"Question: {question}\nGold answer: {gold}{j}\n\nAnswer to grade: {answer}"


# ---- parsing ------------------------------------------------------------------------------------
_FINAL = re.compile(r"answer\s*:\s*(.+)", re.I)
_NA = re.compile(r"\bnot\s+(available|provided|disclosed|included|present|contained|specified|"
                 r"possible to determine)|\bcannot\s+(be\s+)?(determine|answer|calculat)|"
                 r"\binsufficient\s+information|\bdo(es)?\s+not\s+(contain|include|provide|mention)",
                 re.I)
_NUM = re.compile(r"(\()?\s*(-|−)?\s*\$?\s*(\d[\d,]*(?:\.\d+)?|\.\d+)\s*(%|percent)?\s*"
                  r"(?:(billion|million|thousand|bn)\b)?\)?", re.I)
_GOLD_NUMERIC = re.compile(r"^\s*[\$\(\-]*\s*\d[\d,]*(\.\d+)?\s*%?\)?\s*\.?\s*$")


def final_answer(text: str) -> str:
    """The text after the last 'Answer:' (the whole reply if there is none)."""
    hits = _FINAL.findall(text or "")
    return hits[-1].strip() if hits else (text or "").strip()


def is_not_available(text: str) -> bool:
    return bool(_NA.search(final_answer(text)))


def is_numeric_gold(gold: str) -> bool:
    return bool(_GOLD_NUMERIC.match(str(gold)))


def _numbers(text: str):
    """[(value, is_percent, scale_word)] for every number in the text."""
    out = []
    for paren, minus, digits, pct, scale in _NUM.findall(text):
        try:
            v = float(digits.replace(",", ""))
        except ValueError:
            continue
        if minus or (paren and text.strip().endswith(")")):
            v = -v
        out.append((v, bool(pct), (scale or "").lower()))
    return out


def _decimals(s: str) -> int:
    m = re.search(r"\.(\d+)", s)
    return len(m.group(1)) if m else 0


def numeric_match(answer_text: str, gold: str, rel_tol: float = NUM_REL_TOL) -> bool:
    """True if a number on the model's final answer line matches the numeric gold answer."""
    g_vals = _numbers(str(gold))
    if not g_vals:
        return False
    g, g_pct, _ = g_vals[0]
    dec = _decimals(str(gold))
    for v, pct, scale in _numbers(final_answer(answer_text)):
        cands = {v}
        if scale in ("billion", "bn"):
            cands |= {v * 1000}          # gold dollar amounts are in millions
        elif scale in ("thousand", "k"):
            cands |= {v / 1000}
        if g_pct and not pct:
            cands |= {v * 100}           # 0.019 for 1.9%
        elif pct and not g_pct:
            cands |= {v / 100}           # 54.04% for 0.54 (fixed 10 Dec 2026; was one-way only)
        for c in cands:
            if abs(c - g) <= rel_tol * abs(g) or round(c, dec) == round(g, dec):
                return True
    return False


def parse_judge(text: str) -> str:
    """'correct' | 'incorrect' | 'not_available' from the judge's JSON reply (robust to extra text)."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if m:
        try:
            v = json.loads(m.group(0)).get("verdict", "").strip().lower()
            if v in ("correct", "incorrect", "not_available"):
                return v
        except json.JSONDecodeError:
            pass
    low = (text or "").lower()
    for v in ("not_available", "incorrect", "correct"):
        if v in low:
            return v
    return "incorrect"
