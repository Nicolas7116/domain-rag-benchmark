"""Filing routing for the open-corpus setting: which filing(s) does a question refer to?

A real system has a catalog of its documents with metadata (company, document type, period).
Routing picks candidate filings from that catalog before retrieval, so the retriever only
searches inside them (a metadata filter). Two routers:

  rule_route  company match (names and aliases) + fiscal-year / quarter match from the question
              text; no LLM.
  LLM router  the LLM sees the question and the catalog and returns up to `k` filing names, most
              likely first (prompt and parser below; the call goes through ragbench.llm.LLM).

Both return a ranked list of doc_names. Only the catalog (names and metadata) is used, never
the evidence or the answers.
"""
from __future__ import annotations

import json
import re

TYPE_LABEL = {"10k": "10-K annual report", "10q": "10-Q quarterly report", "8k": "8-K current report",
              "earnings": "earnings release"}


def build_catalog(fb) -> list[dict]:
    """One entry per filing: doc_name, company, doc_type, period (from FinanceBench metadata)."""
    cat = []
    for _, r in fb.drop_duplicates("doc_name").sort_values("doc_name").iterrows():
        m = re.search(r"_(\d{4})(Q\d)?", r["doc_name"])
        cat.append({"doc_name": r["doc_name"], "company": r["company"], "doc_type": r["doc_type"],
                    "year": int(m.group(1)) if m else int(str(r["doc_period"])[:4]),
                    "quarter": m.group(2) if m and m.group(2) else None})
    return cat


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", s.lower().replace("&", " and "))).strip()


_STOP = {"inc", "corporation", "corp", "company", "co", "the", "and", "group", "resorts", "health", "beauty"}


def _first_word(company: str) -> str:
    words = [w for w in _norm(company).split() if w not in _STOP]
    return words[0] if words else ""


def company_aliases(entry: dict, shared_first: frozenset = frozenset()) -> set[str]:
    """Names a question may use: full name, name without suffixes, doc-name prefix, first word
    (if distinctive), and a few common tickers/short forms."""
    name = _norm(entry["company"])
    prefix = _norm(entry["doc_name"].split("_20")[0].replace("_", " "))
    words = [w for w in name.split() if w not in _STOP]
    al = {name, prefix, prefix.replace(" ", ""), " ".join(words)}
    if words and len(words[0]) >= 3 and words[0] not in shared_first:  # e.g. "american" is ambiguous
        al.add(words[0])
    extra = {"jpmorgan": {"jpm", "jp morgan", "jpmorgan chase"}, "johnson and johnson": {"j and j", "jnj", "j j"},
             "american express": {"amex"}, "3m": {"mmm"}, "advanced micro devices": {"amd"},
             "activision blizzard": {"activision"}, "the coca cola": {"coca cola", "coke"}}
    for k, v in extra.items():
        if k in name or k == prefix:
            al |= v
    return {a for a in al if a}


def _years(q: str) -> list[int]:
    ys = [int(y) for y in re.findall(r"\b(?:fy\s?)?((?:19|20)\d{2})\b", q.lower())]
    ys += [2000 + int(y) for y in re.findall(r"\bfy\s?'?(\d{2})\b", q.lower())]
    return ys


def rule_route(question: str, catalog: list[dict], k: int = 3) -> list[str]:
    """Rank filings by company match, then year and quarter match. Companies not named in the
    question are excluded; if no company matches, nothing is returned (no filter possible)."""
    qn = " " + _norm(question) + " "
    firsts = [_first_word(c) for c in {e["company"] for e in catalog}]
    shared = frozenset(w for w in firsts if firsts.count(w) > 1)
    comp = [e for e in catalog if any(f" {a} " in qn for a in company_aliases(e, shared))]
    if not comp:
        return []
    years = _years(question)
    quarter = re.search(r"\bq([1-4])\b", question.lower())
    wants_quarter = bool(quarter) or any(w in question.lower() for w in ("quarter", "10-q", "10q"))

    def score(e):
        s = 0.0
        if years:
            if e["year"] in years:
                s += 3
            elif e["year"] - 1 in years:  # a filing restates the prior year
                s += 1
        if wants_quarter:
            s += 2 if e["doc_type"] != "10k" else 0
            if quarter and e["quarter"] == f"Q{quarter.group(1)}":
                s += 2
        else:
            s += 1 if e["doc_type"] == "10k" else 0
        return s

    ranked = sorted(comp, key=lambda e: (-score(e), -e["year"]))
    return [e["doc_name"] for e in ranked[:k]]


ROUTER_SYSTEM = (
    "You route financial questions to source documents. You get a question and a catalog of SEC "
    "filings and earnings documents (one per line: name | company | type | period). Return the "
    "filings most likely to contain the information needed to answer the question, most likely "
    "first. Consider the company, the fiscal year or quarter asked about, and the document type (an "
    "annual 10-K covers a full fiscal year; quarterly questions need a 10-Q, 8-K or earnings release "
    "for that quarter). Reply with JSON only: {\"filings\": [\"<name>\", ...]} with at most K names, "
    "copied exactly from the catalog. If no filing in the catalog fits, return an empty list.")


def catalog_text(catalog: list[dict]) -> str:
    return "\n".join(f"{e['doc_name']} | {e['company']} | {TYPE_LABEL.get(e['doc_type'], e['doc_type'])} | "
                     f"{e['year']}{' ' + e['quarter'] if e['quarter'] else ''}" for e in catalog)


def router_prompt(question: str, catalog: list[dict], k: int = 3) -> tuple[str, str]:
    return (ROUTER_SYSTEM.replace("at most K", f"at most {k}"),
            f"Catalog:\n{catalog_text(catalog)}\n\nQuestion: {question}")


def parse_router(text: str, catalog: list[dict], k: int = 3) -> list[str]:
    """Filing names from the LLM reply, validated against the catalog (unknown names dropped)."""
    names = {e["doc_name"] for e in catalog}
    m = re.search(r"\{.*\}", text, re.S)
    out = []
    try:
        for n in json.loads(m.group(0)).get("filings", []) if m else []:
            n = str(n).strip()
            if n in names and n not in out:
                out.append(n)
    except (json.JSONDecodeError, AttributeError):
        out = [n for n in re.findall(r"[A-Z0-9_]+_\d{4}(?:Q\d)?_[A-Za-z0-9_\-]+", text) if n in names]
    return out[:k]


def route_questions(fb, catalog: list[dict], method: str, k: int = 3, llm=None) -> dict[str, list[str]]:
    """{financebench_id: ranked filing names} for method "rule" or "llm" (llm: a ragbench.llm.LLM;
    replies are cached by the client). An empty list means no filter could be made."""
    out = {}
    for r in fb.itertuples():
        if method == "rule":
            out[r.financebench_id] = rule_route(r.question, catalog, k)
        elif method == "llm":
            system, user = router_prompt(r.question, catalog, k)
            out[r.financebench_id] = parse_router(llm.complete(system, user), catalog, k)
        else:
            raise ValueError(f"unknown router {method}")
    return out
