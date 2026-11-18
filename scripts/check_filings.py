"""Check the FinanceBench filings on disk. Prints counts and scores, never filing content.

Reports: documents without a file, files that match no document, extracted text
length, and evidence coverage (see ragbench.filings.evidence_coverage). Exits
with status 1 if any document is missing or scores below THRESHOLD.

Run from the repo root:  .venv\\Scripts\\python.exe scripts\\check_filings.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ragbench.data import load_financebench  # noqa: E402
from ragbench.filings import (  # noqa: E402
    evidence_coverage, extract_text, filing_index, unmatched_files)

THRESHOLD = 0.95

docs = sorted(load_financebench()["doc_name"].unique())
index = filing_index(docs)
problems = []

print(f"documents: {len(docs)}")
missing = [d for d in docs if not index[d]]
print(f"documents with no file: {len(missing)}")
for d in missing:
    print(f"  MISSING {d}")
    problems.append(d)

extra = unmatched_files(docs)
print(f"files matching no document: {len(extra)}")
for p in extra:
    print(f"  UNMATCHED {p.name}")

print()
print(f"{'coverage':>8}  {'chars':>10}  {'files':>5}  document")
for d in docs:
    paths = index[d]
    if not paths:
        continue
    chars = sum(len(extract_text(p)) for p in paths)
    cov = evidence_coverage(d)
    flag = "" if cov is None or cov >= THRESHOLD else "  <-- LOW"
    if cov is not None and cov < THRESHOLD:
        problems.append(d)
    cov_s = "   n/a" if cov is None else f"{cov:8.2f}"
    print(f"{cov_s}  {chars:10,}  {len(paths):5d}  {d}{flag}")

print()
print("OK" if not problems and not extra else f"PROBLEMS: {len(problems)} documents, {len(extra)} unmatched files")
sys.exit(1 if problems or extra else 0)
