"""Loaders for the FinanceBench source filings in data/FinanceBench/filings/.

Each FinanceBench document (``doc_name`` in financebench_merged.jsonl) maps to
one or more local files. A file belongs to a document when its name, without
extension, equals the ``doc_name`` or starts with ``doc_name + "_"``. Examples:

- ``AMD_2022_10K.pdf``                                -> AMD_2022_10K
- ``JOHNSON_JOHNSON_2023Q2_EARNINGS.pdf`` (EX-99.1 press release) and
  ``JOHNSON_JOHNSON_2023Q2_EARNINGS_EX992.pdf`` (EX-99.2 statements)
                                                       -> JOHNSON_JOHNSON_2023Q2_EARNINGS

Text is extracted once and cached in data/FinanceBench/text_cache/ (not in git).
Nothing here touches the network.
"""
from __future__ import annotations

import os
import re
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path

from .data import DATA, load_financebench

FILINGS = DATA / "FinanceBench" / "filings"
TEXT_CACHE = DATA / "FinanceBench" / "text_cache"

_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link",
         "meta", "param", "source", "track", "wbr"}
_BLOCK = {"address", "article", "blockquote", "div", "h1", "h2", "h3", "h4", "h5",
          "h6", "li", "ol", "p", "section", "table", "tr", "ul"}
_HIDDEN_STYLE = re.compile(r"display\s*:\s*none", re.IGNORECASE)


class _HTMLText(HTMLParser):
    """Visible text of an EDGAR HTML filing. Skips script, style and display:none
    blocks (EDGAR puts XBRL metadata in a hidden header), and separates table
    cells with ' | ' so numbers stay apart."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.stack: list[tuple[str, bool]] = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in _VOID:
            if tag == "br":
                self.parts.append("\n")
            return
        style = dict(attrs).get("style") or ""
        hidden = tag in ("script", "style") or bool(_HIDDEN_STYLE.search(style))
        self.stack.append((tag, hidden))
        if hidden:
            self.hidden += 1
        if tag in _BLOCK:
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append(" | ")

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                self.hidden -= sum(1 for _, h in self.stack[i:] if h)
                del self.stack[i:]
                break
        if tag in _BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)

    def text(self) -> str:
        out = "".join(self.parts).replace("\xa0", " ")
        out = re.sub(r"[ \t]+", " ", out)
        return re.sub(r"\n\s*\n+", "\n", out).strip()


def _html_text(path: Path) -> str:
    parser = _HTMLText()
    parser.feed(path.read_bytes().decode("utf-8", errors="replace"))
    return parser.text()


def _pdf_text(path: Path) -> str:
    from pypdf import PdfReader  # pure Python, no system tools needed

    reader = PdfReader(str(path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def extract_text(path: Path) -> str:
    """Plain text of one filing file (.pdf, .htm or .html), cached on disk."""
    path = Path(path)
    cache = TEXT_CACHE / (path.name + ".txt")
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        return cache.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text = _pdf_text(path)
    elif suffix in (".htm", ".html"):
        text = _html_text(path)
    else:
        raise ValueError(f"unsupported filing type: {path.name}")
    TEXT_CACHE.mkdir(parents=True, exist_ok=True)
    # Write to a temp file, then rename: a concurrent reader never sees a partial cache.
    tmp = cache.with_name(cache.name + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, cache)
    return text


def _belongs(path: Path, doc_name: str) -> bool:
    return path.stem == doc_name or path.stem.startswith(doc_name + "_")


def filing_index(doc_names=None) -> dict[str, list[Path]]:
    """Map each FinanceBench doc_name to its local files (sorted). Documents with
    no file map to an empty list."""
    if doc_names is None:
        doc_names = sorted(load_financebench()["doc_name"].unique())
    files = sorted(p for p in FILINGS.iterdir() if p.is_file())
    return {d: [p for p in files if _belongs(p, d)] for d in doc_names}


def unmatched_files(doc_names=None) -> list[Path]:
    """Files in filings/ that belong to no FinanceBench document."""
    index = filing_index(doc_names)
    matched = {p for paths in index.values() for p in paths}
    return sorted(p for p in FILINGS.iterdir() if p.is_file() and p not in matched)


def document_text(doc_name: str) -> str:
    """All text of one FinanceBench document, joined over its files in order."""
    paths = filing_index([doc_name])[doc_name]
    if not paths:
        raise FileNotFoundError(f"no filing on disk for {doc_name}")
    return "\n\n".join(extract_text(p) for p in paths)


_NUM = re.compile(r"\d[\d,]*\.?\d*")


def _numbers(text: str) -> set[str]:
    """Numbers with at least two digits, commas removed. Single digits are
    ignored because they match almost anything."""
    return {m.replace(",", "") for m in _NUM.findall(text)
            if len(re.sub(r"\D", "", m)) >= 2}


def evidence_coverage(doc_name: str) -> float | None:
    """Mean share of each evidence passage's numbers that appear in the document's
    text, over all questions for this document. None if the document has no
    numbers in its evidence or no file on disk. A value near 1.0 means the file
    contains the figures the questions cite; it does not prove it is the exact
    filing FinanceBench used."""
    if not filing_index([doc_name])[doc_name]:
        return None
    doc_numbers = _numbers(document_text(doc_name))
    scores = []
    for _, row in load_financebench().query("doc_name == @doc_name").iterrows():
        for ev in row["evidence"]:
            needed = _numbers(ev["evidence_text"])
            if needed:
                scores.append(len(needed & doc_numbers) / len(needed))
    return sum(scores) / len(scores) if scores else None


def questions_by_document():
    """{doc_name: [financebench_id, ...]} for quick lookups."""
    grouped = defaultdict(list)
    for _, row in load_financebench().iterrows():
        grouped[row["doc_name"]].append(row["financebench_id"])
    return dict(grouped)
