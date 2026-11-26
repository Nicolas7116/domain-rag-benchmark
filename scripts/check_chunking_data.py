"""Checks that the FinanceBench data is ready for the chunking study. CPU only, no GPU.

Run it after any change to the filings, the text extraction, the evidence locator or the chunking
config. It exits with code 1 if any hard check fails.

Hard checks
  1. questions: 150 unique ids, no empty evidence, every evidence piece belongs to its question's
     document, every document has a filing on disk
  2. filing text: no empty document, no broken characters, no single word longer than the
     smallest chunk
  3. evidence location: every piece is located (words, numbers, or a hand-set span)
  4. page: for PDF filings, the located passage (or one of its copies) is on the page FinanceBench
     gives (evidence_page_num, counted from 0)
  5. full page: the located passage lies inside the region matched by FinanceBench's full page
     text (evidence_text_full_page); this also covers the HTML filings, which have no pages
  6. feasibility: at every chunk size in the config, each piece has at least one relevant chunk
Reported, not failed: location methods, repeated copies, ranges much wider than the evidence.

Usage (repo root): .venv\\Scripts\\python.exe scripts\\check_chunking_data.py configs\\financebench_chunking.yaml
The first run re-reads the PDFs page by page (about 20 minutes); page word counts are then cached
in data/FinanceBench/text_cache/*.pages.json and later runs take about a minute.
"""
import bisect
import json
import os
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from transformers import AutoTokenizer  # noqa: E402

from ragbench.chunking import (EvidenceLocator, chunk_spans, is_relevant,  # noqa: E402
                               overlap_words, split_words, token_lengths)
from ragbench.data import load_financebench  # noqa: E402
from ragbench.filings import TEXT_CACHE, document_text, extract_text, filing_index  # noqa: E402

cfg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "configs" / "financebench_chunking.yaml"
cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
em = cfg["evidence_match"]
manual_spans = cfg.get("manual_spans") or {}
reviewed_copies = cfg.get("reviewed_copies") or {}

failures = []


def fail(msg):
    failures.append(msg)
    print("  FAIL", msg)


def pdf_page_word_counts(path: Path) -> list[int]:
    """Words per page of a PDF, counted the same way as the document text (cached)."""
    cache = TEXT_CACHE / (path.name + ".pages.json")
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        return json.loads(cache.read_text(encoding="utf-8"))
    from pypdf import PdfReader

    counts = [len(split_words(p.extract_text() or "")[0]) for p in PdfReader(str(path)).pages]
    tmp = cache.with_name(cache.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(counts), encoding="utf-8")
    os.replace(tmp, cache)
    return counts


def page_starts(files: list[Path]):
    """Word position where each page starts, over all files of a document; None if any file is HTML."""
    if not all(p.suffix.lower() == ".pdf" for p in files):
        return None
    starts, base = [], 0
    for f in files:
        counts = pdf_page_word_counts(f)
        if sum(counts) != len(split_words(extract_text(f))[0]):
            fail(f"page word counts do not add up for {f.name}")
        for c in counts:
            starts.append(base)
            base += c
    return starts


# ---- 1. questions ----------------------------------------------------------------------------
print("1. questions")
fb = load_financebench()
if cfg["doc_types"] != "all":
    fb = fb[fb["doc_type"].isin(cfg["doc_types"])].reset_index(drop=True)
files = filing_index()
if fb["financebench_id"].nunique() != len(fb):
    fail("duplicate question ids")
for r in fb.itertuples():
    for pi, e in enumerate(r.evidence):
        if not (e.get("evidence_text") or "").strip():
            fail(f"{r.financebench_id}:{pi} has empty evidence text")
        if e.get("doc_name") != r.doc_name:
            fail(f"{r.financebench_id}:{pi} evidence is from {e.get('doc_name')}, question is on {r.doc_name}")
doc_names = sorted(fb["doc_name"].unique())
for d in doc_names:
    if not files.get(d):
        fail(f"no filing on disk for {d}")
n_pieces = sum(len(r.evidence) for r in fb.itertuples())
print(f"  {len(fb)} questions, {n_pieces} evidence pieces, {len(doc_names)} documents")

# ---- 2. filing text --------------------------------------------------------------------------
print("2. filing text")
tok = AutoTokenizer.from_pretrained("BAAI/bge-base-en-v1.5")
tok_cache = {}
docs = {}
smallest_budget = min(cfg["chunk_sizes"]) - 2
for d in doc_names:
    text = document_text(d)
    raw, norm = split_words(text)
    lengths = token_lengths(raw, tok, tok_cache)
    docs[d] = {"raw": raw, "norm": norm, "lengths": lengths}
    if not raw:
        fail(f"{d} has no text")
        continue
    if "�" in text:
        fail(f"{d} has {text.count(chr(0xFFFD))} broken characters")
    if lengths.max() > smallest_budget:
        fail(f"{d}: a word of {lengths.max()} tokens is longer than the smallest chunk")
total_words = sum(len(v["raw"]) for v in docs.values())
total_tokens = sum(int(v["lengths"].sum()) for v in docs.values())
print(f"  {total_words:,} words, {total_tokens:,} tokens (bge tokenizer)")

# ---- 3-5. evidence location, page, full page -------------------------------------------------
print("3. evidence location   4. page (PDF filings)   5. full page")
methods = Counter()
pieces = []  # (question_id, piece, doc, evidence_words, [(start, end, score), ...])
n_page_checked = n_fullpage_checked = 0
for d in doc_names:
    loc = EvidenceLocator(docs[d]["norm"], n=em["ngram"], min_frac=em["min_frac"],
                          alt_frac=em.get("alt_frac"), numeric_fallback=em.get("numeric_fallback", True))
    starts = page_starts(files[d])
    for r in fb[fb["doc_name"] == d].itertuples():
        for pi, e in enumerate(r.evidence):
            key = f"{r.financebench_id}:{pi}"
            method, hits = loc.locate(e["evidence_text"], manual_spans.get(key), reviewed_copies.get(key))
            methods[method] += 1
            if not hits:
                fail(f"{key} ({d}) evidence not located")
                continue
            pieces.append((key, d, len(split_words(e["evidence_text"])[0]), hits))

            if method == "manual":
                # set by hand on purpose elsewhere in the filing (reason in the config)
                print(f"  note: {key} ({d}) uses the hand-set span; page and full-page checks skipped")
                continue

            # 5. full page: one copy must lie (>= 90%) inside the matched full-page region
            full = e.get("evidence_text_full_page") or ""
            _, regions = loc.locate(full)  # same locator as the evidence, so tables are matched fully
            content_ok = None
            if regions:
                n_fullpage_checked += 1
                inside = max(overlap_words((a, z), (ra, rz)) / (z - a)
                             for a, z, _ in hits for ra, rz, _ in regions)
                content_ok = inside >= 0.9
                if not content_ok:
                    fail(f"{key} ({d}, {method}) only {inside:.0%} inside FinanceBench's full page")
            else:
                fail(f"{key} ({d}) FinanceBench's full page text not found in the filing")

            # 4. page: at least one copy must touch the gold page. Page breaks depend on how the PDF
            # was made (some of ours were printed from a browser), so a different page number only
            # fails when the content check above did not confirm the location.
            if starts is not None:
                n_page_checked += 1
                gold = e["evidence_page_num"]
                pages = [(bisect.bisect_right(starts, a) - 1, bisect.bisect_right(starts, z - 1) - 1)
                         for a, z, _ in hits]
                if not any(p0 <= gold <= p1 for p0, p1 in pages):
                    msg = f"{key} ({d}, {method}) located on page(s) {pages}, FinanceBench says page {gold}"
                    if content_ok:
                        print(f"  note: {msg}; content matches FinanceBench's page, so only the pagination differs")
                    else:
                        fail(msg)
    del loc

print(f"  located: words {methods['words']}, words+numbers {methods['words+numbers']}, numbers {methods['numbers']}, by hand {methods['manual']}, "
      f"not located {methods['none']} (of {n_pieces})")
print(f"  page check on {n_page_checked} pieces in PDF filings; full-page check on {n_fullpage_checked} pieces")
multi = [(k, len(h)) for k, _, _, h in pieces if len(h) > 1]
print(f"  pieces with more than one copy in the filing (all copies count as gold): {len(multi)}")
for k, c in multi:
    print(f"    {k}: {c} copies")
wide = [(k, round((h[0][1] - h[0][0]) / max(1, ew), 2)) for k, _, ew, h in pieces
        if (h[0][1] - h[0][0]) > 2.5 * ew]
print(f"  located ranges more than 2.5x the evidence length: {wide if wide else 'none'}")

# ---- 6. feasibility --------------------------------------------------------------------------
print("6. feasibility (each piece has a relevant chunk at every size)")
for size in cfg["chunk_sizes"]:
    for overlap in cfg["overlaps"]:
        spans = {d: chunk_spans(docs[d]["lengths"], size, overlap) for d in doc_names}
        bad = []
        for k, d, _, hits in pieces:
            starts_ = [a for a, _ in spans[d]]
            ok = False
            for a, z, _ in hits:
                i = max(0, bisect.bisect_right(starts_, a) - 1)
                while i < len(spans[d]) and spans[d][i][0] < z:
                    if is_relevant(spans[d][i], (a, z), cfg["min_overlap"]):
                        ok = True
                        break
                    i += 1
                if ok:
                    break
            if not ok:
                bad.append(k)
        n_chunks = sum(len(v) for v in spans.values())
        print(f"  {size} tokens, overlap {overlap}: {n_chunks} chunks, pieces without a relevant chunk: {len(bad)}")
        for k in bad:
            fail(f"{k} has no relevant chunk at {size} tokens, overlap {overlap}")

print()
if failures:
    print(f"{len(failures)} check(s) failed")
    sys.exit(1)
print("all checks passed")
