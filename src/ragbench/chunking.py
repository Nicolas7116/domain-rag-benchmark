"""Chunking of long filings, and locating the gold evidence inside them.

Everything works on word positions. A document is a list of words (whitespace-separated, words
without a letter or digit dropped), so a chunk is a word range [start, end) and the gold evidence
is also a word range. Whether a chunk contains the evidence is then a range overlap, which is the
same test for every chunk size.

Chunk size is measured in tokens of the embedding model's tokenizer (BERT word pieces, which both
MiniLM and bge use). A word's token count does not depend on its neighbours, so the token length
of a chunk is the sum of its words' lengths, and no text needs to be tokenised twice.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

import numpy as np

_NON_ALNUM = re.compile(r"[^0-9a-z]")


def normalise(word: str) -> str:
    """Lower-case and keep letters and digits only: '$1,234.5' -> '12345'."""
    return _NON_ALNUM.sub("", word.lower())


def split_words(text: str) -> tuple[list[str], list[str]]:
    """Return (raw_words, normalised_words), aligned, with empty-after-normalising words dropped."""
    raw, norm = [], []
    for w in text.split():
        n = normalise(w)
        if n:
            raw.append(w)
            norm.append(n)
    return raw, norm


def token_lengths(words: list[str], tokenizer, cache: dict | None = None) -> np.ndarray:
    """Number of word pieces of each word. `cache` (word -> int) is shared across documents."""
    if cache is None:
        cache = {}
    missing = sorted({w for w in words if w not in cache})
    if missing:
        ids = tokenizer(missing, add_special_tokens=False)["input_ids"]
        for w, i in zip(missing, ids):
            cache[w] = max(1, len(i))
    return np.fromiter((cache[w] for w in words), dtype=np.int64, count=len(words))


def chunk_spans(lengths: np.ndarray, size: int, overlap: float = 0.0, reserve: int = 2):
    """Word ranges [(start, end), ...] of chunks holding at most size - reserve word pieces.

    `reserve` leaves room for the two special tokens ([CLS], [SEP]) so that a chunk of `size`
    fills the model's window exactly. `overlap` is the share of a chunk repeated at the start of
    the next one. A single word longer than the budget still forms its own chunk.
    """
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must be in [0, 1)")
    n = len(lengths)
    if n == 0:
        return []
    budget = size - reserve
    if budget < 1:
        raise ValueError("size too small")
    cum = np.concatenate([[0], np.cumsum(lengths)])  # cum[i] = tokens before word i
    stride = max(1, int(round(budget * (1.0 - overlap))))
    spans, start = [], 0
    while start < n:
        end = int(np.searchsorted(cum, cum[start] + budget, side="right")) - 1
        end = min(max(end, start + 1), n)
        spans.append((start, end))
        if end >= n:
            break
        nxt = int(np.searchsorted(cum, cum[start] + stride, side="left"))
        start = min(max(nxt, start + 1), end)  # always move forward, never past the chunk end
    return spans


def ngram_index(norm_words: list[str], n: int = 4) -> dict:
    """Map each n-gram of normalised words to the list of positions where it starts."""
    index = defaultdict(list)
    for i in range(len(norm_words) - n + 1):
        index[tuple(norm_words[i:i + n])].append(i)
    return index


def _vote(index: dict, grams: list, n: int, min_frac: float, max_hits: int, bin_width: int,
          alt_frac: float | None = None):
    """Every evidence n-gram votes for the offset (document position minus evidence position) of
    each place it occurs; the best cluster of offsets (two adjacent bins) wins. Returns a list of
    (first_pos, last_pos, score), positions in the index's own coordinates, best first. The best
    location must score at least `min_frac`, otherwise the list is empty. With `alt_frac`, further
    locations scoring at least `alt_frac` are added (the same passage repeated elsewhere)."""
    if not grams:
        return []
    votes = []  # (evidence_index, doc_position)
    for i, g in enumerate(grams):
        pos = index.get(g)
        if pos and len(pos) <= max_hits:
            votes.extend((i, p) for p in pos)
    found = []
    while votes:
        bins = Counter((p - i) // bin_width for i, p in votes)
        best = max(bins, key=lambda b: bins[b] + bins.get(b + 1, 0))
        cluster = [(i, p) for i, p in votes if (p - i) // bin_width in (best, best + 1)]
        # Each evidence n-gram keeps only its best-aligned position (closest to the median offset),
        # and positions far from that offset are dropped. Otherwise a phrase that repeats nearby
        # ("compared to ... in the prior year") stretches the range beyond the evidence.
        med = sorted(p - i for i, p in cluster)[len(cluster) // 2]
        tol = max(8, len(grams) // 5)  # allows small insertions or deletions in the extracted text
        best_pos = {}
        for i, p in cluster:
            if abs(p - i - med) <= tol and (i not in best_pos or abs(p - i - med) < abs(best_pos[i] - i - med)):
                best_pos[i] = p
        score = len(best_pos) / len(grams)
        threshold = min_frac if not found else alt_frac
        if threshold is None or score < threshold:
            break
        found.append((min(best_pos.values()), max(best_pos.values()) + n - 1, score))
        # drop this cluster and its neighbouring bins before looking for another copy
        votes = [(i, p) for i, p in votes if not best - 1 <= (p - i) // bin_width <= best + 2]
    return found


def locate_evidence_all(index: dict, evidence_text: str, n: int = 4, min_frac: float = 0.3,
                        alt_frac: float | None = None, max_hits: int = 30, bin_width: int = 32):
    """Locations of an evidence passage in a document, by matching word n-grams.

    Returns [(start, end, score), ...] as word positions (end exclusive), best first, where score
    is the share of the evidence's n-grams found at that location. Empty if the best location
    scores below `min_frac`. Other copies scoring at least `alt_frac` follow the best one.
    """
    _, ev = split_words(evidence_text)
    grams = [tuple(ev[i:i + n]) for i in range(len(ev) - n + 1)]
    return [(a, z + 1, s) for a, z, s in _vote(index, grams, n, min_frac, max_hits, bin_width, alt_frac)]


def locate_evidence(index: dict, evidence_text: str, n: int = 4, min_frac: float = 0.3,
                    max_hits: int = 30, bin_width: int = 32):
    """Best location only: (start, end, score), or None. See locate_evidence_all."""
    hits = locate_evidence_all(index, evidence_text, n, min_frac, None, max_hits, bin_width)
    return hits[0] if hits else None


_DIGITS = re.compile(r"\d{2,}")


def _number_runs(norm_words: list[str]):
    """(word_position, digits) for every run of two or more digits in the words. Runs inside a
    merged word are split, so 'netofdoubtfulaccounts-$46and$41' still yields 46 and 41."""
    return [(i, m) for i, w in enumerate(norm_words) for m in _DIGITS.findall(w)]


def numeric_view(norm_words: list[str], n: int = 4):
    """For tables whose words are extracted differently (labels merged or reordered), the numbers
    are still reliable. Returns (positions, index): the word position of every number in the
    document, and an n-gram index over that sequence of numbers."""
    runs = _number_runs(norm_words)
    pos = [i for i, _ in runs]
    nums = [m for _, m in runs]
    index = defaultdict(list)
    for j in range(len(nums) - n + 1):
        index[tuple(nums[j:j + n])].append(j)
    return pos, index


def locate_evidence_numeric_all(view, evidence_text: str, n: int = 4, min_frac: float = 0.3,
                                alt_frac: float | None = None, max_hits: int = 30,
                                bin_width: int = 32):
    """Fallback for locate_evidence_all: match n-grams of consecutive numbers instead of words.
    A range runs from the first to the last matched number, so it can be wider than the evidence
    text (labels between the numbers are not counted). Same return value as locate_evidence_all."""
    pos, index = view
    _, ev = split_words(evidence_text)
    nums = [m for _, m in _number_runs(ev)]
    grams = [tuple(nums[i:i + n]) for i in range(len(nums) - n + 1)]
    return [(pos[a], pos[z] + 1, s)
            for a, z, s in _vote(index, grams, n, min_frac, max_hits, bin_width, alt_frac)]


def locate_evidence_numeric(view, evidence_text: str, n: int = 4, min_frac: float = 0.3,
                            max_hits: int = 30, bin_width: int = 32):
    """Best location only: (start, end, score), or None. See locate_evidence_numeric_all."""
    hits = locate_evidence_numeric_all(view, evidence_text, n, min_frac, None, max_hits, bin_width)
    return hits[0] if hits else None


def find_phrase(norm_words: list[str], phrase: str, start_from: int = 0):
    """First word position of an exact phrase (after normalising) at or after start_from, else None."""
    _, target = split_words(phrase)
    if not target:
        return None
    first = target[0]
    for i in range(start_from, len(norm_words) - len(target) + 1):
        if norm_words[i] == first and norm_words[i:i + len(target)] == target:
            return i
    return None


def locate_between(norm_words: list[str], start_phrase: str, end_phrase: str):
    """Word range from the start of `start_phrase` to the end of the next `end_phrase`. Used for
    the few evidence pieces that cannot be matched automatically (set by hand in the config)."""
    a = find_phrase(norm_words, start_phrase)
    if a is None:
        return None
    b = find_phrase(norm_words, end_phrase, start_from=a)
    if b is None:
        return None
    return a, b + len(split_words(end_phrase)[1]), 1.0


class EvidenceLocator:
    """Locates FinanceBench evidence in one document, trying in order:
    1. word n-grams (most passages); if that match is weak (score < merge_below) and the number
       match points to the same place, the union of the two ranges (tables),
    2. runs of consecutive numbers (tables whose labels are extracted differently),
    3. a hand-set span from the config (start and end phrases), for anything else.
    Other copies of the passage in the same document (score >= alt_frac) are returned too, so a
    chunk holding any copy counts as relevant.
    """

    def __init__(self, norm_words: list[str], n: int = 4, min_frac: float = 0.3,
                 alt_frac: float | None = 0.8, numeric_fallback: bool = True,
                 merge_below: float = 0.8):
        self.norm = norm_words
        self.n, self.min_frac, self.alt_frac = n, min_frac, alt_frac
        self.merge_below = merge_below
        self.numeric_fallback = numeric_fallback
        self.index = ngram_index(norm_words, n)
        self.numview = numeric_view(norm_words, n) if numeric_fallback else None

    def locate(self, evidence_text: str, manual: dict | None = None, alt_frac: float | None = None):
        """Return (method, [(start, end, score), ...]); method is words, words+numbers, numbers,
        manual or none."""
        alt = self.alt_frac if alt_frac is None else alt_frac  # per-piece override (copies read by hand)
        hits = locate_evidence_all(self.index, evidence_text, self.n, self.min_frac, alt)
        if hits:
            # A weak word match (a table whose labels are extracted differently) may cover only part
            # of the passage. If the number match points to the same place, use the union of both.
            if hits[0][2] < self.merge_below and self.numeric_fallback:
                num = locate_evidence_numeric_all(self.numview, evidence_text, self.n, self.min_frac)
                if num and overlap_words(hits[0][:2], num[0][:2]) > 0:
                    a, z, s = hits[0]
                    merged = (min(a, num[0][0]), max(z, num[0][1]), max(s, num[0][2]))
                    return "words+numbers", [merged] + hits[1:]
            return "words", hits
        if self.numeric_fallback:
            hits = locate_evidence_numeric_all(self.numview, evidence_text, self.n, self.min_frac, alt)
            if hits:
                return "numbers", hits
        if manual:
            hit = locate_between(self.norm, manual["start"], manual["end"])
            if hit:
                return "manual", [hit]
        return "none", []


def overlap_words(a: tuple[int, int], b: tuple[int, int]) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def is_relevant(chunk: tuple[int, int], evidence: tuple[int, int], min_overlap: float = 0.5) -> bool:
    """A chunk counts as relevant when at least `min_overlap` of the smaller of the two ranges
    (chunk or evidence) lies inside the other. So a small chunk must be mostly evidence, and a
    large chunk must hold most of the evidence."""
    shared = overlap_words(chunk, evidence)
    smaller = min(chunk[1] - chunk[0], evidence[1] - evidence[0])
    return smaller > 0 and shared >= min_overlap * smaller


def evidence_coverage(chosen, pieces):
    """Share of the gold evidence covered by the given word ranges together (0-1), averaged over a
    question's evidence pieces (best copy per piece); None if there are no pieces. Unlike
    `is_relevant` (one chunk mostly inside the evidence), this says whether the context holds the
    WHOLE evidence: a 128-token chunk with the top of a long financial statement is relevant but
    covers only a small part of it.

    chosen: list of (start, end) word ranges given to the LLM; pieces: list of pieces, each a list
    of alternative (start, end) copies."""
    merged = []
    for a, z in sorted(chosen):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], z)
        else:
            merged.append([a, z])
    per_piece = [max(sum(min(z, cz) - max(a, ca) for a, z in merged if min(z, cz) > max(a, ca))
                     / max(1, cz - ca) for ca, cz in piece) for piece in pieces]
    return round(float(np.mean(per_piece)), 3) if per_piece else None
