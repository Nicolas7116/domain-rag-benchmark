"""Check FiQA splits for leakage and consistency. Prints counts only, never content.

Run from the repo root:  .venv\\Scripts\\python.exe scripts\\check_splits.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ragbench.data import SPLITS, load_fiqa_corpus, load_fiqa_queries, load_fiqa_qrels  # noqa: E402

corpus = load_fiqa_corpus()
queries = load_fiqa_queries()
doc_ids = set(corpus["_id"])
q_ids = set(queries["_id"])

qrels = {s: load_fiqa_qrels(s, allow_test=True) for s in SPLITS}
qid_sets = {s: set(qrels[s]) for s in SPLITS}

print(f"corpus docs: {len(doc_ids)} | queries: {len(q_ids)}")
for s in SPLITS:
    pairs = sum(len(v) for v in qrels[s].values())
    missing_docs = sum(1 for v in qrels[s].values() for d in v if d not in doc_ids)
    missing_q = len(qid_sets[s] - q_ids)
    print(f"{s:5s}: queries with labels={len(qid_sets[s])}, pairs={pairs}, "
          f"labels pointing outside corpus={missing_docs}, query ids not in queries file={missing_q}")

ok = True
for i, a in enumerate(SPLITS):
    for b in SPLITS[i + 1:]:
        overlap = qid_sets[a] & qid_sets[b]
        print(f"query-id overlap {a} vs {b}: {len(overlap)}")
        ok &= len(overlap) == 0

unlabelled = q_ids - set().union(*qid_sets.values())
print(f"queries with no labels in any split: {len(unlabelled)}")

# Query texts duplicated across splits (same wording under different ids)
text_by_id = dict(zip(queries["_id"], queries["text"].str.strip().str.lower()))
seen = {}
dup = 0
for s in SPLITS:
    for qid in qid_sets[s]:
        t = text_by_id.get(qid)
        if t in seen and seen[t] != s:
            dup += 1
        seen.setdefault(t, s)
print(f"query texts appearing in two different splits: {dup}")
ok &= dup == 0

print("RESULT:", "OK, splits are disjoint" if ok else "PROBLEM FOUND, see above")
