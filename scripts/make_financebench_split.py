"""Split FinanceBench into dev and test BY COMPANY (written once, before any new pipeline tuning).

FinanceBench has no official split. The new pipeline components (filing router, re-ranker depth,
agentic re-query loop) are chosen on dev and reported on test, so their numbers do not carry the
"chosen on the same questions" caveat. Splitting by company keeps all filings and questions of a
company on one side (no company seen in both).

Companies are shuffled (seed) and added to dev until it holds about `dev_share` of the questions;
the first seed whose dev set also has at least `min_dev_other` non-10-K questions is used.

Output: configs/financebench_split.yaml (company lists, counts). Commit it; do not regenerate.
Usage: .venv\\Scripts\\python.exe scripts\\make_financebench_split.py
"""
import random
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ragbench.data import load_financebench  # noqa: E402

SEED, DEV_SHARE, MIN_DEV_OTHER = 42, 1 / 3, 10
OUT = ROOT / "configs" / "financebench_split.yaml"
if OUT.exists():
    sys.exit(f"{OUT} exists: the split is fixed once; delete it only if you really mean to redo it")

fb = load_financebench()
n_q = fb.groupby("company").size().to_dict()
n_other = fb[fb["doc_type"] != "10k"].groupby("company").size().to_dict()
target = DEV_SHARE * len(fb)
for seed in range(SEED, SEED + 1000):
    comps = sorted(n_q)
    random.Random(seed).shuffle(comps)
    dev, total = [], 0
    for c in comps:
        if total >= target:
            break
        dev.append(c)
        total += n_q[c]
    if sum(n_other.get(c, 0) for c in dev) >= MIN_DEV_OTHER:
        break
test = sorted(c for c in n_q if c not in dev)
dev = sorted(dev)
info = {
    "seed_used": seed,
    "rule": f"by company; dev about {DEV_SHARE:.2f} of questions with >= {MIN_DEV_OTHER} non-10-K questions",
    "dev": {"companies": dev, "questions": int(sum(n_q[c] for c in dev)),
            "non_10k_questions": int(sum(n_other.get(c, 0) for c in dev)),
            "filings": int(fb[fb["company"].isin(dev)]["doc_name"].nunique())},
    "test": {"companies": test, "questions": int(sum(n_q[c] for c in test)),
             "non_10k_questions": int(sum(n_other.get(c, 0) for c in test)),
             "filings": int(fb[fb["company"].isin(test)]["doc_name"].nunique())},
}
OUT.write_text("# FinanceBench dev/test split by company (scripts/make_financebench_split.py). Fixed: do not regenerate.\n"
               + yaml.safe_dump(info, sort_keys=False, allow_unicode=True), encoding="utf-8")
print(yaml.safe_dump(info, sort_keys=False, allow_unicode=True))
print(f"written: {OUT}")
