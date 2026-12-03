"""Figure for the chunking study: hit@1 and hit@5 against chunk size for bge-base, 10-Ks vs other
filings, with the random-ranking baseline. Reads results/financebench_chunking_retrieval.csv.

Usage (repo root): .venv\\Scripts\\python.exe scripts\\plot_chunking.py
Output: results/figures/chunking_bge_hit.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "results" / "financebench_chunking_retrieval.csv")
df = df[(df.retriever == "bge-base") & (df.overlap == 0.0)]

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = [("hit@1", "hit@1", "#257de0", "-"), ("hit@5", "hit@5", "#f47230", "-"),
          ("rand_hit@5", "random hit@5", "#8c8c8c", "--")]
plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, (group, title) in zip(axes, [("10k", "10-K filings"), ("other", "10-Q, 8-K, earnings releases")]):
    g = df[df.group == group].sort_values("chunk_tokens")
    x = list(range(len(g)))
    ax.axvspan(2.5, 3.5, color="#f3f3f3", zorder=0)
    ax.text(3, 0.97, "over bge's\n512-token limit", ha="center", va="top", fontsize=9, color=INK2)
    for col, label, color, ls in SERIES:
        y = g[col].tolist()
        ax.plot(x, y, ls, color=color, lw=2, marker="o", ms=7, mec="white", mew=2, label=label, zorder=3)
        ax.annotate(f"{y[0]:.2f}", (x[0], y[0]), xytext=(-8, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=9, color=INK)
    ax.set_xticks(x, [str(s) for s in g.chunk_tokens])
    ax.set_xlim(-0.6, 3.6)
    ax.set_xlabel("chunk size (tokens)")
    ax.set_title(f"{title} ({int(g.n_questions.iloc[0])} questions)", color=INK, fontsize=12, loc="left")
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylim(0, 1)
axes[0].set_ylabel("share of questions")
axes[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.88), fontsize=10)
fig.suptitle("Chunking, bge-base, search inside the question's own filing (no overlap)",
             color=INK, fontsize=13, x=0.01, ha="left")
fig.tight_layout()
out = ROOT / "results" / "figures" / "chunking_bge_hit.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=200, facecolor="white")
print(f"written: {out}")
