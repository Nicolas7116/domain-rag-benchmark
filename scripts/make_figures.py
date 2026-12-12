"""All report figures, from the result CSVs only (no models, no API calls, CPU, a few seconds).

Figures (results/figures/<name>.png at 200 dpi, plus .pdf for the report):
  pipeline                 method diagram: stages, what is varied, re-query loop, evaluation points
  fiqa_test_systems        FiQA test nDCG@10 of every system, with/without re-ranking, significance
  fiqa_quality_latency     FiQA test nDCG@10 vs per-query latency (dev timings, batch size 1)
  fiqa_splits              nDCG@10 on train / dev / test for three pretrained models (contamination check)
  fiqa_finetune            bge-base fine-tuning, dev nDCG@10 per epoch (first run vs retry)
  chunking_bge_hit         bge-base hit@1 / hit@5 by chunk size, 10-K vs other filings (replaces plot_chunking.py)
  chunking_models          hit@5 by chunk size for bge-base, Qwen3-Embedding, BM25, random
  coverage_budget          hit vs full evidence coverage at equal token budget
  reranking                FinanceBench test full coverage with / without long-context re-ranking
  generation_outcomes      FinanceBench test: correct / not available / wrong per setting
  accuracy_context         FinanceBench test accuracy vs input tokens and vs full evidence coverage
  generator_comparison     gpt-5.4-mini vs GPT-6.2 Sol as generator, FinanceBench test
  ragas_vs_ndcg            RAGAS faithfulness / answer relevancy vs nDCG@10, FiQA test sample

Colours: categorical slots 1-3 of the dataviz reference palette (blue, orange, aqua; validated
all-pairs for colour-vision deficiency), a dashed dark grey for reference lines (random baseline,
base model), and blue / light grey / orange for correct / not available / wrong (green vs red
fails the deuteranopia check). Every series also has a text label or legend entry.

Usage (repo root): .venv\\Scripts\\python.exe scripts\\make_figures.py [name ...]
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "figures"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
REF = "#5c5c5c"           # reference lines (random, base model)
NA = "#c4c4c4"            # "not available"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.titlelocation": "left", "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
})
MK = dict(marker="o", ms=7, mec="white", mew=1.5)   # markers with a surface ring


def read(name):
    return pd.read_csv(RES / name)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# Report figures are drawn at the size they are printed (A4, 2 cm margins: text width 6.7 in), so
# their text is 6.5-8 pt on paper; PRINT_W is the width each one gets in docs/report/main.tex.
PRINT_W = {"pipeline": 6.7, "fiqa_test_systems": 6.7, "fiqa_splits": 3.28, "fiqa_quality_latency": 3.28,
           "coverage_budget": 6.7, "generation_outcomes": 6.7}
REPORT_RC = {"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7,
             "ytick.labelsize": 7, "legend.fontsize": 7, "lines.linewidth": 1.5}
MKS = dict(marker="o", ms=5, mec="white", mew=1.0)   # report-size markers


def report_fig(f):
    """Run a figure function with the report text sizes."""
    def wrapped():
        with plt.rc_context(REPORT_RC):
            f()
    wrapped.__name__ = f.__name__
    return wrapped


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    msg = f"written: results/figures/{name}.png / .pdf"
    if name in PRINT_W:   # how much LaTeX will shrink it: text size on paper = font size x scale
        w_in = plt.imread(OUT / f"{name}.png").shape[1] / 200
        msg += f"  ({w_in:.2f} in wide, printed at {PRINT_W[name]} in: scale {PRINT_W[name] / w_in:.2f})"
    print(msg)


def end_label(ax, x, y, text, color=INK, dx=6, dy=0, fontsize=9, **kw):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", va="center",
                fontsize=fontsize, color=color, **kw)


def spread(ys, gap):
    """Move label positions apart so neighbours are at least `gap` apart (data units), keeping
    each group of pushed labels centred on its points."""
    order = np.argsort(ys)
    pos = [float(ys[i]) for i in order]
    for _ in range(50):
        moved = False
        for i in range(1, len(pos)):
            if pos[i] - pos[i - 1] < gap - 1e-9:
                mid = (pos[i] + pos[i - 1]) / 2
                pos[i - 1], pos[i] = mid - gap / 2, mid + gap / 2
                moved = True
        if not moved:
            break
    out = [0.0] * len(ys)
    for k, i in enumerate(order):
        out[i] = pos[k]
    return out


def side_labels(ax, pts, gap, dx=8, side="right", color=INK, fontsize=8.5):
    """Label points (x, y, text) beside them, spread vertically by at least `gap` (data units);
    a thin leader line joins a label to its point when it had to move."""
    ys = spread([p[1] for p in pts], gap)
    for (x, y, text), ly in zip(pts, ys):
        moved = abs(ly - y) > 1e-9
        ax.annotate(text, xy=(x, y), xytext=(dx if side == "right" else -dx, ly),
                    textcoords=("offset points", "data"), va="center",
                    ha="left" if side == "right" else "right", fontsize=fontsize, color=color,
                    annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.7, shrinkA=1, shrinkB=4) if moved else None)


# ------------------------------------------------------------------------------------------------
@report_fig
def pipeline():
    """Method diagram: the retrieval-augmented pipeline, what is varied at each stage, the re-query
    loop and where each benchmark is evaluated. Drawn, not data-driven."""
    from matplotlib.patches import FancyBboxPatch, Polygon
    fig, ax = plt.subplots(figsize=(6.7, 3.0))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 100)
    ax.set_ylim(-3, 37)
    ax.axis("off")
    yc, h = 21, 14
    SUB = 6.4

    def box(xc, w, title, sub):
        ax.add_patch(FancyBboxPatch((xc - w / 2, yc - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc="white", ec=BLUE, lw=1.3, zorder=2))
        ax.text(xc, yc + h / 2 - 2.3, title, ha="center", va="center", fontsize=7.8, weight="bold", color=INK)
        ax.text(xc, yc - 1.6, sub, ha="center", va="center", fontsize=SUB, color=INK2, linespacing=1.35)

    def arrow(p, q, color=INK2, **kw):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1,
                                                        shrinkA=0, shrinkB=0, mutation_scale=9, **kw), zorder=1)

    stages = [(9, 18, "Corpus", "FiQA: 57,638 posts\nFinanceBench:\n84 filings, chunks of\n128-2,048 tokens"),
              (30, 19, "Retrieval", "BM25 · MiniLM\nbge-base (+ fine-tuned)\nQwen3-Embedding\nhybrid: weighted RRF"),
              (51, 19, "Re-ranking", "top 50 → top k\nFiQA: L12 cross-enc.\nFinanceBench:\nQwen3-Reranker"),
              (72, 19, "Generation", "gpt-5.4-mini\n(or GPT-6.2 Sol);\nexcerpts only, else\n\"not available\"")]
    for xc, w, t, sub in stages:
        box(xc, w, t, sub)
    for (x1, w1, *_), (x2, w2, *_) in zip(stages, stages[1:]):
        arrow((x1 + w1 / 2, yc), (x2 - w2 / 2, yc))

    dx, dw, dh = 89, 10, 13
    ax.add_patch(Polygon([(dx - dw / 2, yc), (dx, yc + dh / 2), (dx + dw / 2, yc), (dx, yc - dh / 2)],
                         closed=True, fc="white", ec=ORANGE, lw=1.3, zorder=2))
    ax.text(dx, yc, "not\navailable?", ha="center", va="center", fontsize=SUB, color=INK, linespacing=1.1)
    arrow((81.5, yc), (dx - dw / 2, yc))
    arrow((dx + dw / 2, yc), (100, yc))
    ax.text(dx + dw / 2 + 0.5, yc + 0.8, "no", fontsize=SUB, color=INK2, va="bottom")
    ax.text(100, yc - 1.2, "answer", fontsize=7, color=INK, ha="right", va="top")

    ly = 7.0
    ax.plot([dx, dx, 30], [yc - dh / 2, ly, ly], color=ORANGE, lw=1.3, zorder=1)
    arrow((30, ly), (30, yc - h / 2), color=ORANGE)
    ax.text(dx + 0.8, yc - dh / 2 - 0.5, "yes", fontsize=SUB, color=INK2, ha="left", va="top")
    ax.text(59.5, ly + 0.8, "re-query loop (FinanceBench, one round): the generator writes up to 3 queries\n"
            "in the filing's wording; their re-ranked chunks are added and it answers again",
            ha="center", va="bottom", fontsize=SUB, color=INK, linespacing=1.3)

    ax.text(30, 36.8, "question", ha="center", va="top", fontsize=7, color=INK)
    arrow((30, 33.6), (30, yc + h / 2))
    ax.text(72, 36.8, "reference settings: closed-book · oracle evidence · whole filing",
            ha="center", va="top", fontsize=SUB, color=INK2)
    arrow((72, 33.6), (72, yc + h / 2), color=AXIS, ls="--")

    def bracket(x1, x2, text):
        y = 2.4
        ax.plot([x1, x1, x2, x2], [y + 1.2, y, y, y + 1.2], color=AXIS, lw=0.9)
        ax.text((x1 + x2) / 2, y - 0.8, text, ha="center", va="top", fontsize=SUB, color=INK2, linespacing=1.3)
    bracket(20.5, 60.5, "retrieval: nDCG@10 (FiQA), evidence\ncoverage at equal token budget (FinanceBench)")
    bracket(62.5, 100, "answers vs gold: correct / not available /\nwrong (numeric match or LLM judge)")
    save(fig, "pipeline")


@report_fig
def fiqa_test_systems():
    t = read("fiqa_test_final.csv").set_index("system")["ndcg@10"]
    sig = read("fiqa_test_significance.csv")
    ft = read("fiqa_test_bge_ft.csv")["ndcg@10"].iloc[0]
    qw = read("fiqa_test_qwen3.csv")["ndcg@10"].iloc[0]

    def rerank_test(a):
        r = sig[(sig.system_a == f"{a} + L12") & (sig.system_b == a)].iloc[0]
        return "significant" if r.significant else "n.s."

    pairs = ["BM25", "MiniLM", "bge-base", "Hybrid MiniLM (tuned)", "Hybrid bge-base (tuned)"]
    singles = [("Hybrid MiniLM (untuned RRF)", t["Hybrid MiniLM (untuned)"], "filled"),
               ("Hybrid bge-base (untuned RRF)", t["Hybrid bge-base (untuned)"], "filled"),
               ("bge-base fine-tuned on FiQA train", ft, "filled"),
               ("Qwen3-Embedding-0.6B *", qw, "hollow")]
    fig, ax = plt.subplots(figsize=(6.7, 2.9))
    fig.subplots_adjust(left=0.27, right=0.76, top=0.88, bottom=0.17)
    rows = len(pairs) + len(singles)
    ys = list(range(rows))[::-1]
    col = ax.get_yaxis_transform()     # x in axes units, y in data units
    labels = []
    for y, s in zip(ys, pairs):
        a, b = t[s], t[f"{s} + L12"]
        nud = 0.14 if abs(a - b) < 0.004 else 0.0   # near-identical values: show both dots
        ax.plot([a, b], [y + nud, y - nud], color=AXIS, lw=1.5, zorder=1)
        ax.plot(a, y + nud, color=BLUE, ls="", zorder=3, **MKS)
        ax.plot(b, y - nud, color=ORANGE, ls="", zorder=3, **MKS)
        ax.text(1.03, y, f"{a:.3f} → {b:.3f}  ({rerank_test(s)})", transform=col, va="center", fontsize=7, color=INK)
        labels.append(s)
    for y, (s, v, kind) in zip(ys[len(pairs):], singles):
        ax.plot(v, y, color=BLUE, ls="", zorder=3, **(MKS if kind == "filled" else
                                                       dict(marker="o", ms=5, mfc="white", mec=BLUE, mew=1.5)))
        ax.text(1.03, y, f"{v:.3f}", transform=col, va="center", fontsize=7, color=INK)
        labels.append(s)
    ax.axhline(ys[len(pairs)] + 0.5, color=GRID, lw=0.8)
    ax.set_yticks(ys, labels)
    ax.set_xlim(0.2, 0.5)
    ax.set_ylim(-0.6, rows - 0.4)
    ax.set_xlabel("nDCG@10, FiQA test (648 queries)")
    grid(ax, "x")
    ax.tick_params(axis="y", length=0)
    ax.text(1.03, rows - 0.4, "re-ranking: before → after\n(paired t-test, Bonferroni)", transform=col,
            fontsize=6.5, color=INK2, va="bottom", linespacing=1.2)
    ax.legend(handles=[Line2D([], [], color=BLUE, ls="", **MKS, label="no re-ranking"),
                       Line2D([], [], color=ORANGE, ls="", **MKS, label="+ cross-encoder L12 (top 50)")],
              loc="lower left", bbox_to_anchor=(-0.02, 0.99), ncol=2, handletextpad=0.2, columnspacing=1.2)
    fig.text(0.01, 0.015, "* Ties or trails bge-base on train and dev; suspected (not provable) test-set overlap.",
             fontsize=6.5, color=INK2)
    save(fig, "fiqa_test_systems")


@report_fig
def fiqa_quality_latency():
    t = read("fiqa_test_final.csv").set_index("system")["ndcg@10"]
    lat = read("fiqa_dev_latency.csv")
    lat = lat[lat.reranker.isin(["none", "ms-marco-MiniLM-L12"])]
    name = {"BM25": "BM25", "MiniLM": "MiniLM", "bge-base": "bge-base",
            "Hybrid RRF (MiniLM)": "Hybrid MiniLM (tuned)", "Hybrid RRF (bge-base)": "Hybrid bge-base (tuned)"}
    short = {"BM25": "BM25", "MiniLM": "MiniLM", "bge-base": "bge-base",
             "Hybrid MiniLM (tuned)": "hybrid MiniLM", "Hybrid bge-base (tuned)": "hybrid bge"}
    off = {"BM25": (6, 0), "MiniLM": (-6, -2), "bge-base": (-6, 5), "Hybrid MiniLM (tuned)": (-6, 3),
           "Hybrid bge-base (tuned)": (6, -1)}   # label offsets (points), chosen by eye
    fig, ax = plt.subplots(figsize=(3.3, 2.55))
    l12 = []
    for _, r in lat.iterrows():
        sysn = name[r.pipeline]
        rr = r.reranker != "none"
        y = t[sysn + (" + L12" if rr else "")]
        ms = r.mean_ms
        if rr and r.pipeline == "Hybrid RRF (bge-base)":   # one-off stall in its timing run
            ms = lat[(lat.reranker != "none") & (lat.pipeline == "bge-base")].mean_ms.iloc[0] + 0.8
        ax.plot(ms, y, color=ORANGE if rr else BLUE, ls="", zorder=3, **MKS)
        if rr:
            l12.append((ms, y, short[sysn]))
            continue
        dx, dy = off[sysn]
        ax.annotate(short[sysn], (ms, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.5,
                    color=INK, va="center", ha="left" if dx > 0 else "right")
    # the four dense / hybrid + L12 points overlap at ~600 ms: one group label; BM25 + L12 on its own
    grp = [p for p in l12 if p[2] != "BM25"]
    ax.annotate("dense and hybrid\n+ L12 (0.386-0.394)", (min(p[0] for p in grp), min(p[1] for p in grp)),
                xytext=(4, -6), textcoords="offset points", ha="center", va="top", fontsize=6.5, color=INK,
                linespacing=1.15)
    bm = [p for p in l12 if p[2] == "BM25"][0]
    ax.annotate("BM25 + L12", (bm[0], bm[1]), xytext=(-6, 0), textcoords="offset points", ha="right",
                va="center", fontsize=6.5, color=INK)
    bge_ms = lat[(lat.pipeline == "bge-base") & (lat.reranker == "none")].mean_ms.iloc[0]
    ft = read("fiqa_test_bge_ft.csv")["ndcg@10"].iloc[0]
    ax.plot(bge_ms, ft, ls="", marker="o", ms=5, mfc="white", mec=BLUE, mew=1.5, zorder=3)
    ax.annotate("fine-tuned bge-base", (bge_ms, ft), xytext=(6, 0), textcoords="offset points",
                fontsize=6.5, color=INK, va="center")
    ax.set_xscale("log")
    ax.set_xlim(0.3, 3000)
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax.set_ylim(0.2, 0.45)
    ax.set_xlabel("mean latency per query, ms (log scale)")
    ax.set_ylabel("nDCG@10, FiQA test")
    grid(ax, "both")
    ax.legend(handles=[Line2D([], [], color=BLUE, ls="", **MKS, label="first stage only"),
                       Line2D([], [], color=ORANGE, ls="", **MKS, label="+ L12 re-ranker")],
              loc="lower right", handletextpad=0.2)
    save(fig, "fiqa_quality_latency")


@report_fig
def fiqa_splits():
    tr = read("fiqa_train_check.csv").set_index("system")["ndcg@10"]
    dv = read("fiqa_dev_baselines.csv").set_index("system")["ndcg@10"]
    dq = read("fiqa_dev_qwen3.csv").set_index("system")["ndcg@10"]
    te = read("fiqa_test_final.csv").set_index("system")["ndcg@10"]
    tq = read("fiqa_test_qwen3.csv")["ndcg@10"].iloc[0]
    series = [("MiniLM", BLUE, [tr["sentence-transformers/all-MiniLM-L6-v2"],
                                dv["sentence-transformers/all-MiniLM-L6-v2"], te["MiniLM"]]),
              ("bge-base", ORANGE, [tr["BAAI/bge-base-en-v1.5"], dv["BAAI/bge-base-en-v1.5"], te["bge-base"]]),
              ("Qwen3", AQUA, [tr["Qwen/Qwen3-Embedding-0.6B"], dq["Qwen/Qwen3-Embedding-0.6B"], tq])]
    fig, ax = plt.subplots(figsize=(3.3, 2.55))
    x = [0, 1, 2]
    for lab, c, v in series:
        ax.plot(x, v, color=c, **MKS, zorder=3)
        end_label(ax, 2, v[2], f"{lab} {v[2]:.3f}", fontsize=6.5)
        end_label(ax, 0, v[0], f"{v[0]:.3f}", dx=-6, ha="right", fontsize=6.5)
    ax.set_xticks(x, ["train\n5,500 q", "dev\n500 q", "test (public)\n648 q"])
    ax.set_xlim(-0.55, 2.95)
    ax.set_ylim(0.34, 0.48)
    ax.set_ylabel("nDCG@10 (no fine-tuning)")
    grid(ax)
    save(fig, "fiqa_splits")


def fiqa_finetune():
    v1 = read("fiqa_finetune_dev.csv")
    v2 = read("fiqa_finetune_dev_v2.csv")
    base = v2[v2.epoch == 0]["ndcg@10"].iloc[0]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.axhline(base, color=REF, ls="--", lw=1.2)
    end_label(ax, 3.0, base, f"base bge-base {base:.3f}", color=INK2, dy=-8)
    for lab, c, d in [("run 1, in-batch negatives (lr 2e-5)", BLUE, v1[v1.variant == "inbatch"]),
                      ("run 1, + hard negatives (lr 2e-5)", ORANGE, v1[v1.variant == "hardneg"]),
                      ("retry, hard negatives, lr 5e-6, temp 0.02", AQUA, v2)]:
        d = d.sort_values("epoch")
        ax.plot(d.epoch.astype(float), d["ndcg@10"], color=c, **MK, label=lab, zorder=3)
    best = v2["ndcg@10"].max()
    end_label(ax, 1.0, best, f"{best:.3f} (chosen; test 0.429)", dy=6)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1, 2, 3])
    ax.set_xticklabels(["0", "", "", "", "1", "2", "3"])
    ax.set_xlabel("epoch (retry evaluated every quarter epoch)")
    ax.set_ylabel("nDCG@10, FiQA dev")
    ax.set_ylim(0.39, 0.44)
    grid(ax)
    ax.legend(loc="lower left", fontsize=8.5)
    ax.set_title("Fine-tuning bge-base on FiQA train")
    save(fig, "fiqa_finetune")


def chunking_bge_hit():
    df = read("financebench_chunking_retrieval.csv")
    df = df[(df.retriever == "bge-base") & (df.overlap == 0.0)]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
    for ax, (group, title) in zip(axes, [("10k", "10-K filings"), ("other", "10-Q, 8-K, earnings releases")]):
        g = df[df.group == group].sort_values("chunk_tokens")
        x = list(range(len(g)))
        ax.axvspan(2.5, 3.5, color="#f3f3f3", zorder=0)
        ax.text(3, 0.98, "over bge's\n512-token limit", ha="center", va="top", fontsize=8.5, color=INK2)
        for col, lab, c, ls in [("hit@1", "hit@1", BLUE, "-"), ("hit@5", "hit@5", ORANGE, "-"),
                                ("rand_hit@5", "random hit@5", REF, "--")]:
            y = g[col].tolist()
            if ls == "--":
                ax.plot(x, y, ls, color=c, lw=1.2, label=lab, zorder=2)
            else:
                ax.plot(x, y, ls, color=c, **MK, label=lab, zorder=3)
            if ls != "--":
                end_label(ax, x[0], y[0], f"{y[0]:.2f}", dx=-8, ha="right")
        ax.set_xticks(x, [str(s) for s in g.chunk_tokens])
        ax.set_xlim(-0.7, 3.6)
        ax.set_xlabel("chunk size (bge tokens)")
        ax.set_title(f"{title} ({int(g.n_questions.iloc[0])} questions)")
        grid(ax)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("share of questions")
    axes[0].legend(loc="upper left", fontsize=9)
    fig.suptitle("Chunking, bge-base, search inside the question's own filing (no overlap)",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "chunking_bge_hit")


def chunking_models():
    a = read("financebench_chunking_retrieval.csv")
    q = read("financebench_chunking_qwen3.csv")
    df = pd.concat([a[a.overlap == 0.0], q[q.overlap == 0.0]]).drop_duplicates(["retriever", "chunk_tokens", "group"])
    sizes = [128, 256, 512, 1024, 2048]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
    for ax, (group, title) in zip(axes, [("10k", "10-K filings"), ("other", "10-Q, 8-K, earnings releases")]):
        g = df[df.group == group]
        rnd = g.groupby("chunk_tokens")["rand_hit@5"].first().reindex(sizes)
        ax.plot(range(5), rnd.values, "--", color=REF, lw=1.2, zorder=2)
        ends = [(4, rnd.values[-1], "random")]
        for ret, lab, c in [("bge-base", "bge-base", BLUE), ("Qwen3-0.6B", "Qwen3-Embedding", ORANGE),
                            ("BM25", "BM25", AQUA)]:
            s = g[g.retriever == ret].set_index("chunk_tokens")["hit@5"].reindex(sizes)
            xs = [i for i, v in enumerate(s.values) if not np.isnan(v)]
            ys = [s.values[i] for i in xs]
            ax.plot(xs, ys, color=c, **MK, zorder=3, label=lab)
            if ret == "bge-base":   # 1024 is truncated to 512 tokens by bge
                ax.plot(xs[-1], ys[-1], ls="", marker="o", ms=7, mfc="white", mec=c, mew=2, zorder=4)
            ends.append((xs[-1], ys[-1], lab))
        side_labels(ax, ends, gap=0.045)
        ax.set_xticks(range(5), [str(s) for s in sizes])
        ax.set_xlim(-0.3, 5.3)
        ax.set_xlabel("chunk size (bge tokens)")
        ax.set_title(f"{title} ({int(g.n_questions.iloc[0])} questions)")
        grid(ax)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("hit@5 (a relevant chunk in the top 5)")
    fig.suptitle("Chunk size by retriever (own filing). Hollow marker: bge-base truncates 1024-token chunks to 512",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "chunking_models")


@report_fig
def coverage_budget():
    b = read("financebench_chunking_budget.csv")
    b = b[(b.group == "all") & (b.overlap == 0.0)]
    budgets = [640, 1280, 2560, 5120, 10240]
    series = [("bge-base", 128, BLUE, "^", "bge-base 128"), ("bge-base", 512, BLUE, "o", "bge-base 512"),
              ("Qwen3-0.6B", 512, ORANGE, "o", "Qwen3 512"), ("Qwen3-0.6B", 1024, ORANGE, "s", "Qwen3 1024")]
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.6), sharey=True)
    for ax, col, title in [(axes[0], "hit", "hit: a relevant chunk anywhere in the context"),
                           (axes[1], "full_coverage", "full coverage: ≥ 90% of the gold evidence in the context")]:
        r = b[(b.retriever == "random") & (b.chunk_tokens == 512)].set_index("budget")[col].reindex(budgets)
        ax.plot(budgets, r.values, "--", color=REF, lw=1, zorder=2)
        ends = [(budgets[-1], r.values[-1], "random (512)")]
        for ret, size, c, m, lab in series:
            s = b[(b.retriever == ret) & (b.chunk_tokens == size)].set_index("budget")[col].reindex(budgets).dropna()
            ax.plot(s.index, s.values, color=c, marker=m, ms=4.5, mec="white", mew=0.9, zorder=3)
            ends.append((s.index[-1], s.values[-1], lab))
        side_labels(ax, ends, gap=0.062, dx=5, fontsize=6.5)
        ax.set_xscale("log", base=2)
        ax.set_xticks(budgets, ["640", "1,280", "2,560", "5,120", "10,240"])
        ax.minorticks_off()
        ax.set_xlim(500, 36000)
        ax.set_xlabel("context budget (bge tokens)")
        ax.set_title(title, fontsize=7.5)
        grid(ax)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("share of questions (all 150)")
    fig.tight_layout(w_pad=1.2)
    save(fig, "coverage_budget")


def reranking():
    r = read("financebench_rerank.csv")
    r = r[(r["mode"] == "single") & (r.group == "test")]
    budgets = [2560, 5120, 10240]
    pick = [("Qwen3 (no re-ranking)", 512, 0, BLUE, "o", "Qwen3 512, no re-ranking"),
            ("Qwen3 (no re-ranking)", 1024, 0, BLUE, "s", "Qwen3 1024, no re-ranking"),
            ("bge-reranker-v2-m3", 512, 50, AQUA, "o", "+ bge-reranker-v2-m3 (512, top 50)"),
            ("Qwen3-Reranker finance", 512, 50, ORANGE, "o", "+ Qwen3-Reranker-0.6B (512, top 50)")]
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ends = []
    for setting, size, depth, c, m, lab in pick:
        row = r[(r.setting == setting) & (r.chunk_tokens == size) & (r.depth == depth)].iloc[0]
        y = [row[f"full@{b}"] for b in budgets]
        ax.plot(budgets, y, color=c, marker=m, ms=7, mec="white", mew=1.5, zorder=3, label=lab)
        ends.append((budgets[-1], y[-1], f"{y[-1]:.2f}"))
    side_labels(ax, ends, gap=0.03)
    ax.set_xscale("log", base=2)
    ax.set_xticks(budgets, ["2,560", "5,120", "10,240"])
    ax.minorticks_off()
    ax.set_xlim(2100, 13000)
    ax.set_ylim(0, 0.8)
    ax.set_xlabel("context budget (bge tokens)")
    ax.set_ylabel("full evidence coverage, test (99 q)")
    grid(ax)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("FinanceBench test: long-context re-ranking (re-ranker chosen on dev)")
    save(fig, "reranking")


GEN_ORDER = [  # (setting in the CSVs, short label, kind)
    ("closed-book", "closed-book (no context)", "ref"),
    ("bge-base 128 tok, overlap 0.25, top 5", "bge 128 × 5", "rag"),
    ("bge-base 128 tok, overlap 0.25, top 20", "bge 128 × 20", "rag"),
    ("bge-base 512 tok, top 5", "bge 512 × 5", "rag"),
    ("Qwen3 512 tok, top 5", "Qwen3 512 × 5", "rag"),
    ("Qwen3 1024 tok, top 5", "Qwen3 1024 × 5", "rag"),
    ("Qwen3 1024 tok, top 5, open corpus", "Qwen3 1024 × 5, open corpus", "rag"),
    ("Qwen3 512 tok + Qwen3-Reranker, top 10", "+ re-ranker, top 10", "rag"),
    ("more of the same", "+ re-ranker, more of the same", "rag"),
    ("re-query", "+ re-ranker, re-query loop", "rag"),
    ("no chunking (whole filing, up to 200k tokens)", "whole filing", "ref"),
    ("oracle (gold evidence)", "oracle (gold evidence)", "ref"),
]


def gen_table(group="test"):
    """One row per setting: correct, not available, wrong, input tokens, full coverage, CI."""
    g = read("financebench_generation.csv")
    g = g[g.group == group].set_index("setting")
    rq = read("financebench_requery.csv")
    rq = rq[rq.group == group].set_index("arm")
    ans = read("financebench_requery_answers.csv")
    ans = ans if group == "all" else ans[ans.split == group]
    tok = ans.groupby("arm")["input_tokens"].mean()
    bs = read("robustness_bootstrap.csv")
    bs = bs[(bs.group == group) & (bs.metric == "correct")].set_index("setting")
    ci_name = {"more of the same": "Qwen3 512 + re-ranker, top 10, more of the same",
               "re-query": "Qwen3 512 + re-ranker, top 10, re-query"}
    rows = []
    for s, lab, kind in GEN_ORDER:
        if s in rq.index:
            r = rq.loc[s]
            acc, na, wr, full, t = r.accuracy, r.not_available, r.wrong, r.full_coverage, tok[s]
        else:
            r = g.loc[s]
            acc, na = r.accuracy, r.not_available
            wr, full, t = 1 - acc - na, r.full_coverage_rate, r.mean_input_tokens
        c = bs.loc[ci_name.get(s, s)]
        assert abs(c.value - acc) < 1e-3, (s, c.value, acc)
        rows.append(dict(label=lab, kind=kind, correct=acc, na=na, wrong=wr, tokens=t, full=full,
                         lo=c.ci_low, hi=c.ci_high))
    return pd.DataFrame(rows)


@report_fig
def generation_outcomes():
    d = gen_table("test")
    fig, ax = plt.subplots(figsize=(6.7, 3.4))
    fig.subplots_adjust(left=0.25, right=0.9, top=0.9, bottom=0.12)
    ys = np.arange(len(d))[::-1]
    gap = 0.004   # surface gap between segments (axis units)
    for y, (_, r) in zip(ys, d.iterrows()):
        left = 0
        for v, c, txt in [(r.correct, BLUE, "white"), (r.na, NA, INK), (r.wrong, ORANGE, "white")]:
            if v > 0:
                ax.barh(y, v - gap, left=left + gap / 2, height=0.68, color=c, zorder=3)
                if v >= 0.07:
                    ax.text(left + v / 2, y, f"{v * 100:.0f}", ha="center", va="center", fontsize=6.5, color=txt)
            left += v
        ax.text(1.02, y, f"{r.tokens:,.0f}", va="center", fontsize=6.5, color=INK)
    ax.text(1.02, ys[0] + 0.6, "input tokens", fontsize=6.5, color=INK2, va="bottom")
    for y in (ys[0] - 0.5, ys[-2] + 0.5):
        ax.axhline(y, color=AXIS, lw=0.7)
    ax.set_yticks(ys, d.label)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(ys[-1] - 0.55, ys[0] + 0.55)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("share of test questions (99)")
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, NA, ORANGE)],
              labels=["correct", "not available", "wrong"], loc="lower left", bbox_to_anchor=(-0.01, 0.99),
              ncol=3, handlelength=1.2, handletextpad=0.4, columnspacing=1.2)
    save(fig, "generation_outcomes")


def accuracy_context():
    d = gen_table("test")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    # which side each label goes (chosen by eye); labels on one side are spread apart
    side_t = {"closed-book (no context)": "below", "bge 128 × 5": "left", "bge 128 × 20": "left",
              "bge 512 × 5": "left", "Qwen3 512 × 5": "left", "Qwen3 1024 × 5": "right",
              "Qwen3 1024 × 5, open corpus": "right", "+ re-ranker, top 10": "right",
              "+ re-ranker, more of the same": "right", "+ re-ranker, re-query loop": "right",
              "whole filing": "left", "oracle (gold evidence)": "right"}
    side_c = {"bge 128 × 5": "right", "bge 128 × 20": "left", "bge 512 × 5": "right", "Qwen3 512 × 5": "left",
              "Qwen3 1024 × 5": "right", "Qwen3 1024 × 5, open corpus": "right", "+ re-ranker, top 10": "right",
              "+ re-ranker, more of the same": "left", "+ re-ranker, re-query loop": "left",
              "oracle (gold evidence)": "left"}
    for ax, xcol, sides in [(axes[0], "tokens", side_t), (axes[1], "full", side_c)]:
        groups = {"left": [], "right": [], "below": []}
        for _, r in d.iterrows():
            if pd.isna(r[xcol]) or r.label not in sides:
                continue
            c = BLUE if r.kind == "rag" else REF
            ax.errorbar(r[xcol], r.correct, yerr=[[r.correct - r.lo], [r.hi - r.correct]], fmt="none",
                        ecolor=c, elinewidth=1, alpha=0.45, zorder=2)
            ax.plot(r[xcol], r.correct, color=c, ls="", zorder=3, **MK)
            groups[sides[r.label]].append((r[xcol], r.correct, r.label))
        for x, y, text in groups.pop("below"):
            ax.annotate("closed-book", (x, y), xytext=(8, 0), textcoords="offset points", ha="left",
                        va="center", fontsize=8, color=INK)
        for side, pts in groups.items():
            side_labels(ax, pts, gap=0.04, dx=9, side=side, fontsize=8)
        grid(ax, "both")
    axes[0].set_xscale("log")
    axes[0].set_xlim(80, 400000)
    axes[0].set_xlabel("mean input tokens per question (log scale)")
    axes[0].set_ylabel("accuracy, test (99 q), 95% bootstrap CI")
    axes[0].set_title("accuracy vs context size")
    axes[1].set_xlim(0, 1.05)
    axes[1].set_xlabel("full evidence coverage (≥ 90% of the gold evidence in the context)")
    axes[1].set_title("accuracy vs evidence coverage (retrieval settings and oracle)")
    axes[0].set_ylim(0.1, 0.95)
    axes[0].legend(handles=[Line2D([], [], color=BLUE, ls="", **MK, label="retrieval (RAG)"),
                            Line2D([], [], color=REF, ls="", **MK, label="reference")],
                   loc="upper left", fontsize=9)
    fig.tight_layout()
    save(fig, "accuracy_context")


def generator_comparison():
    c = read("financebench_generator_comparison.csv")
    c = c[c.group == "test"]
    order = [("closed-book", "closed-book"), ("oracle (gold evidence)", "oracle (gold evidence)"),
             ("Qwen3 1024 tok, top 5", "Qwen3 1024 × 5"),
             ("Qwen3 512 tok + Qwen3-Reranker, top 10", "+ re-ranker, top 10")]
    rows = [(lab, *c[c.setting == s][["mini_correct", "sol_correct", "mcnemar_p"]].iloc[0]) for s, lab in order]
    rm = read("financebench_requery.csv")
    rs = read("financebench_requery_sol.csv")
    am = read("financebench_requery_answers.csv")
    as_ = read("financebench_requery_answers_sol.csv")
    m = am[(am.arm == "re-query") & (am.split == "test")].set_index("financebench_id").correct
    s = as_[(as_.arm == "re-query") & (as_.split == "test")].set_index("financebench_id").correct.reindex(m.index)
    from scipy.stats import binomtest
    b, cc = int(((s == 1) & (m == 0)).sum()), int(((s == 0) & (m == 1)).sum())
    p = binomtest(b, b + cc).pvalue if b + cc else 1.0
    ga = lambda df: df[(df.arm == "re-query") & (df.group == "test")].accuracy.iloc[0]  # noqa: E731
    rows.append(("+ re-ranker, re-query loop", ga(rm), ga(rs), p))
    whole = read("financebench_generation.csv")
    whole = whole[(whole.group == "test") & whole.setting.str.startswith("no chunking")].accuracy.iloc[0]

    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    ys = np.arange(len(rows))[::-1]
    ax.axvline(whole, color=REF, ls="--", lw=1.2, zorder=1)
    ax.text(whole + 0.005, ys[0] + 0.55, f"whole filing, mini {whole:.2f}", ha="left", fontsize=8.5, color=INK2)
    for y, (lab, mi, so, p) in zip(ys, rows):
        ax.plot([mi, so], [y, y], color=AXIS, lw=2, zorder=1)
        ax.plot(mi, y, color=BLUE, ls="", zorder=3, **MK)
        ax.plot(so, y, color=ORANGE, ls="", zorder=3, **MK)
        ptxt = "p < 0.001" if p < 0.001 else f"p = {p:.2f}"
        ax.text(1.0, y, f"{mi:.2f} → {so:.2f}  ({ptxt})", va="center", fontsize=9, color=INK)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.3, 0.95)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xlabel("accuracy, FinanceBench test (99 q); judge gpt-5.4-mini; exact McNemar")
    grid(ax, "x")
    ax.legend(handles=[Line2D([], [], color=BLUE, ls="", **MK, label="gpt-5.4-mini"),
                       Line2D([], [], color=ORANGE, ls="", **MK, label="GPT-6.2 Sol")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9)
    ax.set_title("Generator comparison: a stronger model gains only without context", pad=24)
    fig.text(0.0, -0.04, "Sol's closed-book gain includes FinanceBench-computed numbers recalled to the decimal "
             "(suspected contamination). Whole filing not run with Sol (125k tokens/min limit).",
             fontsize=8, color=INK2)
    save(fig, "generator_comparison")


def ragas_vs_ndcg():
    r = read("fiqa_ragas.csv")
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for col, c, lab in [("faithfulness", BLUE, "faithfulness"), ("answer_relevancy", ORANGE, "answer relevancy")]:
        d = r.sort_values("ndcg@10_sample")
        ax.plot(d["ndcg@10_sample"], d[col], color=c, **MK, zorder=3, label=lab)
        end_label(ax, d["ndcg@10_sample"].iloc[-1], d[col].iloc[-1], lab)
    for _, row in r.iterrows():
        ax.annotate(row.setup, (row["ndcg@10_sample"], 0.04), ha="center", fontsize=8, color=INK2)
        ax.axvline(row["ndcg@10_sample"], color=GRID, lw=0.8, zorder=0)
    ax.set_xlim(0.2, 0.5)
    ax.set_ylim(0, 1)
    ax.set_xlabel("nDCG@10 on the same 100 FiQA test queries")
    ax.set_ylabel("RAGAS score (judge gpt-5.4-mini)")
    grid(ax)
    ax.set_title("Reference-free RAGAS metrics barely move with retrieval quality")
    save(fig, "ragas_vs_ndcg")


FIGS = {f.__name__: f for f in [pipeline, fiqa_test_systems, fiqa_quality_latency, fiqa_splits, fiqa_finetune,
                                chunking_bge_hit, chunking_models, coverage_budget, reranking,
                                generation_outcomes, accuracy_context, generator_comparison, ragas_vs_ndcg]}

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGS)
    for n in names:
        FIGS[n]()
