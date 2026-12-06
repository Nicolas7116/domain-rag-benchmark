"""Domain adaptation: fine-tune an embedding model (bge-base) on the FiQA TRAIN split (RQ1).

Contrastive training with the multiple-negatives ranking loss: each training pair is
(query, labelled answer passage); every other passage in the batch is a negative ("in-batch
negatives"), optionally plus one mined hard negative per pair. Model selection on the DEV split
(nDCG@10 after every epoch); the test split is not touched here. The chosen checkpoint is then
run once on test with scripts/run_fiqa_test_extra.py.

Data rules (no leakage):
  - training uses only train queries and train qrels;
  - hard negatives are mined with the base model among the top-ranked passages for each train
    query (ranks `hard_negatives.ranks`, skipping the top ranks where unlabelled relevant passages
    are likely in FiQA, whose labels are sparse) and exclude every passage labelled positive for
    any train query (so no negative is another pair's positive in the same batch);
  - dev and test labels are not used to build training data (the full corpus is the search space
    for every split, which is standard).

Memory (4 GB GPU): fp32 weights with fp16 autocast, gradient checkpointing, passages cut at
`max_seq_length_train` tokens for training (evaluation uses the model's normal limit, 512).

Per-variant overrides: lr, epochs, scale, eval_every (evaluate on dev every this share of an
epoch, e.g. 0.25; default 1). With eval_every < 1 a checkpoint is saved only when dev nDCG@10 is
the best so far for that variant.

Outputs
  models/<output_dir>/<variant>/epoch<N>/   checkpoints (gitignored)
  results/fiqa_finetune_dev.csv             dev metrics per variant and epoch (epoch 0 = base model;
                                            fractional epochs with eval_every < 1)

Usage (repo root, GPU free; ~30 min per variant):
  .venv\\Scripts\\python.exe scripts\\finetune_embedder.py configs\\fiqa_finetune_bge.yaml
  add --smoke for a 2-minute check on a few hundred pairs and a small corpus (writes nothing to results/)
"""
import argparse
import csv
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragbench.data import load_fiqa_corpus, load_fiqa_split  # noqa: E402
from ragbench.evaluation import evaluate_run  # noqa: E402
from ragbench.retrieval import dense_run  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config", nargs="?", default=str(ROOT / "configs" / "fiqa_finetune_bge.yaml"))
ap.add_argument("--smoke", action="store_true", help="tiny run to check the pipeline")
ap.add_argument("--variant", default=None, help="train only this variant")
args = ap.parse_args()
cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


seed_all(cfg["seed"])
device = "cuda" if torch.cuda.is_available() else "cpu"
PREFIX = cfg["query_prefix"]

# ---- data ------------------------------------------------------------------------------------
corpus = load_fiqa_corpus()
doc_ids, doc_texts = corpus["_id"].tolist(), corpus["text"].tolist()
text_of = dict(zip(doc_ids, doc_texts))
train_q, train_qrels = load_fiqa_split("train")
dev_q, dev_qrels = load_fiqa_split("dev")
train_queries = dict(zip(train_q["_id"], train_q["text"]))
dev_queries = dict(zip(dev_q["_id"], dev_q["text"]))
pairs = [(q, d) for q, docs in train_qrels.items() for d, s in docs.items() if s > 0 and q in train_queries]
train_pos = {d for _, d in pairs}
print(f"train pairs {len(pairs)} ({len(train_qrels)} queries); dev queries {len(dev_queries)}; corpus {len(doc_ids)}",
      flush=True)

if args.smoke:  # small corpus: dev positives + random passages; few training pairs
    rng = random.Random(0)
    keep = {d for docs in dev_qrels.values() for d in docs} | set(rng.sample(doc_ids, 5000))
    keep |= {d for _, d in pairs[:400]}
    doc_ids = [d for d in doc_ids if d in keep]
    doc_texts = [text_of[d] for d in doc_ids]
    pairs = pairs[:400]
    cfg["epochs"] = 1

# ---- hard negatives (mined once with the base model, train queries only) ---------------------
hard_neg = {}
if any(v.get("hard_negatives") for v in cfg["variants"]):
    hn = cfg["hard_negatives"]
    print(f"mining hard negatives with {cfg['base_model']} (ranks {hn['ranks'][0]}-{hn['ranks'][1]})", flush=True)
    qs = {q: train_queries[q] for q in {q for q, _ in pairs}}
    run = dense_run(cfg["base_model"], doc_ids, doc_texts, qs, query_prefix=PREFIX, k=hn["ranks"][1])
    for q, docs in run.items():
        ranked = [d for d, _ in sorted(docs.items(), key=lambda kv: -kv[1])]
        hard_neg[q] = [d for d in ranked[hn["ranks"][0]:hn["ranks"][1]] if d not in train_pos]
    print(f"  queries with candidates: {sum(bool(v) for v in hard_neg.values())}/{len(hard_neg)}", flush=True)


def make_batches(rng, bs):
    """Shuffle pairs and form batches with no repeated query or positive passage (a repeat would
    turn a true positive into an in-batch negative). Pairs that clash go to the next pass."""
    todo = pairs[:]
    rng.shuffle(todo)
    batches = []
    while todo:
        cur, sq, sd, rest = [], set(), set(), []
        for p in todo:
            if p[0] in sq or p[1] in sd:
                rest.append(p)
                continue
            cur.append(p)
            sq.add(p[0])
            sd.add(p[1])
            if len(cur) == bs:
                batches.append(cur)
                cur, sq, sd = [], set(), set()
        if len(cur) > 1:
            batches.append(cur)
        if len(rest) == len(todo):  # no progress (cannot happen with >= 1 pair per pass, kept as a guard)
            break
        todo = rest
    rng.shuffle(batches)
    return batches


# ---- model and evaluation ----------------------------------------------------------------------
from sentence_transformers import SentenceTransformer  # noqa: E402


def embed(model, texts, max_len):
    """Embeddings with gradients (training forward pass)."""
    model.max_seq_length = max_len
    feats = model.preprocess(texts) if hasattr(model, "preprocess") else model.tokenize(texts)
    feats = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in feats.items()}
    return F.normalize(model(feats)["sentence_embedding"], dim=-1)


@torch.no_grad()
def dev_eval(model):
    model.eval()
    model.max_seq_length = cfg.get("max_seq_length_eval", 512)
    with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
        d = model.encode(doc_texts, batch_size=64, normalize_embeddings=True, convert_to_tensor=True,
                         show_progress_bar=False)
        qids = list(dev_queries)
        qe = model.encode([PREFIX + dev_queries[q] for q in qids], batch_size=64, normalize_embeddings=True,
                          convert_to_tensor=True, show_progress_bar=False)
    run = {}
    for s in range(0, len(qids), 256):
        sc, ix = torch.topk((qe[s:s + 256] @ d.T).float(), 100, dim=1)
        for row, (ss, ii) in enumerate(zip(sc.cpu().numpy(), ix.cpu().numpy())):
            run[qids[s + row]] = {doc_ids[int(j)]: float(v) for j, v in zip(ii, ss)}
    del d, qe
    torch.cuda.empty_cache()
    m = evaluate_run(run, dev_qrels)
    model.train()
    return m


results_path = ROOT / cfg["output"]
rows = []
if results_path.exists() and not args.smoke:
    with results_path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))


def save_rows():
    if args.smoke:
        return
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[-1]))
        w.writeheader()
        w.writerows(rows)


def record(variant, epoch, m, loss, secs):
    rows[:] = [r for r in rows if not (r["variant"] == variant and float(r["epoch"]) == float(epoch))]
    rows.append({"variant": variant, "epoch": epoch, **{k: round(float(v), 4) for k, v in m.items()},
                 "train_loss": "" if loss is None else round(loss, 4), "seconds": round(secs)})
    save_rows()
    print(f"  [{variant}] epoch {epoch}: " + " ".join(f"{k} {float(v):.4f}" for k, v in m.items())
          + ("" if loss is None else f"  loss {loss:.4f}"), flush=True)


out_root = ROOT / ("models/_smoke" if args.smoke else cfg["output_dir"])
for v in cfg["variants"]:
    if args.variant and v["name"] != args.variant:
        continue
    seed_all(cfg["seed"])
    rng = random.Random(cfg["seed"])
    model = SentenceTransformer(cfg["base_model"], device=device)
    model[0].auto_model.gradient_checkpointing_enable()
    model.train()
    print(f"\n== variant {v['name']} (hard negatives: {bool(v.get('hard_negatives'))})", flush=True)
    if not any(r["variant"] == v["name"] and float(r["epoch"]) == 0 for r in rows) or args.smoke:
        t0 = time.time()
        record(v["name"], 0, dev_eval(model), None, time.time() - t0)

    bs = cfg["batch_size"]
    lr, epochs, scale = v.get("lr", cfg["lr"]), v.get("epochs", cfg["epochs"]), v.get("scale", cfg["scale"])
    eval_every = v.get("eval_every", 1.0)
    if args.smoke:
        epochs = 1
    steps_per_epoch = len(make_batches(random.Random(0), bs))
    total = steps_per_epoch * epochs
    warm = int(cfg["warmup"] * total)
    eval_steps = sorted({min(total, round(k * eval_every * steps_per_epoch))
                         for k in range(1, int(round(epochs / eval_every)) + 1)})
    print(f"  lr {lr:g}, epochs {epochs}, scale {scale}, steps {total}, dev checks at {eval_steps}", flush=True)
    best_so_far = float(next((r["ndcg@10"] for r in rows if r["variant"] == v["name"] and float(r["epoch"]) == 0),
                             0.0))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.get("weight_decay", 0.01))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    step, ei = 0, 0

    def checkpoint(i, best):
        label = round((i + 1) * eval_every, 2)
        label = int(label) if label == int(label) else label
        m = dev_eval(model)
        record(v["name"], label, m, float(np.mean(losses)) if losses else None, time.time() - t0)
        if eval_every >= 1 or float(m["ndcg@10"]) > best:
            ck = out_root / v["name"] / f"epoch{label}"
            model.save(str(ck))
            print(f"  saved {ck}", flush=True)
        return max(best, float(m["ndcg@10"]))
    for epoch in range(1, epochs + 1):
        t0, losses = time.time(), []
        for batch in make_batches(rng, bs):
            qs = [PREFIX + train_queries[q] for q, _ in batch]
            ps = [text_of[d] for _, d in batch]
            ns = []
            if v.get("hard_negatives"):
                for q, d in batch:
                    cands = hard_neg.get(q) or []
                    if cands:
                        ns.append(text_of[rng.choice(cands)])
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                qe = embed(model, qs, cfg["max_seq_length_query"])
                ce = embed(model, ps + ns, cfg["max_seq_length_train"])
                logits = (qe @ ce.T).float() * scale
                loss = F.cross_entropy(logits, torch.arange(len(batch), device=device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            losses.append(loss.item())
            if step % 50 == 0:
                print(f"  step {step}/{total} loss {np.mean(losses[-50:]):.4f} lr {sched.get_last_lr()[0]:.2e} "
                      f"[{time.time() - t0:.0f}s]", flush=True)
            if ei < len(eval_steps) and step >= eval_steps[ei]:
                best_so_far = checkpoint(ei, best_so_far)
                ei += 1
                t0, losses = time.time(), []
    if ei < len(eval_steps):  # epochs a few batches shorter than estimated: final check at the end
        checkpoint(len(eval_steps) - 1, best_so_far)
    del model, opt
    torch.cuda.empty_cache()

if not args.smoke:
    best = max(rows, key=lambda r: float(r["ndcg@10"]))
    print(f"\nbest on dev: variant {best['variant']} epoch {best['epoch']} nDCG@10 {best['ndcg@10']}"
          f"  -> {cfg['output_dir']}/{best['variant']}/epoch{best['epoch']} (epoch 0 = base model, no checkpoint)")
    print(f"written: {results_path}")
