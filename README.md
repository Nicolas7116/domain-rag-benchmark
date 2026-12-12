# Benchmarking Domain-Specific RAG on Financial Text

Web & Data Science 2026/27 (Politecnico di Milano), project #22, team 26. Author: Nicolas Loaiza Atehortua.

How well does general-purpose retrieval work on financial text, and which choices help? This repository compares lexical (BM25), dense and hybrid (RRF) retrieval, several embedding models, domain fine-tuning and re-ranking on **FiQA-2018**; studies chunk size, long-context re-ranking and an agentic re-query loop on the long filings behind **FinanceBench**; and measures whether retrieval quality carries over to LLM answers, with two generators. The full plan is in [docs/PLAN.md](docs/PLAN.md).

![pipeline](results/figures/pipeline.png)

## Results

### FiQA retrieval (test split, 648 queries, each configuration run once; nDCG@10)

| System | nDCG@10 | + re-ranking (ms-marco-MiniLM-L12) |
|---|---|---|
| BM25 | 0.238 | 0.330 |
| MiniLM (all-MiniLM-L6-v2) | 0.368 | 0.394 |
| bge-base-en-v1.5 | 0.406 | 0.390 |
| Hybrid RRF, MiniLM (tuned on dev) | 0.388 | 0.387 |
| Hybrid RRF, bge-base (tuned on dev) | 0.407 | 0.386 |
| **bge-base fine-tuned on FiQA train** | **0.429** | |

- BM25, MiniLM and bge-base reproduce published values (0.236, 0.369, 0.407).
- The embedding model matters most: bge-base is significantly better than MiniLM and BM25 (paired t-test, Bonferroni-corrected).
- Tuned hybrid helps MiniLM (+0.020) but not bge-base. Untuned RRF (k = 60, equal weights) is significantly worse.
- Re-ranking helps only BM25 and adds about 600 ms per query.
- **Fine-tuning** bge-base on the 5.5k FiQA training queries (contrastive loss, mined hard negatives) gives +0.023 over the base model (p < 0.0001), but only with BGE's own recipe (lr 5e-6, temperature 0.02); standard settings overfitted and gained nothing. The gain does not transfer to FinanceBench filings.
- Qwen3-Embedding-0.6B scores 0.468 on test but does not beat bge-base on dev or train. We suspect training-data overlap with the public test set (benchmark contamination); this cannot be proven because the training data is not public, so we do not claim Qwen3 is better.

Files: `results/fiqa_test_final.csv`, `results/fiqa_test_significance.csv`, `results/fiqa_test_bge_ft.csv`, `results/fiqa_finetune_dev*.csv`, `results/fiqa_train_check.csv`.

### Chunking and retrieval on FinanceBench (search inside each question's own filing)

![equal-budget coverage](results/figures/coverage_budget.png)

- The best chunk size depends on the model's input limit: bge-base (512-token limit) gets worse beyond 128 tokens on 10-Ks, while Qwen3-Embedding (32k) keeps improving up to 2048.
- At an equal token budget, small chunks have the highest hit rate but the lowest share of questions whose whole evidence is in the context ("full coverage"). Qwen3 at 512–1024 tokens is best among first-stage retrievers (0.473 vs 0.353 for bge-base at 5,120 tokens).
- **Long-context re-ranking** (Qwen3-Reranker-0.6B on the top 50 of 512-token chunks, chosen on a dev split by company) raises test full coverage at 5,120 tokens from 0.384 to 0.515 (p 0.007); the gain is on 10-Ks. Unlike on FiQA, re-ranking pays off here.
- Hybrid with BM25 adds no significant coverage. Searching all 84 filings lowers coverage for every retriever; a rule-based filing router fixes company selection but sends short filings (8-Ks, earnings releases) to the 10-K.

Files: `results/financebench_chunking_*.csv`, `results/financebench_rerank*.csv`, `results/financebench_retrieval_extra.csv`, `results/financebench_routing*.csv`.

### Answers on FinanceBench (150 questions; test = 99 questions of 21 held-out companies)

| Setting (generator gpt-5.4-mini) | Context tokens | Correct | Not available | Wrong | Correct (test) |
|---|---|---|---|---|---|
| Closed-book | 150 | 0.400 | 0.240 | 0.360 | 0.384 |
| bge-base 512 tokens, top 5 | 2,800 | 0.447 | 0.440 | 0.113 | 0.364 |
| Qwen3 1024 tokens, top 5 | 5,300 | 0.593 | 0.287 | 0.120 | 0.535 |
| Qwen3 1024 tokens, top 5, all 84 filings | 5,500 | 0.513 | 0.340 | 0.147 | 0.465 |
| Qwen3 512 + re-ranker, top 10 | 5,300 | 0.693 | 0.167 | 0.140 | 0.626 |
| **+ re-query loop** | 5,700 | **0.800** | 0.040 | 0.160 | **0.778** |
| Whole filing | 89,600 | 0.820 | 0.053 | 0.127 | 0.808 |
| Oracle (gold evidence) | 710 | 0.827 | 0.067 | 0.107 | 0.818 |

- **Retrieval is the bottleneck:** accuracy follows how much of the gold evidence reaches the model.
- **Re-query loop:** when the model says "not available", it writes up to 3 queries in the filing's wording, the new chunks are retrieved and re-ranked, and it answers again. +15 / −0 questions on test (p < 0.0001), +7 / −0 over a control that adds the same amount of text from the original ranking (p 0.016). The result is **not significantly below the whole filing (0.778 vs 0.808 on test, p 0.55) at about 1/15 of the input tokens.**
- RAG cuts wrong answers from 36% (closed-book) to 7–16% by saying "not available"; correct / not available / wrong are reported separately.
- Without the document filter (all 84 filings searched), accuracy drops by 8 points (p 0.012), mostly into "not available".

**Generator comparison** (GPT-6.2 Sol instead of gpt-5.4-mini, same contexts and judge): with context the two are statistically the same (oracle 0.820 vs 0.827; re-ranked 0.727 vs 0.693, p 0.38; re-query 0.807 vs 0.800, p 1.0). Sol's only large gain is closed-book (0.587 vs 0.400), where it recalls FinanceBench-computed figures to the decimal without any document. We suspect it has seen the public benchmark (contamination), but cannot prove it. The re-query loop's gain replicates with Sol (+12 / −0, p 0.0005). Whole filing was not run with Sol (deployment rate limit below the largest prompts).

**Robustness:**
- The LLM judge agrees with a human on 80% of 30 blind answers (Cohen's κ 0.69) and was never more lenient.
- A stronger, independent judge (GPT-6.2 Sol) agrees with the main judge on 95% of 884 judged answers (κ 0.86), changes accuracies by at most 3.3 points and leaves every comparison unchanged.
- A unit-conversion bug in the numeric scorer (fraction gold vs percentage answer) was found during the failure analysis and fixed on 10 Dec 2026; every answer was re-scored from cache (60 verdicts changed, all to correct; 4 test questions per setting at most). All numbers here are after the fix.
- Bootstrap 95% intervals agree with the McNemar tests (test intervals are about ±0.08 wide).
- The ranking of settings is the same at every numeric tolerance from 0 to 5%.

**Failure analysis** (best system, test): 22 failures read by hand. Retrieval 7 (evidence missing 4, partial 3), generator reasoning 3, question or gold answer 9 (metric definitions, questionable golds, fiscal-year naming, a subjective question), scoring 3. 15 of the 22 also fail with the whole filing. File: `results/failure_analysis*.csv`.

**RAGAS on FiQA** (100 test queries): faithfulness 0.93–0.95 and answer relevancy 0.69–0.75 for retrievers from nDCG@10 0.23 to 0.42, with no significant differences. Reference-free metrics barely respond to retrieval quality.

Files: `results/financebench_generation*.csv`, `results/financebench_requery*.csv`, `results/financebench_generator_comparison.csv`, `results/judge_validation.csv`, `results/rejudge_summary.csv`, `results/robustness_*.csv`, `results/fiqa_ragas.csv`.

## Setup

Requirements: Windows or Linux, Python 3.11, an NVIDIA GPU (developed on a 4 GB RTX 3050 Ti).

```
python -m venv .venv
.venv\Scripts\activate                     # Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Do not upgrade langchain beyond 0.3: `ragas` 0.2 breaks with newer versions (pins are in `requirements.txt`).

**Keys.** Copy `.env.example` to `.env` (gitignored) and fill in:
- `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY`, for answer generation and judging (deployments `gpt-5.4-mini` and, for the generator comparison and re-judge, `gpt-6.2-sol`).
- `HF_TOKEN`, only for gated models.

Never commit `.env`.

## Data

Everything goes in `data/` (gitignored):

| Path | Source |
|---|---|
| `data/FiQA/corpus-00000-of-00001.parquet` | Hugging Face `BeIR/fiqa` (corpus) |
| `data/FiQA/queries-00000-of-00001.parquet` | Hugging Face `BeIR/fiqa` (queries) |
| `data/FiQA/qrels/{train,dev,test}.tsv` | Hugging Face `mteb/fiqa` (columns `query-id`, `corpus-id`, `score`) |
| `data/FinanceBench/financebench_merged.jsonl` | Hugging Face `PatronusAI/financebench` (150 rows) |
| `data/FinanceBench/filings/` | the 84 filings linked by `doc_link` in FinanceBench |

**Filings caveat.** Most filings download directly from their `doc_link`. A few had to be saved by hand: Kraft Heinz 2019, PepsiCo Q1 2023, AMD 2015, and the J&J press releases together with their EX-99.2 statement exhibits.

**Checks after placing the data:**
```
.venv\Scripts\python.exe scripts\check_splits.py
.venv\Scripts\python.exe scripts\check_filings.py
.venv\Scripts\python.exe scripts\check_chunking_data.py configs\financebench_chunking.yaml
```
- `check_splits.py`: FiQA splits are disjoint and every label is in the corpus.
- `check_filings.py`: every filing contains its evidence.
- `check_chunking_data.py`: the evidence is located for all 150 questions. The first run takes about an hour.

## Reproducing the results

Run from the repo root, one GPU job at a time. Every script reads one config from `configs/` and writes to `results/`. Embeddings, runs, re-ranker scores and LLM replies are cached under `data/cache/`, so re-runs are fast and cost nothing for calls already made. Commands below are `.venv\Scripts\python.exe scripts\<command>`.

**FiQA, dev split (tuning):**

| Step | Command |
|---|---|
| Baselines (BM25, MiniLM, bge-base) | `run_baselines.py configs\fiqa_dev_baselines.yaml` |
| BM25 stemming check | `bm25_stemmer_check.py` |
| Re-ranker comparison | `run_reranker_check.py configs\fiqa_dev_reranker_latency.yaml` |
| Latency | `run_latency.py configs\fiqa_dev_reranker_latency.yaml` |
| Full matrix with L12 | `run_matrix_dev.py configs\fiqa_dev_matrix_l12.yaml` |
| RRF tuning | `run_rrf_tuning.py configs\fiqa_dev_rrf_tuning.yaml` |
| Qwen3-Embedding | `run_baselines.py configs\fiqa_dev_qwen3.yaml` |
| Fine-tuning bge-base (first run; retry with BGE's recipe) | `finetune_embedder.py configs\fiqa_finetune_bge.yaml`; `finetune_embedder.py configs\fiqa_finetune_bge_v2.yaml --variant hn_lr5e-6` |

**FiQA, test split (final numbers, run once).** The scripts refuse to run again once their output exists.

| Step | Command |
|---|---|
| 12 final configurations and significance tests | `run_fiqa_test.py configs\fiqa_test_final.yaml` |
| Qwen3-Embedding against the saved runs | `run_fiqa_test_extra.py configs\fiqa_test_qwen3.yaml` |
| Fine-tuned bge-base against the saved runs | `run_fiqa_test_extra.py configs\fiqa_test_bge_ft.yaml` |

**FinanceBench retrieval:**

| Step | Command |
|---|---|
| Sizes 128–1024, bge-base / MiniLM / BM25 | `run_chunking_retrieval.py configs\financebench_chunking.yaml` |
| Overlap at 128 tokens | `run_chunking_retrieval.py configs\financebench_chunking_overlap.yaml` |
| Qwen3-Embedding, sizes up to 2048 | `run_chunking_retrieval.py configs\financebench_chunking_qwen3.yaml` |
| Equal token budget (evidence coverage) | `run_chunking_budget.py configs\financebench_chunking_budget.yaml` |
| Transfer check of the FiQA-fine-tuned model | `run_chunking_budget.py configs\financebench_chunking_budget_bgeft.yaml` |
| Hybrid and open-corpus checks | `run_financebench_retrieval_extra.py configs\financebench_retrieval_extra.yaml` |
| Dev/test split by company (fixed) | `make_financebench_split.py` |
| Filing router (rule; LLM router optional, `--no-llm` to skip it) | `run_financebench_routing.py configs\financebench_routing.yaml` |
| Long-context re-ranking | `run_financebench_rerank.py configs\financebench_rerank.yaml` |

**FinanceBench answers** (needs `.env`; pilot with `--limit 5`, free coverage check with `--contexts-only`):

| Step | Command |
|---|---|
| All settings, gpt-5.4-mini | `run_financebench_generation.py configs\financebench_generation.yaml` |
| Re-query loop (free check with `--plan-only`) | `run_financebench_requery.py configs\financebench_requery.yaml` |
| GPT-6.2 Sol as generator | `run_financebench_generation.py configs\financebench_generation_sol.yaml`; `run_financebench_requery.py configs\financebench_requery_sol.yaml` |
| Generator comparison table (free) | `compare_generators.py` |

**Figures** (free, CPU, a few seconds; reads only `results/*.csv`): `make_figures.py` writes all 13 figures to `results/figures/` as PNG and PDF (`make_figures.py <name>` for one).

**Evaluation checks:**

| Step | Command |
|---|---|
| Judge validation: blind sample, then agreement | `make_judge_sample.py`; `score_judge_validation.py` |
| Re-judge with a stronger model (dry run with `--dry-run`) | `run_rejudge.py configs\rejudge.yaml` |
| Bootstrap intervals and numeric-tolerance sensitivity (free) | `robustness_stats.py` |
| RAGAS on FiQA (needs the saved test runs) | `run_fiqa_ragas.py configs\fiqa_ragas.yaml` |

## Repository layout

```
configs/      one YAML per experiment
src/ragbench/
  data.py        FiQA and FinanceBench loaders (test labels need allow_test=True)
  filings.py     filing text extraction (PDF and HTML) with a text cache
  retrieval.py   BM25 (bm25s) and exact dense search, embedding cache
  fusion.py      reciprocal rank fusion (weighted)
  reranking.py   cross-encoder re-ranking; Qwen3-Reranker (long inputs)
  evaluation.py  ranx metrics
  chunking.py    token-based chunking, gold-evidence location, evidence coverage
  routing.py     filing catalog and filing routers (rule, LLM)
  llm.py         LLM client (Azure / Gemini / Ollama) with a disk cache
  answers.py     answer, re-query and judge prompts; numeric scoring
  ragas_llm.py   RAGAS adapter over the cached LLM client
scripts/      experiment and check scripts (see above)
results/      result tables (CSV) and figures
docs/         plan
```

## Notes

- **Seeds:** seed 42 everywhere.
- **FiQA splits:** test only for final runs (`results/fiqa_test_log.txt`); train for fine-tuning and the Qwen3 overlap diagnostic; dev for every choice.
- **FinanceBench split:** 51 dev questions (11 companies) for new pipeline choices, 99 test questions (21 companies) for clean numbers. Choices made before the split (chunk sizes, the first generation settings) used all 150 questions; the re-query loop has no tuned parameters.
- **Licences:** FinanceBench is CC-BY-NC-4.0 and is used for coursework only.
- **Possible pre-training overlap:** the embedding models may have seen FiQA-like text. For two models we suspect overlap with the benchmark itself, but cannot prove it (their training data is not public): Qwen3-Embedding with the FiQA test set (it gains only on test) and GPT-6.2 Sol with FinanceBench (closed-book recall of benchmark-computed figures). Held-out splits and closed-book settings are what reveal the pattern.
- **Cost:** €20.13 of Azure calls in total (from the Azure portal: gpt-5.4-mini €13.52, GPT-6.2 Sol €6.61), paid from an Azure for Students credit.
