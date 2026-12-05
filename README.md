# Benchmarking Domain-Specific RAG on Financial Text

Web & Data Science (Politecnico di Milano), individual project #22.

How well does general-purpose retrieval work on financial text, and which choices help? This repository compares lexical (BM25), dense and hybrid (RRF) retrieval, several embedding models and cross-encoder re-ranking on **FiQA-2018**, studies chunk size on the long filings behind **FinanceBench**, and measures whether retrieval quality carries over to LLM answers. The full plan is in [docs/PLAN.md](docs/PLAN.md).

## Results

**FiQA test split** (648 queries, each configuration run once; nDCG@10):

| System | nDCG@10 | + re-ranking (ms-marco-MiniLM-L12) |
|---|---|---|
| BM25 | 0.238 | 0.330 |
| MiniLM (all-MiniLM-L6-v2) | 0.368 | 0.394 |
| bge-base-en-v1.5 | **0.406** | 0.390 |
| Hybrid RRF, MiniLM (tuned on dev) | 0.388 | 0.387 |
| Hybrid RRF, bge-base (tuned on dev) | **0.407** | 0.386 |

- BM25, MiniLM and bge-base reproduce published values (0.236, 0.369, 0.407).
- The embedding model matters most: bge-base is significantly better than MiniLM and BM25 (paired t-test, Bonferroni-corrected).
- Tuned hybrid helps MiniLM (+0.020) but not bge-base. Untuned RRF (k = 60, equal weights) is significantly worse.
- Re-ranking helps only BM25 and adds about 600 ms per query.
- Qwen3-Embedding-0.6B scores 0.468 on test but does not beat bge-base on dev or train, which points to training-data overlap with the public test set.

Files: `results/fiqa_test_final.csv`, `results/fiqa_test_significance.csv`, `results/fiqa_train_check.csv`.

**Chunking on FinanceBench** (search inside each question's own filing):

![chunking](results/figures/chunking_bge_hit.png)

- The best chunk size depends on the model's input limit: bge-base (512-token limit) gets worse beyond 128 tokens on 10-Ks, while Qwen3-Embedding (32k) keeps improving up to 2048.
- Compared at an equal token budget, small chunks have the highest hit rate but the lowest share of questions whose whole evidence is in the context. Qwen3 at 512–1024 tokens gives the highest full coverage (e.g. 0.473 vs 0.353 for bge-base at 5,120 tokens).
- Hybrid with BM25 adds no significant coverage. Searching all 84 filings instead of the question's own lowers coverage for every retriever; Qwen3 puts the right filing on top for 67% of questions.

Files: `results/financebench_chunking_*.csv`, `results/financebench_retrieval_extra.csv`.

**Answers on FinanceBench** (gpt-5.4-mini, 150 questions per setting):

| Setting | Context tokens | Correct | Not available | Wrong |
|---|---|---|---|---|
| Closed-book | 150 | 0.387 | 0.240 | 0.373 |
| bge-base 512 tokens, top 5 | 2,800 | 0.440 | 0.440 | 0.120 |
| Qwen3 1024 tokens, top 5 | 5,300 | **0.567** | 0.287 | 0.147 |
| Qwen3 1024 tokens, top 5, all 84 filings searched | 5,500 | 0.487 | 0.340 | 0.173 |
| Whole filing | 89,600 | 0.800 | 0.053 | 0.147 |
| Oracle (gold evidence) | 710 | 0.807 | 0.067 | 0.127 |

- Retrieval is the bottleneck: accuracy follows how much of the gold evidence reaches the model.
- Qwen3 1024 × 5 is significantly better than bge-base 512 × 5 (McNemar, Bonferroni-corrected). The whole filing matches the oracle at about 17× the tokens.
- RAG cuts wrong answers from 37% to 9–15% by saying "not available".
- Without the document filter (all 84 filings searched), accuracy drops by 8 points (p 0.012), mostly into "not available" rather than wrong answers.
- The LLM judge agrees with a human on 80% of 30 blind answers (Cohen's κ 0.69) and was never more lenient.

**RAGAS on FiQA** (100 test queries): faithfulness 0.93–0.95 and answer relevancy 0.69–0.75 for retrievers from nDCG@10 0.23 to 0.42, with no significant differences. Reference-free metrics barely respond to retrieval quality.

Files: `results/financebench_generation.csv`, `results/judge_validation.csv`, `results/fiqa_ragas.csv`.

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
- `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY`, for answer generation.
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

Run from the repo root, one GPU job at a time. Every script reads one config from `configs/` and writes to `results/`. Embeddings, runs and LLM replies are cached under `data/cache/`, so re-runs are fast.

**FiQA, dev split (tuning):**

| Step | Command (`.venv\Scripts\python.exe scripts\...`) |
|---|---|
| Baselines (BM25, MiniLM, bge-base) | `run_baselines.py configs\fiqa_dev_baselines.yaml` |
| BM25 stemming check | `bm25_stemmer_check.py` |
| Re-ranker comparison | `run_reranker_check.py configs\fiqa_dev_reranker_latency.yaml` |
| Latency | `run_latency.py configs\fiqa_dev_reranker_latency.yaml` |
| Full matrix with L12 | `run_matrix_dev.py configs\fiqa_dev_matrix_l12.yaml` |
| RRF tuning | `run_rrf_tuning.py configs\fiqa_dev_rrf_tuning.yaml` |
| Qwen3-Embedding | `run_baselines.py configs\fiqa_dev_qwen3.yaml` |

**FiQA, test split (final numbers, run once).** The scripts refuse to run again once their output exists.

| Step | Command |
|---|---|
| 12 final configurations and significance tests | `run_fiqa_test.py configs\fiqa_test_final.yaml` |
| Qwen3-Embedding against the saved runs | `run_fiqa_test_extra.py configs\fiqa_test_qwen3.yaml` |

**FinanceBench chunking:**

| Step | Command |
|---|---|
| Sizes 128–1024, bge-base / MiniLM / BM25 | `run_chunking_retrieval.py configs\financebench_chunking.yaml` |
| Overlap at 128 tokens | `run_chunking_retrieval.py configs\financebench_chunking_overlap.yaml` |
| Qwen3-Embedding, sizes up to 2048 | `run_chunking_retrieval.py configs\financebench_chunking_qwen3.yaml` |
| Equal token budget (evidence coverage) | `run_chunking_budget.py configs\financebench_chunking_budget.yaml` |
| Hybrid and open-corpus checks | `run_financebench_retrieval_extra.py configs\financebench_retrieval_extra.yaml` |
| Figure | `plot_chunking.py` |

**FinanceBench answers** (needs `.env`). Run the pilot with `--limit 5` first:
```
.venv\Scripts\python.exe scripts\run_financebench_generation.py configs\financebench_generation.yaml --limit 5
.venv\Scripts\python.exe scripts\run_financebench_generation.py configs\financebench_generation.yaml
```

**Judge validation** (hand-grade a blind sample, then score agreement):
```
.venv\Scripts\python.exe scripts\make_judge_sample.py
.venv\Scripts\python.exe scripts\score_judge_validation.py
```

**RAGAS on FiQA** (needs `.env` and the saved test runs; pilot with `--limit 5`):
```
.venv\Scripts\python.exe scripts\run_fiqa_ragas.py configs\fiqa_ragas.yaml
```

## Repository layout

```
configs/      one YAML per experiment
src/ragbench/
  data.py        FiQA and FinanceBench loaders (test labels need allow_test=True)
  filings.py     filing text extraction (PDF and HTML) with a text cache
  retrieval.py   BM25 (bm25s) and exact dense search, embedding cache
  fusion.py      reciprocal rank fusion (weighted)
  reranking.py   cross-encoder re-ranking
  evaluation.py  ranx metrics
  chunking.py    token-based chunking and gold-evidence location
  llm.py         LLM client (Azure / Gemini / Ollama) with a disk cache
  answers.py     answer prompts, numeric scoring, LLM judge
  ragas_llm.py   RAGAS adapter over the cached LLM client
scripts/      experiment and check scripts (see above)
results/      result tables (CSV) and figures
docs/         plan
```

## Notes

- **Seeds:** seed 42 everywhere.
- **Test split:** used only for final runs (`results/fiqa_test_log.txt`); the train split only for the Qwen3 overlap diagnostic.
- **Licences:** FinanceBench is CC-BY-NC-4.0 and is used for coursework only.
- **Possible pre-training overlap:** the embedding models may have seen FiQA-like text during pre-training, and recent LLMs may have seen the public filings. The closed-book setting measures the latter. FinanceBench has no dev split, so its settings are chosen on the same 150 questions.
