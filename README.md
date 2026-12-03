# Benchmarking Domain-Specific RAG on Financial Text

Web & Data Science (Politecnico di Milano), individual project #22.

How well does general-purpose retrieval work on financial text, and which choices help? This repository compares lexical (BM25), dense and hybrid (RRF) retrieval, several embedding models and cross-encoder re-ranking on **FiQA-2018**, studies chunk size on the long filings behind **FinanceBench**, and measures whether retrieval quality carries over to LLM answers. The full plan is in [docs/PLAN.md](docs/PLAN.md).

## Results so far

**FiQA test split** (648 queries, each configuration run once; nDCG@10):

| System | nDCG@10 | + re-ranking (ms-marco-MiniLM-L12) |
|---|---|---|
| BM25 | 0.238 | 0.330 |
| MiniLM (all-MiniLM-L6-v2) | 0.368 | 0.394 |
| bge-base-en-v1.5 | **0.406** | 0.390 |
| Hybrid RRF, MiniLM (tuned on dev) | 0.388 | 0.387 |
| Hybrid RRF, bge-base (tuned on dev) | **0.407** | 0.386 |

- BM25, MiniLM and bge-base reproduce published values (0.236, 0.369, 0.407).
- bge-base is significantly better than MiniLM and BM25 (paired t-test, Bonferroni-corrected).
- Tuned hybrid helps MiniLM (+0.020) but not bge-base. Untuned RRF (k = 60, equal weights) is significantly worse.
- Re-ranking helps only BM25 and adds about 600 ms per query.
- Qwen3-Embedding-0.6B ties bge-base on dev (0.425 vs 0.421).

Files: `results/fiqa_test_final.csv`, `results/fiqa_test_significance.csv`.

**Chunking on FinanceBench** (search inside each question's own filing, bge-base):

![chunking](results/figures/chunking_bge_hit.png)

- **10-Ks:** small chunks rank the evidence first far more often. hit@1 is 0.24 at 128 tokens and 0.06 at 512; hit@5 stays at about 0.37.
- **1024 tokens:** results drop, because bge-base reads only 512 tokens of each chunk.
- **Short filings:** the gain from bigger chunks matches a random ranking.

Files: `results/financebench_chunking_retrieval.csv`, `results/financebench_chunking_overlap.csv`.

**Generation** (FinanceBench answer correctness, RAGAS on FiQA): in progress.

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
| Figure | `plot_chunking.py` |

**FinanceBench answers** (needs `.env`). Run the pilot with `--limit 5` first:
```
.venv\Scripts\python.exe scripts\run_financebench_generation.py configs\financebench_generation.yaml --limit 5
.venv\Scripts\python.exe scripts\run_financebench_generation.py configs\financebench_generation.yaml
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
scripts/      experiment and check scripts (see above)
results/      result tables (CSV) and figures
docs/         plan
```

## Notes

- **Seeds:** seed 42 everywhere.
- **Test split:** used only for final runs (`results/fiqa_test_log.txt`).
- **Licences:** FinanceBench is CC-BY-NC-4.0 and is used for coursework only.
- **Possible pre-training overlap:** the embedding models may have seen FiQA-like text during pre-training, and recent LLMs may have seen the public filings. The closed-book setting measures the latter.
