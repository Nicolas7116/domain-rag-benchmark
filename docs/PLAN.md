# Benchmarking Domain-Specific RAG on Financial Text

**Course:** Web & Data Science, Politecnico di Milano
**Project:** #22, individual
**Final presentation:** December 17, 2026

## At a glance

- **Question:** How much does domain-specific financial text hurt general-purpose retrieval, and which design choices (lexical vs dense vs hybrid, re-ranking, chunk size, embedding model) reduce that gap?
- **Retrieval benchmark:** FiQA-2018, 57,638 passages. Dev split for tuning, test split for final numbers only.
- **Chunking and answer benchmark:** FinanceBench, 150 questions answered from 84 source filings (mostly 10-Ks, plus some earnings releases and 8-Ks), about 189 MB.
- **Experiments:** 10 retrieval runs on FiQA (BM25, MiniLM, bge, hybrid, with and without re-ranking); a chunk-size comparison on the FinanceBench filings; answer quality scored with an LLM (RAGAS on a subsample, plus correctness against gold answers).
- **Status (19 Nov 2026):** data, splits, and filings are in place and verified. No results yet. The baselines are the next step.
- **Timeline:** baselines this week; full matrix and chunking study next week; generation Dec 2–8; report and slides by Dec 16; presentation Dec 17.
- **Limits:** pretrained models may have seen FiQA-like text, so results are reported with that caveat. The LLM backend depends on whether the course provides credits.

## 1. Motivation

General-purpose embedding models are trained mostly on web text. Financial text (SEC filings, earnings reports, analyst Q&A) uses specialised vocabulary, tickers, and numerical content. This creates a *domain shift*: the retriever may miss relevant passages that a lexical method or a domain-adapted model would find. This project measures how large that effect is and which retrieval design choices mitigate it.

## 2. Research questions

- **RQ1.** How do lexical (BM25), dense, and hybrid (Reciprocal Rank Fusion) retrieval compare on financial QA, and how large is the domain-shift gap for general-purpose embeddings?
- **RQ2.** How much does cross-encoder re-ranking improve each retriever, and at what latency cost?
- **RQ3.** Does chunk granularity matter for long financial documents?
- **RQ4.** Do retrieval gains carry over to answer quality (faithfulness and answer relevance)?

## 3. Data

| Use | Dataset | Size | Relevance labels | Notes |
|---|---|---|---|---|
| Retrieval benchmark (RQ1, RQ2) | **FiQA-2018** (BEIR) | 57,638 passages; 648 test queries | Yes (qrels) | Forum-style financial Q&A. Mean passage 133 words, median 90. Dev split for any tuning. |
| Correctness and chunking (RQ3, RQ4) | **FinanceBench** (PatronusAI) | 150 questions, each with a gold answer and evidence passage | Gold answer + evidence | Questions about 10-K filings. The full filings behind each question are needed for retrieval. Licence CC-BY-NC-4.0 (coursework use). |

**Why FinanceBench for chunking?** FiQA passages average about 130 words, so both 256-token and 1024-token chunks would leave almost every passage as a single chunk. The chunking comparison would then show no difference. FinanceBench questions are answered from full filings, which are long enough for chunk size to matter. The 84 source filings total about 189 MB locally.

**Datasets considered and not used.** FinanceRAG (ICAIF'24 challenge, FinDER / FinQA / TAT-QA subsets) was checked. The copies available provided queries and a pre-chunked corpus (median passage 78 words) but no relevance labels and no answers, so they could not support RQ1–2 or RQ4. They can be reconsidered if labels are found.

## 4. Experimental design

### 4.1 Main matrix (FiQA-2018)

| Lever | Options |
|---|---|
| Retrieval | BM25 (k1 = 1.2, b = 0.75) · Dense · Hybrid (RRF, k = 60) |
| Embedding model | `all-MiniLM-L6-v2` (small, general) · `bge-base-en-v1.5` (stronger, general) |
| Re-ranking | None · `ms-marco-MiniLM-L12` (main) · top 50 → top 10. Dev check of three cross-encoders: L12 was best for every first stage, L6 is the cheaper alternative (half the latency), `bge-reranker-base` was the weakest and slowest. |

This gives 12 configurations. BM25 does not use the embedding model, so 10 unique runs are needed.

**Stretch goal:** fine-tune MiniLM on the FiQA training split (about 5.5k queries) and test whether domain adaptation closes part of the gap.

### 4.2 Chunking study (RQ3)

- Corpus: the filings linked from FinanceBench (84 documents: mostly 10-Ks, plus 10-Qs, 8-Ks and earnings releases), split into pages or sections. Whether to include the non-10-K sources is an open choice (see Open points).
- Setting: each question is searched only inside its own source filing (the standard FinanceBench single-document setting). A harder open-corpus variant over all 84 filings is optional.
- Chunk sizes, measured in tokens of the model's tokenizer: 128, 256, 512 and 1024, with no overlap. Overlap (10%, 20%) is tested only at the best size, so size and overlap are not changed together. 1024 exceeds the input limit of both embedding models (MiniLM 256, bge-base 512 tokens) and is included only as a flagged "too large" case; the share of truncated chunks is reported.
- Retriever: bge-base, the best single retriever on FiQA dev (nDCG@10 0.421, against 0.387 for MiniLM), and it reads twice as many tokens. Two cheap retrieval-only checks: BM25 (no token limit) and MiniLM (128 and 256 only), to see whether the size curve is specific to one model.
- Labels: the gold evidence text is located in the filing text as a word range. A chunk is relevant if at least half of the smaller of chunk and evidence overlaps (so a small chunk must be mostly evidence and a large one must hold most of it). This is stricter than a filing-level or page-level hit, which would be easy to get (a 10-K has 300 to 1,100 chunks). All 189 evidence pieces are located (150 of 150 questions kept): 171 by matching word sequences, 6 tables by words and numbers together, 11 tables by matching runs of numbers (their labels are extracted differently), and 1 by hand (a J&J table that is an image in our copy of the filing; documented in the config). When a filing repeats the same passage (10-Ks restate text across sections), every near-identical copy counts as gold (6 pieces, including 3 partial repeats checked by hand). `scripts/check_chunking_data.py` verifies every location against FinanceBench's page number and full page text and confirms that each piece has a relevant chunk at every size; it passes.
- Metrics: hit@1/3/5, MRR@10, and the share of a question's evidence pieces covered by the top 5 chunks (31 questions have two evidence pieces and 4 have three). Results are split into 10-K and other documents.
- Re-ranking is not part of the chunking grid (it did not help bge-base on FiQA); it can be tested once at the best size.
- Answer correctness (needs the LLM) is measured only for the best two or three settings, plus a no-chunking baseline (the first part of the document that fits the LLM's context). Retrieval alone cannot score no-chunking: with one chunk per filing, the right chunk is always found.
- Report the token-length distribution of the filings and the evidence-length distribution (median 190 words, 90th percentile 500) to justify the sizes.
- **Done:** the filings are downloaded, checked against FinanceBench's evidence, and cached as text. Total size is about 189 MB.

### 4.3 Generation (RQ4)

- LLM: Gemini Flash (free tier) by default. Ollama with Qwen2.5-3B is the local fallback. The backend is a config switch, so it can change if credits are provided.
- **Faithfulness and answer relevancy (FiQA):** RAGAS on a fixed subsample of about 100 queries for four key configurations. FiQA has no gold answers, so these two metrics don't measure correctness.
- **Answer correctness (FinanceBench):** the generated answer is compared with the gold answer. Numeric answers are matched within a stated tolerance; text answers are judged by the LLM against the gold answer.
- All LLM calls are cached to disk for reproducibility and to respect rate limits.

### 4.4 Exploratory analysis

- UMAP 2D plots of query and passage embeddings, for MiniLM, bge, and the fine-tuned model if available.
- Quantitative domain-gap measure: distance from each query to its relevant passages versus to random passages.
- Failure analysis: queries where BM25 beats dense retrieval and vice versa, examined for jargon, tickers, and numerical content.

## 5. Metrics

- **Retrieval:** Recall@5, Recall@10, MRR@10, nDCG@10 (computed with `ranx`). Paired significance tests via `ranx.compare`.
- **Latency:** mean and P95 milliseconds per query, reported separately for retrieval and re-ranking.
- **Generation:** RAGAS Faithfulness and Answer Relevancy (FiQA); answer correctness against gold answers (FinanceBench).

**Sanity check:** published BEIR nDCG@10 on FiQA is about 0.24 for BM25 and about 0.40 for bge-base. Our baseline numbers should be close to these before any further experiments.

## 6. Implementation

- **Stack:** Python 3.11, PyTorch, Hugging Face (`sentence-transformers`, `transformers`), `beir`, `ranx`, `ragas`, `bm25s`, `umap-learn`, `matplotlib` / `seaborn`.
- **Retrieval:** exact dense search with torch / numpy (57k × 768 vectors fit in memory). This is deterministic and needs no index tuning. FAISS is optional.
- **Design:** a modular package under `src/ragbench/`, driven by YAML configs, with thin Jupyter notebooks that call the package.
- **Reproducibility:** fixed random seeds; embeddings, runs, and LLM responses are cached and keyed by configuration hash.
- **Hardware:** NVIDIA RTX 3050 Ti (4 GB). Models are chosen to fit this budget.

## 7. Repository structure

```
RAG-W&DS/
├── configs/            # YAML experiment configurations
├── src/ragbench/
│   ├── data.py         # dataset loading
│   ├── chunking.py     # sliding-window chunking, MaxP aggregation
│   ├── retrieval/      # bm25, dense, hybrid (RRF)
│   ├── reranking/      # cross-encoder
│   ├── generation/     # LLM backends, prompts, cache
│   ├── evaluation/     # ranx metrics, RAGAS, latency, significance
│   └── visualization/  # UMAP, tables
├── scripts/run_matrix.py
├── notebooks/          # 01 ingestion · 02 retrieval · 03 re-ranking/hybrid · 04 RAGAS · 05 visualisations
├── results/  figures/
└── docs/               # this plan, AI-use record
```

## 8. Timeline

| Week | Dates | Work |
|---|---|---|
| 1 | Nov 18–24 | Environment and repository setup. FiQA loading. BM25 and both dense models. Baseline metrics checked against BEIR values. Fetch the FinanceBench filings and check their size. |
| 2 | Nov 25 – Dec 1 | RRF hybrid. Cross-encoder re-ranking. Full FiQA matrix with latency and significance tests. Chunking study. |
| 3 | Dec 2–8 | Generation backend and RAGAS subsample. UMAP plots and failure analysis. Fine-tuning if time allows. |
| 4 | Dec 9–16 | Technical report (6–8 pages), AI-use and error-analysis document, README with reproduction steps, slides. |
| — | **Dec 17** | Final presentation. |

## 9. Verification

- Unit tests for chunking (overlap and MaxP), RRF fusion on toy inputs, and metric wrappers on hand-computed examples.
- A smoke-test configuration (50 queries) runs end to end in about one minute before full runs.
- Baseline nDCG@10 values fall within about ±0.02 of published BEIR results.
- A fresh clone can be reproduced by following only the README.

## 10. Open points

- Done: the FinanceBench filings are downloaded (84 documents, about 189 MB) and verified.
- Decide whether the chunking study uses all 84 documents or only the 10-K/10-Q filings. Earnings releases and 8-Ks are shorter and may not show a chunk-size effect.
- Check whether the course provides LLM credits; if so, the generation backend may change.
