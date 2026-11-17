# Benchmarking Domain-Specific RAG on Financial Text

**Course:** Web & Data Science, Politecnico di Milano
**Project:** #22, individual
**Final presentation:** December 17, 2026

## 1. Motivation

General-purpose embedding models are trained mostly on web text. Financial text (SEC filings, earnings reports, analyst Q&A) uses specialised vocabulary, tickers, and numerical content. This creates a *domain shift*: the retriever may miss relevant passages that a lexical method or a domain-adapted model would find. This project measures how large that effect is and which retrieval design choices mitigate it.

## 2. Research questions

- **RQ1.** How do lexical (BM25), dense, and hybrid (Reciprocal Rank Fusion) retrieval compare on financial QA, and how large is the domain-shift gap for general-purpose embeddings?
- **RQ2.** How much does cross-encoder re-ranking improve each retriever, and at what latency cost?
- **RQ3.** Does chunk granularity matter for long financial documents?
- **RQ4.** Do retrieval gains carry over to answer quality (faithfulness and answer relevance)?

## 3. Data

| Use | Dataset | Size | Notes |
|---|---|---|---|
| Main benchmark | **FiQA-2018** (BEIR) | ~57k passages, 648 test queries with relevance labels | Financial Q&A from forums and SEC-related text. Dev split is used for any tuning. |
| Chunking study | **FinanceRAG** subset (FinQA or FinDER), fallback FinanceBench | To be confirmed in Week 1 | Long 10-K and report pages with tables. Chunking has a real effect on these documents. |

**Why a second dataset for chunking?** FiQA passages average about 130 words, so both 256-token and 1024-token chunks would leave almost every passage as a single chunk. The chunking comparison would then show no difference. We therefore study chunking on documents long enough for it to matter.

## 4. Experimental design

### 4.1 Main matrix (FiQA-2018)

| Lever | Options |
|---|---|
| Retrieval | BM25 (k1 = 1.2, b = 0.75) · Dense · Hybrid (RRF, k = 60) |
| Embedding model | `all-MiniLM-L6-v2` (small, general) · `bge-base-en-v1.5` (stronger, general) |
| Re-ranking | None · `bge-reranker-base` (top 50 → top 10) |

This gives 12 configurations. BM25 does not use the embedding model, so 10 unique runs are needed.

**Stretch goal:** fine-tune MiniLM on the FiQA training split (about 5.5k queries) and test whether domain adaptation closes part of the gap.

### 4.2 Chunking study (RQ3)

- Chunk sizes: 256 tokens with 10% overlap versus 1024 tokens with 20% overlap.
- Chunk scores are aggregated to document scores with MaxP, so the original document-level relevance labels still apply.
- Run with the best retriever from RQ1, with and without re-ranking.
- Report the token-length distribution of both corpora to justify the setting.

### 4.3 Generation (RQ4)

- LLM: Gemini Flash (free tier) by default. Ollama with Qwen2.5-3B is the local fallback. The backend is a config switch, so it can change if credits are provided.
- Evaluation: RAGAS Faithfulness and Answer Relevancy on a fixed subsample of about 100 questions for four key configurations. All LLM calls are cached to disk for reproducibility and to respect rate limits.

### 4.4 Exploratory analysis

- UMAP 2D plots of query and passage embeddings, for MiniLM, bge, and the fine-tuned model if available.
- Quantitative domain-gap measure: distance from each query to its relevant passages versus to random passages.
- Failure analysis: queries where BM25 beats dense retrieval and vice versa, examined for jargon, tickers, and numerical content.

## 5. Metrics

- **Retrieval:** Recall@5, Recall@10, MRR@10, nDCG@10 (computed with `ranx`). Paired significance tests via `ranx.compare`.
- **Latency:** mean and P95 milliseconds per query, reported separately for retrieval and re-ranking.
- **Generation:** RAGAS Faithfulness and Answer Relevancy.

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
| 1 | Nov 18–24 | Environment and repository setup. FiQA loading. BM25 and both dense models. Baseline metrics checked against BEIR values. Confirm the chunking dataset. |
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

- Confirm availability and licensing of the FinanceRAG subset.
- Decide whether to add a second long-document corpus if the chunking study shows no effect.
- Check whether the course provides LLM credits; if so, the generation backend may change.
