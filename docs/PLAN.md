# Benchmarking Domain-Specific RAG on Financial Text

**Course:** Web & Data Science, Politecnico di Milano
**Project:** #22, individual
**Final presentation:** December 17, 2026

## At a glance

- **Question:** How much does domain-specific financial text hurt general-purpose retrieval, and which design choices (lexical vs dense vs hybrid, embedding model, re-ranking, chunk size) reduce that gap? Do retrieval gains carry over to answers?
- **Retrieval benchmark:** FiQA-2018, 57,638 passages. Dev split (500 queries) for all tuning, test split (648 queries) for final numbers only, one run per configuration.
- **Chunking and answer benchmark:** FinanceBench, 150 questions answered from 84 source filings (64 10-Ks, 8 10-Qs, 6 8-Ks, 6 earnings releases), about 189 MB.
- **Status (3 Dec 2026):** FiQA dev tuning and final test runs are done; the chunking study (retrieval part) is done; the generation pipeline is written and the LLM (Azure `gpt-5.4-mini`) is confirmed. Next: answer generation and RAGAS, extra embedding models, failure analysis, report.
- **Limits:** pretrained models may have seen FiQA-like text; FinanceBench has no dev/test split, so its settings are chosen on the same 150 questions; recent LLMs may have seen the public filings (measured by a closed-book setting).

## 1. Motivation

General-purpose embedding models are trained mostly on web text. Financial text (SEC filings, earnings reports, analyst Q&A) uses specialised vocabulary, tickers, and numerical content. This creates a *domain shift*: the retriever may miss relevant passages that a lexical method or a domain-adapted model would find. This project measures how large that effect is and which retrieval design choices mitigate it.

## 2. Research questions

- **RQ1.** How do lexical (BM25), dense, and hybrid (Reciprocal Rank Fusion) retrieval compare on financial QA, and how much does the embedding model matter?
- **RQ2.** How much does cross-encoder re-ranking improve each retriever, and at what latency cost?
- **RQ3.** Does chunk granularity matter for long financial documents?
- **RQ4.** Do retrieval gains carry over to answer quality (correctness, faithfulness, answer relevance)?

## 3. Data

| Use | Dataset | Size | Labels | Notes |
|---|---|---|---|---|
| Retrieval benchmark (RQ1, RQ2) | **FiQA-2018** (BEIR) | 57,638 passages; dev 500, test 648 queries | qrels | Forum-style financial Q&A. Mean passage 133 words. |
| Chunking and correctness (RQ3, RQ4) | **FinanceBench** (PatronusAI) | 150 questions, 189 evidence pieces, 84 filings | gold answer + evidence | Licence CC-BY-NC-4.0 (coursework use). 52 gold answers are plain numbers, 98 are sentences. |

**Why FinanceBench for chunking?** FiQA passages are short (about 130 words), so chunk size would make no difference. FinanceBench filings are long (median 84k tokens, up to 328k).

**Not used.** FinanceRAG (FinDER / FinQA / TAT-QA): the copies available had no relevance labels and no answers.

## 4. Experimental design

### 4.1 Retrieval on FiQA (RQ1, RQ2) — done

| Lever | Options |
|---|---|
| Retrieval | BM25 (k1 = 1.2, b = 0.75, no stemming, matching the BEIR setup) · Dense (exact search) · Hybrid RRF |
| Embedding model | `all-MiniLM-L6-v2` · `bge-base-en-v1.5` · `Qwen3-Embedding-0.6B` (newer, 6× larger). Planned: `jina-embeddings-v5-text-small`, `EmbeddingGemma-300M` |
| Re-ranking | None · `ms-marco-MiniLM-L12` on the top 50 (chosen on dev over L6 and `bge-reranker-base`) |
| Hybrid tuning | RRF k and BM25 weight tuned on dev: k = 10, BM25 weight 0.5 (MiniLM) and 0.2 (bge-base); untuned k = 60, equal weights kept as a reference |

Latency is measured per query (batch size 1, mean and P95). Final test runs: 12 configurations, each run once and logged; paired t-tests on nDCG@10 for 11 planned comparisons, Bonferroni-corrected.

**Test results (nDCG@10).** BM25 0.238, MiniLM 0.368, bge-base 0.406, which reproduce the published values (0.236, 0.369, 0.407). bge-base is significantly better than MiniLM and BM25. Tuned hybrid helps MiniLM (+0.020, significant) but not bge-base (+0.001); untuned hybrid is significantly worse than tuned. Re-ranking helps only BM25 (+0.092, significant) and costs about 600 ms per query. Qwen3-Embedding ties bge-base on dev (0.425 vs 0.421); its test run is pending.

**Dropped:** fine-tuning MiniLM on the FiQA train split (no time; the results already answer RQ1 and RQ2).

### 4.2 Chunking study on FinanceBench (RQ3) — retrieval part done

- **Setting:** each question is searched only inside its own filing (single-document setting). This separates chunking from picking the right document; it assumes the document is known (as with a company/year metadata filter), so the numbers are an upper bound. Planned: an open-corpus variant over all 84 filings (same embeddings, a hit must come from the right filing).
- **Chunk sizes** in tokens of the bge tokenizer: 128, 256, 512, 1024 (1024 exceeds bge-base's 512-token input limit and is flagged); all models get the same chunks. Overlap 0, 0.1, 0.25 tested at the best size.
- **Retrievers:** bge-base (main), MiniLM (128, 256), BM25 (all sizes); Qwen3-Embedding at 128–2048 (it reads 32k tokens, so 1024 and 2048 are not truncated: tests whether the 1024 drop is truncation or chunk size).
- **Labels:** gold evidence located in the filing as a word range (all 189 pieces: 171 by word sequences, 6 by words and numbers, 11 by number runs, 1 by hand); repeated copies count as gold. A chunk is relevant if at least half of the smaller of chunk and evidence overlaps. Verified by `scripts/check_chunking_data.py`.
- **Metrics:** hit@1/3/5, MRR@10, evidence-piece coverage in the top 5, each with the expected score of a random ranking (bigger chunks leave fewer candidates). Split 10-K vs other; robustness check without the number-matched and hand-set pieces.
- **Results (bge-base, 10-Ks):** hit@1 0.24 at 128 tokens, 0.06 at 512; hit@5 flat at about 0.37 from 128 to 512, 0.29 at 1024 (truncation). On short filings the rise with size matches the random baseline. Overlap 0.25 raises hit@5 from 0.40 to 0.46. BM25 is weak on 10-Ks but better than dense on short filings.

### 4.3 Generation (RQ4, and the LLM part of RQ3)

- **LLM:** Azure `gpt-5.4-mini` (quota 500K tokens/min), low reasoning effort, every reply cached on disk. A stronger model may be used as the judge, and optionally as a second generator on two settings.
- **FinanceBench, 150 questions per setting:**

| Setting | Context | Purpose |
|---|---|---|
| Closed-book | none | lower bound; also measures what the model memorised |
| Oracle | gold evidence | upper bound (perfect retrieval) |
| bge-base 128 tokens, overlap 0.25, top 5 | ~640 tokens | best retrieval setting |
| bge-base 512 tokens, top 5 | ~2,600 tokens | more context per hit |
| No chunking | whole filing, up to 200k tokens | is retrieval needed with a long-context model? |

- **Prompt:** answer only from the excerpts; if the period or figure asked about is not there, say it is not available; end with a single "Answer:" line. Fixed in advance, checked on a 5-question pilot.
- **Scoring:** numeric gold answers by numeric match (1% relative tolerance or equal after rounding; billions/millions and percent/fraction normalised); other answers by an LLM judge against the gold answer and justification; "not available" counted separately. The judge is validated by hand-grading about 30 answers. Accuracy is also split by whether retrieval found the evidence.
- **FiQA, RAGAS:** faithfulness and answer relevancy on 100 test queries for BM25, BM25 + L12, MiniLM and bge-base (spanning retrieval quality). FiQA has no gold answers, so these do not measure correctness.

### 4.4 Exploratory analysis

- Failure analysis: wrong FinanceBench answers classified as retrieval miss, wrong calculation, wrong period, or refusal; FiQA queries where BM25 beats dense and vice versa.
- UMAP 2D plots of query and passage embeddings (to decide later whether they are kept).

## 5. Metrics

- **Retrieval:** nDCG@10, MRR@10, Recall@5/10 (`ranx`); hit@k and MRR@10 for chunking. Paired t-tests via `ranx.compare`, Bonferroni-corrected.
- **Latency:** mean and P95 ms per query, retrieval and re-ranking separately.
- **Generation:** answer accuracy and not-available rate (FinanceBench); RAGAS faithfulness and answer relevancy (FiQA).

## 6. Implementation

- **Stack:** Python 3.11, PyTorch (CUDA), `sentence-transformers`, `transformers`, `bm25s`, `ranx`, `ragas`, `openai`, `matplotlib`.
- **Code:** package `src/ragbench/` driven by YAML configs in `configs/`, one script per experiment in `scripts/`. Notebooks are not used (confirmed with the professor).
- **Reproducibility:** seed 42; embeddings, runs and LLM replies cached on disk; test runs refuse to run twice and are logged in `results/fiqa_test_log.txt`.
- **Hardware:** NVIDIA RTX 3050 Ti (4 GB); embedding models up to 0.7B parameters in fp16/bf16.

## 7. Timeline

| Dates | Work |
|---|---|
| Nov 18 – Dec 3 | Done: data, FiQA baselines, re-ranker choice, latency, RRF tuning, final FiQA test runs, chunking study, generation pipeline. |
| Dec 3–5 | Generation pilot and full FinanceBench run; Qwen3 test and chunking runs; RAGAS script, extra embedders, open-corpus mode. |
| Dec 6–9 | RAGAS run, judge validation, extra embedder runs, figures, failure analysis. |
| Dec 10–14 | Technical report, slides, README. |
| Dec 15–16 | Buffer and rehearsal. |
| **Dec 17** | Final presentation. |

## 8. Open points

- Whether the whole-filing baseline should stay or use a shorter cut (to discuss with the professor).
- Price and input limit of `gpt-5.4-mini` to confirm; flagship quota for the judge.
- Keep or drop the UMAP plots (decide after the generation results).
