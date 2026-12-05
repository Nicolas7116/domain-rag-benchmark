# Benchmarking Domain-Specific RAG on Financial Text

**Course:** Web & Data Science, Politecnico di Milano
**Project:** #22, individual
**Final presentation:** December 17, 2026

## At a glance

- **Question:** How much does domain-specific financial text hurt general-purpose retrieval, and which design choices (lexical vs dense vs hybrid, embedding model, re-ranking, chunk size) reduce that gap? Do retrieval gains carry over to answers?
- **Retrieval benchmark:** FiQA-2018, 57,638 passages. Dev split (500 queries) for all tuning, test split (648 queries) for final numbers only, one run per configuration.
- **Chunking and answer benchmark:** FinanceBench, 150 questions answered from 84 source filings (64 10-Ks, 8 10-Qs, 6 8-Ks, 6 earnings releases), about 189 MB.
- **Status (3 Dec 2026):** all main experiments are done: FiQA tuning and test runs, chunking study (including equal-context and open-corpus checks), FinanceBench answer generation (8 settings), judge validation, RAGAS. Remaining: figures, failure analysis, report and slides.
- **Limits:** pretrained models may have seen FiQA-like text (and Qwen3 likely the FiQA test set); FinanceBench has no dev/test split, so its settings are chosen on the same 150 questions; recent LLMs may have seen the public filings (measured by a closed-book setting).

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

## 4. Experiments and results

### 4.1 Retrieval on FiQA (RQ1, RQ2)

| Lever | Options |
|---|---|
| Retrieval | BM25 (k1 = 1.2, b = 0.75, no stemming, matching the BEIR setup) · Dense (exact search) · Hybrid RRF |
| Embedding model | `all-MiniLM-L6-v2` · `bge-base-en-v1.5` · `Qwen3-Embedding-0.6B` (newer, 6× larger) |
| Re-ranking | None · `ms-marco-MiniLM-L12` on the top 50 (chosen on dev over L6 and `bge-reranker-base`) |
| Hybrid tuning | RRF k and BM25 weight tuned on dev: k = 10, BM25 weight 0.5 (MiniLM) and 0.2 (bge-base); untuned k = 60, equal weights kept as a reference |

Latency is measured per query (batch size 1, mean and P95). Final test runs: 12 configurations, each run once and logged; paired t-tests on nDCG@10 for 11 planned comparisons, Bonferroni-corrected.

**Results (test, nDCG@10).**
- BM25 0.238, MiniLM 0.368, bge-base 0.406, reproducing the published values (0.236, 0.369, 0.407). bge-base is significantly better than MiniLM and BM25: **the embedding model matters most**.
- Tuned hybrid helps MiniLM (+0.020, significant) but not bge-base (+0.001); untuned hybrid is significantly worse than tuned. BM25 only helps the weaker dense model, and only with tuned weights.
- Re-ranking helps only BM25 (+0.092, significant), never significantly for dense or hybrid, and costs about 600 ms per query (dense retrieval: 8–14 ms).
- **Qwen3-Embedding:** 0.468 on test (+0.062 over bge-base, significant), but on held-out queries it does not beat bge-base (dev 0.425 vs 0.421; train 0.416 vs 0.435). The test gain most likely comes from training-data overlap with the public test set, so it is reported as a contamination finding, not as a better model.

**Dropped:** fine-tuning MiniLM on the FiQA train split; extra embedders (Jina v5, EmbeddingGemma), since Qwen3 already answers the "newer model" question.

### 4.2 Chunking study on FinanceBench (RQ3)

- **Setting:** each question is searched only inside its own filing (single-document setting, as with a company/year metadata filter). An open-corpus variant searches all 84 filings.
- **Chunk sizes** in tokens of the bge tokenizer: 128, 256, 512, 1024, 2048; all models get the same chunks. Overlap 0, 0.1, 0.25 at 128 tokens.
- **Retrievers:** bge-base (512-token input limit), MiniLM (256), BM25, Qwen3-Embedding (32k input, nothing truncated); hybrid RRF of dense and BM25 with two settings fixed in advance (plain, FiQA-tuned).
- **Labels:** gold evidence located in the filing as a word range (all 189 pieces: 171 by word sequences, 6 by words and numbers, 11 by number runs, 1 by hand); repeated copies count as gold. Verified by `scripts/check_chunking_data.py`.
- **Metrics:** hit@k and MRR@10 with a random-ranking baseline; and, at **equal token budgets** (640–10,240 tokens), **full evidence coverage** (share of questions with at least 90% of the gold evidence in the context). Coverage at a budget reproduces the coverage measured in the generation run exactly, and predicts answer accuracy.

**Results.**
- **The best chunk size depends on the model's input limit.** bge-base gets worse beyond 128 tokens on 10-Ks (MRR 0.295 → 0.174 at 512, truncated at 1024); Qwen3 keeps improving up to 2048 (MRR 0.230 → 0.445).
- **Hit@k misleads for small chunks.** At equal budget, small chunks find the right area but split the evidence: bge 128 has the highest hit rate but the lowest full coverage (0.193 at 2,560 tokens vs 0.280 for bge 512, p 0.011).
- **At equal budget Qwen3 is still better** (+0.06 to +0.12 full coverage over bge's best; e.g. Qwen3 1024 0.473 vs bge 512 0.353 at 5,120 tokens, p 0.010). Most of its 2048-token gain in hit@5 was more context: at equal budget, 512–1024 is the sweet spot.
- Overlap does not raise coverage. Hybrid adds no significant coverage to Qwen3 and a non-significant gain to bge (as on FiQA).
- **Open corpus:** full coverage drops for every retriever (Qwen3 1024: 0.473 → 0.347, p < 0.0001). Finding the right filing is the main failure: Qwen3 puts it on top for 67% of questions, bge 48%, BM25 26%. The embedding model matters more here (Qwen3 vs bge 0.347 vs 0.220, p 0.005).

### 4.3 Generation (RQ4, and the LLM part of RQ3)

- **LLM:** Azure `gpt-5.4-mini`, low reasoning effort, every reply cached on disk; same model as judge.
- **Prompt:** answer only from the excerpts; if the period or figure is not there, say it is not available; end with a single "Answer:" line. Fixed in advance, checked on a 5-question pilot.
- **Scoring:** numeric gold answers by numeric match (1% relative tolerance or equal after rounding); other answers by an LLM judge against the gold answer and justification; "not available" counted separately. **Judge validation:** 30 blind hand-graded answers, agreement 0.80, Cohen's κ 0.69 (0.87 on correct vs not); the judge was never more lenient than the human and too strict 3 times, so accuracies are slightly conservative.

**FinanceBench results (150 questions per setting):**

| Setting | Context tokens | Correct | Not available | Wrong |
|---|---|---|---|---|
| Closed-book | 150 | 0.387 | 0.240 | 0.373 |
| bge-base 128 tokens, overlap 0.25, top 5 | 880 | 0.340 | 0.573 | 0.087 |
| bge-base 128 tokens, overlap 0.25, top 20 | 2,900 | 0.467 | 0.433 | 0.100 |
| bge-base 512 tokens, top 5 | 2,800 | 0.440 | 0.440 | 0.120 |
| Qwen3 512 tokens, top 5 | 2,800 | 0.527 | 0.360 | 0.113 |
| Qwen3 1024 tokens, top 5 | 5,300 | 0.567 | 0.287 | 0.147 |
| Whole filing (up to 200k tokens) | 89,600 | 0.800 | 0.053 | 0.147 |
| Oracle (gold evidence) | 710 | 0.807 | 0.067 | 0.127 |

- **Retrieval is the bottleneck:** with at least 90% of the evidence in the context, accuracy approaches the oracle; the order of the settings by full coverage is their order by accuracy.
- Qwen3 1024 × 5 is significantly better than bge 512 × 5 (+0.127, McNemar p 0.005, Bonferroni 0.043) and the only retrieval setting significantly above closed-book.
- The whole filing matches the oracle at about 17× the tokens of Qwen3 1024 × 5 (about $0.07 vs $0.004 per question) and twice the latency.
- RAG lowers wrong answers from 37% (closed-book) to 9–15% by saying "not available"; correct / not available / wrong are reported separately.
- **Open corpus** (Qwen3 1024 × 5 over all 84 filings, excerpts labelled with their source filing): correct 0.487 / not available 0.340 / wrong 0.173, against 0.567 / 0.287 / 0.147 with the document known. Losing the document filter costs 8 points (McNemar p 0.012), mostly turned into "not available"; the wrong-answer rate does not rise significantly (p 0.45).

**FiQA, RAGAS** (100 test queries; BM25, BM25 + L12, MiniLM, bge-base): faithfulness 0.93–0.95 and answer relevancy 0.69–0.75 while nDCG@10 goes from 0.23 to 0.42; no paired difference is significant, and per query nDCG correlates only weakly with faithfulness (Spearman 0.18). **Reference-free metrics barely respond to retrieval quality**: the LLM stays faithful to whatever passages it gets, and FiQA passages are usually on topic even when not labelled relevant. Gold-answer evaluation (FinanceBench) is needed to see the effect of retrieval.

### 4.4 Exploratory analysis (to do)

- Failure analysis: wrong and not-available FinanceBench answers of the best retrieval setting classified as retrieval miss, partial coverage, wrong calculation, wrong period, or judge error.
- UMAP 2D plots of query and passage embeddings (decide later whether they are kept).

## 5. Metrics

- **Retrieval:** nDCG@10, MRR@10, Recall@5/10 (`ranx`); hit@k, MRR@10 and evidence coverage at equal token budget for chunking. Paired t-tests via `ranx.compare` (FiQA), exact McNemar and Wilcoxon (FinanceBench, RAGAS), Bonferroni-corrected.
- **Latency:** mean and P95 ms per query, retrieval and re-ranking separately.
- **Generation:** correct / not available / wrong (FinanceBench); RAGAS faithfulness and answer relevancy, also on answered questions only (FiQA).

## 6. Implementation

- **Stack:** Python 3.11, PyTorch (CUDA), `sentence-transformers`, `transformers`, `bm25s`, `ranx`, `ragas`, `openai`, `matplotlib`.
- **Code:** package `src/ragbench/` driven by YAML configs in `configs/`, one script per experiment in `scripts/`. Notebooks are not used (confirmed with the professor).
- **Reproducibility:** seed 42; embeddings, runs and LLM replies cached on disk; test runs refuse to run twice and are logged in `results/fiqa_test_log.txt`.
- **Hardware:** NVIDIA RTX 3050 Ti (4 GB); embedding models up to 0.6B parameters in fp16/bf16.
- **Cost:** about €12–13 of LLM calls in total (Azure portal, 19.6M tokens; Azure for Students credit).

## 7. Timeline

| Dates | Work |
|---|---|
| Nov 18 – Dec 3 | Done: data, FiQA tuning and test runs, chunking study, equal-context and open-corpus checks, generation (8 settings), judge validation, RAGAS. |
| Dec 4–6 | Open-corpus generation run (done); figures; failure analysis. |
| Dec 7–13 | Technical report, slides, README. |
| Dec 14–16 | Buffer and rehearsal. |
| **Dec 17** | Final presentation. |

## 8. Open points

- Keep or drop the UMAP plots.
- Optional robustness checks: tighter numeric tolerance (free); re-judging with a stronger model (about $2–3).
