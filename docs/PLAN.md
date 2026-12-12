# Benchmarking Domain-Specific RAG on Financial Text

**Course:** Web & Data Science, Politecnico di Milano
**Project:** #22, individual
**Deadline:** December 17, 2026 (technical report)

## At a glance

- **Question:** How much does domain-specific financial text hurt general-purpose retrieval, and which design choices (lexical vs dense vs hybrid, embedding model, domain fine-tuning, re-ranking, chunk size, agentic re-querying) reduce that gap? Do retrieval gains carry over to answers, and does a stronger generator change that?
- **Retrieval benchmark:** FiQA-2018, 57,638 passages. Train split (5,500 queries) for fine-tuning, dev (500) for all tuning, test (648) for final numbers only, one run per configuration.
- **Long-document and answer benchmark:** FinanceBench, 150 questions answered from 84 source filings (64 10-Ks, 8 10-Qs, 6 8-Ks, 6 earnings releases), about 189 MB. Split by company into dev (51 questions) and test (99) for the later pipeline choices.
- **Status (12 Dec 2026):** all experiments, figures and the failure analysis are done; all FinanceBench numbers are after the 10 Dec scorer fix. Remaining: technical report, AI-use document and slides (submission 16 Dec, 16:00; presentation 18 Dec). Not done (future work): synthetic-query adaptation on the filings, open-corpus full pipeline, UMAP plots.
- **Limits:** pretrained models may have seen FiQA-like text (Qwen3-Embedding likely the FiQA test set, GPT-6.2 Sol likely FinanceBench); the first FinanceBench settings were chosen on all 150 questions, before the dev/test split existed; test intervals are wide (99 questions).

## 1. Motivation

General-purpose embedding models are trained mostly on web text. Financial text (SEC filings, earnings reports, analyst Q&A) uses specialised vocabulary, tickers, and numerical content. This creates a *domain shift*: the retriever may miss relevant passages that a lexical method or a domain-adapted model would find. This project measures how large that effect is and which retrieval design choices mitigate it.

## 2. Research questions

- **RQ1.** How do lexical (BM25), dense, and hybrid (Reciprocal Rank Fusion) retrieval compare on financial QA, how much does the embedding model matter, and does domain fine-tuning help?
- **RQ2.** How much does re-ranking improve each retriever, and at what latency cost?
- **RQ3.** Does chunk granularity matter for long financial documents, and how should the retrieval pipeline for them be built?
- **RQ4.** Do retrieval gains carry over to answer quality (correctness, faithfulness, answer relevance), and does a stronger generator change the picture?

## 3. Data

| Use | Dataset | Size | Labels | Notes |
|---|---|---|---|---|
| Retrieval benchmark (RQ1, RQ2) | **FiQA-2018** (BEIR) | 57,638 passages; train 5,500, dev 500, test 648 queries | qrels | Forum-style financial Q&A. Mean passage 133 words. |
| Long documents and correctness (RQ3, RQ4) | **FinanceBench** (PatronusAI) | 150 questions, 189 evidence pieces, 84 filings | gold answer + evidence | Licence CC-BY-NC-4.0 (coursework use). 52 gold answers are plain numbers, 98 are sentences. |

**Why FinanceBench for chunking?** FiQA passages are short (about 130 words), so chunk size would make no difference. FinanceBench filings are long (median 84k tokens, up to 328k).

**FinanceBench split.** Fixed by company (seed 42; `configs/financebench_split.yaml`): dev 11 companies / 51 questions, test 21 companies / 99 questions. Used for every choice made after 5 Dec (filing router, re-ranker, depth); results are reported on test.

**Not used.** FinanceRAG (FinDER / FinQA / TAT-QA): the copies available had no relevance labels and no answers.

## 4. Experiments and results

### 4.1 Retrieval on FiQA (RQ1, RQ2)

| Lever | Options |
|---|---|
| Retrieval | BM25 (k1 = 1.2, b = 0.75, no stemming, matching the BEIR setup) · Dense (exact search) · Hybrid RRF |
| Embedding model | `all-MiniLM-L6-v2` · `bge-base-en-v1.5` · `Qwen3-Embedding-0.6B` (newer, 6× larger) · bge-base fine-tuned on FiQA train |
| Re-ranking | None · `ms-marco-MiniLM-L12` on the top 50 (chosen on dev over L6 and `bge-reranker-base`) |
| Hybrid tuning | RRF k and BM25 weight tuned on dev: k = 10, BM25 weight 0.5 (MiniLM) and 0.2 (bge-base); untuned k = 60, equal weights kept as a reference |

Latency is measured per query (batch size 1, mean and P95). Final test runs: each configuration run once and logged; paired t-tests on nDCG@10, Bonferroni-corrected.

**Results (test, nDCG@10).**
- BM25 0.238, MiniLM 0.368, bge-base 0.406, reproducing the published values (0.236, 0.369, 0.407). bge-base is significantly better than MiniLM and BM25: **the embedding model matters most**.
- Tuned hybrid helps MiniLM (+0.020, significant) but not bge-base (+0.001); untuned hybrid is significantly worse than tuned. BM25 only helps the weaker dense model, and only with tuned weights.
- Re-ranking helps only BM25 (+0.092, significant), never significantly for dense or hybrid, and costs about 600 ms per query (dense retrieval: 8–14 ms).
- **Domain fine-tuning** (bge-base, FiQA train, multiple-negatives ranking loss with one mined hard negative per pair, checkpoint chosen on dev): 0.429, +0.023 over the base model (p < 0.0001) and +0.022 over the tuned hybrid, now the best FiQA model on clean evidence. It worked only with BGE's own recipe (lr 5e-6, temperature 0.02, one epoch); a first run with standard settings (lr 2e-5, temperature 0.05, three epochs) overfitted and gained nothing. The gain is FiQA-specific: on FinanceBench filings the fine-tuned model is no better than the base model (no significant difference in 19 budget × size cells).
- **Qwen3-Embedding:** 0.468 on test (+0.062 over bge-base, significant), but on held-out queries it does not beat bge-base (dev 0.425 vs 0.421; train 0.416 vs 0.435). We suspect the test gain comes from training-data overlap with the public test set; this cannot be proven (the training data is not public), so it is reported as suspected contamination, not as a better model.

### 4.2 Retrieval on long filings: chunking, re-ranking, routing (RQ3)

- **Setting:** each question is searched only inside its own filing (single-document setting, as with a company/year metadata filter). An open-corpus variant searches all 84 filings.
- **Chunk sizes** in tokens of the bge tokenizer: 128, 256, 512, 1024, 2048; all models get the same chunks. Overlap 0, 0.1, 0.25 at 128 tokens.
- **Retrievers:** bge-base (512-token input limit), MiniLM (256), BM25, Qwen3-Embedding (32k input, nothing truncated); hybrid RRF of dense and BM25 with two settings fixed in advance.
- **Labels:** gold evidence located in the filing as a word range (all 189 pieces: 171 by word sequences, 6 by words and numbers, 11 by number runs, 1 by hand); repeated copies count as gold. Verified by `scripts/check_chunking_data.py`.
- **Metrics:** hit@k and MRR@10 with a random-ranking baseline; and, at **equal token budgets** (640–10,240 tokens), **full evidence coverage** (share of questions with at least 90% of the gold evidence in the context). Coverage at a budget reproduces the coverage measured in the generation run exactly, and predicts answer accuracy.

**Results.**
- **The best chunk size depends on the model's input limit.** bge-base gets worse beyond 128 tokens on 10-Ks (MRR 0.295 → 0.174 at 512, truncated at 1024); Qwen3 keeps improving up to 2048 (MRR 0.230 → 0.445).
- **Hit@k misleads for small chunks.** At equal budget, small chunks find the right area but split the evidence: bge 128 has the highest hit rate but the lowest full coverage (0.193 at 2,560 tokens vs 0.280 for bge 512, p 0.011).
- **At equal budget Qwen3 is still better** (+0.06 to +0.12 full coverage over bge's best; e.g. Qwen3 1024 0.473 vs bge 512 0.353 at 5,120 tokens, p 0.010). At equal budget, 512–1024 is the sweet spot.
- Overlap does not raise coverage. Hybrid adds no significant coverage to Qwen3 and a non-significant gain to bge (as on FiQA).
- **Long-context re-ranking** (Qwen3-Embedding top 10/20/50 re-scored by Qwen3-Reranker-0.6B with a generic or a finance instruction, or by bge-reranker-v2-m3; chosen on dev): Qwen3-Reranker, finance instruction, 512-token chunks, depth 50. Test full coverage 0.404 / 0.515 / 0.646 at 2,560 / 5,120 / 10,240 tokens vs 0.293 / 0.384 / 0.515 without re-ranking (p 0.003 / 0.007 / 0.002); above the best first stage (Qwen3 1024) at 2,560 and 10,240 tokens. The gain is on 10-Ks; the instruction matters little on test; bge-reranker-v2-m3 is weak. About 5 s per question on the laptop GPU.
- **Open corpus:** full coverage drops for every retriever (Qwen3 1024: 0.473 → 0.347, p < 0.0001). Finding the right filing is the main failure: Qwen3 puts it on top for 67% of questions, bge 48%, BM25 26%.
- **Filing router** (rule-based: company aliases plus year/quarter in the question): right filing first for 85% of questions (test 89%), but coverage barely improves (0.347 → 0.353) because all misrouted questions are short filings (8-Ks, earnings releases, 10-Qs) sent to the 10-K. An LLM router (gpt-5.4-mini, catalog + question) fixes document type but picks the wrong fiscal year on some 10-Ks: test route@1 0.889 for both routers, so the open-corpus full pipeline was not built.

### 4.3 Generation (RQ4, and the LLM part of RQ3)

- **Generator:** Azure `gpt-5.4-mini`, low reasoning effort, every reply cached on disk. **Judge:** the same model, validated by hand and by a stronger model (below).
- **Prompt:** answer only from the excerpts; if the period or figure is not there, say it is not available; end with a single "Answer:" line. Fixed in advance, checked on a 5-question pilot.
- **Scoring:** numeric gold answers by numeric match (1% relative tolerance or equal after rounding); other answers by the LLM judge against the gold answer and justification; "not available" counted separately.

**FinanceBench results (150 questions per setting; test = 99 questions):**

| Setting | Context tokens | Correct | Not available | Wrong | Correct (test) |
|---|---|---|---|---|---|
| Closed-book | 150 | 0.400 | 0.240 | 0.360 | 0.384 |
| bge-base 128 tokens, overlap 0.25, top 5 | 880 | 0.353 | 0.573 | 0.073 | 0.283 |
| bge-base 128 tokens, overlap 0.25, top 20 | 2,900 | 0.473 | 0.433 | 0.093 | 0.394 |
| bge-base 512 tokens, top 5 | 2,800 | 0.447 | 0.440 | 0.113 | 0.364 |
| Qwen3 512 tokens, top 5 | 2,800 | 0.553 | 0.360 | 0.087 | 0.455 |
| Qwen3 1024 tokens, top 5 | 5,300 | 0.593 | 0.287 | 0.120 | 0.535 |
| Qwen3 1024 tokens, top 5, open corpus | 5,500 | 0.513 | 0.340 | 0.147 | 0.465 |
| Qwen3 512 + Qwen3-Reranker, top 10 | 5,300 | 0.693 | 0.167 | 0.140 | 0.626 |
| + more of the same (control) | 5,700 | 0.753 | 0.093 | 0.153 | 0.707 |
| **+ re-query loop** | 5,700 | **0.800** | 0.040 | 0.160 | **0.778** |
| Whole filing (up to 200k tokens) | 89,600 | 0.820 | 0.053 | 0.127 | 0.808 |
| Oracle (gold evidence) | 710 | 0.827 | 0.067 | 0.107 | 0.818 |

- **Retrieval is the bottleneck:** the order of the settings by full coverage is their order by accuracy; with at least 90% of the evidence in the context, accuracy approaches the oracle.
- Qwen3 1024 × 5 is significantly better than bge 512 × 5 (+0.147, McNemar p 0.002). Re-ranking adds +0.10 (all, p 0.040) / +0.09 (test, p 0.19, not significant on test alone), mainly by turning "not available" into correct answers.
- **Re-query loop** (extension): triggered only by the model's own "not available" (17% of questions); the model writes up to 3 queries in the filing's wording, each is retrieved and re-ranked inside the filing, up to 5,120 tokens are added, and the model answers again. Nothing tuned. Test: +15 / −0 over the single round (p < 0.0001), +7 / −0 over the control with the same extra budget from the original ranking (p 0.016), not significantly below the whole filing (0.778 vs 0.808, p 0.55) at about 1/15 of the input tokens. Wrong answers rise slightly (0.152 → 0.182 on test).
- RAG lowers wrong answers from 36% (closed-book) to 7–16% by saying "not available"; correct / not available / wrong are reported separately.
- **Open corpus:** losing the document filter costs 8 points (p 0.012), mostly turned into "not available"; the wrong-answer rate does not rise significantly (p 0.45).

**Generator comparison** (extension; GPT-6.2 Sol as generator, same contexts, judge gpt-5.4-mini plus Sol as second judge):

| Setting | gpt-5.4-mini | GPT-6.2 Sol | McNemar p |
|---|---|---|---|
| Closed-book | 0.400 | 0.587 | < 0.0001 |
| Oracle | 0.827 | 0.820 | 1.0 |
| Qwen3 1024 × 5 | 0.593 | 0.613 | 0.61 |
| Qwen3 512 + re-ranker, top 10 | 0.693 | 0.727 | 0.38 |
| + re-query loop | 0.800 | 0.807 | 1.0 |

- With context the two generators are statistically the same, so the system's quality is set by retrieval, not by the generator; a cheap model with good retrieval matches a frontier one.
- Sol's closed-book gain suggests contamination (suspected, not provable): it gets 29 of 52 numeric answers right without documents (mini 10), including FinanceBench-computed figures to the decimal.
- The re-query loop's gain replicates with Sol (+12 / −0, p 0.0005).
- Whole filing not run with Sol: the deployment's rate limit (125k tokens per minute) is below the largest prompts.

**Robustness of the answer results** (extension):
- **Hand validation:** 30 blind answers, agreement 0.80, Cohen's κ 0.69 (0.87 on correct vs not); the judge was never more lenient than the human.
- **Stronger judge:** GPT-6.2 Sol re-grades all 884 judge-scored answers: agreement 0.95, κ 0.86, accuracies change by −0.007 to −0.033, the ordering of settings and every key test are unchanged. Neither judge is closer to the human grades.
- **Bootstrap 95% intervals** (10,000 resamples) agree with the McNemar tests; e.g. re-query − whole filing on test −0.030 (−0.101 to +0.030).
- **Scorer fix (10 Dec 2026):** the numeric scorer converted fractions to percentages but not the reverse, so four correct ratio answers (fraction golds such as 0.54, answered as 54.04%) were marked wrong in every setting. Fixed and re-scored from cache: 60 verdicts changed, all to correct. All numbers in this plan are after the fix.
- **Numeric tolerance** 0 to 5%: the ranking of settings is unchanged; rounding-only scoring is harsh for the strongest settings because the model rounds computed ratios differently from the gold.

**FiQA, RAGAS** (100 test queries; BM25, BM25 + L12, MiniLM, bge-base): faithfulness 0.93–0.95 and answer relevancy 0.69–0.75 while nDCG@10 goes from 0.23 to 0.42; no paired difference is significant, and per query nDCG correlates only weakly with faithfulness (Spearman 0.18). **Reference-free metrics barely respond to retrieval quality**; gold-answer evaluation (FinanceBench) is needed to see the effect of retrieval.

### 4.4 Remaining analysis

- Failure analysis (done, `results/failure_analysis*.csv`): the 22 test failures of the best system, read by hand. Retrieval 7 (evidence missing 4, partial 3), generator reasoning 3, question or gold answer 9 (metric definitions 3, questionable gold 3, fiscal-year naming 2, subjective 1), scoring 3 (correct "none found" given as not available 2, strict judge 1). 15 also fail with the whole filing, 10 with the oracle: after the best pipeline, retrieval explains only about a third of the errors.
- Figures (done, `scripts/make_figures.py`, see section 7).

## 5. Metrics

- **Retrieval:** nDCG@10, MRR@10, Recall@5/10 (`ranx`); hit@k, MRR@10 and evidence coverage at equal token budget on FinanceBench. Paired t-tests via `ranx.compare` (FiQA), exact McNemar and Wilcoxon (FinanceBench, RAGAS), Bonferroni-corrected; bootstrap intervals for the answer results.
- **Latency:** mean and P95 ms per query, retrieval and re-ranking separately.
- **Generation:** correct / not available / wrong (FinanceBench); RAGAS faithfulness and answer relevancy, also on answered questions only (FiQA).

## 6. Implementation

- **Stack:** Python 3.11, PyTorch (CUDA), `sentence-transformers`, `transformers`, `bm25s`, `ranx`, `ragas`, `openai`, `scipy`, `matplotlib`.
- **Code:** package `src/ragbench/` driven by YAML configs in `configs/`, one script per experiment in `scripts/`. Notebooks are not used (confirmed with the professor).
- **Reproducibility:** seed 42; embeddings, runs, re-ranker scores and LLM replies cached on disk; test runs refuse to run twice and are logged in `results/fiqa_test_log.txt`; paid runs have free checks first (`--contexts-only`, `--plan-only`, `--dry-run`, cache-only mode).
- **Hardware:** NVIDIA RTX 3050 Ti (4 GB); embedding and re-ranking models up to 0.6B parameters in fp16/bf16; fine-tuning with gradient checkpointing and fp16 autocast.
- **Cost:** €20.13 of Azure calls in total (from the Azure portal: gpt-5.4-mini €13.52, GPT-6.2 Sol €6.61), paid from an Azure for Students credit.

## 7. Timeline

| Dates | Work |
|---|---|
| Nov 18 – Dec 3 | Data, FiQA tuning and test runs, chunking study, equal-context and open-corpus checks, generation, judge validation, RAGAS. |
| Dec 4–6 | Open-corpus generation, FinanceBench split, fine-tuning, long-context re-ranking, re-query loop, generator comparison, robustness checks, LLM router. |
| Dec 6–10 | Figures; failure analysis (found and fixed the numeric-scorer bug; all answers re-scored from cache). |
| Dec 10–15 | Technical report, AI-use and error-analysis document, slides. |
| **Dec 16, 16:00** | Submission (three PDFs). |
| **Dec 18, 15:30** | Presentation (6 min + 3 min Q&A, remote). |

## 8. Not done (future work)

- Synthetic-query domain adaptation on the filings (the FiQA fine-tuning gain did not transfer, so adaptation should target the deployment corpus).
- The full pipeline in the open corpus (needs a router that gets both document type and fiscal year right; the rule and LLM routers fail on complementary questions).
- UMAP plots of the embedding spaces (dropped: not needed for any research question).
