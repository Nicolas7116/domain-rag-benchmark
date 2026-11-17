# CLAUDE.md — Project memory

This file is the working memory for this project. Keep it current: when a decision is made, a constraint is discovered, or a step is completed, update this file in the same session.

## Project

Individual project #22 for Web & Data Science (Politecnico di Milano; instructors Prof. Francesco Pierri and Mathyas Giudici).
Benchmark of domain-specific RAG on financial text: lexical (BM25) vs dense vs hybrid (RRF) retrieval, with embedding-model and re-ranking variations, plus a chunking study on long documents.

- Full plan for the professor: `docs/PLAN.md`
- Internal planning notes (with the reasoning behind changes to the original draft): `C:\Users\nicol\.claude\plans\i-have-been-chatting-composed-moler.md`
- Final presentation: **17 Dec 2026, 08:30, Sala Emilio Gatti ED 20A**
- Weekly support sessions on Wed/Thu from 18–19 Nov: a 2–3 minute progress update each time (done, current metrics or issues, next steps).

## Decisions

- **Lever 2 is the embedding model** (MiniLM vs bge-base), not chunk size. FiQA passages are short (~130 words on average), so 256 vs 1024 chunking would be nearly identical.
- **Chunking study uses a long-document financial corpus** (FinanceRAG FinQA/FinDER subset; fallback FinanceBench). Verify availability in Week 1.
- **BM25 via `bm25s`**, not `rank-bm25` (much faster on 57k docs, no Java needed).
- **Dense search is exact** (torch/numpy). FAISS is optional. No Qdrant server.
- **LLM for generation and RAGAS judging:** Gemini Flash free tier by default, Ollama Qwen2.5-3B as a local fallback. Backend is a config switch. Revisit when the professor answers about credits.
- **RAGAS runs on a ~100-question subsample** for four key configurations, with all LLM calls cached on disk.
- **Significance tests** via `ranx.compare` (paired).
- **Stretch goal:** fine-tune MiniLM on the FiQA train split.

## Constraints

- Hardware: NVIDIA RTX 3050 Ti Laptop, **4 GB VRAM**. Do not plan around 7B models locally.
- Budget: free options only for now. Revisit once credits are confirmed.
- System Python is **3.8.2**, too old. Use a 3.11 environment (conda or uv) with CUDA-enabled torch.
- The git repository is not set up here. The current git root is `C:\Users\nicol\Documents\GitHub` (the parent folder, which holds many unrelated projects). Initialize a repository inside `RAG-W&DS` before committing project files.

## Conventions

- Seed everything (default seed 42) and make every run reproducible from a config file in `configs/`.
- Cache embeddings, runs, and LLM responses on disk, keyed by configuration hash.
- Notebooks contain no logic; they import from `src/ragbench/`.
- Keep large data, embeddings, and caches out of git (`.gitignore`). Commit final tables and figures.
- API keys go in `.env`, never in code or in this file.
- Activate the environment with `.venv\Scripts\activate` (PowerShell or cmd) or call `.venv\Scripts\python.exe` directly. Install torch with the cu126 index first, then `pip install -r requirements.txt`.
- **Do not upgrade langchain beyond 0.3.** `ragas` 0.2.x breaks with langchain-community 0.4+ (missing `chat_models.vertexai`). The pins are in `requirements.txt`.
- `.qodo/` (tool config, not created by this project) is untracked and intentionally not committed unless the user says otherwise.

## Status

- [x] Plan approved (Nov 17, 2026)
- [x] Plan saved to `docs/PLAN.md`
- [x] Git repository initialized inside `RAG-W&DS` (branch `main`, no commits yet)
- [x] Python 3.11 venv at `.venv/` with torch 2.14.1+cu126; GPU verified (RTX 3050 Ti)
- [x] `requirements.txt` installed; smoke test passed (MiniLM encodes on CUDA)
- [ ] FiQA loaded; BM25 baseline; MiniLM and bge baselines checked against BEIR values
- [ ] FinanceRAG subset availability confirmed
- [ ] Week 1 support-session update prepared

## Open questions

- Does the course provide LLM credits? If yes, switch the generation backend and possibly enlarge the RAGAS subsample.
- Is the FinanceRAG subset usable (licence, corpus format, qrels)?

## Log

- 2026-11-17: Planning session. Decisions above were agreed with the user. Original draft from an earlier Gemini conversation was reviewed and changed (see the internal plan file).
