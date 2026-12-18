# ScholarGPT — AI Research Intelligence Platform

ScholarGPT is a modular, local-first research intelligence platform for multi-document scientific paper ingestion, hybrid dense + sparse retrieval, cross-encoder reranking, grounded question answering with verified page-level citations, and RAG evaluation.

## Current Status: Phase 2 — Core Hybrid RAG & Grounded QA

Implemented across Phases 1 & 2:
- **Ingestion & Security (`backend/app/ingestion/`)**: `%PDF-` signature validation, SHA-256 deduplication, `pypdfium2` + selective `pdfplumber` extraction, section-aware chunking with page ranges, path-traversal protection, non-destructive prompt-injection detection, and secret-redacting logging.
- **SQLite Persistence (`backend/app/storage/`)**: `workspaces`, `papers`, `chunks`, `ingestion_events`, `paper_index_status`, `conversations`, and `messages` tables (`WAL` mode, foreign keys enforced).
- **Hybrid Retrieval & Reranking (`backend/app/retrieval/`)**:
  - `FastEmbed` (`BAAI/bge-small-en-v1.5`, L2-normalized 384-d ONNX embeddings) + persisted per-workspace `FAISS` (`IndexFlatIP`) with explicit `chunk_id` mapping.
  - `BM25Okapi` sparse retrieval (`rank_bm25`) with scientific tokenization.
  - Reciprocal Rank Fusion (RRF) with candidate deduplication and dense/sparse/fused traces.
  - `FlashRank` (`ms-marco-TinyBERT-L-2-v2`) cross-encoder reranking with graceful RRF fallback.
- **Grounded QA & Privacy-First LLM Routing (`backend/app/reasoning/`, `backend/app/llm/`)**:
  - Deduplicated, token-budgeted context construction wrapping all document text as `<untrusted_document_chunk>`.
  - Optional **Google Gemini Free Tier** provider (`GEMINI_API_KEY`) with clean degradation to **Evidence-Only Mode** when unconfigured, timed out, or quota-limited (`HTTP 429`). Never forwards uploaded documents to secondary providers.
  - Deterministic inline `[Paper, p. X]` citation verification, insufficient-evidence abstention, follow-up query rewriting, and SSE streaming (`/qa/stream`).

> **Note:** `phase0_benchmark/` contains the Phase 0 memory feasibility & Gemini verification harness and is preserved separately.

## Local Setup

### 1. Create Virtual Environment & Install Backend Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` in the repository root:

```powershell
Copy-Item .env.example .env
```

- Leave `GEMINI_API_KEY` empty to run in **Evidence-Only Mode**, or add your Google AI Studio free-tier key to `.env` to enable grounded LLM synthesis. Never commit `.env`.

### 3. Start the Backend Server

```powershell
Set-Location backend
..\.venv\Scripts\uvicorn.exe app.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`.

### 4. Run Tests

```powershell
Set-Location backend
..\.venv\Scripts\pytest.exe
```
