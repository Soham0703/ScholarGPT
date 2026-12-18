<div align="center">

# ScholarGPT — AI Research Intelligence Platform

**Evidence-grounded multi-paper RAG, structured cross-paper comparison, contradiction discovery, and provenance-backed knowledge graphs.**

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white)](backend/requirements.txt)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=flat-square&logo=fastapi&logoColor=white)](backend/app/main.py)
[![React](https://img.shields.io/badge/React-18%20%C2%B7%20TypeScript-38BDF8?style=flat-square&logo=react&logoColor=0B0E14)](frontend/package.json)
[![Retrieval](https://img.shields.io/badge/Retrieval-FAISS%20%2B%20BM25%20%2B%20FlashRank-3B82F6?style=flat-square)](backend/app/retrieval/hybrid.py)
[![Storage](https://img.shields.io/badge/Storage-SQLite%20WAL%20%2B%20NetworkX-10B981?style=flat-square)](backend/app/storage/database.py)
[![Tests](https://img.shields.io/badge/Backend%20Tests-69%20Passing-10B981?style=flat-square)](backend/tests)
[![Deployment](https://img.shields.io/badge/Runtime-Local--First%20(Not%20Deployed)-F59E0B?style=flat-square)](#privacy-and-limitations)

[Overview](#overview) · [Architecture](#system-architecture) · [Pipeline](#technical-pipeline) · [Features](#features) · [Evaluation](#evaluation) · [Installation](#local-installation) · [Privacy & Limitations](#privacy-and-limitations)

</div>

---

## Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Technical Pipeline](#technical-pipeline)
- [Features](#features)
- [Evaluation](#evaluation)
- [Technology Stack](#technology-stack)
- [Local Installation](#local-installation)
- [Privacy and Limitations](#privacy-and-limitations)
- [Project Structure](#project-structure)
- [Roadmap](#roadmap)
- [License and Attribution](#license-and-attribution)

---

## Overview

Basic single-document PDF chatbots struggle with cross-paper synthesis: naive dense search misses exact benchmark acronyms, unverified generation conflates findings across papers or fabricates page references, and single-pass retrieval misses bridge evidence required by multi-hop questions.

**ScholarGPT** addresses these failure modes as a **local-first, workspace-isolated AI Research Intelligence Platform**:

- **Intended Users:** AI/ML researchers, literature reviewers, and applied RAG engineers auditing multi-paper claims with strict source traceability.
- **Core Capabilities:**
  - Security-hardened PDF ingestion (`%PDF-` signature validation, SHA-256 deduplication, prompt-injection flagging without destroying scientific prose).
  - Two-stage hybrid retrieval (`FastEmbed` + `FAISS IndexFlatIP` fused with SQLite-versioned `BM25Okapi` via RRF) and `FlashRank` cross-encoder reranking.
  - Bounded 2-hop query decomposition with multi-target coverage verification (`complete`, `partial`, `insufficient`).
  - Side-by-side 8-dimension paper comparison matrix with explicit `Not reported` reporting and cross-paper isolation.
  - Guardrail-enforced cross-paper contradiction discovery separating direct conflicts from contextual or methodological disagreements.
  - Persistent `SQLite` + `NetworkX` research knowledge graph with chunk-level node and edge provenance.
  - Built-in RAG Evaluation Lab surfacing Phase 3 through Phase 4C benchmark artifacts and audit caveats.
  - Privacy-first **Evidence-Only** synthesis by default, with optional opt-in Google Gemini Free Tier support.

> **Deployment Note:** ScholarGPT currently runs locally (`FastAPI` + `Vite`). No interactive public cloud backend is hosted at this time.

---

## System Architecture

```mermaid
flowchart TB
    UI["React 18 + TypeScript + Vite UI (7 Route-Split Surfaces)"] -->|"/api proxy"| API["FastAPI REST + SSE Router Layer"]

    subgraph Ingestion["Ingestion & Security Pipeline"]
        PDF["pypdfium2 + selective pdfplumber"] --> SEC["Path Sanitizer & Unicode/Injection Scanner"]
        SEC --> CHUNK["Section-Aware Chunker (380 tok / 60 overlap)"]
    end

    subgraph Storage["Workspace Persistence (SQLite WAL + FAISS)"]
        DB[("SQLite DB (12 Tables + Corpus Version Triggers)")]
        IDX[("Per-Workspace FAISS IndexFlatIP (384-d)")]
    end

    subgraph Retrieval["Hybrid & Multi-Hop Retrieval"]
        EMB["FastEmbed (BAAI/bge-small-en-v1.5)"] --> DENSE["Dense FAISS Search"]
        BM25["Cached BM25Okapi (Version-Invalidated)"] --> SPARSE["Sparse Keyword Search"]
        DENSE --> RRF["Reciprocal Rank Fusion (rrf_k=60)"]
        SPARSE --> RRF
        RRF --> RERANK["FlashRank Cross-Encoder (TinyBERT)"]
        RERANK --> MH["Bounded 2-Hop Query Decomposer & Bridge"]
    end

    subgraph Reasoning["Evidence-Grounded Intelligence Services"]
        QA["Grounded QA & Streaming SSE"]
        CMP["8-Dimension Comparison Engine"]
        CON["5-Class Contradiction Discovery"]
        KG["NetworkX Knowledge Graph Builder"]
        EVAL["Read-Only Allowlisted Eval Artifact API"]
        VER["Deterministic Citation & Attribution Verifier"]
    end

    subgraph Routing["Privacy-First Generation Router"]
        ROUTER{"Gemini Configured & Not Forced Offline?"}
        EO["Local Evidence-Only Extractive Mode (Default)"]
        GEM["Opt-In Google Gemini Free Tier API"]
        ROUTER -->|"No / 429 / Timeout"| EO
        ROUTER -->|"Yes (Scoped Prompts Only)"| GEM
    end

    API --> Ingestion
    CHUNK --> DB
    CHUNK --> IDX
    API --> Retrieval
    DB --> BM25
    IDX --> DENSE
    MH --> Reasoning
    QA --> ROUTER
    CMP --> ROUTER
    CON --> ROUTER
    EO --> VER
    GEM --> VER
    KG --> DB
    EVAL --> DB
```

---

## Technical Pipeline

1. **PDF Validation & Extraction (`backend/app/ingestion/`):** Rejects non-`%PDF-` headers, encrypted/empty/scanned PDFs, and oversized uploads (`max_upload_mb=20`, `max_pages_per_pdf=100`). Deduplicates within each workspace via SHA-256 (`HTTP 409`), extracts page text via `pypdfium2`, runs selective `pdfplumber` table extraction, and flags suspicious instruction-like or invisible Unicode patterns while preserving original scientific text.
2. **Section-Aware Chunking (`chunker.py`):** Splits prose along detected section boundaries (`380` target tokens, `60` token overlap), tracking `paper_id`, `section`, `page_start`, `page_end`, `char_count`, and injection metadata.
3. **Dense & Sparse Indexing (`backend/app/retrieval/`):** Embeds chunks in batches using `FastEmbed` (`BAAI/bge-small-en-v1.5`, L2-normalized `384`-d ONNX vectors) persisted per workspace in `FAISS` (`IndexFlatIP`). Sparse `BM25Okapi` corpora use scientific tokenization and cache invalidation backed by SQLite triggers (`workspace_corpus_versions`).
4. **Hybrid Fusion & Reranking (`hybrid.py`, `reranker.py`):** Executes dense (`top_k=20`) and sparse (`top_k=20`) retrieval in parallel scopes, combines candidates via RRF (`rrf_k=60`, `hybrid_candidates_k=20`), and reranks top candidates (`rerank_top_k=6`) with `FlashRank` (`ms-marco-TinyBERT-L-2-v2`), degrading cleanly to RRF order if reranker initialization fails.
5. **Bounded Multi-Hop Retrieval (`multi_hop.py`):** Analyzes eligibility and executes at most **2 hops** (`multi_hop_max_hops=2`, enforced by config, Pydantic `QARequest`, and UI controls) with duplicate-subquery loop guards, prompt-injection bridge filtering, and ground-truth coverage verification (`complete`, `partial`, `insufficient`).
6. **Evidence Fencing & Citation Verification (`context_builder.py`, `citation_verifier.py`):** Wraps retrieved chunks inside `<untrusted_document_chunk>` tags, enforces configurable token budgets (`context_max_tokens=2200`), and verifies inline `[Paper Title, p. X]` / `[Paper Title, pp. X-Y]` citations deterministically against the exact retrieved passage spans—stripping/flagging fabricated citations and abstaining when evidence falls below thresholds.
7. **Evidence-Only Synthesis (`evidence_only.py`, `router.py`):** When no Gemini key is active, `force_evidence_only=true`, or Gemini fails (`HTTP 429`/timeout), ScholarGPT builds structured, page-cited extractive outputs entirely locally without calling secondary providers.

---

## Features

All seven product surfaces in `frontend/src/pages/` are implemented with workspace isolation, loading/empty/error states, `Escape`-dismissible drawers, and route-level React lazy loading:

| Surface | Route | Core Capabilities | Source Page |
| :--- | :--- | :--- | :--- |
| **Dashboard** | `/` | Workspace selector/creator, vector readiness, backend health, recent documents, and direct workflow navigation | [`DashboardPage.tsx`](frontend/src/pages/DashboardPage.tsx) |
| **Document Library** | `/library` | Drag-and-drop PDF ingestion, duplicate (`HTTP 409`) links, chunk/event/injection inspector, FAISS indexing/force-reindex, cascade deletion | [`LibraryPage.tsx`](frontend/src/pages/LibraryPage.tsx) |
| **Research Chat** | `/chat` | Sync QA & `fetch()` SSE streaming (`/qa/stream`) with `Stop` control, clickable `[Paper, p. X]` citations, Retrieved Context vs Verified/Invalid Citation inspector, expandable Technical Trace, persisted history | [`ResearchChatPage.tsx`](frontend/src/pages/ResearchChatPage.tsx) |
| **Paper Comparison** | `/compare` | Compare `2–6` workspace papers across 8 scientific dimensions with explicit `Not reported` reasons, cross-paper isolation, clickable citations, and saved comparison reopening | [`ComparePage.tsx`](frontend/src/pages/ComparePage.tsx) |
| **Contradiction Discovery** | `/contradictions` | Pairwise tension analysis across 5 classifications (`direct_contradiction`, `contextual_disagreement`, `methodological_disagreement`, `apparent_contradiction`, `insufficient_evidence`), explicit `deterministic_heuristic_uncalibrated` score framing, shared anchors vs setup differences | [`ContradictionsPage.tsx`](frontend/src/pages/ContradictionsPage.tsx) |
| **Knowledge Graph** | `/graph` | Interactive SVG canvas (zoom, pan, directional edges, 160-node cap decluttering), Paper Neighborhood ego graphs, Paper-to-Paper path finder, node/edge chunk provenance drawer | [`KnowledgeGraphPage.tsx`](frontend/src/pages/KnowledgeGraphPage.tsx) |
| **Evaluation Lab** | `/eval` | Read-only benchmark browser for Phase 3, 3.1, 4A, 4B, and 4C artifacts with grouped bar charts, latency breakdowns, per-query inspectors, and methodological caveats | [`EvaluationLabPage.tsx`](frontend/src/pages/EvaluationLabPage.tsx) |

<details>
<summary>Backend FastAPI Endpoint Inventory (verified in <code>backend/app/api/</code>)</summary>

| Domain | Endpoints |
| :--- | :--- |
| **Health & Workspaces** | `GET /api/health` · `POST /api/workspaces` · `GET /api/workspaces` · `GET /api/workspaces/{ws}` |
| **Documents & Chunks** | `POST /api/workspaces/{ws}/documents` · `GET /documents` · `GET /documents/{paper_id}` · `GET /documents/{paper_id}/chunks` · `DELETE /documents/{paper_id}` |
| **Indexing & Retrieval** | `POST /api/workspaces/{ws}/index` · `GET /api/workspaces/{ws}/index/status` · `POST /api/workspaces/{ws}/retrieve` |
| **Grounded QA & History** | `POST /api/workspaces/{ws}/qa` · `POST /api/workspaces/{ws}/qa/stream` · `GET /api/workspaces/{ws}/conversations` · `GET /conversations/{conv_id}` |
| **Paper Comparison** | `POST /api/workspaces/{ws}/compare` · `GET /api/workspaces/{ws}/comparisons` · `GET /api/workspaces/{ws}/comparisons/{cmp_id}` |
| **Contradiction Discovery** | `POST /api/workspaces/{ws}/contradictions/discover` · `GET /reports` · `GET /reports/{id}` · `GET /candidates` · `GET /candidates/{id}` |
| **Knowledge Graph** | `POST /api/workspaces/{ws}/graph/build` · `GET /stats` · `GET /nodes` · `GET /edges` · `GET /edges/{id}/evidence` · `GET /papers/{id}/neighborhood` · `GET /connections` |
| **Evaluation** | `GET /api/workspaces/{ws}/eval/runs` · `GET /api/eval/artifacts` · `GET /api/eval/artifacts/{artifact_id}` |

</details>

---

## Evaluation

All benchmarks below were executed reproducibly in **Evidence-Only** mode (without an LLM judge) over a 5-paper Open-Access CC BY 4.0 NLP/RAG corpus (`205` chunks, `263,354` characters; `eval_dataset.json` v1.0.0 with `8` dev and `16` test questions—`14` answerable and `2` unanswerable). Raw JSON artifacts reside in [`backend/eval_corpus/`](backend/eval_corpus).

### 1. Phase 3.1 Audited 4-Way Retrieval Ablation (Held-Out Test Split, 3 Repetitions)

Source: [`backend/eval_corpus/results_audit/ablation_test.json`](backend/eval_corpus/results_audit/ablation_test.json)

| Configuration | Recall@5 | Recall@10 | Precision@5 | MRR@10 | NDCG@10 | Median Latency | Total / Partial Misses |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_dense_only` | `0.7857` | `0.8571` | `0.2286` | `0.6607` | `0.6825` | `19.34 ms` | `2` / `0` |
| `B_bm25_only` | **`0.9286`** | **`0.9643`** | `0.3143` | **`0.8571`** | **`0.8593`** | **`5.97 ms`** | `0` / **`1`** |
| `C_hybrid_rrf` | `0.8571` | `0.8929` | `0.2714` | `0.7738` | `0.7726` | `18.04 ms` | `1` / `1` |
| `D_hybrid_rrf_rerank` | **`0.9286`** | `0.9286` | **`0.3286`** | `0.7083` | `0.7388` | `1449.81 ms` | `1` / `0` |

- **Audited Grounding & Timing (`D` on test split):** `citation_validity_rate=1.0`, `refusal_accuracy=1.0`, `false_abstention_rate=0.0`, `citation_evidence_support_rate=0.9559` (lexical token-overlap proxy), `answer_faithfulness=null` / `answer_relevance=null` (`not_evaluated_no_llm_judge`). Cold-start init (`reranker_cold_init_ms=103.85`, `bm25_cold_build_ms=68.86`) is measured separately from warm BM25 cache hits (`3.286 ms`).
- **Key Audit Finding:** `B_bm25_only` outperformed `D_hybrid_rrf_rerank` on `MRR@10` and `NDCG@10` on this `14`-question set due to exact lexical overlap in the benchmark questions and cross-encoder rank shifts (`TinyBERT`) on passages such as DPR's *Related Work*.

### 2. Phase 4A Multi-Hop Retrieval & Coverage Integrity Audit (Test Split)

Source: [`backend/eval_corpus/results_phase4a/multihop_test.json`](backend/eval_corpus/results_phase4a/multihop_test.json)

| Metric | Single-Pass Hybrid+Rerank | Bounded 2-Hop Retrieval |
| :--- | :---: | :---: |
| **Targets Covered@10 (Micro)** | `15/17` (`0.8824`) | **`16/17`** (**`0.9412`**) |
| **Macro Recall@5 / Recall@10** | `0.9286` / `0.9286` | **`0.9643`** / **`0.9643`** |
| **MRR@10 / NDCG@10** | `0.7083` / `0.7419` | **`0.7440`** / **`0.7877`** |
| **GT Complete Coverage Rate (QA)** | `0.8571` (`0.3333` multi-target) | **`0.9286`** (**`0.6667`** multi-target) |
| **False-Complete Rate (Audit)** | `0.0714` (`1` case: `test-14`) | **`0.0`** (`0` false-completes) |
| **Median Retrieval Latency** | `295.31 ms` | `355.02 ms` (`p95: 743.99 ms`) |

### 3. Phase 4B Paper Comparison Audit (`6` Curated Cases)

Source: [`backend/eval_corpus/results_phase4b/comparison_eval.json`](backend/eval_corpus/results_phase4b/comparison_eval.json)

- **Dimension Evidence Coverage:** `1.0` (`18/18` expected supported `(case, dimension, paper)` slots matched).
- **Not-Reported Handling:** `1.0` (`2/2` expected unreported slots correctly returned `not_reported`).
- **Cross-Paper Attribution:** `1.0` (`55/55` total paper slots, including `9/9` three-paper slots, with `0` cross-paper leaks).
- **Citation Validity & Lexical Support:** `177` verified citations (`0` invalid; `citation_validity_rate=1.0`, checking format + paper + page span only) and `0.9744` `cited_lexical_support_rate` (`5` of `195` cited sentences flagged as lexically unsupported). Median comparison latency: `11891.88 ms` (`p95: 16826.37 ms`).

### 4. Phase 4C Contradiction Discovery & Knowledge Graph Evaluation

Source: [`backend/eval_corpus/results_phase4c/phase4c_eval.json`](backend/eval_corpus/results_phase4c/phase4c_eval.json)

- **Real 5-Paper Corpus (`5` papers):** Extracted `12` candidates (`4` `contextual_disagreement`, `2` `apparent_contradiction`, `6` `insufficient_evidence`, `0` false `direct_contradiction`), confirming `1.0` citations and attribution parity in `13886.26 ms`.
- **Controlled Synthetic Benchmark (`c4c-01..c4c-08`):** `1.0` accuracy (`TP=5, FP=0, FN=0, TN=3`) verifying deterministic contract rules on synthetic pairs.
- **Knowledge Graph Quality (`5`-paper corpus):** `82` nodes and `114` edges built in `9663.45 ms`, with `1.0` node/edge chunk provenance completeness, `0.0` duplicate entity rate, `3` verified `PAPER_CITES_PAPER` edges, and verified cross-workspace isolation.

### 5. Automated Test Verification

- **Backend Suite (`pytest`):** **69 passed** (`0` failed, `0` skipped) across all 16 test files in [`backend/tests/`](backend/tests), covering ingestion, chunking, security, SQLite triggers & BM25 cache invalidation, FAISS/BM25/RRF/reranking, Evidence-Only & mocked Gemini QA/streaming, multi-hop bounds, comparison auditing, contradiction guardrails, knowledge graph invariants, and evaluation artifact API security.
- **Frontend Verification:** Zero errors on `tsc -b --pretty false` and `vite build` (`1879` modules, `25.84 kB` entry JS chunk after route lazy splitting).

> **Important Benchmark Caveats:** The evaluation datasets are small (`8` dev / `16` test QA queries; `6` comparison cases; `8` synthetic controlled contradiction cases) and exhibit lexical terminology overlap with source papers. Lexical token-overlap support (`0.9559` / `0.9744`) is a deterministic heuristic, **not** semantic entailment; semantic `answer_faithfulness` and `answer_relevance` are unmeasured (`null`); and contradiction confidence scores (`deterministic_heuristic_uncalibrated`) are rule-based heuristics rather than calibrated probabilities.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend API** | Python `3.12+`, FastAPI (`0.115+`), Uvicorn, Pydantic v2, `pydantic-settings`, `httpx` |
| **Frontend UI** | React `18.3`, TypeScript `5.7`, Vite `6.1`, React Router `7`, Tailwind CSS v4, `lucide-react`, `react-markdown`, `remark-gfm`, custom SVG graph & bar charts |
| **Dense Retrieval** | `FastEmbed` (`BAAI/bge-small-en-v1.5`, 384-d L2-normalized ONNX), `faiss-cpu` (`IndexFlatIP`), `numpy` |
| **Sparse & Reranking** | `rank-bm25` (`BM25Okapi`) with scientific tokenizer, `FlashRank` (`ms-marco-TinyBERT-L-2-v2`) |
| **Ingestion & Graph** | `pypdfium2`, selective `pdfplumber`, `NetworkX` (`MultiDiGraph`) |
| **Persistence & Eval** | `SQLite` (`WAL` mode, foreign keys, `workspace_corpus_versions` triggers), local workspace FAISS/chunk files, custom Python evaluation harnesses |
| **LLM Routing** | Local **Evidence-Only** synthesis (default) + optional opt-in Google Gemini Free Tier (`gemini-2.5-flash` over HTTPS) |

---

## Local Installation

The commands below are verified for **Windows PowerShell** from `D:\Python Projects\ScholarGPT`. Use separate terminals for the backend and frontend.

### Terminal 1 — Backend Setup & FastAPI Server

```powershell
Set-Location 'D:\Python Projects\ScholarGPT'

# 1. Create and activate Python virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install backend dependencies
pip install -r backend\requirements.txt

# 3. Create local environment file from template
Copy-Item .env.example .env
# Optional: edit .env and set GEMINI_API_KEY=... (leave blank for Evidence-Only mode)

# 4. Start FastAPI (binds to 127.0.0.1:8001 to match Vite's default proxy target)
Set-Location backend
..\.venv\Scripts\uvicorn.exe app.main:app --reload --host 127.0.0.1 --port 8001
```

FastAPI interactive docs will be available at `http://127.0.0.1:8001/docs`.

### Terminal 2 — Frontend Setup & Vite Dev Server

> Note: On Windows PowerShell where script execution policy restricts `npm.ps1`, invoke `npm.cmd`. The Vite dev server (`frontend/vite.config.ts`) proxies `/api` requests by default to `http://127.0.0.1:8001` (override via the `VITE_API_TARGET` environment variable if needed).

```powershell
Set-Location 'D:\Python Projects\ScholarGPT\frontend'

# 1. Install frontend dependencies
npm.cmd install

# 2. Run TypeScript check & production build check (optional)
npm.cmd run typecheck
npm.cmd run build

# 3. Start Vite dev server on http://127.0.0.1:5173
npm.cmd run dev
```

Open `http://127.0.0.1:5173` in your browser.

### Running Tests & Reproducible CLI Benchmarks

On Windows, import `faiss` before `pytest` so the FAISS DLL initializes cleanly before test imports, and set `HF_HUB_OFFLINE=1` when running offline with cached models:

```powershell
Set-Location 'D:\Python Projects\ScholarGPT\backend'
$env:HF_HUB_OFFLINE='1'
..\.venv\Scripts\python.exe -c "import faiss, pytest, sys; sys.exit(pytest.main(['-v']))"
```

Run the single-command Phase 3 evaluation benchmark against a temporary SQLite/FAISS workspace:

```powershell
Set-Location 'D:\Python Projects\ScholarGPT\backend'
..\.venv\Scripts\python.exe -m app.eval.cli --split test
```

---

## Privacy and Limitations

- **Evidence-Only Default:** Leaving `GEMINI_API_KEY` empty (or toggling `Evidence-Only` in the UI / setting `force_evidence_only=true`) keeps 100% of PDF parsing, embeddings, retrieval, comparison, contradiction checks, and synthesis local with zero external API calls.
- **Explicit Data Transmission When Gemini Is Enabled:** If you configure `GEMINI_API_KEY` in `.env` and leave `force_evidence_only=false`, ScholarGPT transmits only the current query, recent conversation history (up to 4 turns capped at 300 characters/turn during follow-up query rewriting), and token-budgeted `<untrusted_document_chunk>` text excerpts (or up to 900 characters per claim side in contradiction synthesis) to Google's Gemini API (`generativelanguage.googleapis.com`). Uploaded PDFs are never silently forwarded to Groq, OpenRouter, or other secondary providers (`ENABLE_SECONDARY_FALLBACKS=false` by default).
- **Gemini Live Testing Disclosure:** Gemini HTTP error (`429`) and timeout degradation paths are verified via deterministic mocked unit tests in `test_qa_and_llm.py`, `test_multihop.py`, `test_comparison.py`, and `test_contradictions.py`; live end-to-end QA/comparison verification runs exercised local Evidence-Only mode without an active `GEMINI_API_KEY`.
- **Contradiction & Knowledge Graph Scope:** Contradiction confidence scores (`deterministic_heuristic_uncalibrated`) require human researcher inspection and are not calibrated statistical probabilities. On graphs exceeding 160 nodes, `GraphCanvas` renders the top 160 nodes by Paper/degree priority to prevent label overlap while keeping full backend stats and neighborhood/path queries accessible.
- **Local Execution:** ScholarGPT is built and tested for local execution (`127.0.0.1`); cloud deployment and authentication are not included.

---

## Project Structure

```text
ScholarGPT/
├── .env.example
├── .gitignore
├── README.md
├── backend/
│   ├── pyproject.toml
│   ├── requirements.txt
│   ├── app/
│   │   ├── config.py                    # Centralized Pydantic settings & path resolvers
│   │   ├── exceptions.py                # Domain error hierarchy (400/404/409/422)
│   │   ├── logging_config.py            # Secret-redacting logger configuration
│   │   ├── main.py                      # FastAPI factory & exception handlers
│   │   ├── api/                         # Health, workspaces, docs, retrieval, QA, compare, contradictions, KG, eval
│   │   ├── ingestion/                   # pypdfium2, selective pdfplumber, section chunker, sanitizer
│   │   ├── retrieval/                   # FastEmbedder, FAISS store, BM25 cache, hybrid RRF, FlashRank reranker
│   │   ├── reasoning/                   # Multi-hop, context builder, citation verifier, QA, comparison, contradiction, KG
│   │   ├── llm/                         # LLM router, Gemini HTTPS provider, Evidence-Only formatter
│   │   ├── storage/                     # SQLite WAL schema, triggers, and typed repositories
│   │   ├── schemas/                     # Pydantic request/response contracts
│   │   └── eval/                        # Phase 3, 4A, 4B, 4C evaluation runners & metrics
│   ├── eval_corpus/                     # CC BY 4.0 PDFs, ATTRIBUTION.md, datasets & saved JSON/CSV results
│   └── tests/                           # 16 pytest modules (69 passing tests)
├── frontend/
│   ├── package.json
│   ├── vite.config.ts                   # /api proxy + Rollup manual chunking
│   └── src/
│       ├── api/                         # Typed fetch wrapper, SSE reader & endpoint definitions
│       ├── components/                  # AppShell, chat, comparison/source drawer, SVG graph, eval charts, UI kit
│       ├── context/                     # WorkspaceContext & health/index state
│       └── pages/                       # 7 route-split pages (Dashboard, Library, Chat, Compare, Contradictions, Graph, Eval)
└── phase0_benchmark/                    # Phase 0 512 MB memory & Gemini feasibility harness
```

---

## Roadmap

Core backend phases (Phases 1–4C, including integrity audits) and all seven frontend workspaces (Phases 2A–2D plus final bundle/accessibility polish) are complete. Remaining future improvements include:

- Adding a formal repository `LICENSE` file.
- Supporting optional public deployment (e.g., static frontend + containerized backend hosting) with rate limiting and pre-indexed demo workspaces.
- Expanding benchmark evaluation sets with paraphrased, low-lexical-overlap queries and optional LLM-judge semantic faithfulness metrics.
- Triggering live custom-workspace benchmark evaluations from the Evaluation Lab UI (currently read-only over saved `eval_corpus` artifacts and persisted `eval_runs`).
- Supporting WebGL/canvas virtualization for workspace knowledge graphs well above the 160-node interactive SVG threshold.

---

## License and Attribution

- **Repository License:** No root `LICENSE` file is currently included in this repository. Inspect repository settings or contact the author before redistributing application source code.
- **Bundled Evaluation Corpus (`CC BY 4.0`):** The five sample research papers in `backend/eval_corpus/pdfs/` are open-access ACL Anthology publications distributed under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)**. Full paper titles, authors, and official anthology links are documented in [`backend/eval_corpus/ATTRIBUTION.md`](backend/eval_corpus/ATTRIBUTION.md):
  1. `dpr_2020.pdf` — *Dense Passage Retrieval for Open-Domain Question Answering* (Karpukhin et al., EMNLP 2020)
  2. `fid_2021.pdf` — *Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering* (Izacard & Grave, EACL 2021)
  3. `prefix_tuning_2021.pdf` — *Prefix-Tuning: Optimizing Continuous Prompts for Generation* (Li & Liang, ACL-IJCNLP 2021)
  4. `incontext_ralm_2023.pdf` — *In-Context Retrieval-Augmented Language Models* (Ram et al., TACL 2023)
  5. `ragas_2024.pdf` — *RAGAs: Automated Evaluation of Retrieval Augmented Generation* (Es et al., EACL System Demonstrations 2024)
