"""SQLite connection management and schema initialization."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS workspaces (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS papers (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    original_filename TEXT NOT NULL,
    stored_filename TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    title TEXT,
    authors_json TEXT NOT NULL DEFAULT '[]',
    page_count INTEGER NOT NULL DEFAULT 0,
    file_size_bytes INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    error_message TEXT,
    injection_flagged INTEGER NOT NULL DEFAULT 0,
    injection_summary_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(workspace_id, sha256)
);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    section TEXT NOT NULL,
    page_start INTEGER NOT NULL,
    page_end INTEGER NOT NULL,
    char_count INTEGER NOT NULL,
    token_estimate INTEGER NOT NULL,
    text TEXT NOT NULL,
    injection_flagged INTEGER NOT NULL DEFAULT 0,
    injection_findings_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    UNIQUE(paper_id, chunk_index)
);

CREATE TABLE IF NOT EXISTS ingestion_events (
    id TEXT PRIMARY KEY,
    paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    detail TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS paper_index_status (
    paper_id TEXT PRIMARY KEY REFERENCES papers(id) ON DELETE CASCADE,
    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    embedding_model TEXT NOT NULL,
    vector_dim INTEGER NOT NULL,
    indexed_chunk_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    error_message TEXT,
    indexed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    raw_query TEXT,
    rewritten_query TEXT,
    content TEXT NOT NULL,
    provider_used TEXT NOT NULL,
    mode TEXT NOT NULL,
    citations_json TEXT NOT NULL DEFAULT '[]',
    trace_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_runs (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    dataset_name TEXT NOT NULL,
    dataset_version TEXT NOT NULL,
    split TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS paper_comparisons (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    paper_ids_json TEXT NOT NULL,
    dimensions_json TEXT NOT NULL,
    mode TEXT NOT NULL,
    provider_used TEXT NOT NULL,
    model_used TEXT NOT NULL,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS kg_nodes (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    entity_type TEXT NOT NULL,
    canonical_key TEXT NOT NULL,
    label TEXT NOT NULL,
    aliases_json TEXT NOT NULL,
    description TEXT,
    paper_id TEXT REFERENCES papers(id) ON DELETE CASCADE,
    provenance_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(workspace_id, entity_type, canonical_key)
);

CREATE TABLE IF NOT EXISTS kg_edges (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    source_node_id TEXT NOT NULL REFERENCES kg_nodes(id) ON DELETE CASCADE,
    target_node_id TEXT NOT NULL REFERENCES kg_nodes(id) ON DELETE CASCADE,
    relation_type TEXT NOT NULL,
    confidence REAL NOT NULL,
    extraction_method TEXT NOT NULL,
    rationale TEXT NOT NULL,
    provenance_json TEXT NOT NULL,
    supporting_paper_ids_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(workspace_id, source_node_id, target_node_id, relation_type)
);

CREATE TABLE IF NOT EXISTS contradiction_reports (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    paper_ids_json TEXT NOT NULL,
    candidate_count INTEGER NOT NULL,
    mode TEXT NOT NULL,
    provider_used TEXT NOT NULL,
    model_used TEXT NOT NULL,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS contradiction_candidates (
    id TEXT PRIMARY KEY,
    report_id TEXT NOT NULL REFERENCES contradiction_reports(id) ON DELETE CASCADE,
    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    paper_a_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    paper_b_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    topic TEXT NOT NULL,
    classification TEXT NOT NULL,
    confidence REAL NOT NULL,
    confidence_level TEXT NOT NULL,
    candidate_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_kg_nodes_workspace ON kg_nodes(workspace_id, entity_type);
CREATE INDEX IF NOT EXISTS idx_kg_nodes_paper ON kg_nodes(paper_id);
CREATE INDEX IF NOT EXISTS idx_kg_edges_workspace ON kg_edges(workspace_id, relation_type);
CREATE INDEX IF NOT EXISTS idx_kg_edges_source ON kg_edges(source_node_id);
CREATE INDEX IF NOT EXISTS idx_kg_edges_target ON kg_edges(target_node_id);
CREATE INDEX IF NOT EXISTS idx_contradiction_reports_ws ON contradiction_reports(workspace_id, created_at);
CREATE INDEX IF NOT EXISTS idx_contradiction_candidates_ws ON contradiction_candidates(workspace_id, classification, confidence);

CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

INSERT OR IGNORE INTO schema_meta (key, value)
VALUES ('db_instance_id', lower(hex(randomblob(8))));

CREATE TABLE IF NOT EXISTS workspace_corpus_versions (
    workspace_id TEXT PRIMARY KEY REFERENCES workspaces(id) ON DELETE CASCADE,
    version INTEGER NOT NULL DEFAULT 0
);

CREATE TRIGGER IF NOT EXISTS trg_chunks_ai
AFTER INSERT ON chunks
BEGIN
    INSERT INTO workspace_corpus_versions (workspace_id, version)
    VALUES (NEW.workspace_id, 1)
    ON CONFLICT(workspace_id) DO UPDATE SET version = version + 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_chunks_au
AFTER UPDATE ON chunks
BEGIN
    INSERT INTO workspace_corpus_versions (workspace_id, version)
    VALUES (NEW.workspace_id, 1)
    ON CONFLICT(workspace_id) DO UPDATE SET version = version + 1;
    INSERT INTO workspace_corpus_versions (workspace_id, version)
    SELECT OLD.workspace_id, 1
    WHERE OLD.workspace_id != NEW.workspace_id
    ON CONFLICT(workspace_id) DO UPDATE SET version = version + 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_chunks_ad
AFTER DELETE ON chunks
BEGIN
    INSERT INTO workspace_corpus_versions (workspace_id, version)
    SELECT OLD.workspace_id, 1
    WHERE EXISTS (SELECT 1 FROM workspaces WHERE id = OLD.workspace_id)
    ON CONFLICT(workspace_id) DO UPDATE SET version = version + 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_papers_ai
AFTER INSERT ON papers
BEGIN
    INSERT INTO workspace_corpus_versions (workspace_id, version)
    VALUES (NEW.workspace_id, 1)
    ON CONFLICT(workspace_id) DO UPDATE SET version = version + 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_papers_au
AFTER UPDATE ON papers
BEGIN
    INSERT INTO workspace_corpus_versions (workspace_id, version)
    VALUES (NEW.workspace_id, 1)
    ON CONFLICT(workspace_id) DO UPDATE SET version = version + 1;
    INSERT INTO workspace_corpus_versions (workspace_id, version)
    SELECT OLD.workspace_id, 1
    WHERE OLD.workspace_id != NEW.workspace_id
    ON CONFLICT(workspace_id) DO UPDATE SET version = version + 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_papers_ad
AFTER DELETE ON papers
BEGIN
    INSERT INTO workspace_corpus_versions (workspace_id, version)
    SELECT OLD.workspace_id, 1
    WHERE EXISTS (SELECT 1 FROM workspaces WHERE id = OLD.workspace_id)
    ON CONFLICT(workspace_id) DO UPDATE SET version = version + 1;
END;

CREATE INDEX IF NOT EXISTS idx_papers_workspace_id ON papers(workspace_id);
CREATE INDEX IF NOT EXISTS idx_papers_sha256 ON papers(sha256);
CREATE INDEX IF NOT EXISTS idx_chunks_paper_order ON chunks(paper_id, chunk_index);
CREATE INDEX IF NOT EXISTS idx_chunks_workspace_id ON chunks(workspace_id);
CREATE INDEX IF NOT EXISTS idx_ingestion_events_paper_id ON ingestion_events(paper_id);
CREATE INDEX IF NOT EXISTS idx_paper_index_workspace_id ON paper_index_status(workspace_id);
CREATE INDEX IF NOT EXISTS idx_conversations_workspace_id ON conversations(workspace_id);
CREATE INDEX IF NOT EXISTS idx_messages_conversation_id ON messages(conversation_id, created_at);
"""


class Database:
    """Thread-safe SQLite connection manager with repeatable schema initialization."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def init_db(self) -> None:
        """Create database directory, apply pragmas, and initialize schema safely."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as conn:
            conn.executescript(SCHEMA_SQL)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a configured SQLite connection inside a transaction boundary."""
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA busy_timeout = 5000;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def health_check(self) -> bool:
        """Verify SQLite database responds to a lightweight read query."""
        with self.connection() as conn:
            row = conn.execute("SELECT 1 AS ok").fetchone()
            return bool(row and row["ok"] == 1)
