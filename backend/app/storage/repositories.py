"""Repository layer for workspaces, papers, chunks, and ingestion events."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from app.storage.database import Database


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class ChunkInput:
    """Chunk persistence payload created during document ingestion."""

    chunk_index: int
    section: str
    page_start: int
    page_end: int
    char_count: int
    token_estimate: int
    text: str
    injection_flagged: bool
    injection_findings: list[dict[str, Any]]


class WorkspaceRepository:
    """Data access methods for research workspaces."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def create(self, name: str, description: str | None = None) -> dict[str, Any]:
        """Create and persist a new workspace."""
        now = utc_now_iso()
        workspace_id = str(uuid4())
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO workspaces (id, name, description, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (workspace_id, name, description, now, now),
            )
        return self.get(workspace_id)  # type: ignore[return-value]

    def get(self, workspace_id: str) -> dict[str, Any] | None:
        """Fetch a workspace by ID including its paper count."""
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT w.*, COUNT(p.id) AS paper_count
                FROM workspaces w
                LEFT JOIN papers p ON p.workspace_id = w.id
                WHERE w.id = ?
                GROUP BY w.id
                """,
                (workspace_id,),
            ).fetchone()
        return dict(row) if row else None

    def list_all(self) -> list[dict[str, Any]]:
        """List all workspaces ordered by creation time descending."""
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT w.*, COUNT(p.id) AS paper_count
                FROM workspaces w
                LEFT JOIN papers p ON p.workspace_id = w.id
                GROUP BY w.id
                ORDER BY w.created_at DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]


class PaperRepository:
    """Data access methods for ingested papers and ingestion audit events."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def get_by_sha256(self, workspace_id: str, sha256: str) -> dict[str, Any] | None:
        """Return an existing paper in the workspace matching the SHA-256 digest."""
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT * FROM papers
                WHERE workspace_id = ? AND sha256 = ?
                """,
                (workspace_id, sha256),
            ).fetchone()
        return self._deserialize_paper(dict(row)) if row else None

    def create(
        self,
        *,
        paper_id: str,
        workspace_id: str,
        original_filename: str,
        stored_filename: str,
        sha256: str,
        file_size_bytes: int,
        status: str = "processing",
    ) -> dict[str, Any]:
        """Insert a new paper record."""
        now = utc_now_iso()
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO papers (
                    id, workspace_id, original_filename, stored_filename, sha256,
                    file_size_bytes, status, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    paper_id,
                    workspace_id,
                    original_filename,
                    stored_filename,
                    sha256,
                    file_size_bytes,
                    status,
                    now,
                    now,
                ),
            )
        return self.get(paper_id)  # type: ignore[return-value]

    def mark_completed(
        self,
        *,
        paper_id: str,
        title: str | None,
        authors: list[str],
        page_count: int,
        injection_flagged: bool,
        injection_summary: dict[str, Any],
    ) -> dict[str, Any]:
        """Update paper metadata after successful parsing and chunking."""
        now = utc_now_iso()
        with self.db.connection() as conn:
            conn.execute(
                """
                UPDATE papers
                SET title = ?,
                    authors_json = ?,
                    page_count = ?,
                    status = 'completed',
                    error_message = NULL,
                    injection_flagged = ?,
                    injection_summary_json = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    title,
                    json.dumps(authors),
                    page_count,
                    int(injection_flagged),
                    json.dumps(injection_summary),
                    now,
                    paper_id,
                ),
            )
        return self.get(paper_id)  # type: ignore[return-value]

    def mark_failed(self, paper_id: str, error_message: str) -> None:
        """Mark paper ingestion as failed with a safe error summary."""
        now = utc_now_iso()
        with self.db.connection() as conn:
            conn.execute(
                """
                UPDATE papers
                SET status = 'failed',
                    error_message = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (error_message[:500], now, paper_id),
            )

    def get(self, paper_id: str) -> dict[str, Any] | None:
        """Fetch a single paper along with its chunk count."""
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT p.*, COUNT(c.id) AS chunk_count
                FROM papers p
                LEFT JOIN chunks c ON c.paper_id = p.id
                WHERE p.id = ?
                GROUP BY p.id
                """,
                (paper_id,),
            ).fetchone()
        return self._deserialize_paper(dict(row)) if row else None

    def list_by_workspace(self, workspace_id: str) -> list[dict[str, Any]]:
        """List all papers belonging to a workspace."""
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT p.*, COUNT(c.id) AS chunk_count
                FROM papers p
                LEFT JOIN chunks c ON c.paper_id = p.id
                WHERE p.workspace_id = ?
                GROUP BY p.id
                ORDER BY p.created_at DESC
                """,
                (workspace_id,),
            ).fetchall()
        return [self._deserialize_paper(dict(r)) for r in rows]

    def delete(self, paper_id: str) -> bool:
        """Delete a paper record and rely on foreign keys to cascade chunks/events/KG rows."""
        with self.db.connection() as conn:
            cur = conn.execute("DELETE FROM papers WHERE id = ?", (paper_id,))
        return cur.rowcount > 0

    def record_event(
        self,
        *,
        paper_id: str,
        workspace_id: str,
        stage: str,
        status: str,
        detail: str | None = None,
    ) -> None:
        """Append an ingestion status audit event."""
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO ingestion_events (id, paper_id, workspace_id, stage, status, detail, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (str(uuid4()), paper_id, workspace_id, stage, status, detail, utc_now_iso()),
            )

    def list_events(self, paper_id: str) -> list[dict[str, Any]]:
        """Return chronological ingestion events for a paper."""
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM ingestion_events
                WHERE paper_id = ?
                ORDER BY created_at ASC
                """,
                (paper_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _deserialize_paper(row: dict[str, Any]) -> dict[str, Any]:
        row["authors"] = json.loads(row.pop("authors_json", "[]"))
        row["injection_summary"] = json.loads(row.pop("injection_summary_json", "{}"))
        row["injection_flagged"] = bool(row.get("injection_flagged", 0))
        return row


class ChunkRepository:
    """Data access methods for document chunks."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def bulk_insert(
        self,
        *,
        paper_id: str,
        workspace_id: str,
        chunks: list[ChunkInput],
    ) -> int:
        """Insert all chunks for a paper inside a single transaction."""
        now = utc_now_iso()
        records = [
            (
                str(uuid4()),
                paper_id,
                workspace_id,
                chunk.chunk_index,
                chunk.section,
                chunk.page_start,
                chunk.page_end,
                chunk.char_count,
                chunk.token_estimate,
                chunk.text,
                int(chunk.injection_flagged),
                json.dumps(chunk.injection_findings),
                now,
            )
            for chunk in chunks
        ]
        with self.db.connection() as conn:
            conn.executemany(
                """
                INSERT INTO chunks (
                    id, paper_id, workspace_id, chunk_index, section,
                    page_start, page_end, char_count, token_estimate,
                    text, injection_flagged, injection_findings_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                records,
            )
        return len(records)

    def list_by_paper(self, paper_id: str) -> list[dict[str, Any]]:
        """Return ordered chunks for a paper."""
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM chunks
                WHERE paper_id = ?
                ORDER BY chunk_index ASC
                """,
                (paper_id,),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["injection_flagged"] = bool(item.get("injection_flagged", 0))
            item["injection_findings"] = json.loads(item.pop("injection_findings_json", "[]"))
            result.append(item)
        return result

    def list_by_workspace_with_papers(self, workspace_id: str) -> list[dict[str, Any]]:
        """Return all chunks in a workspace joined with parent paper title and filename."""
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT c.*, p.title AS paper_title, p.original_filename AS paper_filename
                FROM chunks c
                JOIN papers p ON p.id = c.paper_id
                WHERE c.workspace_id = ? AND p.status = 'completed'
                ORDER BY p.created_at ASC, c.chunk_index ASC
                """,
                (workspace_id,),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["injection_flagged"] = bool(item.get("injection_flagged", 0))
            item["injection_findings"] = json.loads(item.pop("injection_findings_json", "[]"))
            result.append(item)
        return result

    def get_many_with_papers(self, chunk_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Fetch chunks and paper metadata by chunk IDs."""
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        with self.db.connection() as conn:
            rows = conn.execute(
                f"""
                SELECT c.*, p.title AS paper_title, p.original_filename AS paper_filename
                FROM chunks c
                JOIN papers p ON p.id = c.paper_id
                WHERE c.id IN ({placeholders})
                """,
                chunk_ids,
            ).fetchall()
        result: dict[str, dict[str, Any]] = {}
        for row in rows:
            item = dict(row)
            item["injection_flagged"] = bool(item.get("injection_flagged", 0))
            item["injection_findings"] = json.loads(item.pop("injection_findings_json", "[]"))
            result[item["id"]] = item
        return result


class IndexStatusRepository:
    """Data access methods for per-paper vector indexing status."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def upsert_status(
        self,
        *,
        paper_id: str,
        workspace_id: str,
        embedding_model: str,
        vector_dim: int,
        indexed_chunk_count: int,
        status: str,
        error_message: str | None = None,
    ) -> None:
        """Create or update indexing status for a paper."""
        now = utc_now_iso()
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO paper_index_status (
                    paper_id, workspace_id, embedding_model, vector_dim,
                    indexed_chunk_count, status, error_message, indexed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(paper_id) DO UPDATE SET
                    embedding_model = excluded.embedding_model,
                    vector_dim = excluded.vector_dim,
                    indexed_chunk_count = excluded.indexed_chunk_count,
                    status = excluded.status,
                    error_message = excluded.error_message,
                    indexed_at = excluded.indexed_at
                """,
                (
                    paper_id,
                    workspace_id,
                    embedding_model,
                    vector_dim,
                    indexed_chunk_count,
                    status,
                    error_message,
                    now,
                ),
            )

    def list_by_workspace(self, workspace_id: str) -> list[dict[str, Any]]:
        """List indexing status joined with paper titles for a workspace."""
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT p.id AS paper_id, p.title AS paper_title, p.original_filename,
                       COALESCE(s.status, 'pending') AS status,
                       COALESCE(s.indexed_chunk_count, 0) AS indexed_chunk_count,
                       COALESCE(s.embedding_model, '') AS embedding_model,
                       COALESCE(s.vector_dim, 0) AS vector_dim,
                       s.error_message, s.indexed_at
                FROM papers p
                LEFT JOIN paper_index_status s ON s.paper_id = p.id
                WHERE p.workspace_id = ? AND p.status = 'completed'
                ORDER BY p.created_at ASC
                """,
                (workspace_id,),
            ).fetchall()
        return [dict(r) for r in rows]


class ConversationRepository:
    """Data access methods for multi-turn research conversations and messages."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def create_conversation(self, workspace_id: str, title: str) -> dict[str, Any]:
        """Create a new conversation inside a workspace."""
        now = utc_now_iso()
        conv_id = str(uuid4())
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO conversations (id, workspace_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (conv_id, workspace_id, title[:160], now, now),
            )
        return self.get_conversation(conv_id)  # type: ignore[return-value]

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        """Fetch conversation metadata by ID."""
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
        return dict(row) if row else None

    def list_by_workspace(self, workspace_id: str) -> list[dict[str, Any]]:
        """List conversations in a workspace ordered by latest activity."""
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM conversations
                WHERE workspace_id = ?
                ORDER BY updated_at DESC
                """,
                (workspace_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def add_message(
        self,
        *,
        conversation_id: str,
        workspace_id: str,
        role: str,
        content: str,
        raw_query: str | None = None,
        rewritten_query: str | None = None,
        provider_used: str = "user",
        mode: str = "user",
        citations: list[dict[str, Any]] | None = None,
        trace: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist a conversation message and bump conversation updated_at."""
        now = utc_now_iso()
        msg_id = str(uuid4())
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO messages (
                    id, conversation_id, workspace_id, role, raw_query, rewritten_query,
                    content, provider_used, mode, citations_json, trace_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg_id,
                    conversation_id,
                    workspace_id,
                    role,
                    raw_query,
                    rewritten_query,
                    content,
                    provider_used,
                    mode,
                    json.dumps(citations or []),
                    json.dumps(trace or {}),
                    now,
                ),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
        return self._get_message(msg_id)  # type: ignore[return-value]

    def list_messages(self, conversation_id: str, limit: int = 50) -> list[dict[str, Any]]:
        """Return chronological messages for a conversation."""
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (conversation_id, limit),
            ).fetchall()
        return [self._deserialize_message(dict(r)) for r in rows]

    def _get_message(self, message_id: str) -> dict[str, Any] | None:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM messages WHERE id = ?", (message_id,)).fetchone()
        return self._deserialize_message(dict(row)) if row else None

    @staticmethod
    def _deserialize_message(row: dict[str, Any]) -> dict[str, Any]:
        row["citations"] = json.loads(row.pop("citations_json", "[]"))
        row["trace"] = json.loads(row.pop("trace_json", "{}"))
        return row


class ComparisonRepository:
    """Data access methods for persisted multi-paper comparison reports."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def save(
        self,
        *,
        comparison_id: str,
        workspace_id: str,
        paper_ids: list[str],
        dimensions: list[str],
        mode: str,
        provider_used: str,
        model_used: str,
        result: dict[str, Any],
        created_at: str | None = None,
    ) -> dict[str, Any]:
        """Persist a generated paper comparison report."""
        ts = created_at or utc_now_iso()
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO paper_comparisons (
                    id, workspace_id, paper_ids_json, dimensions_json,
                    mode, provider_used, model_used, result_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    comparison_id,
                    workspace_id,
                    json.dumps(paper_ids),
                    json.dumps(dimensions),
                    mode,
                    provider_used,
                    model_used,
                    json.dumps(result),
                    ts,
                ),
            )
        return self.get(comparison_id)  # type: ignore[return-value]

    def get(self, comparison_id: str) -> dict[str, Any] | None:
        """Retrieve a persisted comparison report by ID."""
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM paper_comparisons WHERE id = ?",
                (comparison_id,),
            ).fetchone()
        return self._deserialize(dict(row)) if row else None

    def list_by_workspace(self, workspace_id: str, limit: int = 50) -> list[dict[str, Any]]:
        """List comparison summaries in a workspace ordered newest first."""
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT id, workspace_id, paper_ids_json, dimensions_json,
                       mode, provider_used, model_used, created_at
                FROM paper_comparisons
                WHERE workspace_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (workspace_id, limit),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["paper_ids"] = json.loads(item.pop("paper_ids_json", "[]"))
            item["dimensions"] = json.loads(item.pop("dimensions_json", "[]"))
            out.append(item)
        return out

    @staticmethod
    def _deserialize(row: dict[str, Any]) -> dict[str, Any]:
        row["paper_ids"] = json.loads(row.pop("paper_ids_json", "[]"))
        row["dimensions"] = json.loads(row.pop("dimensions_json", "[]"))
        row["result"] = json.loads(row.pop("result_json", "{}"))
        return row


def _dedupe_provenance(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate provenance records while preserving first-seen order."""
    seen: set[tuple[Any, ...]] = set()
    result: list[dict[str, Any]] = []
    for item in items:
        key = (
            item.get("paper_id"),
            item.get("chunk_id"),
            item.get("page_start"),
            item.get("page_end"),
            item.get("excerpt", "")[:160],
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


class KnowledgeGraphRepository:
    """Data access layer for persistent workspace-scoped knowledge graph nodes and edges."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def upsert_node(
        self,
        *,
        node_id: str,
        workspace_id: str,
        entity_type: str,
        canonical_key: str,
        label: str,
        aliases: list[str] | None = None,
        description: str | None = None,
        paper_id: str | None = None,
        provenance: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Insert or merge a workspace-scoped knowledge graph node preserving provenance."""
        now = utc_now_iso()
        aliases_list = [a for a in (aliases or []) if a]
        prov_list = _dedupe_provenance(provenance or [])
        meta_dict = metadata or {}

        with self.db.connection() as conn:
            existing = conn.execute(
                """
                SELECT * FROM kg_nodes
                WHERE workspace_id = ? AND entity_type = ? AND canonical_key = ?
                """,
                (workspace_id, entity_type, canonical_key),
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO kg_nodes (
                        id, workspace_id, entity_type, canonical_key, label,
                        aliases_json, description, paper_id, provenance_json,
                        metadata_json, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        node_id,
                        workspace_id,
                        entity_type,
                        canonical_key,
                        label,
                        json.dumps(sorted(set(aliases_list))),
                        description,
                        paper_id,
                        json.dumps(prov_list),
                        json.dumps(meta_dict),
                        now,
                        now,
                    ),
                )
                target_id = node_id
            else:
                existing_d = dict(existing)
                target_id = existing_d["id"]
                merged_aliases = sorted(
                    set(json.loads(existing_d.get("aliases_json") or "[]")) | set(aliases_list)
                )
                merged_prov = _dedupe_provenance(
                    json.loads(existing_d.get("provenance_json") or "[]") + prov_list
                )
                merged_meta = {**json.loads(existing_d.get("metadata_json") or "{}"), **meta_dict}
                merged_desc = existing_d.get("description") or description
                merged_label = existing_d["label"]
                if len(label) > len(merged_label) and len(label) <= 64:
                    merged_label = label
                conn.execute(
                    """
                    UPDATE kg_nodes
                    SET label = ?,
                        aliases_json = ?,
                        description = ?,
                        paper_id = COALESCE(paper_id, ?),
                        provenance_json = ?,
                        metadata_json = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        merged_label,
                        json.dumps(merged_aliases),
                        merged_desc,
                        paper_id,
                        json.dumps(merged_prov),
                        json.dumps(merged_meta),
                        now,
                        target_id,
                    ),
                )
        return self.get_node(workspace_id, target_id)  # type: ignore[return-value]

    def upsert_edge(
        self,
        *,
        edge_id: str,
        workspace_id: str,
        source_node_id: str,
        target_node_id: str,
        relation_type: str,
        confidence: float,
        extraction_method: str,
        rationale: str,
        provenance: list[dict[str, Any]],
        supporting_paper_ids: list[str],
    ) -> dict[str, Any]:
        """Insert or merge a workspace-scoped knowledge graph relationship."""
        now = utc_now_iso()
        prov_list = _dedupe_provenance(provenance)
        paper_ids = sorted(set(pid for pid in supporting_paper_ids if pid))
        with self.db.connection() as conn:
            existing = conn.execute(
                """
                SELECT * FROM kg_edges
                WHERE workspace_id = ?
                  AND source_node_id = ?
                  AND target_node_id = ?
                  AND relation_type = ?
                """,
                (workspace_id, source_node_id, target_node_id, relation_type),
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO kg_edges (
                        id, workspace_id, source_node_id, target_node_id, relation_type,
                        confidence, extraction_method, rationale, provenance_json,
                        supporting_paper_ids_json, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        edge_id,
                        workspace_id,
                        source_node_id,
                        target_node_id,
                        relation_type,
                        float(confidence),
                        extraction_method,
                        rationale,
                        json.dumps(prov_list),
                        json.dumps(paper_ids),
                        now,
                        now,
                    ),
                )
                target_id = edge_id
            else:
                existing_d = dict(existing)
                target_id = existing_d["id"]
                merged_prov = _dedupe_provenance(
                    json.loads(existing_d.get("provenance_json") or "[]") + prov_list
                )
                merged_pids = sorted(
                    set(json.loads(existing_d.get("supporting_paper_ids_json") or "[]")) | set(paper_ids)
                )
                merged_conf = max(float(existing_d["confidence"]), float(confidence))
                merged_rationale = existing_d["rationale"]
                if rationale and rationale not in merged_rationale and len(merged_rationale) < 400:
                    merged_rationale = f"{merged_rationale}; {rationale}"
                conn.execute(
                    """
                    UPDATE kg_edges
                    SET confidence = ?,
                        extraction_method = ?,
                        rationale = ?,
                        provenance_json = ?,
                        supporting_paper_ids_json = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        merged_conf,
                        extraction_method,
                        merged_rationale,
                        json.dumps(merged_prov),
                        json.dumps(merged_pids),
                        now,
                        target_id,
                    ),
                )
        return self.get_edge(workspace_id, target_id)  # type: ignore[return-value]

    def get_node(self, workspace_id: str, node_id: str) -> dict[str, Any] | None:
        """Fetch a single node strictly scoped to a workspace."""
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM kg_nodes WHERE workspace_id = ? AND id = ?",
                (workspace_id, node_id),
            ).fetchone()
        return self._deserialize_node(dict(row)) if row else None

    def list_nodes(
        self,
        workspace_id: str,
        *,
        entity_type: str | None = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        """List graph nodes in a workspace, optionally filtered by entity type."""
        with self.db.connection() as conn:
            if entity_type:
                rows = conn.execute(
                    """
                    SELECT * FROM kg_nodes
                    WHERE workspace_id = ? AND entity_type = ?
                    ORDER BY entity_type ASC, label ASC
                    LIMIT ?
                    """,
                    (workspace_id, entity_type, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM kg_nodes
                    WHERE workspace_id = ?
                    ORDER BY entity_type ASC, label ASC
                    LIMIT ?
                    """,
                    (workspace_id, limit),
                ).fetchall()
        return [self._deserialize_node(dict(r)) for r in rows]

    def get_edge(self, workspace_id: str, edge_id: str) -> dict[str, Any] | None:
        """Fetch a single graph edge strictly scoped to a workspace."""
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM kg_edges WHERE workspace_id = ? AND id = ?",
                (workspace_id, edge_id),
            ).fetchone()
        return self._deserialize_edge(dict(row)) if row else None

    def list_edges(
        self,
        workspace_id: str,
        *,
        relation_type: str | None = None,
        node_id: str | None = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """List graph edges in a workspace with optional relation or endpoint filtering."""
        clauses = ["workspace_id = ?"]
        params: list[Any] = [workspace_id]
        if relation_type:
            clauses.append("relation_type = ?")
            params.append(relation_type)
        if node_id:
            clauses.append("(source_node_id = ? OR target_node_id = ?)")
            params.extend([node_id, node_id])
        params.append(limit)
        sql = f"SELECT * FROM kg_edges WHERE {' AND '.join(clauses)} ORDER BY relation_type ASC, confidence DESC LIMIT ?"
        with self.db.connection() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [self._deserialize_edge(dict(r)) for r in rows]

    def delete_workspace_graph(self, workspace_id: str) -> None:
        """Remove all graph nodes and edges for a workspace."""
        with self.db.connection() as conn:
            conn.execute("DELETE FROM kg_edges WHERE workspace_id = ?", (workspace_id,))
            conn.execute("DELETE FROM kg_nodes WHERE workspace_id = ?", (workspace_id,))

    def cleanup_paper(self, workspace_id: str, paper_id: str) -> dict[str, int]:
        """Remove paper-owned nodes/edges and prune deleted-paper provenance from shared entities."""
        now = utc_now_iso()
        removed_nodes = 0
        removed_edges = 0
        with self.db.connection() as conn:
            # 1. Remove paper-owned nodes (Paper, ResearchFinding, Limitation); cascades their edges
            cur = conn.execute(
                "DELETE FROM kg_nodes WHERE workspace_id = ? AND paper_id = ?",
                (workspace_id, paper_id),
            )
            removed_nodes += cur.rowcount

            # 2. Prune deleted paper provenance from remaining edges
            edge_rows = conn.execute(
                "SELECT * FROM kg_edges WHERE workspace_id = ?",
                (workspace_id,),
            ).fetchall()
            for row in edge_rows:
                ed = dict(row)
                prov = [p for p in json.loads(ed.get("provenance_json") or "[]") if p.get("paper_id") != paper_id]
                pids = [pid for pid in json.loads(ed.get("supporting_paper_ids_json") or "[]") if pid != paper_id]
                if not prov or not pids:
                    conn.execute("DELETE FROM kg_edges WHERE id = ?", (ed["id"],))
                    removed_edges += 1
                elif len(prov) != len(json.loads(ed.get("provenance_json") or "[]")) or len(pids) != len(json.loads(ed.get("supporting_paper_ids_json") or "[]")):
                    conn.execute(
                        """
                        UPDATE kg_edges
                        SET provenance_json = ?, supporting_paper_ids_json = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (json.dumps(prov), json.dumps(pids), now, ed["id"]),
                    )

            # 3. Prune deleted paper provenance from remaining shared nodes and drop orphaned nodes
            node_rows = conn.execute(
                "SELECT * FROM kg_nodes WHERE workspace_id = ?",
                (workspace_id,),
            ).fetchall()
            for row in node_rows:
                nd = dict(row)
                orig_prov = json.loads(nd.get("provenance_json") or "[]")
                new_prov = [p for p in orig_prov if p.get("paper_id") != paper_id]
                edge_cnt = conn.execute(
                    """
                    SELECT COUNT(*) FROM kg_edges
                    WHERE workspace_id = ? AND (source_node_id = ? OR target_node_id = ?)
                    """,
                    (workspace_id, nd["id"], nd["id"]),
                ).fetchone()[0]
                if edge_cnt == 0 and not new_prov:
                    conn.execute("DELETE FROM kg_nodes WHERE id = ?", (nd["id"],))
                    removed_nodes += 1
                elif len(new_prov) != len(orig_prov):
                    conn.execute(
                        "UPDATE kg_nodes SET provenance_json = ?, updated_at = ? WHERE id = ?",
                        (json.dumps(new_prov), now, nd["id"]),
                    )
        return {"removed_nodes": removed_nodes, "removed_edges": removed_edges}

    @staticmethod
    def _deserialize_node(row: dict[str, Any]) -> dict[str, Any]:
        row["aliases"] = json.loads(row.pop("aliases_json", "[]"))
        row["provenance"] = json.loads(row.pop("provenance_json", "[]"))
        row["metadata"] = json.loads(row.pop("metadata_json", "{}"))
        return row

    @staticmethod
    def _deserialize_edge(row: dict[str, Any]) -> dict[str, Any]:
        row["provenance"] = json.loads(row.pop("provenance_json", "[]"))
        row["supporting_paper_ids"] = json.loads(row.pop("supporting_paper_ids_json", "[]"))
        return row


class ContradictionRepository:
    """Data access layer for persisted contradiction discovery reports and candidates."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def save_report(
        self,
        *,
        report_id: str,
        workspace_id: str,
        paper_ids: list[str],
        candidates: list[dict[str, Any]],
        mode: str,
        provider_used: str,
        model_used: str,
        result: dict[str, Any],
        created_at: str | None = None,
    ) -> dict[str, Any]:
        """Persist a contradiction discovery report and its normalized candidate rows."""
        ts = created_at or utc_now_iso()
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO contradiction_reports (
                    id, workspace_id, paper_ids_json, candidate_count,
                    mode, provider_used, model_used, result_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report_id,
                    workspace_id,
                    json.dumps(paper_ids),
                    len(candidates),
                    mode,
                    provider_used,
                    model_used,
                    json.dumps(result),
                    ts,
                ),
            )
            for cand in candidates:
                conn.execute(
                    """
                    INSERT INTO contradiction_candidates (
                        id, report_id, workspace_id, paper_a_id, paper_b_id,
                        topic, classification, confidence, confidence_level,
                        candidate_json, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cand["candidate_id"],
                        report_id,
                        workspace_id,
                        cand["paper_a"]["paper_id"],
                        cand["paper_b"]["paper_id"],
                        cand["topic"],
                        cand["classification"],
                        float(cand["confidence"]),
                        cand["confidence_level"],
                        json.dumps(cand),
                        ts,
                    ),
                )
        return self.get_report(workspace_id, report_id)  # type: ignore[return-value]

    def get_report(self, workspace_id: str, report_id: str) -> dict[str, Any] | None:
        """Retrieve a contradiction discovery report strictly scoped to a workspace."""
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT * FROM contradiction_reports
                WHERE workspace_id = ? AND id = ?
                """,
                (workspace_id, report_id),
            ).fetchone()
        return self._deserialize_report(dict(row)) if row else None

    def list_reports(self, workspace_id: str, limit: int = 50) -> list[dict[str, Any]]:
        """List contradiction reports for a workspace ordered newest first."""
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT id, workspace_id, paper_ids_json, candidate_count,
                       mode, provider_used, model_used, created_at
                FROM contradiction_reports
                WHERE workspace_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (workspace_id, limit),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["paper_ids"] = json.loads(item.pop("paper_ids_json", "[]"))
            out.append(item)
        return out

    def list_candidates(
        self,
        workspace_id: str,
        *,
        report_id: str | None = None,
        classification: str | None = None,
        confidence_level: str | None = None,
        min_confidence: float | None = None,
        paper_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Query persisted contradiction candidates in a workspace with optional filters."""
        clauses = ["workspace_id = ?"]
        params: list[Any] = [workspace_id]
        if report_id:
            clauses.append("report_id = ?")
            params.append(report_id)
        if classification:
            clauses.append("classification = ?")
            params.append(classification)
        if confidence_level:
            clauses.append("confidence_level = ?")
            params.append(confidence_level)
        if min_confidence is not None:
            clauses.append("confidence >= ?")
            params.append(float(min_confidence))
        if paper_id:
            clauses.append("(paper_a_id = ? OR paper_b_id = ?)")
            params.extend([paper_id, paper_id])
        params.append(limit)
        sql = (
            f"SELECT candidate_json, report_id, created_at FROM contradiction_candidates "
            f"WHERE {' AND '.join(clauses)} ORDER BY created_at DESC, confidence DESC LIMIT ?"
        )
        with self.db.connection() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            cand = json.loads(row["candidate_json"])
            cand.setdefault("report_id", row["report_id"])
            cand.setdefault("created_at", row["created_at"])
            results.append(cand)
        return results

    def get_candidate(self, workspace_id: str, candidate_id: str) -> dict[str, Any] | None:
        """Retrieve a single contradiction candidate strictly scoped to a workspace."""
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT candidate_json, report_id, created_at
                FROM contradiction_candidates
                WHERE workspace_id = ? AND id = ?
                """,
                (workspace_id, candidate_id),
            ).fetchone()
        if not row:
            return None
        cand = json.loads(row["candidate_json"])
        cand.setdefault("report_id", row["report_id"])
        cand.setdefault("created_at", row["created_at"])
        return cand

    @staticmethod
    def _deserialize_report(row: dict[str, Any]) -> dict[str, Any]:
        row["paper_ids"] = json.loads(row.pop("paper_ids_json", "[]"))
        row["result"] = json.loads(row.pop("result_json", "{}"))
        return row

    def cleanup_paper(self, workspace_id: str, paper_id: str) -> int:
        """Delete persisted contradiction reports and candidates involving a removed paper."""
        removed_reports = 0
        with self.db.connection() as conn:
            conn.execute(
                """
                DELETE FROM contradiction_candidates
                WHERE workspace_id = ? AND (paper_a_id = ? OR paper_b_id = ?)
                """,
                (workspace_id, paper_id, paper_id),
            )
            rows = conn.execute(
                "SELECT id, paper_ids_json FROM contradiction_reports WHERE workspace_id = ?",
                (workspace_id,),
            ).fetchall()
            for row in rows:
                pids = json.loads(row["paper_ids_json"] or "[]")
                if paper_id in pids:
                    conn.execute("DELETE FROM contradiction_reports WHERE id = ?", (row["id"],))
                    removed_reports += 1
        return removed_reports
