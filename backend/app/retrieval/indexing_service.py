"""Workspace indexing orchestrator connecting SQLite chunks, FastEmbed, and FAISS."""

from __future__ import annotations

import logging
from typing import Any

from app.config import Settings
from app.exceptions import NotFoundError
from app.retrieval.embedder import EmbedderProtocol
from app.retrieval.vector_store import FaissVectorStore
from app.storage.repositories import ChunkRepository, IndexStatusRepository, WorkspaceRepository


logger = logging.getLogger(__name__)


class IndexingService:
    """Indexes persisted workspace chunks into FAISS and updates SQLite index status."""

    def __init__(
        self,
        *,
        settings: Settings,
        workspace_repo: WorkspaceRepository,
        chunk_repo: ChunkRepository,
        index_status_repo: IndexStatusRepository,
        embedder: EmbedderProtocol,
    ) -> None:
        self.settings = settings
        self.workspace_repo = workspace_repo
        self.chunk_repo = chunk_repo
        self.index_status_repo = index_status_repo
        self.embedder = embedder

    def vector_store_for(self, workspace_id: str) -> FaissVectorStore:
        """Return FaissVectorStore bound to the workspace directory."""
        return FaissVectorStore(self.settings.resolved_index_dir() / workspace_id)

    def index_workspace(self, workspace_id: str, *, force_reindex: bool = False) -> dict[str, Any]:
        """Generate embeddings for unindexed workspace chunks and persist FAISS index."""
        if not self.workspace_repo.get(workspace_id):
            raise NotFoundError(f"Workspace '{workspace_id}' not found.")

        chunks = self.chunk_repo.list_by_workspace_with_papers(workspace_id)
        store = self.vector_store_for(workspace_id)
        if not chunks and force_reindex:
            store.clear()

        already_indexed = set() if force_reindex else store.existing_chunk_ids()

        pending_chunks = [c for c in chunks if c["id"] not in already_indexed]
        added_vectors = 0

        if pending_chunks:
            texts = [c["text"] for c in pending_chunks]
            chunk_ids = [c["id"] for c in pending_chunks]
            vectors = self.embedder.embed_passages(
                texts,
                batch_size=self.settings.embedding_batch_size,
            )
            vector_dim = int(vectors.shape[1])
            added_vectors = store.add_vectors(
                chunk_ids=chunk_ids,
                vectors=vectors,
                embedding_model=self.embedder.model_name,
                replace_existing=force_reindex,
            )
        else:
            meta = store.get_metadata()
            vector_dim = int(meta.get("dim", 0))

        # Update per-paper status rows accurately from current indexed chunk set
        indexed_ids = store.existing_chunk_ids()
        by_paper: dict[str, list[dict[str, Any]]] = {}
        for chunk in chunks:
            by_paper.setdefault(chunk["paper_id"], []).append(chunk)

        for paper_id, p_chunks in by_paper.items():
            indexed_count = sum(1 for c in p_chunks if c["id"] in indexed_ids)
            status = "indexed" if indexed_count == len(p_chunks) and indexed_count > 0 else "pending"
            self.index_status_repo.upsert_status(
                paper_id=paper_id,
                workspace_id=workspace_id,
                embedding_model=self.embedder.model_name,
                vector_dim=vector_dim,
                indexed_chunk_count=indexed_count,
                status=status,
            )

        logger.info(
            "Workspace indexing complete workspace_id=%s added_vectors=%d total_vectors=%d",
            workspace_id,
            added_vectors,
            len(indexed_ids),
        )
        return self.get_status(workspace_id, last_added_vectors=added_vectors)

    def get_status(self, workspace_id: str, *, last_added_vectors: int = 0) -> dict[str, Any]:
        """Return current FAISS and per-paper indexing status for a workspace."""
        if not self.workspace_repo.get(workspace_id):
            raise NotFoundError(f"Workspace '{workspace_id}' not found.")

        store = self.vector_store_for(workspace_id)
        meta = store.get_metadata()
        papers = self.index_status_repo.list_by_workspace(workspace_id)
        return {
            "workspace_id": workspace_id,
            "vector_index_ready": meta["ready"],
            "total_vectors": meta["vector_count"],
            "vector_dim": meta["dim"],
            "embedding_model": meta["embedding_model"] or self.embedder.model_name,
            "last_added_vectors": last_added_vectors,
            "papers": papers,
        }
