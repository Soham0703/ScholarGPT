"""Workspace-scoped FAISS vector index with persistent chunk-ID mapping."""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from app.retrieval.embedder import normalize_vectors


@dataclass(slots=True)
class DenseSearchHit:
    """Single dense retrieval match from FAISS."""

    chunk_id: str
    score: float
    rank: int


class FaissVectorStore:
    """Manages an IndexFlatIP FAISS index and chunk_id mapping for one workspace."""

    def __init__(self, workspace_dir: Path) -> None:
        self.workspace_dir = workspace_dir
        self.index_path = workspace_dir / "index.faiss"
        self.mapping_path = workspace_dir / "chunk_ids.json"
        self.meta_path = workspace_dir / "meta.json"
        self._lock = threading.Lock()
        self._index: faiss.Index | None = None
        self._chunk_ids: list[str] = []
        self._meta: dict[str, Any] = {}

    def exists(self) -> bool:
        """Return True if persisted FAISS index and mapping files exist on disk."""
        return self.index_path.exists() and self.mapping_path.exists()

    def load(self) -> bool:
        """Load persisted FAISS index and chunk ID mapping into memory."""
        with self._lock:
            if not self.exists():
                self._index = None
                self._chunk_ids = []
                self._meta = {}
                return False
            self._index = faiss.read_index(str(self.index_path))
            self._chunk_ids = json.loads(self.mapping_path.read_text(encoding="utf-8"))
            if self.meta_path.exists():
                self._meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            else:
                self._meta = {"dim": self._index.d, "chunk_count": len(self._chunk_ids)}
            if self._index.ntotal != len(self._chunk_ids):
                raise RuntimeError(
                    f"Corrupted vector store in {self.workspace_dir}: "
                    f"FAISS ntotal={self._index.ntotal} != mapping len={len(self._chunk_ids)}"
                )
            return True

    def get_metadata(self) -> dict[str, Any]:
        """Return vector store metadata, loading from disk if needed."""
        if self._index is None and self.exists():
            self.load()
        return {
            "ready": self._index is not None and self._index.ntotal > 0,
            "vector_count": self._index.ntotal if self._index is not None else 0,
            "dim": self._meta.get("dim", self._index.d if self._index is not None else 0),
            "embedding_model": self._meta.get("embedding_model", ""),
            "updated_at": self._meta.get("updated_at"),
        }

    def existing_chunk_ids(self) -> set[str]:
        """Return the set of chunk IDs already stored in this workspace index."""
        if self._index is None and self.exists():
            self.load()
        return set(self._chunk_ids)

    def add_vectors(
        self,
        *,
        chunk_ids: list[str],
        vectors: np.ndarray,
        embedding_model: str,
        replace_existing: bool = False,
    ) -> int:
        """Add normalized vectors and persist index + mappings atomically."""
        if len(chunk_ids) != len(vectors):
            raise ValueError("chunk_ids length must match vectors row count.")
        if not chunk_ids:
            return 0

        norm_vecs = normalize_vectors(vectors)
        dim = int(norm_vecs.shape[1])

        with self._lock:
            if replace_existing or not self.exists():
                index: faiss.Index = faiss.IndexFlatIP(dim)
                existing_ids: list[str] = []
            else:
                index = faiss.read_index(str(self.index_path))
                existing_ids = json.loads(self.mapping_path.read_text(encoding="utf-8"))
                if index.d != dim:
                    raise ValueError(
                        f"Vector dimension mismatch: existing index dim={index.d}, new vectors dim={dim}. "
                        "Run with force_reindex=True to rebuild."
                    )

            seen = set(existing_ids)
            to_add_ids: list[str] = []
            to_add_rows: list[np.ndarray] = []
            for cid, vec in zip(chunk_ids, norm_vecs):
                if cid not in seen:
                    seen.add(cid)
                    to_add_ids.append(cid)
                    to_add_rows.append(vec)

            if not to_add_ids:
                self._index = index
                self._chunk_ids = existing_ids
                return 0

            batch_matrix = np.vstack(to_add_rows).astype(np.float32)
            index.add(batch_matrix)
            new_ids = existing_ids + to_add_ids
            meta = {
                "embedding_model": embedding_model,
                "dim": dim,
                "chunk_count": len(new_ids),
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            self._persist_locked(index, new_ids, meta)
            return len(to_add_ids)

    def search(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int = 20,
        allowed_chunk_ids: set[str] | None = None,
    ) -> list[DenseSearchHit]:
        """Search FAISS index by cosine similarity, optionally filtered to allowed_chunk_ids."""
        if self._index is None and not self.load():
            return []
        with self._lock:
            if self._index is None or self._index.ntotal == 0:
                return []
            q = normalize_vectors(query_vector)
            fetch_k = (
                min(self._index.ntotal, max(top_k * 5, top_k))
                if allowed_chunk_ids is not None
                else min(self._index.ntotal, top_k)
            )
            scores, indices = self._index.search(q, fetch_k)
            hits: list[DenseSearchHit] = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self._chunk_ids):
                    continue
                cid = self._chunk_ids[idx]
                if allowed_chunk_ids is not None and cid not in allowed_chunk_ids:
                    continue
                hits.append(DenseSearchHit(chunk_id=cid, score=float(score), rank=len(hits) + 1))
                if len(hits) >= top_k:
                    break
            return hits

    def _persist_locked(self, index: faiss.Index, chunk_ids: list[str], meta: dict[str, Any]) -> None:
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        tmp_idx = self.workspace_dir / "index.faiss.tmp"
        tmp_map = self.workspace_dir / "chunk_ids.json.tmp"
        tmp_meta = self.workspace_dir / "meta.json.tmp"

        faiss.write_index(index, str(tmp_idx))
        tmp_map.write_text(json.dumps(chunk_ids), encoding="utf-8")
        tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        os.replace(tmp_idx, self.index_path)
        os.replace(tmp_map, self.mapping_path)
        os.replace(tmp_meta, self.meta_path)

        self._index = index
        self._chunk_ids = chunk_ids
        self._meta = meta

    def clear(self) -> None:
        """Remove persisted FAISS files and reset in-memory index state."""
        with self._lock:
            for path in (self.index_path, self.mapping_path, self.meta_path):
                if path.exists() and path.is_file():
                    path.unlink()
            self._index = None
            self._chunk_ids = []
            self._meta = {}
