"""BM25 sparse keyword retrieval over workspace document chunks."""

from __future__ import annotations

import math
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from app.storage.database import Database


_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")


@dataclass(slots=True)
class SparseSearchHit:
    """Single sparse BM25 match."""

    chunk_id: str
    score: float
    rank: int


def tokenize_scientific(text: str) -> list[str]:
    """Tokenize scientific text preserving compound terms and sub-tokens."""
    lowered = text.lower()
    raw_tokens = _TOKEN_RE.findall(lowered)
    tokens: list[str] = []
    for tok in raw_tokens:
        tokens.append(tok)
        if "-" in tok or "_" in tok or "." in tok:
            parts = [p for p in re.split(r"[-_.]", tok) if p]
            if len(parts) > 1:
                tokens.extend(parts)
    return tokens


class BM25SparseStore:
    """In-memory BM25Okapi index built from persisted SQLite workspace chunks."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self._chunks = chunks
        self._chunk_ids = [c["id"] for c in chunks]
        self._paper_ids = [c["paper_id"] for c in chunks]
        tokenized = [tokenize_scientific(c["text"]) for c in chunks]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None
        # Standard Okapi IDF log((N - df + 0.5)/(df + 0.5)) is strictly <= 0 whenever N <= 2
        # for any term with df >= 1, suppressing all BM25 scores to <= 0. Use Lucene BM25
        # non-negative IDF log(1 + (N - df + 0.5)/(df + 0.5)) for N <= 2 only so tiny
        # workspaces remain searchable without altering ranking on N >= 3 corpora.
        if self._bm25 is not None and 0 < len(tokenized) <= 2 and self._bm25.idf:
            n_docs = len(tokenized)
            df_counts: dict[str, int] = {}
            for doc in self._bm25.doc_freqs:
                for word in doc:
                    df_counts[word] = df_counts.get(word, 0) + 1
            self._bm25.idf = {
                word: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                for word, df in df_counts.items()
            }

    @property
    def document_count(self) -> int:
        """Return total number of chunks in this BM25 corpus."""
        return len(self._chunk_ids)

    def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        allowed_paper_ids: set[str] | None = None,
    ) -> list[SparseSearchHit]:
        """Score query against BM25 corpus and return top_k non-zero hits."""
        if self._bm25 is None or not self._chunk_ids:
            return []
        q_tokens = tokenize_scientific(query)
        if not q_tokens:
            return []

        scores = self._bm25.get_scores(q_tokens)
        ranked_indices = np.argsort(scores)[::-1]
        hits: list[SparseSearchHit] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
                break
            if allowed_paper_ids is not None and self._paper_ids[idx] not in allowed_paper_ids:
                continue
            hits.append(
                SparseSearchHit(
                    chunk_id=self._chunk_ids[idx],
                    score=score,
                    rank=len(hits) + 1,
                )
            )
            if len(hits) >= top_k:
                break
        return hits


class BM25WorkspaceCache:
    """Thread-safe workspace-level BM25 cache with deterministic signature invalidation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._build_locks: dict[str, threading.Lock] = {}
        self._entries: dict[str, tuple[str, BM25SparseStore, dict[str, dict[str, Any]]]] = {}
        self.hits: int = 0
        self.misses: int = 0

    def _get_build_lock(self, workspace_id: str) -> threading.Lock:
        with self._lock:
            lock = self._build_locks.get(workspace_id)
            if lock is None:
                lock = threading.Lock()
                self._build_locks[workspace_id] = lock
            return lock

    @staticmethod
    def compute_corpus_signature(db: Database, workspace_id: str) -> str:
        """Read O(1) trigger-maintained corpus version and DB instance ID for a workspace."""
        with db.connection() as conn:
            row = conn.execute(
                """
                SELECT
                    COALESCE((SELECT value FROM schema_meta WHERE key = 'db_instance_id'), '') AS db_id,
                    COALESCE((SELECT version FROM workspace_corpus_versions WHERE workspace_id = ?), 0) AS corpus_ver
                """,
                (workspace_id,),
            ).fetchone()
        if row is None:
            return "default:0"
        return f"{row['db_id']}:{row['corpus_ver']}"

    def get_or_build(
        self,
        *,
        db: Database,
        workspace_id: str,
        chunks_loader: Callable[[], list[dict[str, Any]]],
    ) -> tuple[BM25SparseStore, dict[str, dict[str, Any]], bool]:
        """Return cached (BM25SparseStore, chunk_map, cache_hit) validated by corpus signature."""
        sig = self.compute_corpus_signature(db, workspace_id)
        with self._lock:
            cached = self._entries.get(workspace_id)
            if cached is not None and cached[0] == sig:
                self.hits += 1
                return cached[1], cached[2], True

        # Serialize rebuilds per workspace so concurrent requests don't stampede or overwrite newer state
        build_lock = self._get_build_lock(workspace_id)
        with build_lock:
            sig = self.compute_corpus_signature(db, workspace_id)
            with self._lock:
                cached = self._entries.get(workspace_id)
                if cached is not None and cached[0] == sig:
                    self.hits += 1
                    return cached[1], cached[2], True

            chunks = chunks_loader()
            store = BM25SparseStore(chunks)
            chunk_map = {c["id"]: c for c in chunks}
            post_sig = self.compute_corpus_signature(db, workspace_id)

            with self._lock:
                # Only cache if corpus did not mutate mid-load
                if post_sig == sig:
                    self._entries[workspace_id] = (sig, store, chunk_map)
                self.misses += 1
            return store, chunk_map, False

    def invalidate(self, workspace_id: str | None = None) -> None:
        """Explicitly invalidate cached BM25 index for a workspace or all workspaces."""
        with self._lock:
            if workspace_id is None:
                self._entries.clear()
            else:
                self._entries.pop(workspace_id, None)
