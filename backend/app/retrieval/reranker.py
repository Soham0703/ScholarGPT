"""Lightweight ONNX cross-encoder reranking using FlashRank."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

from app.retrieval.hybrid import RetrievalCandidate


logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RerankOutput:
    """Output from cross-encoder reranking including graceful degradation status."""

    candidates: list[RetrievalCandidate]
    reranked: bool
    model_name: str
    error: str | None = None


class FlashRankReranker:
    """Thread-safe FlashRank reranker that degrades gracefully if unavailable."""

    def __init__(self, model_name: str = "ms-marco-TinyBERT-L-2-v2", cache_dir: Path | None = None) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._ranker = None
        self._init_error: str | None = None
        self._lock = threading.Lock()

    def _get_ranker(self):
        if self._ranker is not None:
            return self._ranker
        if self._init_error is not None:
            return None
        with self._lock:
            if self._ranker is not None:
                return self._ranker
            if self._init_error is not None:
                return None
            try:
                from flashrank import Ranker

                kwargs: dict = {"model_name": self.model_name}
                if self.cache_dir is not None:
                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                    kwargs["cache_dir"] = str(self.cache_dir)
                logger.info("Initializing FlashRank reranker model=%s", self.model_name)
                self._ranker = Ranker(**kwargs)
                return self._ranker
            except Exception as exc:  # noqa: BLE001
                self._init_error = f"Reranker initialization failed: {type(exc).__name__}"
                logger.warning("FlashRank unavailable (%s); falling back to RRF ordering.", exc)
                return None

    def rerank(
        self,
        *,
        query: str,
        candidates: list[RetrievalCandidate],
        top_k: int = 6,
    ) -> RerankOutput:
        """Rerank candidates using cross-encoder scores while preserving provenance."""
        if not candidates:
            return RerankOutput(candidates=[], reranked=False, model_name=self.model_name)

        ranker = self._get_ranker()
        if ranker is None:
            return RerankOutput(
                candidates=candidates[:top_k],
                reranked=False,
                model_name=self.model_name,
                error=self._init_error,
            )

        try:
            from flashrank import RerankRequest

            passages = [{"id": c.chunk_id, "text": c.text} for c in candidates]
            # Serialize FlashRank inference to prevent concurrent ONNX buffer spikes
            with self._lock:
                raw_results = ranker.rerank(RerankRequest(query=query, passages=passages))

            by_id = {c.chunk_id: c for c in candidates}
            reranked_list: list[RetrievalCandidate] = []
            for rank_idx, item in enumerate(raw_results[:top_k], start=1):
                cid = str(item["id"])
                cand = by_id.get(cid)
                if cand is None:
                    continue
                cand.rerank_score = float(item["score"])
                cand.rerank_rank = rank_idx
                reranked_list.append(cand)

            return RerankOutput(
                candidates=reranked_list,
                reranked=True,
                model_name=self.model_name,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("FlashRank inference failed (%s); returning RRF order.", exc)
            return RerankOutput(
                candidates=candidates[:top_k],
                reranked=False,
                model_name=self.model_name,
                error=f"Reranker inference failed: {type(exc).__name__}",
            )
