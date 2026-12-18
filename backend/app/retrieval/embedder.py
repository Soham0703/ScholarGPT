"""Local ONNX dense embedding engine using fastembed."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Protocol

import numpy as np

from app.exceptions import EmbeddingModelError


logger = logging.getLogger(__name__)


class EmbedderProtocol(Protocol):
    """Protocol for dense passage and query embedding providers."""

    model_name: str

    def embed_passages(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        """Return L2-normalized float32 embeddings of shape (len(texts), dim)."""

    def embed_query(self, query: str) -> np.ndarray:
        """Return L2-normalized float32 embedding of shape (dim,)."""


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 2D float32 array row-wise for cosine inner-product search."""
    if vectors.size == 0:
        return vectors.astype(np.float32)
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    return (arr / norms).astype(np.float32)


class FastEmbedder:
    """Thread-safe lazy wrapper around fastembed TextEmbedding (ONNX Runtime)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", cache_dir: Path | None = None) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from fastembed import TextEmbedding

                kwargs: dict = {"model_name": self.model_name}
                if self.cache_dir is not None:
                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                    kwargs["cache_dir"] = str(self.cache_dir)
                logger.info("Initializing FastEmbed model=%s", self.model_name)
                self._model = TextEmbedding(**kwargs)
                return self._model
            except Exception as exc:  # noqa: BLE001
                logger.error("Failed to initialize FastEmbed model=%s: %s", self.model_name, exc)
                raise EmbeddingModelError(
                    f"Unable to initialize embedding model '{self.model_name}'. "
                    "Ensure the model is cached locally or internet access is available."
                ) from exc

    def embed_passages(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        """Generate L2-normalized float32 embeddings for document passages in batches."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        model = self._get_model()
        try:
            embed_fn = getattr(model, "passage_embed", None) or model.embed
            vectors = list(embed_fn(texts, batch_size=batch_size))
            return normalize_vectors(np.vstack(vectors))
        except EmbeddingModelError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.error("Passage embedding inference failed: %s", exc)
            raise EmbeddingModelError("Failed while generating passage embeddings.") from exc

    def embed_query(self, query: str) -> np.ndarray:
        """Generate an L2-normalized 1D float32 embedding for a search query."""
        model = self._get_model()
        try:
            query_fn = getattr(model, "query_embed", None) or model.embed
            vectors = list(query_fn([query]))
            return normalize_vectors(np.vstack(vectors))[0]
        except EmbeddingModelError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.error("Query embedding inference failed: %s", exc)
            raise EmbeddingModelError("Failed while generating query embedding.") from exc
