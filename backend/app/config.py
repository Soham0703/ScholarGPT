"""Centralized configuration for ScholarGPT backend."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "ScholarGPT API"
    app_version: str = "0.1.0"
    app_env: str = Field(default="development")
    log_level: str = Field(default="INFO")

    # Storage paths (relative paths resolve against PROJECT_ROOT for portability)
    database_path: Path = Field(default=Path("backend/data/scholargpt.db"))
    upload_dir: Path = Field(default=Path("backend/data/uploads"))
    index_dir: Path = Field(default=Path("backend/data/indexes"))
    model_cache_dir: Path = Field(default=Path("backend/data/models"))

    # Ingestion limits
    max_upload_mb: int = Field(default=20, ge=1, le=200)
    max_pages_per_pdf: int = Field(default=100, ge=1, le=1000)
    min_avg_chars_per_page: int = Field(default=30, ge=1, le=500)

    # Chunking parameters
    chunk_size_tokens: int = Field(default=380, ge=50, le=2000)
    chunk_overlap_tokens: int = Field(default=60, ge=0, le=500)

    # Phase 2 retrieval, reranking & context parameters
    fastembed_model: str = Field(default="BAAI/bge-small-en-v1.5")
    flashrank_model: str = Field(default="ms-marco-TinyBERT-L-2-v2")
    embedding_batch_size: int = Field(default=16, ge=1, le=256)
    dense_top_k: int = Field(default=20, ge=1, le=100)
    sparse_top_k: int = Field(default=20, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1, le=500)
    hybrid_candidates_k: int = Field(default=20, ge=1, le=100)
    rerank_top_k: int = Field(default=6, ge=1, le=50)
    min_rerank_score: float = Field(default=0.05, ge=0.0, le=1.0)
    context_max_tokens: int = Field(default=2200, ge=200, le=16000)

    # Phase 4A controlled multi-hop retrieval parameters
    multi_hop_enabled: bool = Field(default=True)
    multi_hop_max_hops: int = Field(default=2, ge=1, le=2)
    multi_hop_max_subqueries: int = Field(default=3, ge=1, le=6)
    multi_hop_per_hop_top_k: int = Field(default=4, ge=1, le=15)
    multi_hop_max_total_candidates: int = Field(default=12, ge=1, le=30)
    multi_hop_timeout_seconds: float = Field(default=15.0, ge=1.0, le=60.0)

    # Optional API keys & LLM config (never logged or returned in API responses)
    gemini_api_key: str | None = Field(default=None, repr=False)
    gemini_model: str = Field(default="gemini-2.5-flash")
    gemini_timeout_seconds: float = Field(default=30.0, ge=5.0, le=120.0)
    groq_api_key: str | None = Field(default=None, repr=False)
    openrouter_api_key: str | None = Field(default=None, repr=False)

    def resolved_database_path(self) -> Path:
        """Return absolute platform-independent path to the SQLite database."""
        return (
            self.database_path
            if self.database_path.is_absolute()
            else (PROJECT_ROOT / self.database_path).resolve()
        )

    def resolved_upload_dir(self) -> Path:
        """Return absolute platform-independent path to the PDF upload directory."""
        return (
            self.upload_dir
            if self.upload_dir.is_absolute()
            else (PROJECT_ROOT / self.upload_dir).resolve()
        )

    def resolved_index_dir(self) -> Path:
        """Return absolute platform-independent path to workspace FAISS index storage."""
        return (
            self.index_dir
            if self.index_dir.is_absolute()
            else (PROJECT_ROOT / self.index_dir).resolve()
        )

    def resolved_model_cache_dir(self) -> Path:
        """Return absolute platform-independent path to local ONNX model cache."""
        return (
            self.model_cache_dir
            if self.model_cache_dir.is_absolute()
            else (PROJECT_ROOT / self.model_cache_dir).resolve()
        )

    @property
    def max_upload_bytes(self) -> int:
        """Maximum allowed PDF upload size in bytes."""
        return self.max_upload_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
