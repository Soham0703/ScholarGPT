"""Document, chunk, and ingestion status schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class IngestionEventResponse(BaseModel):
    """Single stage event during PDF ingestion."""

    id: str
    stage: str
    status: str
    detail: str | None = None
    created_at: str


class PaperResponse(BaseModel):
    """Serialized ingested paper summary."""

    id: str
    workspace_id: str
    original_filename: str
    stored_filename: str
    sha256: str
    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    page_count: int
    file_size_bytes: int
    status: str
    error_message: str | None = None
    injection_flagged: bool
    injection_summary: dict[str, Any] = Field(default_factory=dict)
    chunk_count: int = 0
    created_at: str
    updated_at: str


class PaperDetailResponse(PaperResponse):
    """Paper summary extended with chronological ingestion status events."""

    events: list[IngestionEventResponse] = Field(default_factory=list)


class ChunkResponse(BaseModel):
    """Serialized document chunk with page-level provenance."""

    id: str
    paper_id: str
    workspace_id: str
    chunk_index: int
    section: str
    page_start: int
    page_end: int
    char_count: int
    token_estimate: int
    text: str
    injection_flagged: bool
    injection_findings: list[dict[str, Any]] = Field(default_factory=list)
    created_at: str
