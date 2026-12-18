"""Pydantic schemas for Grounded QA, verified citations, and conversations."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class QARequest(BaseModel):
    """Payload to ask a grounded research question in a workspace."""

    query: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = None
    paper_ids: list[str] | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)
    use_reranker: bool = True
    force_evidence_only: bool = False
    enable_multi_hop: bool | None = None
    max_hops: int | None = Field(default=None, ge=1, le=2)


class VerifiedCitationSchema(BaseModel):
    """Verified inline citation anchored to a retrieved paper and page span."""

    raw_citation: str
    paper_id: str
    paper_title: str
    page_start: int
    page_end: int
    chunk_id: str
    section: str


class InvalidCitationSchema(BaseModel):
    """Fabricated or out-of-range citation detected by verification."""

    raw_citation: str
    reason: str


class ContextEvidenceSchema(BaseModel):
    """Passage included in the untrusted context sent to generation / Evidence-Only mode."""

    source_id: str
    chunk_id: str
    paper_id: str
    paper_title: str
    section: str
    page_start: int
    page_end: int
    text: str
    injection_flagged: bool
    rrf_score: float
    rerank_score: float | None = None
    hop_number: int = 1
    hop_numbers: list[int] = Field(default_factory=lambda: [1])
    subquery: str | None = None
    matched_subqueries: list[str] = Field(default_factory=list)


class QAResponse(BaseModel):
    """Complete Grounded QA response with citations, evidence passages, and retrieval trace."""

    conversation_id: str
    raw_query: str
    rewritten_query: str
    rewrite_method: str
    answer: str
    mode: str
    provider_used: str
    model_used: str
    fallback_reason: str | None = None
    abstention_reason: str | None = None
    multi_hop_used: bool = False
    coverage_status: str = "complete"
    citations_valid: bool
    verified_citations: list[VerifiedCitationSchema] = Field(default_factory=list)
    invalid_citations: list[InvalidCitationSchema] = Field(default_factory=list)
    evidence: list[ContextEvidenceSchema] = Field(default_factory=list)
    trace: dict[str, Any] = Field(default_factory=dict)


class ConversationSummarySchema(BaseModel):
    """Metadata summary for a research conversation."""

    id: str
    workspace_id: str
    title: str
    created_at: str
    updated_at: str


class ConversationMessageSchema(BaseModel):
    """Persisted turn inside a conversation."""

    id: str
    conversation_id: str
    role: str
    raw_query: str | None = None
    rewritten_query: str | None = None
    content: str
    provider_used: str
    mode: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    trace: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class ConversationDetailSchema(ConversationSummarySchema):
    """Conversation metadata with chronological messages."""

    messages: list[ConversationMessageSchema] = Field(default_factory=list)
