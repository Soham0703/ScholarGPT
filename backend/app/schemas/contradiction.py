"""Pydantic schemas for cross-paper contradiction discovery and reporting."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.schemas.comparison import ComparedPaperMetadataSchema
from app.schemas.qa import InvalidCitationSchema, VerifiedCitationSchema


class ContradictionDiscoveryRequest(BaseModel):
    """Request payload to run contradiction discovery over workspace papers."""

    paper_ids: list[str] | None = Field(default=None, max_length=6)
    max_candidates: int = Field(default=12, ge=1, le=30)
    classification_filter: list[str] | None = None
    use_reranker: bool = True
    force_evidence_only: bool = False


class ContradictionEvidenceItemSchema(BaseModel):
    """Chunk-level evidence supporting one side of a contradiction candidate."""

    paper_id: str
    paper_title: str
    paper_filename: str
    page_start: int
    page_end: int
    section: str | None = None
    chunk_id: str
    excerpt: str
    citation: str


class ContradictionPaperClaimSchema(BaseModel):
    """Claim, methodological context, and verified citations for one paper."""

    paper_id: str
    paper_title: str
    paper_filename: str
    claim: str
    polarity: str
    datasets: list[str] = Field(default_factory=list)
    methods: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    citations_valid: bool
    claims_supported: bool
    verified_citations: list[VerifiedCitationSchema] = Field(default_factory=list)
    invalid_citations: list[InvalidCitationSchema] = Field(default_factory=list)
    evidence: list[ContradictionEvidenceItemSchema] = Field(default_factory=list)


class ContradictionCandidateSchema(BaseModel):
    """Individual classified cross-paper disagreement or contradiction report."""

    candidate_id: str
    report_id: str | None = None
    created_at: str | None = None
    topic: str
    classification: str
    confidence: float
    confidence_level: str
    confidence_methodology: str = "deterministic_heuristic_uncalibrated"
    explanation: str
    missing_information: list[str] = Field(default_factory=list)
    differences: dict[str, list[str]] = Field(default_factory=dict)
    shared_anchors: dict[str, list[str]] = Field(default_factory=dict)
    guardrail_notes: list[str] = Field(default_factory=list)
    paper_attribution_valid: bool
    paper_a: ContradictionPaperClaimSchema
    paper_b: ContradictionPaperClaimSchema


class ContradictionReportSummarySchema(BaseModel):
    """Lightweight summary record of a persisted contradiction discovery run."""

    id: str
    workspace_id: str
    paper_ids: list[str] = Field(default_factory=list)
    candidate_count: int
    mode: str
    provider_used: str
    model_used: str
    created_at: str


class ContradictionDiscoveryResponse(BaseModel):
    """Complete evidence-grounded contradiction discovery report."""

    report_id: str
    workspace_id: str
    created_at: str | None = None
    analyzed_papers: list[ComparedPaperMetadataSchema] = Field(default_factory=list)
    candidate_count: int
    classification_counts: dict[str, int] = Field(default_factory=dict)
    candidates: list[ContradictionCandidateSchema] = Field(default_factory=list)
    mode: str
    provider_used: str
    model_used: str
    fallback_reason: str | None = None
    citations_valid: bool
    paper_attribution_valid: bool
    latency_ms: float
