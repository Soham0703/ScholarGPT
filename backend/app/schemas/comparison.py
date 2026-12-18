"""Pydantic schemas for evidence-grounded multi-paper research comparisons."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.schemas.qa import (
    ContextEvidenceSchema,
    InvalidCitationSchema,
    VerifiedCitationSchema,
)


class ComparisonRequest(BaseModel):
    """Request payload to compare two or more ingested workspace papers."""

    paper_ids: list[str] = Field(min_length=2, max_length=6)
    dimensions: list[str] | None = None
    per_paper_top_k: int = Field(default=3, ge=1, le=6)
    use_reranker: bool = True
    force_evidence_only: bool = False


class ComparedPaperMetadataSchema(BaseModel):
    """Metadata identifying a paper included in a comparison."""

    paper_id: str
    paper_title: str
    paper_filename: str
    page_count: int = 0


class PaperDimensionEvidenceSchema(BaseModel):
    """Evidence and grounded findings for one paper along a single comparison dimension."""

    paper_id: str
    paper_title: str
    paper_filename: str
    status: str  # "supported" | "not_reported"
    summary: str
    missing_reason: str | None = None
    verified_citations: list[VerifiedCitationSchema] = Field(default_factory=list)
    invalid_citations: list[InvalidCitationSchema] = Field(default_factory=list)
    evidence: list[ContextEvidenceSchema] = Field(default_factory=list)


class ComparisonDimensionSchema(BaseModel):
    """Side-by-side comparison along one structured research dimension."""

    dimension_key: str
    dimension_label: str
    status: str  # "supported" | "partial" | "not_reported"
    paper_findings: list[PaperDimensionEvidenceSchema] = Field(default_factory=list)
    comparative_analysis: str
    comparative_verified_citations: list[VerifiedCitationSchema] = Field(default_factory=list)
    comparative_invalid_citations: list[InvalidCitationSchema] = Field(default_factory=list)


class ComparisonSummarySchema(BaseModel):
    """Lightweight summary record of a persisted workspace comparison."""

    comparison_id: str
    workspace_id: str
    paper_ids: list[str] = Field(default_factory=list)
    dimensions: list[str] = Field(default_factory=list)
    mode: str
    provider_used: str
    model_used: str
    created_at: str


class ComparisonResponse(BaseModel):
    """Complete evidence-grounded comparison report across selected papers."""

    comparison_id: str
    workspace_id: str
    created_at: str
    papers: list[ComparedPaperMetadataSchema] = Field(default_factory=list)
    dimensions: list[ComparisonDimensionSchema] = Field(default_factory=list)
    mode: str  # "grounded_llm" | "evidence_only"
    provider_used: str
    model_used: str
    fallback_reason: str | None = None
    citations_valid: bool
    cross_paper_attribution_valid: bool
    coverage_summary: dict[str, Any] = Field(default_factory=dict)
    trace: dict[str, Any] = Field(default_factory=dict)
