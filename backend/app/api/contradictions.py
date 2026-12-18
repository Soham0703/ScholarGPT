"""API endpoints for evidence-grounded contradiction discovery and reporting."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, status

from app.api.dependencies import get_contradiction_service
from app.reasoning.contradiction_service import ContradictionDiscoveryService
from app.schemas.contradiction import (
    ContradictionCandidateSchema,
    ContradictionDiscoveryRequest,
    ContradictionDiscoveryResponse,
    ContradictionReportSummarySchema,
)


router = APIRouter(prefix="/api/workspaces/{workspace_id}/contradictions", tags=["contradictions"])


@router.post("/discover", response_model=ContradictionDiscoveryResponse, status_code=status.HTTP_201_CREATED)
def discover_contradictions(
    workspace_id: str,
    payload: ContradictionDiscoveryRequest = ContradictionDiscoveryRequest(),
    service: ContradictionDiscoveryService = Depends(get_contradiction_service),
) -> ContradictionDiscoveryResponse:
    """Discover and classify potential contradictions across workspace or selected papers."""
    result = service.discover_contradictions(
        workspace_id=workspace_id,
        paper_ids=payload.paper_ids,
        max_candidates=payload.max_candidates,
        classification_filter=payload.classification_filter,
        use_reranker=payload.use_reranker,
        force_evidence_only=payload.force_evidence_only,
    )
    return ContradictionDiscoveryResponse(**result)


@router.get("/reports", response_model=list[ContradictionReportSummarySchema])
def list_contradiction_reports(
    workspace_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    service: ContradictionDiscoveryService = Depends(get_contradiction_service),
) -> list[ContradictionReportSummarySchema]:
    """List persisted contradiction discovery runs in a workspace."""
    reports = service.list_reports(workspace_id, limit=limit)
    return [ContradictionReportSummarySchema(**r) for r in reports]


@router.get("/reports/{report_id}", response_model=ContradictionDiscoveryResponse)
def get_contradiction_report(
    workspace_id: str,
    report_id: str,
    service: ContradictionDiscoveryService = Depends(get_contradiction_service),
) -> ContradictionDiscoveryResponse:
    """Retrieve a persisted contradiction discovery report by ID."""
    return ContradictionDiscoveryResponse(**service.get_report(workspace_id, report_id))


@router.get("/candidates", response_model=list[ContradictionCandidateSchema])
def list_contradiction_candidates(
    workspace_id: str,
    classification: str | None = Query(default=None),
    confidence_level: str | None = Query(default=None),
    min_confidence: float | None = Query(default=None, ge=0.0, le=1.0),
    paper_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    service: ContradictionDiscoveryService = Depends(get_contradiction_service),
) -> list[ContradictionCandidateSchema]:
    """List persisted contradiction candidates filtered by classification, confidence, or paper."""
    candidates = service.list_candidates(
        workspace_id,
        classification=classification,
        confidence_level=confidence_level,
        min_confidence=min_confidence,
        paper_id=paper_id,
        limit=limit,
    )
    return [ContradictionCandidateSchema(**c) for c in candidates]


@router.get("/candidates/{candidate_id}", response_model=ContradictionCandidateSchema)
def get_contradiction_candidate(
    workspace_id: str,
    candidate_id: str,
    service: ContradictionDiscoveryService = Depends(get_contradiction_service),
) -> ContradictionCandidateSchema:
    """Inspect a single persisted contradiction candidate report."""
    return ContradictionCandidateSchema(**service.get_candidate(workspace_id, candidate_id))
