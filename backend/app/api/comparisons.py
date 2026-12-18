"""Research paper comparison endpoints and persisted comparison retrieval."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from app.api.dependencies import (
    get_comparison_repo,
    get_comparison_service,
    get_workspace_repo,
)
from app.exceptions import InvalidDocumentError, NotFoundError
from app.ingestion.sanitizer import validate_identifier
from app.schemas.comparison import (
    ComparisonRequest,
    ComparisonResponse,
    ComparisonSummarySchema,
)
from app.storage.repositories import ComparisonRepository, WorkspaceRepository


router = APIRouter(prefix="/api/workspaces/{workspace_id}", tags=["comparisons"])


@router.post("/compare", response_model=ComparisonResponse)
def compare_papers(
    workspace_id: str,
    payload: ComparisonRequest,
    request: Request,
) -> ComparisonResponse:
    """Generate and persist an evidence-grounded comparison across two or more papers."""
    service = get_comparison_service(request, workspace_id)
    result = service.compare(
        workspace_id=workspace_id,
        paper_ids=payload.paper_ids,
        dimensions=payload.dimensions,
        per_paper_top_k=payload.per_paper_top_k,
        use_reranker=payload.use_reranker,
        force_evidence_only=payload.force_evidence_only,
    )
    return ComparisonResponse(**result)


@router.get("/comparisons", response_model=list[ComparisonSummarySchema])
def list_comparisons(
    workspace_id: str,
    workspace_repo: WorkspaceRepository = Depends(get_workspace_repo),
    comparison_repo: ComparisonRepository = Depends(get_comparison_repo),
) -> list[ComparisonSummarySchema]:
    """List persisted comparisons generated inside a workspace."""
    if not workspace_repo.get(workspace_id):
        raise NotFoundError(f"Workspace '{workspace_id}' not found.")
    rows = comparison_repo.list_by_workspace(workspace_id)
    return [
        ComparisonSummarySchema(
            comparison_id=r["id"],
            workspace_id=r["workspace_id"],
            paper_ids=r["paper_ids"],
            dimensions=r["dimensions"],
            mode=r["mode"],
            provider_used=r["provider_used"],
            model_used=r["model_used"],
            created_at=r["created_at"],
        )
        for r in rows
    ]


@router.get("/comparisons/{comparison_id}", response_model=ComparisonResponse)
def get_comparison(
    workspace_id: str,
    comparison_id: str,
    workspace_repo: WorkspaceRepository = Depends(get_workspace_repo),
    comparison_repo: ComparisonRepository = Depends(get_comparison_repo),
) -> ComparisonResponse:
    """Retrieve a previously persisted paper comparison report."""
    try:
        validate_identifier(comparison_id, "comparison_id")
    except ValueError as exc:
        raise InvalidDocumentError("Invalid comparison_id format.") from exc
    if not workspace_repo.get(workspace_id):
        raise NotFoundError(f"Workspace '{workspace_id}' not found.")
    row = comparison_repo.get(comparison_id)
    if not row or row["workspace_id"] != workspace_id:
        raise NotFoundError(f"Comparison '{comparison_id}' not found in workspace '{workspace_id}'.")
    return ComparisonResponse(**row["result"])
