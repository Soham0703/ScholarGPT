"""Workspace management endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status

from app.api.dependencies import get_workspace_repo
from app.exceptions import NotFoundError
from app.schemas.workspace import WorkspaceCreateRequest, WorkspaceResponse
from app.storage.repositories import WorkspaceRepository


router = APIRouter(prefix="/api/workspaces", tags=["workspaces"])


@router.post("", response_model=WorkspaceResponse, status_code=status.HTTP_201_CREATED)
def create_workspace(
    payload: WorkspaceCreateRequest,
    repo: WorkspaceRepository = Depends(get_workspace_repo),
) -> WorkspaceResponse:
    """Create a new isolated research workspace."""
    created = repo.create(name=payload.name.strip(), description=payload.description)
    return WorkspaceResponse(**created)


@router.get("", response_model=list[WorkspaceResponse])
def list_workspaces(
    repo: WorkspaceRepository = Depends(get_workspace_repo),
) -> list[WorkspaceResponse]:
    """List all research workspaces."""
    return [WorkspaceResponse(**ws) for ws in repo.list_all()]


@router.get("/{workspace_id}", response_model=WorkspaceResponse)
def get_workspace(
    workspace_id: str,
    repo: WorkspaceRepository = Depends(get_workspace_repo),
) -> WorkspaceResponse:
    """Retrieve a single workspace by ID."""
    workspace = repo.get(workspace_id)
    if not workspace:
        raise NotFoundError(f"Workspace '{workspace_id}' not found.")
    return WorkspaceResponse(**workspace)
