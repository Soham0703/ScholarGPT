"""Workspace request and response schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


class WorkspaceCreateRequest(BaseModel):
    """Payload to create a new research workspace."""

    name: str = Field(min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=500)


class WorkspaceResponse(BaseModel):
    """Serialized workspace representation."""

    id: str
    name: str
    description: str | None
    paper_count: int = 0
    created_at: str
    updated_at: str
