"""Health check schemas."""

from __future__ import annotations

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Response payload for GET /api/health."""

    status: str
    app_name: str
    version: str
    database_ok: bool
    max_upload_mb: int
    max_pages_per_pdf: int
