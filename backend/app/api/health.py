"""Health check endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status

from app.api.dependencies import get_app_settings, get_database
from app.config import Settings
from app.schemas.health import HealthResponse
from app.storage.database import Database


router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    response: Response,
    settings: Settings = Depends(get_app_settings),
    db: Database = Depends(get_database),
) -> HealthResponse:
    """Verify API readiness and SQLite connectivity."""
    db_ok = False
    try:
        db_ok = db.health_check()
    except Exception:  # noqa: BLE001
        db_ok = False

    if not db_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthResponse(
        status="ok" if db_ok else "degraded",
        app_name=settings.app_name,
        version=settings.app_version,
        database_ok=db_ok,
        max_upload_mb=settings.max_upload_mb,
        max_pages_per_pdf=settings.max_pages_per_pdf,
    )
