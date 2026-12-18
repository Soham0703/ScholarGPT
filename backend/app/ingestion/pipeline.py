"""End-to-end document ingestion orchestrator."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.config import Settings
from app.exceptions import DuplicateDocumentError, NotFoundError, ScholarGPTError
from app.ingestion.chunker import SectionAwareChunker
from app.ingestion.pdf_parser import compute_sha256, parse_pdf_bytes, validate_pdf_bytes
from app.ingestion.sanitizer import resolve_safe_upload_path, sanitize_display_filename
from app.storage.repositories import ChunkRepository, PaperRepository, WorkspaceRepository


logger = logging.getLogger(__name__)


class IngestionPipeline:
    """Validates, stores, parses, scans, chunks, and persists uploaded PDFs."""

    def __init__(
        self,
        *,
        settings: Settings,
        workspace_repo: WorkspaceRepository,
        paper_repo: PaperRepository,
        chunk_repo: ChunkRepository,
    ) -> None:
        self.settings = settings
        self.workspace_repo = workspace_repo
        self.paper_repo = paper_repo
        self.chunk_repo = chunk_repo
        self.chunker = SectionAwareChunker(
            chunk_size_tokens=settings.chunk_size_tokens,
            chunk_overlap_tokens=settings.chunk_overlap_tokens,
        )

    def ingest_pdf(
        self,
        *,
        workspace_id: str,
        raw_filename: str | None,
        file_bytes: bytes,
    ) -> dict[str, Any]:
        """Execute full Phase 1 ingestion for an uploaded PDF."""
        workspace = self.workspace_repo.get(workspace_id)
        if not workspace:
            raise NotFoundError(f"Workspace '{workspace_id}' not found.")

        safe_filename = sanitize_display_filename(raw_filename)
        validate_pdf_bytes(file_bytes, safe_filename, self.settings.max_upload_bytes)
        sha256 = compute_sha256(file_bytes)

        existing = self.paper_repo.get_by_sha256(workspace_id, sha256)
        if existing and existing["status"] == "completed":
            raise DuplicateDocumentError(
                f"Duplicate PDF detected: already ingested as '{existing['original_filename']}'.",
                existing_paper_id=existing["id"],
            )

        paper_id = str(uuid4())
        stored_path: Path = resolve_safe_upload_path(
            self.settings.resolved_upload_dir(),
            workspace_id,
            paper_id,
        )
        stored_path.parent.mkdir(parents=True, exist_ok=True)
        stored_path.write_bytes(file_bytes)

        self.paper_repo.create(
            paper_id=paper_id,
            workspace_id=workspace_id,
            original_filename=safe_filename,
            stored_filename=stored_path.name,
            sha256=sha256,
            file_size_bytes=len(file_bytes),
            status="processing",
        )
        self.paper_repo.record_event(
            paper_id=paper_id,
            workspace_id=workspace_id,
            stage="upload_validated",
            status="ok",
            detail=f"Stored safely as {stored_path.name} ({len(file_bytes)} bytes).",
        )

        try:
            parsed = parse_pdf_bytes(
                file_bytes,
                filename=safe_filename,
                max_upload_bytes=self.settings.max_upload_bytes,
                max_pages=self.settings.max_pages_per_pdf,
                min_avg_chars_per_page=self.settings.min_avg_chars_per_page,
            )
            self.paper_repo.record_event(
                paper_id=paper_id,
                workspace_id=workspace_id,
                stage="pdf_extracted",
                status="ok",
                detail=f"Extracted {parsed.page_count} pages.",
            )

            chunks = self.chunker.chunk_pages(parsed.pages)
            if not chunks:
                raise ScholarGPTError("No chunks produced after parsing PDF.", status_code=422)

            flagged_chunks = [c for c in chunks if c.injection_flagged]
            injection_summary = {
                "flagged_chunk_count": len(flagged_chunks),
                "total_findings": sum(len(c.injection_findings) for c in flagged_chunks),
            }

            inserted = self.chunk_repo.bulk_insert(
                paper_id=paper_id,
                workspace_id=workspace_id,
                chunks=chunks,
            )
            self.paper_repo.record_event(
                paper_id=paper_id,
                workspace_id=workspace_id,
                stage="chunked_and_persisted",
                status="ok",
                detail=f"Persisted {inserted} chunks (flagged={len(flagged_chunks)}).",
            )

            inferred_title = parsed.title or Path(safe_filename).stem
            completed_paper = self.paper_repo.mark_completed(
                paper_id=paper_id,
                title=inferred_title,
                authors=parsed.authors,
                page_count=parsed.page_count,
                injection_flagged=bool(flagged_chunks),
                injection_summary=injection_summary,
            )
            self.paper_repo.record_event(
                paper_id=paper_id,
                workspace_id=workspace_id,
                stage="completed",
                status="ok",
                detail="Ingestion completed.",
            )
            logger.info(
                "Ingested paper_id=%s workspace_id=%s pages=%d chunks=%d flagged=%s",
                paper_id,
                workspace_id,
                parsed.page_count,
                inserted,
                bool(flagged_chunks),
            )
            return completed_paper
        except Exception as exc:
            self.paper_repo.mark_failed(paper_id, str(exc))
            self.paper_repo.record_event(
                paper_id=paper_id,
                workspace_id=workspace_id,
                stage="failed",
                status="error",
                detail=str(exc)[:300],
            )
            # Remove unusable raw file from disk if ingestion fails
            if stored_path.exists():
                stored_path.unlink(missing_ok=True)
            raise
