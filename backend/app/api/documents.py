"""Document upload, listing, ingestion status, and chunk inspection endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, UploadFile, status

from app.api.dependencies import (
    get_app_settings,
    get_chunk_repo,
    get_database,
    get_ingestion_pipeline,
    get_knowledge_graph_service,
    get_paper_repo,
    get_workspace_repo,
)
from app.config import Settings
from app.exceptions import DocumentTooLargeError, NotFoundError
from app.ingestion.pipeline import IngestionPipeline
from app.reasoning.knowledge_graph import KnowledgeGraphService
from app.schemas.document import (
    ChunkResponse,
    IngestionEventResponse,
    PaperDetailResponse,
    PaperResponse,
)
from app.storage.database import Database
from app.storage.repositories import (
    ChunkRepository,
    ContradictionRepository,
    PaperRepository,
    WorkspaceRepository,
)


router = APIRouter(prefix="/api/workspaces/{workspace_id}/documents", tags=["documents"])


def _ensure_workspace_exists(workspace_repo: WorkspaceRepository, workspace_id: str) -> None:
    if not workspace_repo.get(workspace_id):
        raise NotFoundError(f"Workspace '{workspace_id}' not found.")


@router.post("", response_model=PaperResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    workspace_id: str,
    file: UploadFile = File(...),
    settings: Settings = Depends(get_app_settings),
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
) -> PaperResponse:
    """Upload, validate, parse, scan, chunk, and persist a scientific PDF."""
    max_bytes = settings.max_upload_bytes
    # Read at most max_bytes + 1 so oversized uploads fail fast without unbounded memory buffering
    chunks: list[bytes] = []
    total_read = 0
    try:
        while True:
            piece = await file.read(1024 * 1024)
            if not piece:
                break
            total_read += len(piece)
            if total_read > max_bytes:
                raise DocumentTooLargeError(
                    f"Uploaded PDF exceeds maximum size limit of {settings.max_upload_mb} MB."
                )
            chunks.append(piece)
    finally:
        await file.close()

    file_bytes = b"".join(chunks)
    paper = pipeline.ingest_pdf(
        workspace_id=workspace_id,
        raw_filename=file.filename,
        file_bytes=file_bytes,
    )
    return PaperResponse(**paper)


@router.get("", response_model=list[PaperResponse])
def list_documents(
    workspace_id: str,
    workspace_repo: WorkspaceRepository = Depends(get_workspace_repo),
    paper_repo: PaperRepository = Depends(get_paper_repo),
) -> list[PaperResponse]:
    """List all papers uploaded to a workspace."""
    _ensure_workspace_exists(workspace_repo, workspace_id)
    papers = paper_repo.list_by_workspace(workspace_id)
    return [PaperResponse(**p) for p in papers]


@router.get("/{paper_id}", response_model=PaperDetailResponse)
def get_document_status(
    workspace_id: str,
    paper_id: str,
    workspace_repo: WorkspaceRepository = Depends(get_workspace_repo),
    paper_repo: PaperRepository = Depends(get_paper_repo),
) -> PaperDetailResponse:
    """Retrieve ingestion metadata and chronological status events for a paper."""
    _ensure_workspace_exists(workspace_repo, workspace_id)
    paper = paper_repo.get(paper_id)
    if not paper or paper["workspace_id"] != workspace_id:
        raise NotFoundError(f"Document '{paper_id}' not found in workspace '{workspace_id}'.")

    events = [IngestionEventResponse(**ev) for ev in paper_repo.list_events(paper_id)]
    return PaperDetailResponse(**paper, events=events)


@router.get("/{paper_id}/chunks", response_model=list[ChunkResponse])
def list_document_chunks(
    workspace_id: str,
    paper_id: str,
    workspace_repo: WorkspaceRepository = Depends(get_workspace_repo),
    paper_repo: PaperRepository = Depends(get_paper_repo),
    chunk_repo: ChunkRepository = Depends(get_chunk_repo),
) -> list[ChunkResponse]:
    """List ordered, page-attributed chunks extracted from a paper."""
    _ensure_workspace_exists(workspace_repo, workspace_id)
    paper = paper_repo.get(paper_id)
    if not paper or paper["workspace_id"] != workspace_id:
        raise NotFoundError(f"Document '{paper_id}' not found in workspace '{workspace_id}'.")

    chunks = chunk_repo.list_by_paper(paper_id)
    return [ChunkResponse(**c) for c in chunks]


@router.delete("/{paper_id}", response_model=dict)
def delete_document(
    workspace_id: str,
    paper_id: str,
    settings: Settings = Depends(get_app_settings),
    db: Database = Depends(get_database),
    workspace_repo: WorkspaceRepository = Depends(get_workspace_repo),
    paper_repo: PaperRepository = Depends(get_paper_repo),
    kg_service: KnowledgeGraphService = Depends(get_knowledge_graph_service),
) -> dict[str, object]:
    """Delete an ingested paper, cascade SQLite chunks/events, and clean up workspace KG & contradiction reports."""
    _ensure_workspace_exists(workspace_repo, workspace_id)
    paper = paper_repo.get(paper_id)
    if not paper or paper["workspace_id"] != workspace_id:
        raise NotFoundError(f"Document '{paper_id}' not found in workspace '{workspace_id}'.")

    kg_cleanup = kg_service.cleanup_paper(workspace_id, paper_id)
    removed_reports = ContradictionRepository(db).cleanup_paper(workspace_id, paper_id)
    deleted = paper_repo.delete(paper_id)
    stored_path = settings.resolved_upload_dir() / workspace_id / paper["stored_filename"]
    if stored_path.exists() and stored_path.is_file():
        stored_path.unlink()

    return {
        "deleted": deleted,
        "paper_id": paper_id,
        "workspace_id": workspace_id,
        "kg_cleanup": kg_cleanup,
        "removed_contradiction_reports": removed_reports,
    }
