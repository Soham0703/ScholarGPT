"""Database initialization and repository tests."""

from __future__ import annotations

from uuid import uuid4

from app.storage.database import Database
from app.storage.repositories import ChunkInput, ChunkRepository, PaperRepository, WorkspaceRepository


def test_init_db_is_repeatable_and_healthy(db: Database) -> None:
    db.init_db()
    db.init_db()
    assert db.health_check() is True


def test_workspace_paper_chunk_lifecycle_and_fk_cascade(db: Database) -> None:
    ws_repo = WorkspaceRepository(db)
    paper_repo = PaperRepository(db)
    chunk_repo = ChunkRepository(db)

    ws = ws_repo.create(name="NLP Benchmarks", description="RAG evaluation papers")
    assert ws["name"] == "NLP Benchmarks"
    assert ws["paper_count"] == 0

    paper_id = str(uuid4())
    paper_repo.create(
        paper_id=paper_id,
        workspace_id=ws["id"],
        original_filename="dpr.pdf",
        stored_filename=f"{paper_id}.pdf",
        sha256="a" * 64,
        file_size_bytes=2048,
    )
    inserted = chunk_repo.bulk_insert(
        paper_id=paper_id,
        workspace_id=ws["id"],
        chunks=[
            ChunkInput(
                chunk_index=0,
                section="Abstract",
                page_start=1,
                page_end=1,
                char_count=45,
                token_estimate=10,
                text="Dense passage retrieval improves recall.",
                injection_flagged=False,
                injection_findings=[],
            )
        ],
    )
    assert inserted == 1

    completed = paper_repo.mark_completed(
        paper_id=paper_id,
        title="Dense Passage Retrieval",
        authors=["Vladimir Karpukhin"],
        page_count=10,
        injection_flagged=False,
        injection_summary={"flagged_chunk_count": 0, "total_findings": 0},
    )
    assert completed["status"] == "completed"
    assert completed["chunk_count"] == 1
    assert completed["authors"] == ["Vladimir Karpukhin"]

    chunks = chunk_repo.list_by_paper(paper_id)
    assert len(chunks) == 1
    assert chunks[0]["page_start"] == 1
    assert chunks[0]["section"] == "Abstract"

    # Deleting workspace must cascade to papers and chunks
    with db.connection() as conn:
        conn.execute("DELETE FROM workspaces WHERE id = ?", (ws["id"],))
    assert paper_repo.get(paper_id) is None
    assert chunk_repo.list_by_paper(paper_id) == []
