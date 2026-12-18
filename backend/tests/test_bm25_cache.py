"""Tests for BM25 workspace cache hits and automatic corpus-signature invalidation."""

from __future__ import annotations

import threading
import time
from uuid import uuid4

from app.retrieval.sparse_store import BM25WorkspaceCache
from app.storage.database import Database
from app.storage.repositories import ChunkInput, ChunkRepository, PaperRepository, WorkspaceRepository


def test_bm25_cache_hits_and_invalidates_on_corpus_change(db: Database) -> None:
    ws_repo = WorkspaceRepository(db)
    paper_repo = PaperRepository(db)
    chunk_repo = ChunkRepository(db)
    cache = BM25WorkspaceCache()

    ws = ws_repo.create(name="Cache Test")
    wid = ws["id"]

    p1 = str(uuid4())
    paper_repo.create(
        paper_id=p1,
        workspace_id=wid,
        original_filename="p1.pdf",
        stored_filename=f"{p1}.pdf",
        sha256="1" * 64,
        file_size_bytes=100,
    )
    chunk_repo.bulk_insert(
        paper_id=p1,
        workspace_id=wid,
        chunks=[
            ChunkInput(
                chunk_index=0,
                section="Abstract",
                page_start=1,
                page_end=1,
                char_count=30,
                token_estimate=6,
                text="Dense passage retrieval baseline.",
                injection_flagged=False,
                injection_findings=[],
            )
        ],
    )
    paper_repo.mark_completed(
        paper_id=p1,
        title="Paper 1",
        authors=[],
        page_count=1,
        injection_flagged=False,
        injection_summary={},
    )

    loader_calls = 0

    def loader():
        nonlocal loader_calls
        loader_calls += 1
        return chunk_repo.list_by_workspace_with_papers(wid)

    # First call: miss
    store1, _, hit1 = cache.get_or_build(db=db, workspace_id=wid, chunks_loader=loader)
    assert hit1 is False
    assert loader_calls == 1
    assert store1.document_count == 1

    # Second call with unchanged corpus: hit (loader not called!)
    store2, _, hit2 = cache.get_or_build(db=db, workspace_id=wid, chunks_loader=loader)
    assert hit2 is True
    assert loader_calls == 1
    assert store2 is store1

    # Add a second completed paper -> signature changes -> cache invalidates automatically!
    p2 = str(uuid4())
    paper_repo.create(
        paper_id=p2,
        workspace_id=wid,
        original_filename="p2.pdf",
        stored_filename=f"{p2}.pdf",
        sha256="2" * 64,
        file_size_bytes=100,
    )
    chunk_repo.bulk_insert(
        paper_id=p2,
        workspace_id=wid,
        chunks=[
            ChunkInput(
                chunk_index=0,
                section="Abstract",
                page_start=1,
                page_end=1,
                char_count=35,
                token_estimate=7,
                text="Fusion-in-Decoder T5 architecture.",
                injection_flagged=False,
                injection_findings=[],
            )
        ],
    )
    paper_repo.mark_completed(
        paper_id=p2,
        title="Paper 2",
        authors=[],
        page_count=1,
        injection_flagged=False,
        injection_summary={},
    )

    store3, _, hit3 = cache.get_or_build(db=db, workspace_id=wid, chunks_loader=loader)
    assert hit3 is False
    assert loader_calls == 2
    assert store3.document_count == 2

    # Case A: Marking an existing paper as failed must invalidate the cache
    paper_repo.mark_failed(p2, "Simulated re-ingest failure")
    store4, _, hit4 = cache.get_or_build(db=db, workspace_id=wid, chunks_loader=loader)
    assert hit4 is False
    assert loader_calls == 3
    assert store4.document_count == 1

    # Case B: Deleting a paper (FK cascade deletes its chunks) must invalidate the cache
    with db.connection() as conn:
        conn.execute("DELETE FROM papers WHERE id = ?", (p1,))
    store5, _, hit5 = cache.get_or_build(db=db, workspace_id=wid, chunks_loader=loader)
    assert hit5 is False
    assert loader_calls == 4
    assert store5.document_count == 0


def test_bm25_cache_invalidates_on_direct_chunk_mutation_and_concurrent_access(db: Database) -> None:
    ws_repo = WorkspaceRepository(db)
    paper_repo = PaperRepository(db)
    chunk_repo = ChunkRepository(db)
    cache = BM25WorkspaceCache()

    ws = ws_repo.create(name="Concurrent Cache Test")
    wid = ws["id"]
    p1 = str(uuid4())
    paper_repo.create(
        paper_id=p1,
        workspace_id=wid,
        original_filename="p1.pdf",
        stored_filename=f"{p1}.pdf",
        sha256="3" * 64,
        file_size_bytes=100,
    )
    chunk_repo.bulk_insert(
        paper_id=p1,
        workspace_id=wid,
        chunks=[
            ChunkInput(
                chunk_index=0,
                section="Abstract",
                page_start=1,
                page_end=1,
                char_count=30,
                token_estimate=6,
                text="Initial baseline passage text.",
                injection_flagged=False,
                injection_findings=[],
            ),
            ChunkInput(
                chunk_index=1,
                section="Appendix",
                page_start=2,
                page_end=2,
                char_count=34,
                token_estimate=6,
                text="Unrelated appendix reference note.",
                injection_flagged=False,
                injection_findings=[],
            ),
            ChunkInput(
                chunk_index=2,
                section="Conclusion",
                page_start=3,
                page_end=3,
                char_count=32,
                token_estimate=6,
                text="Future work and summary details.",
                injection_flagged=False,
                injection_findings=[],
            ),
        ],
    )
    paper_repo.mark_completed(
        paper_id=p1,
        title="Paper 1",
        authors=[],
        page_count=1,
        injection_flagged=False,
        injection_summary={},
    )

    # Concurrent cold access should execute loader only once via per-workspace build lock
    loader_calls = 0
    call_lock = threading.Lock()

    def slow_loader():
        nonlocal loader_calls
        time.sleep(0.03)
        with call_lock:
            loader_calls += 1
        return chunk_repo.list_by_workspace_with_papers(wid)

    results = []
    threads = [
        threading.Thread(
            target=lambda: results.append(cache.get_or_build(db=db, workspace_id=wid, chunks_loader=slow_loader))
        )
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert loader_calls == 1
    assert len(results) == 4
    assert sum(1 for _, _, hit in results if not hit) == 1
    assert sum(1 for _, _, hit in results if hit) == 3

    # Direct SQL chunk text/char_count replacement without touching papers.updated_at must invalidate
    with db.connection() as conn:
        conn.execute(
            "UPDATE chunks SET text = ?, char_count = ? WHERE paper_id = ? AND chunk_index = 0",
            ("Replaced scientific passage with updated terminology.", 53, p1),
        )
    rebuilt_store, chunk_map, hit_after_update = cache.get_or_build(
        db=db,
        workspace_id=wid,
        chunks_loader=lambda: chunk_repo.list_by_workspace_with_papers(wid),
    )
    assert hit_after_update is False
    assert rebuilt_store.search("updated terminology", top_k=1)
    assert any("updated terminology" in c["text"] for c in chunk_map.values())


def test_bm25_cache_invalidates_on_same_length_text_and_metadata_mutations(db: Database) -> None:
    """Verify triggers invalidate cache even when id, created_at, and char_count stay identical."""
    ws_repo = WorkspaceRepository(db)
    paper_repo = PaperRepository(db)
    chunk_repo = ChunkRepository(db)
    cache = BM25WorkspaceCache()

    ws = ws_repo.create(name="Strict Trigger Cache Test")
    wid = ws["id"]
    p1 = str(uuid4())
    paper_repo.create(
        paper_id=p1,
        workspace_id=wid,
        original_filename="paper.pdf",
        stored_filename=f"{p1}.pdf",
        sha256="4" * 64,
        file_size_bytes=512,
    )
    original_text = "Alpha retriever uses sparse BM25 scoring."  # exactly 41 chars
    chunk_repo.bulk_insert(
        paper_id=p1,
        workspace_id=wid,
        chunks=[
            ChunkInput(
                chunk_index=0,
                section="Abstract",
                page_start=1,
                page_end=1,
                char_count=len(original_text),
                token_estimate=8,
                text=original_text,
                injection_flagged=False,
                injection_findings=[],
            ),
            ChunkInput(
                chunk_index=1,
                section="Experiments",
                page_start=2,
                page_end=2,
                char_count=35,
                token_estimate=7,
                text="Baseline evaluation on NaturalQA.",
                injection_flagged=False,
                injection_findings=[],
            ),
            ChunkInput(
                chunk_index=2,
                section="Conclusion",
                page_start=3,
                page_end=3,
                char_count=31,
                token_estimate=6,
                text="Summary of retrieval ablation.",
                injection_flagged=False,
                injection_findings=[],
            ),
        ],
    )
    paper_repo.mark_completed(
        paper_id=p1,
        title="Original Paper Title",
        authors=[],
        page_count=3,
        injection_flagged=False,
        injection_summary={},
    )

    loader = lambda: chunk_repo.list_by_workspace_with_papers(wid)  # noqa: E731
    store1, map1, hit1 = cache.get_or_build(db=db, workspace_id=wid, chunks_loader=loader)
    assert hit1 is False
    target_chunk = next(c for c in map1.values() if c["chunk_index"] == 0)
    orig_id = target_chunk["id"]
    orig_created_at = target_chunk["created_at"]
    orig_char_count = target_chunk["char_count"]

    # Case 1 & 3: Replace text with DIFFERENT text of the EXACT SAME char_count, preserving id & created_at
    same_len_text = "Omega reranker uses neural cross-entropy."  # exactly 41 chars!
    assert len(same_len_text) == len(original_text) == orig_char_count
    with db.connection() as conn:
        conn.execute(
            "UPDATE chunks SET text = ? WHERE id = ?",
            (same_len_text, orig_id),
        )
    store2, map2, hit2 = cache.get_or_build(db=db, workspace_id=wid, chunks_loader=loader)
    assert hit2 is False
    assert map2[orig_id]["id"] == orig_id
    assert map2[orig_id]["created_at"] == orig_created_at
    assert map2[orig_id]["char_count"] == orig_char_count
    assert map2[orig_id]["text"] == same_len_text
    assert store2.search("Omega reranker", top_k=1)
    assert store2.search("Alpha sparse", top_k=1) == []

    # Warm hit check
    _, _, hit2_warm = cache.get_or_build(db=db, workspace_id=wid, chunks_loader=loader)
    assert hit2_warm is True

    # Case 2a: Change chunk metadata (page_start, page_end, section) WITHOUT touching text
    with db.connection() as conn:
        conn.execute(
            "UPDATE chunks SET page_start = 7, page_end = 8, section = 'Methods' WHERE id = ?",
            (orig_id,),
        )
    _, map3, hit3 = cache.get_or_build(db=db, workspace_id=wid, chunks_loader=loader)
    assert hit3 is False
    assert map3[orig_id]["page_start"] == 7
    assert map3[orig_id]["page_end"] == 8
    assert map3[orig_id]["section"] == "Methods"

    # Case 2b: Change parent paper title metadata without touching chunks
    with db.connection() as conn:
        conn.execute(
            "UPDATE papers SET title = ? WHERE id = ?",
            ("Renamed Paper Title", p1),
        )
    _, map4, hit4 = cache.get_or_build(db=db, workspace_id=wid, chunks_loader=loader)
    assert hit4 is False
    assert map4[orig_id]["paper_title"] == "Renamed Paper Title"

    # Case 4: Direct chunk deletion must also invalidate
    with db.connection() as conn:
        conn.execute("DELETE FROM chunks WHERE id = ?", (orig_id,))
    store5, map5, hit5 = cache.get_or_build(db=db, workspace_id=wid, chunks_loader=loader)
    assert hit5 is False
    assert orig_id not in map5
    assert store5.document_count == 2
