"""Context selection, deduplication, token budgeting, and untrusted-data fencing."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.ingestion.chunker import estimate_tokens
from app.ingestion.sanitizer import wrap_untrusted_context
from app.retrieval.hybrid import RetrievalCandidate


@dataclass(slots=True)
class ContextItem:
    """Selected evidence passage ready for grounded generation or Evidence-Only display."""

    source_id: str
    chunk_id: str
    paper_id: str
    paper_title: str
    paper_filename: str
    section: str
    page_start: int
    page_end: int
    text: str
    injection_flagged: bool
    rrf_score: float
    rerank_score: float | None
    dense_score: float | None
    sparse_score: float | None
    hop_number: int = 1
    hop_numbers: list[int] = field(default_factory=lambda: [1])
    subquery: str | None = None
    matched_subqueries: list[str] = field(default_factory=list)


@dataclass(slots=True)
class BuiltContext:
    """Packaged untrusted context block and structured source items."""

    items: list[ContextItem]
    formatted_context: str
    total_tokens: int
    dropped_duplicates: int
    dropped_budget: int


def _word_jaccard(a: str, b: str) -> float:
    set_a = set(a.lower().split())
    set_b = set(b.lower().split())
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


class ContextBuilder:
    """Constructs a deduplicated, token-budgeted, untrusted-fenced evidence context."""

    def __init__(self, *, max_tokens: int = 2200) -> None:
        self.max_tokens = max_tokens

    def build(self, candidates: list[RetrievalCandidate]) -> BuiltContext:
        """Select non-duplicate evidence passages within context_max_tokens."""
        selected: list[ContextItem] = []
        used_tokens = 0
        dropped_duplicates = 0
        dropped_budget = 0

        for cand in candidates:
            # Deduplicate overlapping chunks from the same paper
            is_dup = any(
                item.paper_id == cand.paper_id and _word_jaccard(item.text, cand.text) >= 0.80
                for item in selected
            )
            if is_dup:
                dropped_duplicates += 1
                continue

            chunk_tokens = estimate_tokens(cand.text) + 25  # +25 for XML wrapper & citation metadata
            if selected and (used_tokens + chunk_tokens > self.max_tokens):
                dropped_budget += 1
                continue

            source_id = f"C{len(selected) + 1}"
            selected.append(
                ContextItem(
                    source_id=source_id,
                    chunk_id=cand.chunk_id,
                    paper_id=cand.paper_id,
                    paper_title=cand.paper_title,
                    paper_filename=cand.paper_filename,
                    section=cand.section,
                    page_start=cand.page_start,
                    page_end=cand.page_end,
                    text=cand.text,
                    injection_flagged=cand.injection_flagged,
                    rrf_score=cand.rrf_score,
                    rerank_score=cand.rerank_score,
                    dense_score=cand.dense_score,
                    sparse_score=cand.sparse_score,
                    hop_number=cand.hop_number,
                    hop_numbers=list(cand.hop_numbers) if cand.hop_numbers else [cand.hop_number],
                    subquery=cand.subquery,
                    matched_subqueries=list(cand.matched_subqueries),
                )
            )
            used_tokens += chunk_tokens

        blocks: list[str] = []
        for item in selected:
            page_label = (
                f"p. {item.page_start}"
                if item.page_start == item.page_end
                else f"pp. {item.page_start}-{item.page_end}"
            )
            fenced = wrap_untrusted_context(
                item.text,
                paper_id=item.paper_id,
                page_start=item.page_start,
                page_end=item.page_end,
                injection_flagged=item.injection_flagged,
            )
            hop_tag = (
                f" | Hop: {', '.join(str(h) for h in item.hop_numbers)}"
                if item.hop_numbers
                else f" | Hop: {item.hop_number}"
            )
            blocks.append(
                f"[{item.source_id}] Paper Title: {item.paper_title} | Section: {item.section} | Pages: {page_label}{hop_tag}\n"
                f"{fenced}"
            )

        return BuiltContext(
            items=selected,
            formatted_context="\n\n".join(blocks),
            total_tokens=used_tokens,
            dropped_duplicates=dropped_duplicates,
            dropped_budget=dropped_budget,
        )
