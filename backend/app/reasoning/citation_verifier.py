"""Deterministic verification of inline page-level citations against retrieved evidence."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.reasoning.context_builder import ContextItem


_BRACKET_RE = re.compile(r"\[([^\[\]\n]{3,180})\]")
_CITE_INNER_RE = re.compile(r"^(?P<paper>.+?),\s*pp?\.\s*(?P<start>\d+)(?:\s*[-–]\s*(?P<end>\d+))?\s*$", re.IGNORECASE)


@dataclass(slots=True)
class VerifiedCitation:
    """Validated inline citation matched to a retrieved context passage."""

    raw_citation: str
    paper_id: str
    paper_title: str
    page_start: int
    page_end: int
    chunk_id: str
    section: str


@dataclass(slots=True)
class InvalidCitation:
    """Rejected inline citation that failed verification against retrieved sources."""

    raw_citation: str
    reason: str


@dataclass(slots=True)
class CitationVerificationResult:
    """Outcome of checking all inline citations in a generated answer."""

    verified: list[VerifiedCitation] = field(default_factory=list)
    invalid: list[InvalidCitation] = field(default_factory=list)
    sanitized_text: str = ""

    @property
    def all_valid(self) -> bool:
        """Return True when no invalid citations were detected."""
        return len(self.invalid) == 0


def _normalize_title(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _match_context_item(
    paper_ref: str,
    page_start: int,
    page_end: int,
    context_items: list[ContextItem],
) -> tuple[ContextItem | None, str]:
    norm_ref = _normalize_title(paper_ref)
    if not norm_ref:
        return None, "Empty paper reference in citation."

    paper_matches: list[ContextItem] = []
    for item in context_items:
        norm_title = _normalize_title(item.paper_title)
        norm_stem = _normalize_title(item.paper_filename.rsplit(".", 1)[0])
        if (
            norm_ref == norm_title
            or norm_ref == norm_stem
            or (len(norm_ref) >= 4 and (norm_ref in norm_title or norm_title in norm_ref))
        ):
            paper_matches.append(item)

    if not paper_matches:
        return None, f"Paper '{paper_ref}' is not present in retrieved sources."

    for item in paper_matches:
        # Every cited page in [page_start..page_end] must be covered by the retrieved chunk span
        if item.page_start <= page_start and page_end <= item.page_end:
            return item, ""

    available_pages = sorted({p for item in paper_matches for p in range(item.page_start, item.page_end + 1)})
    return None, (
        f"Cited page(s) {page_start}-{page_end} not present in retrieved passages for '{paper_ref}' "
        f"(retrieved pages: {available_pages})."
    )


def verify_citations(answer_text: str, context_items: list[ContextItem]) -> CitationVerificationResult:
    """Verify every [Paper, p. X] citation against retrieved chunks and reject fabricated references."""
    verified: list[VerifiedCitation] = []
    invalid: list[InvalidCitation] = []
    seen_verified: set[tuple[str, int, int]] = set()
    invalid_raw_to_reason: dict[str, str] = {}

    for match in _BRACKET_RE.finditer(answer_text):
        inner = match.group(1).strip()
        cite_match = _CITE_INNER_RE.match(inner)
        if not cite_match:
            continue

        raw_cite = match.group(0)
        paper_ref = cite_match.group("paper").strip()
        p_start = int(cite_match.group("start"))
        p_end = int(cite_match.group("end") or p_start)
        if p_end < p_start:
            invalid.append(InvalidCitation(raw_citation=raw_cite, reason="Invalid descending page range."))
            invalid_raw_to_reason[raw_cite] = "Invalid descending page range."
            continue

        matched_item, err = _match_context_item(paper_ref, p_start, p_end, context_items)
        if matched_item is None:
            invalid.append(InvalidCitation(raw_citation=raw_cite, reason=err))
            invalid_raw_to_reason[raw_cite] = err
            continue

        key = (matched_item.chunk_id, p_start, p_end)
        if key not in seen_verified:
            seen_verified.add(key)
            verified.append(
                VerifiedCitation(
                    raw_citation=raw_cite,
                    paper_id=matched_item.paper_id,
                    paper_title=matched_item.paper_title,
                    page_start=p_start,
                    page_end=p_end,
                    chunk_id=matched_item.chunk_id,
                    section=matched_item.section,
                )
            )

    sanitized = answer_text
    for raw_cite in invalid_raw_to_reason:
        sanitized = sanitized.replace(raw_cite, "[Unverified citation removed]")

    return CitationVerificationResult(
        verified=verified,
        invalid=invalid,
        sanitized_text=sanitized,
    )
