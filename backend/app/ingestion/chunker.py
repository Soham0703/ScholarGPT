"""Section-aware document chunking preserving page ranges and security flags."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.ingestion.pdf_parser import ExtractedPage
from app.ingestion.sanitizer import inspect_text_security
from app.storage.repositories import ChunkInput


_NUMBERED_HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+){0,2}\.?|[A-Z]\.\d*\.?)\s+[A-Z][A-Za-z0-9 ,:\-()/]{2,80}$"
)

_STANDARD_HEADINGS = {
    "abstract",
    "introduction",
    "background",
    "related work",
    "methodology",
    "method",
    "methods",
    "approach",
    "model",
    "experimental setup",
    "experiments",
    "evaluation",
    "results",
    "discussion",
    "limitations",
    "conclusion",
    "conclusions",
    "future work",
    "acknowledgments",
    "acknowledgements",
    "references",
    "appendix",
}


@dataclass(slots=True)
class _PageSegment:
    section: str
    page_number: int
    text: str


def estimate_tokens(text: str) -> int:
    """Estimate token count cleanly without external tokenizer overhead."""
    words = text.split()
    return max(1, int(len(words) * 1.3)) if words else 0


def detect_section_heading(line: str) -> str | None:
    """Return normalized section heading if line reliably matches a scientific heading."""
    candidate = " ".join(line.strip().split())
    if not candidate or len(candidate) > 90 or candidate.endswith("."):
        return None

    lowered = candidate.lower().rstrip(":")
    if lowered in _STANDARD_HEADINGS:
        return candidate.rstrip(":")
    if _NUMBERED_HEADING_RE.match(candidate):
        return candidate
    return None


def _split_into_section_segments(pages: list[ExtractedPage]) -> list[_PageSegment]:
    """Split pages into ordered section-tagged text blocks preserving exact page numbers."""
    segments: list[_PageSegment] = []
    current_section = "Preamble"

    for page in pages:
        buffer: list[str] = []
        for raw_line in page.text.splitlines():
            heading = detect_section_heading(raw_line)
            if heading is not None:
                if buffer:
                    text = "\n".join(buffer).strip()
                    if text:
                        segments.append(
                            _PageSegment(
                                section=current_section,
                                page_number=page.page_number,
                                text=text,
                            )
                        )
                    buffer.clear()
                current_section = heading
                buffer.append(raw_line.strip())
            else:
                buffer.append(raw_line)

        if buffer:
            text = "\n".join(buffer).strip()
            if text:
                segments.append(
                    _PageSegment(
                        section=current_section,
                        page_number=page.page_number,
                        text=text,
                    )
                )
    return segments


class SectionAwareChunker:
    """Split parsed PDF pages into traceable, section- and page-bounded chunks."""

    def __init__(self, *, chunk_size_tokens: int = 380, chunk_overlap_tokens: int = 60) -> None:
        if chunk_overlap_tokens >= chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must be smaller than chunk_size_tokens.")
        self.chunk_size_tokens = chunk_size_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens

    def chunk_pages(self, pages: list[ExtractedPage]) -> list[ChunkInput]:
        """Build ordered ChunkInput objects from extracted PDF pages."""
        segments = _split_into_section_segments(pages)
        if not segments:
            return []

        # Group contiguous segments sharing the same section so chunks respect section boundaries
        section_groups: list[tuple[str, list[tuple[int, str]]]] = []
        for seg in segments:
            if section_groups and section_groups[-1][0] == seg.section:
                section_groups[-1][1].append((seg.page_number, seg.text))
            else:
                section_groups.append((seg.section, [(seg.page_number, seg.text)]))

        chunks: list[ChunkInput] = []
        # Approximate word budget corresponding to token settings (~1.3 tokens/word)
        max_words = max(20, int(self.chunk_size_tokens / 1.3))
        overlap_words = max(0, int(self.chunk_overlap_tokens / 1.3))

        for section_name, page_blocks in section_groups:
            word_stream: list[tuple[str, int]] = []
            for page_num, block_text in page_blocks:
                for word in block_text.split():
                    word_stream.append((word, page_num))

            if not word_stream:
                continue

            step = max(1, max_words - overlap_words)
            for start in range(0, len(word_stream), step):
                window = word_stream[start : start + max_words]
                if not window:
                    break
                chunk_text = " ".join(w for w, _ in window)
                page_start = window[0][1]
                page_end = window[-1][1]
                scan = inspect_text_security(chunk_text)

                chunks.append(
                    ChunkInput(
                        chunk_index=len(chunks),
                        section=section_name,
                        page_start=page_start,
                        page_end=page_end,
                        char_count=len(chunk_text),
                        token_estimate=estimate_tokens(chunk_text),
                        text=chunk_text,
                        injection_flagged=scan.flagged,
                        injection_findings=scan.findings,
                    )
                )
                if start + max_words >= len(word_stream):
                    break

        return chunks
