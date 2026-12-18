"""PDF validation and page-by-page scientific text extraction."""

from __future__ import annotations

import gc
import hashlib
import io
from dataclasses import dataclass, field
from typing import Any

import pdfplumber
import pypdfium2 as pdfium

from app.exceptions import (
    DocumentTooLargeError,
    EmptyOrScannedDocumentError,
    EncryptedDocumentError,
    InvalidDocumentError,
)


PDF_SIGNATURE = b"%PDF-"


@dataclass(slots=True)
class ExtractedPage:
    """Extracted text and table metadata for a single PDF page."""

    page_number: int
    text: str
    used_pdfplumber_tables: bool = False


@dataclass(slots=True)
class ParsedPDFResult:
    """Complete parsed representation of a validated PDF document."""

    sha256: str
    file_size_bytes: int
    page_count: int
    title: str | None
    authors: list[str]
    pages: list[ExtractedPage] = field(default_factory=list)


def compute_sha256(data: bytes) -> str:
    """Return lowercase hexadecimal SHA-256 digest of uploaded bytes."""
    return hashlib.sha256(data).hexdigest()


def validate_pdf_bytes(data: bytes, filename: str, max_upload_bytes: int) -> None:
    """Verify non-empty PDF payload, size bound, extension, and PDF magic signature."""
    if not filename.lower().endswith(".pdf"):
        raise InvalidDocumentError("Only .pdf files are supported.")
    if not data:
        raise InvalidDocumentError("Uploaded file is empty.")
    if len(data) > max_upload_bytes:
        limit_mb = max_upload_bytes // (1024 * 1024)
        raise DocumentTooLargeError(f"Uploaded PDF exceeds maximum size limit of {limit_mb} MB.")
    if PDF_SIGNATURE not in data[:1024]:
        raise InvalidDocumentError("Invalid file signature: file does not start with a %PDF- header.")


def _should_extract_tables_with_pdfplumber(page_text: str) -> bool:
    """Heuristic deciding when selective pdfplumber table extraction adds value."""
    stripped = page_text.strip()
    if not stripped:
        return True
    if "Table " in page_text or "TABLE " in page_text or "Tab." in page_text:
        return True
    return False


def _format_tables(tables: list[list[list[str | None]]]) -> str:
    """Convert pdfplumber extracted tables into readable pipe-delimited rows."""
    formatted_tables: list[str] = []
    for table in tables:
        rows: list[str] = []
        for row in table:
            cells = [(cell or "").replace("\n", " ").strip() for cell in row]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            formatted_tables.append("\n".join(rows))
    return "\n\n".join(formatted_tables)


def parse_pdf_bytes(
    data: bytes,
    *,
    filename: str,
    max_upload_bytes: int,
    max_pages: int,
    min_avg_chars_per_page: int,
) -> ParsedPDFResult:
    """Validate and extract text page-by-page using pypdfium2 and selective pdfplumber."""
    validate_pdf_bytes(data, filename, max_upload_bytes)
    sha256 = compute_sha256(data)

    doc: pdfium.PdfDocument | None = None
    try:
        doc = pdfium.PdfDocument(data)
    except Exception as exc:  # noqa: BLE001
        msg = str(exc).lower()
        if "password" in msg or "encrypt" in msg or "security" in msg:
            raise EncryptedDocumentError("Encrypted or password-protected PDFs are not supported.") from exc
        raise InvalidDocumentError("Malformed or unreadable PDF document.") from exc

    try:
        page_count = len(doc)
        if page_count == 0:
            raise EmptyOrScannedDocumentError("Uploaded PDF contains 0 pages.")
        if page_count > max_pages:
            raise DocumentTooLargeError(
                f"PDF has {page_count} pages, exceeding the limit of {max_pages} pages."
            )

        metadata = _safe_get_metadata(doc)
        title = (metadata.get("Title") or "").strip() or None
        raw_author = (metadata.get("Author") or "").strip()
        authors = [a.strip() for a in raw_author.split(",") if a.strip()] if raw_author else []

        extracted_pages: list[ExtractedPage] = []
        table_candidate_indices: list[int] = []

        for idx in range(page_count):
            page = doc[idx]
            textpage = page.get_textpage()
            try:
                text = textpage.get_text_bounded()
            finally:
                textpage.close()
                page.close()

            extracted_pages.append(ExtractedPage(page_number=idx + 1, text=text or ""))
            if _should_extract_tables_with_pdfplumber(text or ""):
                table_candidate_indices.append(idx)
    except (EmptyOrScannedDocumentError, DocumentTooLargeError, EncryptedDocumentError):
        raise
    except Exception as exc:  # noqa: BLE001
        raise InvalidDocumentError("Failed while reading PDF pages.") from exc
    finally:
        if doc is not None:
            doc.close()

    # Selectively invoke pdfplumber only on candidate pages to recover structured tables
    if table_candidate_indices:
        try:
            with pdfplumber.open(io.BytesIO(data)) as plumber_doc:
                for idx in table_candidate_indices:
                    if idx >= len(plumber_doc.pages):
                        continue
                    plumber_page = plumber_doc.pages[idx]
                    try:
                        tables = plumber_page.extract_tables() or []
                        if tables:
                            table_block = _format_tables(tables)
                            if table_block:
                                existing = extracted_pages[idx].text.rstrip()
                                extracted_pages[idx].text = (
                                    f"{existing}\n\n[Extracted Tables]\n{table_block}"
                                    if existing
                                    else f"[Extracted Tables]\n{table_block}"
                                )
                                extracted_pages[idx].used_pdfplumber_tables = True
                    finally:
                        plumber_page.flush_cache()
        except Exception:
            # Selective table enrichment is best-effort; retain pypdfium2 text if pdfplumber fails
            pass
        finally:
            gc.collect()

    total_non_ws = sum(len("".join(p.text.split())) for p in extracted_pages)
    min_required = max(20, page_count * min_avg_chars_per_page)
    if total_non_ws < min_required:
        raise EmptyOrScannedDocumentError(
            "PDF contains insufficient extractable text and appears empty or scanned/image-only."
        )

    return ParsedPDFResult(
        sha256=sha256,
        file_size_bytes=len(data),
        page_count=page_count,
        title=title,
        authors=authors,
        pages=extracted_pages,
    )


def _safe_get_metadata(doc: pdfium.PdfDocument) -> dict[str, Any]:
    """Read PDF info dictionary defensively across pypdfium2 versions."""
    try:
        return doc.get_metadata_dict(skip_empty=True) or {}
    except Exception:  # noqa: BLE001
        return {}
