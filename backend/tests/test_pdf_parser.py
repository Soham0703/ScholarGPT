"""PDF validation, extraction, table enrichment, and failure-handling tests."""

from __future__ import annotations

import pytest

from app.exceptions import (
    DocumentTooLargeError,
    EmptyOrScannedDocumentError,
    EncryptedDocumentError,
    InvalidDocumentError,
)
from app.ingestion.pdf_parser import compute_sha256, parse_pdf_bytes
from tests.conftest import build_pdf_bytes


def test_parse_valid_multipage_pdf_preserves_pages_and_metadata() -> None:
    pdf_bytes = build_pdf_bytes(
        [
            ["Abstract", "Dense retrieval encodes queries and passages into vectors."],
            ["1. Introduction", "BM25 struggles with lexical mismatch across synonyms."],
        ],
        title="Dense Passage Retrieval",
        author="Vladimir Karpukhin, Barlas Oguz",
    )
    parsed = parse_pdf_bytes(
        pdf_bytes,
        filename="dpr.pdf",
        max_upload_bytes=2 * 1024 * 1024,
        max_pages=10,
        min_avg_chars_per_page=15,
    )
    assert parsed.sha256 == compute_sha256(pdf_bytes)
    assert parsed.page_count == 2
    assert parsed.title == "Dense Passage Retrieval"
    assert parsed.authors == ["Vladimir Karpukhin", "Barlas Oguz"]
    assert parsed.pages[0].page_number == 1
    assert "Dense retrieval encodes queries" in parsed.pages[0].text
    assert parsed.pages[1].page_number == 2
    assert "BM25 struggles" in parsed.pages[1].text


def test_selective_pdfplumber_extracts_table_on_table_page() -> None:
    pdf_bytes = build_pdf_bytes(
        [
            [
                "3. Results",
                "Table 1 reports exact match scores across Natural Questions.",
            ]
        ],
        table_grid_on_page=0,
    )
    parsed = parse_pdf_bytes(
        pdf_bytes,
        filename="results.pdf",
        max_upload_bytes=2 * 1024 * 1024,
        max_pages=10,
        min_avg_chars_per_page=15,
    )
    assert parsed.pages[0].used_pdfplumber_tables is True
    assert "[Extracted Tables]" in parsed.pages[0].text
    assert "DPR-Base" in parsed.pages[0].text


def test_rejects_non_pdf_signature_and_wrong_extension() -> None:
    with pytest.raises(InvalidDocumentError, match=r"\.pdf"):
        parse_pdf_bytes(
            b"%PDF-1.4 fake",
            filename="notes.txt",
            max_upload_bytes=1024 * 1024,
            max_pages=10,
            min_avg_chars_per_page=15,
        )

    with pytest.raises(InvalidDocumentError, match="%PDF-"):
        parse_pdf_bytes(
            b"MZ\x90\x00not a pdf executable",
            filename="payload.pdf",
            max_upload_bytes=1024 * 1024,
            max_pages=10,
            min_avg_chars_per_page=15,
        )


def test_rejects_malformed_pdf_bytes() -> None:
    with pytest.raises(InvalidDocumentError, match="Malformed"):
        parse_pdf_bytes(
            b"%PDF-1.4\ncorrupted garbage bytes without xref or root",
            filename="broken.pdf",
            max_upload_bytes=1024 * 1024,
            max_pages=10,
            min_avg_chars_per_page=15,
        )


def test_rejects_encrypted_pdf() -> None:
    enc_bytes = build_pdf_bytes(
        [["Abstract", "Secret encrypted text"]],
        encrypted=True,
    )
    with pytest.raises(EncryptedDocumentError):
        parse_pdf_bytes(
            enc_bytes,
            filename="encrypted.pdf",
            max_upload_bytes=1024 * 1024,
            max_pages=10,
            min_avg_chars_per_page=15,
        )


def test_rejects_empty_or_scanned_pdf() -> None:
    scanned_like_bytes = build_pdf_bytes([[], []])
    with pytest.raises(EmptyOrScannedDocumentError):
        parse_pdf_bytes(
            scanned_like_bytes,
            filename="scanned.pdf",
            max_upload_bytes=1024 * 1024,
            max_pages=10,
            min_avg_chars_per_page=15,
        )


def test_rejects_oversized_or_too_many_pages() -> None:
    pdf_bytes = build_pdf_bytes([["Page 1 text enough characters here"], ["Page 2 text enough characters here"]])
    with pytest.raises(DocumentTooLargeError, match="maximum size"):
        parse_pdf_bytes(
            pdf_bytes,
            filename="big.pdf",
            max_upload_bytes=100,
            max_pages=10,
            min_avg_chars_per_page=10,
        )

    with pytest.raises(DocumentTooLargeError, match="exceeding the limit"):
        parse_pdf_bytes(
            pdf_bytes,
            filename="many_pages.pdf",
            max_upload_bytes=1024 * 1024,
            max_pages=1,
            min_avg_chars_per_page=10,
        )
