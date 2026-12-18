"""Shared pytest fixtures and minimal deterministic PDF builders."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.storage.database import Database


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_pdf_bytes(
    pages_lines: list[list[str]],
    *,
    title: str | None = None,
    author: str | None = None,
    table_grid_on_page: int | None = None,
    encrypted: bool = False,
) -> bytes:
    """Construct a valid minimal PDF 1.4 byte payload with real text and optional table lines."""
    objects: list[bytes] = []

    # 1: Catalog, 2: Pages
    page_obj_nums = []
    # Reserve object IDs: 1=Catalog, 2=Pages, 3=Font, 4=Info(optional)
    next_id = 5
    page_entries: list[tuple[int, int, bytes]] = []
    for idx, lines in enumerate(pages_lines):
        page_id = next_id
        content_id = next_id + 1
        next_id += 2
        page_obj_nums.append(page_id)

        stream_cmds = ["BT", "/F1 11 Tf", "50 750 Td", "15 TL"]
        for line in lines:
            stream_cmds.append(f"({_pdf_escape(line)}) Tj T*")
        stream_cmds.append("ET")

        if table_grid_on_page is not None and idx == table_grid_on_page:
            # Draw simple 2x2 grid lines in bottom half of page for pdfplumber detection
            stream_cmds.extend(
                [
                    "q 1 w",
                    "50 300 400 80 re S",
                    "50 340 m 450 340 l S",
                    "250 300 m 250 380 l S",
                    "Q",
                    "BT /F1 10 Tf 60 355 Td (Model) Tj 200 0 Td (Accuracy) Tj ET",
                    "BT /F1 10 Tf 60 315 Td (DPR-Base) Tj 200 0 Td (81.4) Tj ET",
                ]
            )

        content_bytes = "\n".join(stream_cmds).encode("utf-8")
        page_entries.append((page_id, content_id, content_bytes))

    kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_nums)
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {len(page_obj_nums)} >>\nendobj\n".encode("ascii"))
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")

    info_parts = []
    if title:
        info_parts.append(f"/Title ({_pdf_escape(title)})")
    if author:
        info_parts.append(f"/Author ({_pdf_escape(author)})")
    info_dict = " ".join(info_parts)
    objects.append(f"4 0 obj\n<< {info_dict} >>\nendobj\n".encode("utf-8"))

    for page_id, content_id, content_bytes in page_entries:
        objects.append(
            (
                f"{page_id} 0 obj\n"
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>\n"
                f"endobj\n"
            ).encode("ascii")
        )
        objects.append(
            (
                f"{content_id} 0 obj\n<< /Length {len(content_bytes)} >>\nstream\n".encode("ascii")
                + content_bytes
                + b"\nendstream\nendobj\n"
            )
        )

    encrypt_ref = ""
    if encrypted:
        enc_id = next_id
        next_id += 1
        objects.append(
            f"{enc_id} 0 obj\n<< /Filter /Standard /V 1 /R 2 /O (abc) /U (def) /P -4 >>\nendobj\n".encode("ascii")
        )
        encrypt_ref = f"/Encrypt {enc_id} 0 R "

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)

    xref_pos = len(out)
    total_objs = len(offsets)
    out.extend(f"xref\n0 {total_objs}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    out.extend(
        (
            f"trailer\n<< /Size {total_objs} /Root 1 0 R /Info 4 0 R {encrypt_ref}>>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(out)


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    """Provide isolated Settings pointing to temporary SQLite DB and upload directory."""
    return Settings(
        app_env="test",
        database_path=tmp_path / "test_scholargpt.db",
        upload_dir=tmp_path / "uploads",
        index_dir=tmp_path / "indexes",
        max_upload_mb=2,
        max_pages_per_pdf=10,
        min_avg_chars_per_page=15,
        chunk_size_tokens=90,
        chunk_overlap_tokens=20,
        gemini_api_key="AIzaFakeTestSecretKey1234567890",
    )


@pytest.fixture()
def db(test_settings: Settings) -> Database:
    """Provide an initialized SQLite Database instance."""
    database = Database(test_settings.resolved_database_path())
    database.init_db()
    return database


@pytest.fixture()
def client(test_settings: Settings) -> TestClient:
    """Provide FastAPI TestClient wired to temporary storage."""
    app = create_app(test_settings)
    with TestClient(app) as test_client:
        yield test_client
