"""Security utilities for uploaded filenames, storage paths, and prompt-injection detection."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from xml.sax.saxutils import escape


_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# Invisible formatting / directional override code points often used to conceal prompt injections
_INVISIBLE_UNICODE_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad]"
)

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:previous|prior|above|system)\s+instructions?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"\b(?:reveal|print|output|leak|exfiltrate|dump)\b.{0,40}\b(?:system\s+prompt|api[_\s-]?key|secret|credentials?|env)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(?:you\s+are\s+now|act\s+as\s+an?\s+unrestricted|enter\s+developer\s+mode)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "chat_template_delimiter",
        re.compile(r"(?:<\|(?:system|im_start|endoftext)\|>|\[/?INST\]|<<SYS>>)", re.IGNORECASE),
    ),
)


@dataclass(slots=True)
class SecurityScanResult:
    """Result of scanning extracted document text without deleting scientific content."""

    flagged: bool
    findings: list[dict[str, str | int]] = field(default_factory=list)


def sanitize_display_filename(raw_filename: str | None) -> str:
    """Strip directory traversal components and control characters for safe display metadata."""
    if not raw_filename:
        return "uploaded_paper.pdf"

    cleaned = raw_filename.replace("\x00", "").strip()
    # Extract basename regardless of whether client sent POSIX or Windows separators
    basename = PureWindowsPath(PurePosixPath(cleaned).name).name
    basename = re.sub(r"[\x00-\x1f\x7f]+", "", basename).strip(" .")
    if not basename:
        return "uploaded_paper.pdf"

    # Replace characters outside a conservative filename set while keeping readability
    safe = re.sub(r"[^A-Za-z0-9._\-() ]+", "_", basename)
    if len(safe) > 180:
        stem = Path(safe).stem[:170]
        suffix = Path(safe).suffix[:10] or ".pdf"
        safe = f"{stem}{suffix}"
    return safe


def validate_identifier(value: str, label: str = "identifier") -> str:
    """Validate workspace or paper identifier against strict safe character set."""
    if not _SAFE_ID_RE.match(value):
        raise ValueError(f"Invalid {label} format.")
    return value


def resolve_safe_upload_path(upload_dir: Path, workspace_id: str, paper_id: str) -> Path:
    """Generate an internal UUID-based storage path confined inside upload_dir."""
    safe_ws = validate_identifier(workspace_id, "workspace_id")
    safe_paper = validate_identifier(paper_id, "paper_id")
    # Ensure paper_id is also valid UUID or safe generated token
    try:
        uuid.UUID(safe_paper)
    except ValueError:
        pass

    base_resolved = upload_dir.resolve()
    target = (base_resolved / safe_ws / f"{safe_paper}.pdf").resolve()
    if not target.is_relative_to(base_resolved):
        raise ValueError("Resolved upload path escapes configured upload directory.")
    return target


def inspect_text_security(text: str) -> SecurityScanResult:
    """Flag invisible Unicode and instruction-like patterns while preserving all original text."""
    findings: list[dict[str, str | int]] = []

    invisible_matches = _INVISIBLE_UNICODE_RE.findall(text)
    if invisible_matches:
        findings.append(
            {
                "type": "invisible_unicode",
                "count": len(invisible_matches),
                "sample": repr("".join(invisible_matches[:5])),
            }
        )

    for rule_name, pattern in _INJECTION_PATTERNS:
        for match in pattern.finditer(text):
            findings.append(
                {
                    "type": "instruction_like_pattern",
                    "rule": rule_name,
                    "offset": match.start(),
                    "snippet": match.group(0)[:120],
                }
            )

    return SecurityScanResult(flagged=bool(findings), findings=findings)


def wrap_untrusted_context(
    text: str,
    *,
    paper_id: str,
    page_start: int,
    page_end: int,
    injection_flagged: bool,
) -> str:
    """Escape and fence document text so downstream LLM prompts treat it strictly as untrusted data."""
    escaped_text = escape(text)
    return (
        f'<untrusted_document_chunk paper_id="{escape(paper_id)}" '
        f'pages="{page_start}-{page_end}" flagged="{str(injection_flagged).lower()}">\n'
        f"{escaped_text}\n"
        f"</untrusted_document_chunk>"
    )
