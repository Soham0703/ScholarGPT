"""Structured logging configuration with secret redaction."""

from __future__ import annotations

import logging
import re

from app.config import Settings


_SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"sk-[0-9A-Za-z\-_]{16,}"),
    re.compile(r"gsk_[0-9A-Za-z\-_]{16,}"),
)


class SecretRedactingFilter(logging.Filter):
    """Mask known secret values and API-key patterns from log records."""

    def __init__(self, secret_values: list[str | None]) -> None:
        super().__init__()
        self._secrets = [s for s in secret_values if s and len(s) >= 8]

    def _redact(self, text: str) -> str:
        redacted = text
        for secret in self._secrets:
            if secret in redacted:
                redacted = redacted.replace(secret, "[REDACTED]")
        for pattern in _SECRET_PATTERNS:
            redacted = pattern.sub("[REDACTED_KEY]", redacted)
        return redacted

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self._redact(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    self._redact(a) if isinstance(a, str) else a for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: self._redact(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


def configure_logging(settings: Settings) -> None:
    """Configure root logger with secret redaction filter."""
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    if not root_logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)

    secret_filter = SecretRedactingFilter(
        [settings.gemini_api_key, settings.groq_api_key, settings.openrouter_api_key]
    )
    for handler in root_logger.handlers:
        # Avoid stacking duplicate filters across test/lifespan reloads
        handler.filters = [f for f in handler.filters if not isinstance(f, SecretRedactingFilter)]
        handler.addFilter(secret_filter)
