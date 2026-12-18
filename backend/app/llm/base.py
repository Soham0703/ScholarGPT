"""Base interfaces and exceptions for generation providers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Protocol


class LLMProviderError(Exception):
    """Base error raised by an LLM provider."""


class LLMQuotaError(LLMProviderError):
    """Raised when provider returns HTTP 429 or quota exhaustion."""


class LLMUnavailableError(LLMProviderError):
    """Raised when provider is unconfigured, unauthorized, timed out, or down."""


@dataclass(slots=True)
class LLMResult:
    """Normalized completion payload returned by an LLM provider."""

    text: str
    provider: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class LLMProviderProtocol(Protocol):
    """Protocol implemented by generation providers."""

    provider_name: str
    model_name: str

    def is_configured(self) -> bool:
        """Return True if provider credentials are configured."""

    def generate(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_output_tokens: int = 900,
    ) -> LLMResult:
        """Generate a synchronous completion."""

    def stream_generate(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_output_tokens: int = 900,
    ) -> Iterator[str]:
        """Yield generated text chunks for streaming responses."""
