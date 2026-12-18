"""Privacy-preserving LLM router (Gemini optional -> Evidence-Only fallback only)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

from app.llm.base import LLMProviderProtocol, LLMQuotaError, LLMUnavailableError
from app.llm.evidence_only import format_evidence_only_answer
from app.reasoning.context_builder import ContextItem


@dataclass(slots=True)
class RoutedGeneration:
    """Outcome of routing grounded generation through configured LLM or Evidence-Only mode."""

    text: str
    provider_used: str
    model_used: str
    mode: str  # "grounded_llm" | "evidence_only"
    fallback_reason: str | None = None


class LLMRouter:
    """Routes generation strictly to primary Gemini (if enabled) or local Evidence-Only mode."""

    def __init__(self, primary_provider: LLMProviderProtocol | None) -> None:
        self.primary_provider = primary_provider

    def is_llm_available(self) -> bool:
        """Return True if the configured primary provider has credentials ready."""
        return bool(self.primary_provider and self.primary_provider.is_configured())

    def generate_grounded(
        self,
        *,
        query: str,
        system_instruction: str,
        user_prompt: str,
        context_items: list[ContextItem],
        force_evidence_only: bool = False,
        hop_trace: dict[str, Any] | None = None,
    ) -> RoutedGeneration:
        """Generate grounded response or degrade safely to Evidence-Only mode."""
        if force_evidence_only:
            reason = "Evidence-Only mode requested by user"
            return RoutedGeneration(
                text=format_evidence_only_answer(
                    query=query,
                    context_items=context_items,
                    fallback_reason=reason,
                    hop_trace=hop_trace,
                ),
                provider_used="evidence_only",
                model_used="extractive",
                mode="evidence_only",
                fallback_reason=reason,
            )

        if not self.is_llm_available() or self.primary_provider is None:
            reason = "Gemini API key not configured"
            return RoutedGeneration(
                text=format_evidence_only_answer(
                    query=query,
                    context_items=context_items,
                    fallback_reason=reason,
                    hop_trace=hop_trace,
                ),
                provider_used="evidence_only",
                model_used="extractive",
                mode="evidence_only",
                fallback_reason=reason,
            )

        try:
            res = self.primary_provider.generate(
                system_instruction=system_instruction,
                user_prompt=user_prompt,
            )
            return RoutedGeneration(
                text=res.text,
                provider_used=res.provider,
                model_used=res.model,
                mode="grounded_llm",
            )
        except (LLMQuotaError, LLMUnavailableError) as exc:
            reason = str(exc)
            return RoutedGeneration(
                text=format_evidence_only_answer(
                    query=query,
                    context_items=context_items,
                    fallback_reason=reason,
                    hop_trace=hop_trace,
                ),
                provider_used="evidence_only",
                model_used="extractive",
                mode="evidence_only",
                fallback_reason=reason,
            )

    def stream_grounded(
        self,
        *,
        query: str,
        system_instruction: str,
        user_prompt: str,
        context_items: list[ContextItem],
        force_evidence_only: bool = False,
        hop_trace: dict[str, Any] | None = None,
    ) -> tuple[str, str, str, str | None, Iterator[str]]:
        """Return (mode, provider_used, model_used, fallback_reason, text_iterator)."""
        if force_evidence_only or not self.is_llm_available() or self.primary_provider is None:
            reason = (
                "Evidence-Only mode requested by user"
                if force_evidence_only
                else "Gemini API key not configured"
            )
            text = format_evidence_only_answer(
                query=query,
                context_items=context_items,
                fallback_reason=reason,
                hop_trace=hop_trace,
            )
            return "evidence_only", "evidence_only", "extractive", reason, iter([text])

        # Try streaming; if initial handshake fails with quota/unavailable, fall back cleanly
        try:
            stream_iter = self.primary_provider.stream_generate(
                system_instruction=system_instruction,
                user_prompt=user_prompt,
            )
            first_chunk = next(stream_iter, None)
            if first_chunk is None:
                raise LLMUnavailableError("Gemini stream produced no output.")

            def _chained() -> Iterator[str]:
                yield first_chunk
                yield from stream_iter

            return (
                "grounded_llm",
                self.primary_provider.provider_name,
                self.primary_provider.model_name,
                None,
                _chained(),
            )
        except (LLMQuotaError, LLMUnavailableError) as exc:
            reason = str(exc)
            text = format_evidence_only_answer(
                query=query,
                context_items=context_items,
                fallback_reason=reason,
                hop_trace=hop_trace,
            )
            return "evidence_only", "evidence_only", "extractive", reason, iter([text])
