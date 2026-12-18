"""Google Gemini API free-tier provider over HTTPS."""

from __future__ import annotations

import json
import logging
from typing import Iterator

import httpx

from app.llm.base import LLMQuotaError, LLMResult, LLMUnavailableError


logger = logging.getLogger(__name__)


class GeminiProvider:
    """Optional Google Gemini API provider (free-tier compatible, no billing required)."""

    provider_name = "gemini"

    def __init__(
        self,
        *,
        api_key: str | None,
        model_name: str = "gemini-2.5-flash",
        timeout_seconds: float = 30.0,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
    ) -> None:
        self._api_key = (api_key or "").strip()
        self.model_name = model_name
        self.timeout_seconds = timeout_seconds
        self.base_url = base_url.rstrip("/")

    def is_configured(self) -> bool:
        """Return True when a non-placeholder Gemini API key is configured."""
        return bool(self._api_key) and self._api_key != "your_gemini_api_key_here"

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }

    def _build_payload(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        temperature: float,
        max_output_tokens: int,
    ) -> dict:
        return {
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_output_tokens,
            },
        }

    def generate(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_output_tokens: int = 900,
    ) -> LLMResult:
        """Call Gemini generateContent endpoint and return normalized LLMResult."""
        if not self.is_configured():
            raise LLMUnavailableError("Gemini API key is not configured.")

        url = f"{self.base_url}/models/{self.model_name}:generateContent"
        payload = self._build_payload(
            system_instruction=system_instruction,
            user_prompt=user_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )

        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(url, headers=self._headers(), json=payload)
        except httpx.TimeoutException as exc:
            raise LLMUnavailableError("Gemini API request timed out.") from exc
        except httpx.HTTPError as exc:
            raise LLMUnavailableError(f"Gemini transport error: {type(exc).__name__}") from exc

        self._raise_for_status(resp)
        data = resp.json()
        text = self._extract_text(data)
        usage = data.get("usageMetadata", {})
        return LLMResult(
            text=text,
            provider=self.provider_name,
            model=self.model_name,
            prompt_tokens=usage.get("promptTokenCount"),
            completion_tokens=usage.get("candidatesTokenCount"),
        )

    def stream_generate(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_output_tokens: int = 900,
    ) -> Iterator[str]:
        """Stream generated text fragments via Gemini SSE endpoint."""
        if not self.is_configured():
            raise LLMUnavailableError("Gemini API key is not configured.")

        url = f"{self.base_url}/models/{self.model_name}:streamGenerateContent?alt=sse"
        payload = self._build_payload(
            system_instruction=system_instruction,
            user_prompt=user_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )

        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                with client.stream("POST", url, headers=self._headers(), json=payload) as resp:
                    if resp.status_code != 200:
                        resp.read()
                        self._raise_for_status(resp)
                    for raw_line in resp.iter_lines():
                        if not raw_line or not raw_line.startswith("data:"):
                            continue
                        chunk_json = raw_line[5:].strip()
                        if not chunk_json or chunk_json == "[DONE]":
                            continue
                        parsed = json.loads(chunk_json)
                        fragment = self._extract_text(parsed, allow_empty=True)
                        if fragment:
                            yield fragment
        except (LLMQuotaError, LLMUnavailableError):
            raise
        except httpx.TimeoutException as exc:
            raise LLMUnavailableError("Gemini streaming request timed out.") from exc
        except httpx.HTTPError as exc:
            raise LLMUnavailableError(f"Gemini streaming error: {type(exc).__name__}") from exc

    def _raise_for_status(self, resp: httpx.Response) -> None:
        if resp.status_code == 200:
            return
        if resp.status_code == 429:
            logger.warning("Gemini API quota/rate limit reached (HTTP 429).")
            raise LLMQuotaError("Gemini free-tier rate limit or quota exceeded (HTTP 429).")
        if resp.status_code in (401, 403):
            logger.warning("Gemini API authentication/permission error (HTTP %d).", resp.status_code)
            raise LLMUnavailableError("Gemini API key was rejected or lacks permission.")
        logger.warning("Gemini API returned HTTP %d.", resp.status_code)
        raise LLMUnavailableError(f"Gemini API returned HTTP {resp.status_code}.")

    @staticmethod
    def _extract_text(data: dict, *, allow_empty: bool = False) -> str:
        candidates = data.get("candidates") or []
        if not candidates:
            if allow_empty:
                return ""
            raise LLMUnavailableError("Gemini returned no generation candidates.")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
        if not text and not allow_empty:
            raise LLMUnavailableError("Gemini returned an empty response.")
        return text
