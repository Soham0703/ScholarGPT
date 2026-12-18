"""Standalone query rewriting for follow-up questions in conversation history."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from app.llm.base import LLMProviderProtocol, LLMProviderError


logger = logging.getLogger(__name__)

_FOLLOWUP_CUE_RE = re.compile(
    r"\b(it|its|they|them|their|these|those|this paper|that paper|this method|"
    r"that method|this approach|the authors?|above|previous|former|latter)\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class RewriteResult:
    """Result of rewriting a conversational follow-up into a standalone query."""

    original_query: str
    standalone_query: str
    method: str  # "unchanged" | "llm" | "deterministic_anchor"


class QueryRewriter:
    """Rewrites context-dependent follow-up queries without multi-hop decomposition."""

    def __init__(self, llm_provider: LLMProviderProtocol | None = None) -> None:
        self.llm_provider = llm_provider

    @staticmethod
    def needs_rewrite(query: str, history: list[dict[str, Any]]) -> bool:
        """Return True if history exists and the query appears context-dependent."""
        if not history:
            return False
        stripped = query.strip()
        if _FOLLOWUP_CUE_RE.search(stripped):
            return True
        if len(stripped.split()) <= 5:
            return True
        return False

    def rewrite(
        self,
        *,
        query: str,
        history: list[dict[str, Any]],
        use_llm: bool = True,
    ) -> RewriteResult:
        """Rewrite a follow-up question into a standalone retrieval query."""
        cleaned = query.strip()
        if not self.needs_rewrite(cleaned, history):
            return RewriteResult(original_query=cleaned, standalone_query=cleaned, method="unchanged")

        recent_turns = history[-4:]
        if use_llm and self.llm_provider and self.llm_provider.is_configured():
            try:
                history_lines = []
                for msg in recent_turns:
                    role = "User" if msg["role"] == "user" else "Assistant"
                    text = (msg.get("raw_query") or msg.get("content") or "")[:300]
                    history_lines.append(f"{role}: {text}")
                prompt = (
                    "Conversation:\n"
                    + "\n".join(history_lines)
                    + f"\n\nFollow-up question: {cleaned}\n\n"
                    "Rewrite the follow-up question as a single standalone search query "
                    "preserving all technical terms. Return ONLY the rewritten query."
                )
                res = self.llm_provider.generate(
                    system_instruction=(
                        "You rewrite follow-up research questions into concise standalone search queries. "
                        "Do not answer the question."
                    ),
                    user_prompt=prompt,
                    temperature=0.0,
                    max_output_tokens=100,
                )
                rewritten = res.text.strip().strip('"')
                if rewritten and len(rewritten) <= 300:
                    return RewriteResult(
                        original_query=cleaned,
                        standalone_query=rewritten,
                        method="llm",
                    )
            except LLMProviderError as exc:
                logger.info("LLM query rewrite skipped (%s); using deterministic anchor.", exc)

        # Deterministic offline fallback: anchor to previous user query + cited paper titles
        prev_topics: list[str] = []
        for msg in reversed(recent_turns):
            if msg["role"] == "user":
                prev_q = (msg.get("rewritten_query") or msg.get("raw_query") or msg.get("content") or "").strip()
                if prev_q:
                    prev_topics.append(prev_q[:120])
                    break
        cited_papers: list[str] = []
        for msg in reversed(recent_turns):
            for cite in msg.get("citations") or []:
                title = cite.get("paper_title")
                if title and title not in cited_papers:
                    cited_papers.append(title)
            if cited_papers:
                break

        anchor_parts = prev_topics + cited_papers[:2]
        if not anchor_parts:
            return RewriteResult(original_query=cleaned, standalone_query=cleaned, method="unchanged")

        anchored = f"{cleaned} (Context: {'; '.join(anchor_parts)})"
        return RewriteResult(
            original_query=cleaned,
            standalone_query=anchored,
            method="deterministic_anchor",
        )
