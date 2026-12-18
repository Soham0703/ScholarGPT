"""Tests for Grounded QA, Evidence-Only mode, abstention, query rewriting, and mocked Gemini failover."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm.base import LLMQuotaError, LLMResult, LLMUnavailableError
from app.llm.gemini_provider import GeminiProvider
from app.main import create_app
from app.reasoning.query_rewriter import QueryRewriter
from app.retrieval.hybrid import RetrievalCandidate
from app.retrieval.reranker import RerankOutput
from tests.conftest import build_pdf_bytes


class DeterministicStubEmbedder:
    """Fast deterministic bag-of-hash embedder for unit tests (never used outside tests)."""

    model_name = "stub-hash-32d"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(32, dtype=np.float32)
        for tok in text.lower().split():
            v[hash(tok) % 32] += 1.0
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    def embed_passages(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._vec(query)


class StubReranker:
    """Deterministic lexical overlap reranker for isolated QA/LLM tests."""

    model_name = "stub-reranker"

    def rerank(self, *, query: str, candidates: list[RetrievalCandidate], top_k: int = 6) -> RerankOutput:
        q_words = set(query.lower().split())
        scored: list[tuple[float, RetrievalCandidate]] = []
        for c in candidates:
            c_words = set(c.text.lower().split())
            overlap = len(q_words & c_words) / max(1, len(q_words))
            c.rerank_score = round(overlap, 4)
            scored.append((overlap, c))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        out = [c for _, c in scored[:top_k]]
        for idx, cand in enumerate(out, start=1):
            cand.rerank_rank = idx
        return RerankOutput(candidates=out, reranked=True, model_name=self.model_name)


class MockGeminiSuccessProvider:
    provider_name = "gemini"
    model_name = "gemini-2.5-flash"

    def is_configured(self) -> bool:
        return True

    def generate(self, *, system_instruction: str, user_prompt: str, temperature: float = 0.1, max_output_tokens: int = 900) -> LLMResult:
        if "Rewrite the follow-up question" in user_prompt:
            return LLMResult(
                text="How does Dense Passage Retrieval train its dual encoder with in-batch negatives?",
                provider="gemini",
                model="gemini-2.5-flash",
            )
        return LLMResult(
            text=(
                "### Direct Evidence\n"
                "- DPR encodes questions and passages separately and uses in-batch negatives for training "
                "[Dense Passage Study, p. 1].\n"
                "- It includes an invalid reference here [Dense Passage Study, p. 99].\n\n"
                "### Synthesis / Interpretation\n"
                "This dual-encoder formulation separates passage indexing from query encoding [Dense Passage Study, p. 1]."
            ),
            provider="gemini",
            model="gemini-2.5-flash",
        )

    def stream_generate(self, *, system_instruction: str, user_prompt: str, temperature: float = 0.1, max_output_tokens: int = 900) -> Iterator[str]:
        yield "### Direct Evidence\n"
        yield "- DPR trains dual encoders [Dense Passage Study, p. 1]."


class MockGeminiQuotaExhaustedProvider:
    provider_name = "gemini"
    model_name = "gemini-2.5-flash"

    def is_configured(self) -> bool:
        return True

    def generate(self, **kwargs) -> LLMResult:
        raise LLMQuotaError("Gemini free-tier rate limit or quota exceeded (HTTP 429).")

    def stream_generate(self, **kwargs) -> Iterator[str]:
        raise LLMQuotaError("Gemini free-tier rate limit or quota exceeded (HTTP 429).")


def _setup_workspace_with_pdf(client: TestClient) -> tuple[str, str]:
    ws_id = client.post("/api/workspaces", json={"name": "QA Test WS"}).json()["id"]
    pdf_bytes = build_pdf_bytes(
        [
            [
                "Abstract",
                "Dense Passage Study introduces dual BERT encoders trained with in-batch negatives for open-domain QA.",
            ],
            [
                "2. Experiments",
                "Top-20 passage retrieval accuracy reaches 78.4 percent on Natural Questions compared to BM25.",
            ],
        ],
        title="Dense Passage Study",
        author="Vladimir Karpukhin",
    )
    up = client.post(
        f"/api/workspaces/{ws_id}/documents",
        files={"file": ("dpr_study.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 201
    idx = client.post(f"/api/workspaces/{ws_id}/index", json={"force_reindex": False})
    assert idx.status_code == 200
    assert idx.json()["vector_index_ready"] is True
    return ws_id, up.json()["id"]


def test_evidence_only_mode_when_no_gemini_key(tmp_path: Path) -> None:
    settings = Settings(
        app_env="test",
        database_path=tmp_path / "db.sqlite",
        upload_dir=tmp_path / "uploads",
        index_dir=tmp_path / "indexes",
        gemini_api_key=None,
        min_rerank_score=0.05,
    )
    app = create_app(settings, embedder=DeterministicStubEmbedder(), reranker=StubReranker())
    with TestClient(app) as client:
        ws_id, _ = _setup_workspace_with_pdf(client)
        resp = client.post(
            f"/api/workspaces/{ws_id}/qa",
            json={"query": "How does Dense Passage Study train dual BERT encoders?"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["mode"] == "evidence_only"
        assert body["provider_used"] == "evidence_only"
        assert "Gemini API key not configured" in (body["fallback_reason"] or "")
        assert body["citations_valid"] is True
        assert len(body["verified_citations"]) >= 1
        assert body["verified_citations"][0]["page_start"] == 1


def test_gemini_429_degrades_gracefully_to_evidence_only(tmp_path: Path) -> None:
    settings = Settings(
        app_env="test",
        database_path=tmp_path / "db.sqlite",
        upload_dir=tmp_path / "uploads",
        index_dir=tmp_path / "indexes",
        min_rerank_score=0.05,
    )
    app = create_app(
        settings,
        embedder=DeterministicStubEmbedder(),
        reranker=StubReranker(),
        llm_provider=MockGeminiQuotaExhaustedProvider(),
    )
    with TestClient(app) as client:
        ws_id, _ = _setup_workspace_with_pdf(client)
        resp = client.post(
            f"/api/workspaces/{ws_id}/qa",
            json={"query": "What accuracy does Natural Questions achieve?"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["mode"] == "evidence_only"
        assert "429" in (body["fallback_reason"] or "")
        assert body["citations_valid"] is True


def test_grounded_qa_verifies_citations_rewrites_followup_and_abstains(tmp_path: Path) -> None:
    settings = Settings(
        app_env="test",
        database_path=tmp_path / "db.sqlite",
        upload_dir=tmp_path / "uploads",
        index_dir=tmp_path / "indexes",
        min_rerank_score=0.20,
    )
    app = create_app(
        settings,
        embedder=DeterministicStubEmbedder(),
        reranker=StubReranker(),
        llm_provider=MockGeminiSuccessProvider(),
    )
    with TestClient(app) as client:
        ws_id, _ = _setup_workspace_with_pdf(client)

        # Turn 1: Grounded QA with citation verification catching fabricated p. 99
        r1 = client.post(
            f"/api/workspaces/{ws_id}/qa",
            json={"query": "How does Dense Passage Study train dual encoders?"},
        )
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["mode"] == "grounded_llm"
        assert b1["provider_used"] == "gemini"
        assert len(b1["verified_citations"]) == 1
        assert b1["verified_citations"][0]["page_start"] == 1
        assert len(b1["invalid_citations"]) == 1
        assert b1["citations_valid"] is False
        assert "[Unverified citation removed]" in b1["answer"]

        # Turn 2: Follow-up triggers QueryRewriter
        conv_id = b1["conversation_id"]
        r2 = client.post(
            f"/api/workspaces/{ws_id}/qa",
            json={"query": "How does it train with negatives?", "conversation_id": conv_id},
        )
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["rewrite_method"] == "llm"
        assert "Dense Passage Retrieval" in b2["rewritten_query"]

        # Turn 3: Unanswerable unrelated query triggers insufficient-evidence abstention
        r3 = client.post(
            f"/api/workspaces/{ws_id}/qa",
            json={"query": "What is the melting point of titanium alloy in aerospace turbines?"},
        )
        assert r3.status_code == 200
        b3 = r3.json()
        assert b3["mode"] == "abstained"
        assert "Insufficient evidence" in b3["answer"]

        # Streaming endpoint works cleanly
        with client.stream(
            "POST",
            f"/api/workspaces/{ws_id}/qa/stream",
            json={"query": "How does Dense Passage Study encode passages?"},
        ) as stream_resp:
            assert stream_resp.status_code == 200
            raw_sse = stream_resp.read().decode("utf-8")
            assert "event: trace" in raw_sse
            assert "event: token" in raw_sse
            assert "event: done" in raw_sse


def test_gemini_provider_http_429_and_timeout_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = GeminiProvider(api_key="AIzaFakeKey1234567890")

    class Fake429Client:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def post(self, *args, **kwargs):
            return httpx.Response(429, json={"error": {"message": "Quota exceeded"}})

    monkeypatch.setattr(httpx, "Client", Fake429Client)
    with pytest.raises(LLMQuotaError):
        provider.generate(system_instruction="sys", user_prompt="user")

    class FakeTimeoutClient(Fake429Client):
        def post(self, *args, **kwargs):
            raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(httpx, "Client", FakeTimeoutClient)
    with pytest.raises(LLMUnavailableError, match="timed out"):
        provider.generate(system_instruction="sys", user_prompt="user")


def test_query_rewriter_deterministic_offline_anchor() -> None:
    rewriter = QueryRewriter(llm_provider=None)
    history = [
        {
            "role": "user",
            "raw_query": "How does DPR encode queries?",
            "rewritten_query": "How does DPR encode queries?",
            "content": "How does DPR encode queries?",
            "citations": [],
        },
        {
            "role": "assistant",
            "content": "DPR uses a BERT encoder.",
            "citations": [{"paper_title": "Dense Passage Retrieval"}],
        },
    ]
    res = rewriter.rewrite(query="What dataset was it evaluated on?", history=history, use_llm=True)
    assert res.method == "deterministic_anchor"
    assert "Dense Passage Retrieval" in res.standalone_query


def _parse_sse_events(raw_sse: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_sse.strip().split("\n\n"):
        event_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if event_name and data_lines:
            import json

            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def test_streaming_qa_includes_verified_evidence_and_handles_empty_evidence(tmp_path: Path) -> None:
    settings = Settings(
        app_env="test",
        database_path=tmp_path / "stream_ev.db",
        upload_dir=tmp_path / "uploads",
        index_dir=tmp_path / "indexes",
        gemini_api_key=None,
        min_rerank_score=0.15,
    )
    app = create_app(settings, embedder=DeterministicStubEmbedder(), reranker=StubReranker())
    with TestClient(app) as client:
        ws_id, paper_id = _setup_workspace_with_pdf(client)

        # 1. Valid Evidence-Only streaming QA includes verified evidence in done payload
        with client.stream(
            "POST",
            f"/api/workspaces/{ws_id}/qa/stream",
            json={"query": "How does Dense Passage Study encode passages?", "force_evidence_only": True},
        ) as stream_resp:
            assert stream_resp.status_code == 200
            events = _parse_sse_events(stream_resp.read().decode("utf-8"))

        names = [name for name, _ in events]
        assert "trace" in names and "token" in names and "done" in names
        done_payload = dict(events)["done"]
        assert done_payload["mode"] == "evidence_only"
        assert done_payload["citations_valid"] is True
        assert len(done_payload["evidence"]) >= 1
        first_ev = done_payload["evidence"][0]
        assert first_ev["paper_id"] == paper_id
        assert first_ev["page_start"] >= 1
        assert first_ev["hop_number"] >= 1
        assert isinstance(first_ev["hop_numbers"], list)
        assert "injection_flagged" in first_ev

        # 2. Abstained / unanswerable stream works cleanly with empty evidence
        with client.stream(
            "POST",
            f"/api/workspaces/{ws_id}/qa/stream",
            json={"query": "What is the melting point of titanium alloy in aerospace turbines?"},
        ) as empty_resp:
            assert empty_resp.status_code == 200
            empty_events = _parse_sse_events(empty_resp.read().decode("utf-8"))

        empty_done = dict(empty_events)["done"]
        assert empty_done["mode"] == "abstained"
        assert empty_done["evidence"] == []
        assert empty_done["verified_citations"] == []
