"""Grounded Question Answering and conversation history endpoints."""

from __future__ import annotations

import json
from typing import Iterator

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from app.api.dependencies import (
    get_conversation_repo,
    get_qa_service,
    get_workspace_repo,
)
from app.exceptions import NotFoundError
from app.schemas.qa import (
    ContextEvidenceSchema,
    ConversationDetailSchema,
    ConversationMessageSchema,
    ConversationSummarySchema,
    InvalidCitationSchema,
    QARequest,
    QAResponse,
    VerifiedCitationSchema,
)
from app.storage.repositories import ConversationRepository, WorkspaceRepository


router = APIRouter(prefix="/api/workspaces/{workspace_id}", tags=["qa"])


@router.post("/qa", response_model=QAResponse)
def ask_question(
    workspace_id: str,
    payload: QARequest,
    request: Request,
) -> QAResponse:
    """Answer a research question using hybrid retrieval, reranking, and verified citations."""
    qa_service = get_qa_service(request, workspace_id)
    res = qa_service.answer(
        workspace_id=workspace_id,
        query=payload.query,
        conversation_id=payload.conversation_id,
        paper_ids=payload.paper_ids,
        top_k=payload.top_k,
        use_reranker=payload.use_reranker,
        force_evidence_only=payload.force_evidence_only,
        enable_multi_hop=payload.enable_multi_hop,
        max_hops=payload.max_hops,
    )
    return QAResponse(
        conversation_id=res.conversation_id,
        raw_query=res.raw_query,
        rewritten_query=res.rewritten_query,
        rewrite_method=res.rewrite_method,
        answer=res.answer,
        mode=res.mode,
        provider_used=res.provider_used,
        model_used=res.model_used,
        fallback_reason=res.fallback_reason,
        abstention_reason=res.abstention_reason,
        multi_hop_used=res.multi_hop_used,
        coverage_status=res.coverage_status,
        citations_valid=res.citations.all_valid,
        verified_citations=[
            VerifiedCitationSchema(
                raw_citation=c.raw_citation,
                paper_id=c.paper_id,
                paper_title=c.paper_title,
                page_start=c.page_start,
                page_end=c.page_end,
                chunk_id=c.chunk_id,
                section=c.section,
            )
            for c in res.citations.verified
        ],
        invalid_citations=[
            InvalidCitationSchema(raw_citation=c.raw_citation, reason=c.reason)
            for c in res.citations.invalid
        ],
        evidence=[
            ContextEvidenceSchema(
                source_id=item.source_id,
                chunk_id=item.chunk_id,
                paper_id=item.paper_id,
                paper_title=item.paper_title,
                section=item.section,
                page_start=item.page_start,
                page_end=item.page_end,
                text=item.text,
                injection_flagged=item.injection_flagged,
                rrf_score=item.rrf_score,
                rerank_score=item.rerank_score,
                hop_number=item.hop_number,
                hop_numbers=item.hop_numbers,
                subquery=item.subquery,
                matched_subqueries=item.matched_subqueries,
            )
            for item in res.context_items
        ],
        trace=res.trace,
    )


@router.post("/qa/stream")
def stream_question(
    workspace_id: str,
    payload: QARequest,
    request: Request,
) -> StreamingResponse:
    """Stream grounded QA trace, answer tokens, and verified citations via SSE."""
    qa_service = get_qa_service(request, workspace_id)

    def _event_stream() -> Iterator[str]:
        for event_name, event_payload in qa_service.stream_answer(
            workspace_id=workspace_id,
            query=payload.query,
            conversation_id=payload.conversation_id,
            paper_ids=payload.paper_ids,
            top_k=payload.top_k,
            use_reranker=payload.use_reranker,
            force_evidence_only=payload.force_evidence_only,
            enable_multi_hop=payload.enable_multi_hop,
            max_hops=payload.max_hops,
        ):
            yield f"event: {event_name}\ndata: {json.dumps(event_payload)}\n\n"

    return StreamingResponse(_event_stream(), media_type="text/event-stream")


@router.get("/conversations", response_model=list[ConversationSummarySchema])
def list_conversations(
    workspace_id: str,
    workspace_repo: WorkspaceRepository = Depends(get_workspace_repo),
    conversation_repo: ConversationRepository = Depends(get_conversation_repo),
) -> list[ConversationSummarySchema]:
    """List conversations inside a workspace."""
    if not workspace_repo.get(workspace_id):
        raise NotFoundError(f"Workspace '{workspace_id}' not found.")
    return [ConversationSummarySchema(**c) for c in conversation_repo.list_by_workspace(workspace_id)]


@router.get("/conversations/{conversation_id}", response_model=ConversationDetailSchema)
def get_conversation(
    workspace_id: str,
    conversation_id: str,
    workspace_repo: WorkspaceRepository = Depends(get_workspace_repo),
    conversation_repo: ConversationRepository = Depends(get_conversation_repo),
) -> ConversationDetailSchema:
    """Fetch a conversation and its chronological messages with retrieval traces."""
    if not workspace_repo.get(workspace_id):
        raise NotFoundError(f"Workspace '{workspace_id}' not found.")
    conv = conversation_repo.get_conversation(conversation_id)
    if not conv or conv["workspace_id"] != workspace_id:
        raise NotFoundError(f"Conversation '{conversation_id}' not found in workspace.")
    messages = [
        ConversationMessageSchema(**m)
        for m in conversation_repo.list_messages(conversation_id)
    ]
    return ConversationDetailSchema(**conv, messages=messages)
