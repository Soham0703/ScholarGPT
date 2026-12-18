"""Phase 4A separate evaluation runner comparing Single-Pass vs Multi-Hop retrieval and grounded QA."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.config import PROJECT_ROOT, Settings
from app.eval.dataset import EvalDataset, EvalQuestion, load_eval_dataset
from app.eval.metrics import (
    compute_citation_evidence_support,
    compute_citation_validity_rate,
    evaluate_retrieval_query,
    match_chunk_to_targets,
)
from app.eval.runner import _first_relevant_rank, _latency_summary, _mean_or_none
from app.ingestion.pipeline import IngestionPipeline
from app.llm.base import LLMProviderProtocol
from app.llm.router import LLMRouter
from app.reasoning.multi_hop import MultiHopRetriever
from app.reasoning.qa_service import GroundedQAService
from app.reasoning.query_rewriter import QueryRewriter
from app.retrieval.embedder import EmbedderProtocol, FastEmbedder
from app.retrieval.hybrid import HybridRetriever, RetrievalCandidate
from app.retrieval.indexing_service import IndexingService
from app.retrieval.reranker import FlashRankReranker
from app.retrieval.sparse_store import BM25WorkspaceCache
from app.retrieval.vector_store import FaissVectorStore
from app.storage.database import Database
from app.storage.repositories import (
    ChunkRepository,
    ConversationRepository,
    IndexStatusRepository,
    PaperRepository,
    WorkspaceRepository,
)


def _targets_covered_count(candidates: list[RetrievalCandidate], expected_evidence: list[dict], k: int = 10) -> tuple[int, int]:
    """Return (distinct_targets_covered, total_expected_targets) within top-k candidates."""
    if not expected_evidence:
        return 0, 0
    covered: set[str] = set()
    for c in candidates[:k]:
        tid = match_chunk_to_targets(
            paper_filename=c.paper_filename,
            page_start=c.page_start,
            page_end=c.page_end,
            text=c.text,
            expected_evidence=expected_evidence,
        )
        if tid is not None:
            covered.add(tid)
    return len(covered), len(expected_evidence)


def _evaluate_retrieval_mode(
    *,
    label: str,
    enable_multi_hop: bool,
    mh_retriever: MultiHopRetriever,
    workspace_id: str,
    questions: list[EvalQuestion],
    eval_top_k: int = 10,
    repetitions: int = 3,
) -> dict[str, Any]:
    per_query: list[dict[str, Any]] = []
    latencies: list[float] = []
    runtime_errors = 0

    for rep in range(max(1, repetitions)):
        for q_idx, q in enumerate(questions):
            t0 = time.perf_counter()
            mh_res = mh_retriever.retrieve(
                workspace_id=workspace_id,
                query=q.query,
                top_k=eval_top_k,
                use_reranker=True,
                enable_multi_hop=enable_multi_hop,
                max_hops=2 if enable_multi_hop else 1,
                use_llm_for_bridge=False,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed_ms)

            final_cands = mh_res.raw_candidates[:eval_top_k]
            if rep == 0:
                retrieved_dicts = [
                    {
                        "chunk_id": c.chunk_id,
                        "paper_filename": c.paper_filename,
                        "section": c.section,
                        "page_start": c.page_start,
                        "page_end": c.page_end,
                        "text": c.text,
                        "rrf_score": c.rrf_score,
                        "rerank_score": c.rerank_score,
                    }
                    for c in final_cands
                ]
                metrics = evaluate_retrieval_query(
                    retrieved_chunks=retrieved_dicts,
                    expected_evidence=q.expected_evidence,
                )
                first_rel = _first_relevant_rank(final_cands, q.expected_evidence) if q.expected_evidence else None
                cov_5, tot_t = _targets_covered_count(final_cands, q.expected_evidence, k=5)
                cov_10, _ = _targets_covered_count(final_cands, q.expected_evidence, k=10)

                per_query.append(
                    {
                        "question_id": q.id,
                        "split": q.split,
                        "category": q.category,
                        "query": q.query,
                        "answerable": bool(q.expected_evidence),
                        "multi_hop_triggered": mh_res.multi_hop_used,
                        "strategy": mh_res.plan.strategy,
                        "hops_executed": sum(
                            1 for h in mh_res.hops if h.status in {"sufficient", "insufficient"}
                        ),
                        "bridge_terms": mh_res.bridge_terms,
                        "subqueries": [h.subquery for h in mh_res.hops],
                        "candidates_returned": len(final_cands),
                        "targets_covered_at_5": cov_5 if q.expected_evidence else None,
                        "targets_covered_at_10": cov_10 if q.expected_evidence else None,
                        "total_targets": tot_t if q.expected_evidence else None,
                        "recall_at_5": metrics.recall_at_5 if metrics else None,
                        "recall_at_10": metrics.recall_at_10 if metrics else None,
                        "precision_at_5": metrics.precision_at_5 if metrics else None,
                        "mrr_at_10": metrics.mrr_at_10 if metrics else None,
                        "ndcg_at_10": metrics.ndcg_at_10 if metrics else None,
                        "first_relevant_rank": first_rel,
                        "latency_ms": round(elapsed_ms, 2),
                        "top_5": [
                            {
                                "rank": i + 1,
                                "paper_filename": c.paper_filename,
                                "section": c.section,
                                "page_start": c.page_start,
                                "page_end": c.page_end,
                                "hop_numbers": c.hop_numbers,
                                "rerank_score": c.rerank_score,
                            }
                            for i, c in enumerate(final_cands[:5])
                        ],
                    }
                )
            else:
                row = per_query[q_idx]
                row["latency_ms"] = round((row["latency_ms"] * rep + elapsed_ms) / (rep + 1), 2)

    answerable = [r for r in per_query if r["answerable"]]
    total_expected_targets = sum(r["total_targets"] or 0 for r in answerable)
    total_covered_5 = sum(r["targets_covered_at_5"] or 0 for r in answerable)
    total_covered_10 = sum(r["targets_covered_at_10"] or 0 for r in answerable)

    total_misses = [r for r in answerable if (r["recall_at_10"] or 0.0) == 0.0]
    partial_misses = [r for r in answerable if 0.0 < (r["recall_at_10"] or 0.0) < 1.0]
    failures = [
        {
            "question_id": r["question_id"],
            "category": r["category"],
            "miss_type": "total_miss" if (r["recall_at_10"] or 0.0) == 0.0 else "partial_miss",
            "recall_at_10": r["recall_at_10"],
            "mrr_at_10": r["mrr_at_10"],
        }
        for r in answerable
        if (r["recall_at_10"] or 0.0) < 1.0 or (r["mrr_at_10"] or 0.0) == 0.0
    ]

    by_category: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in answerable:
        grouped[r["category"]].append(r)
    for cat, rows in grouped.items():
        cat_targets = sum(r["total_targets"] or 0 for r in rows)
        cat_cov10 = sum(r["targets_covered_at_10"] or 0 for r in rows)
        by_category[cat] = {
            "count": len(rows),
            "target_coverage_at_10": f"{cat_cov10}/{cat_targets}",
            "recall_at_5": _mean_or_none([r["recall_at_5"] for r in rows]),
            "recall_at_10": _mean_or_none([r["recall_at_10"] for r in rows]),
            "precision_at_5": _mean_or_none([r["precision_at_5"] for r in rows]),
            "mrr_at_10": _mean_or_none([r["mrr_at_10"] for r in rows]),
            "ndcg_at_10": _mean_or_none([r["ndcg_at_10"] for r in rows]),
            "mean_latency_ms": round(statistics.mean([r["latency_ms"] for r in rows]), 2),
        }

    return {
        "mode_label": label,
        "answerable_count": len(answerable),
        "repetitions": max(1, repetitions),
        "metrics": {
            "micro_target_coverage_at_5": round(total_covered_5 / max(1, total_expected_targets), 4),
            "micro_target_coverage_at_10": round(total_covered_10 / max(1, total_expected_targets), 4),
            "targets_covered_at_5": f"{total_covered_5}/{total_expected_targets}",
            "targets_covered_at_10": f"{total_covered_10}/{total_expected_targets}",
            "recall_at_5": _mean_or_none([r["recall_at_5"] for r in answerable]),
            "recall_at_10": _mean_or_none([r["recall_at_10"] for r in answerable]),
            "precision_at_5": _mean_or_none([r["precision_at_5"] for r in answerable]),
            "mrr_at_10": _mean_or_none([r["mrr_at_10"] for r in answerable]),
            "ndcg_at_10": _mean_or_none([r["ndcg_at_10"] for r in answerable]),
            "mean_candidates_returned": round(statistics.mean([r["candidates_returned"] for r in answerable]), 2),
        },
        "by_category": by_category,
        "latency_ms": _latency_summary(latencies),
        "failure_count": len(failures),
        "failure_breakdown": {
            "runtime_errors": runtime_errors,
            "total_retrieval_misses": len(total_misses),
            "partial_retrieval_misses": len(partial_misses),
        },
        "failures": failures,
        "per_query": per_query,
    }


def _qa_context_targets_covered(context_items: list[Any], expected_evidence: list[dict]) -> tuple[int, int]:
    """Count distinct ground-truth targets actually present in final QA ContextItems."""
    if not expected_evidence:
        return 0, 0
    covered: set[str] = set()
    for item in context_items:
        tid = match_chunk_to_targets(
            paper_filename=item.paper_filename,
            page_start=item.page_start,
            page_end=item.page_end,
            text=item.text,
            expected_evidence=expected_evidence,
        )
        if tid is not None:
            covered.add(tid)
    return len(covered), len(expected_evidence)


def _evaluate_qa_mode(
    *,
    qa_service: GroundedQAService,
    workspace_id: str,
    questions: list[EvalQuestion],
    enable_multi_hop: bool,
    repetitions: int = 2,
) -> dict[str, Any]:
    per_query: list[dict[str, Any]] = []
    latencies: list[float] = []

    for rep in range(max(1, repetitions)):
        for q_idx, q in enumerate(questions):
            t0 = time.perf_counter()
            qa_res = qa_service.answer(
                workspace_id=workspace_id,
                query=q.query,
                use_reranker=True,
                force_evidence_only=True,
                enable_multi_hop=enable_multi_hop,
                max_hops=2 if enable_multi_hop else 1,
            )
            ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(ms)

            if rep == 0:
                cit_valid = compute_citation_validity_rate(mode=qa_res.mode, verification=qa_res.citations)
                cit_supp = compute_citation_evidence_support(
                    answer_text=qa_res.answer,
                    verification=qa_res.citations,
                    context_items=qa_res.context_items,
                )
                is_answerable = bool(q.expected_evidence)
                cov_ctx, tot_t = _qa_context_targets_covered(qa_res.context_items, q.expected_evidence)
                actual_complete = (
                    is_answerable and (qa_res.mode != "abstained") and (cov_ctx == tot_t)
                )
                false_complete = (
                    is_answerable
                    and (qa_res.mode != "abstained")
                    and (qa_res.coverage_status == "complete")
                    and (cov_ctx < tot_t)
                )
                false_abstention = is_answerable and (qa_res.mode == "abstained")

                per_query.append(
                    {
                        "question_id": q.id,
                        "category": q.category,
                        "answerable": is_answerable,
                        "mode": qa_res.mode,
                        "multi_hop_used": qa_res.multi_hop_used,
                        "coverage_status": qa_res.coverage_status,
                        "qa_targets_covered": cov_ctx if is_answerable else None,
                        "total_targets": tot_t if is_answerable else None,
                        "actual_complete_coverage": actual_complete if is_answerable else None,
                        "false_complete": false_complete if is_answerable else None,
                        "verified_citation_count": len(qa_res.citations.verified),
                        "invalid_citation_count": len(qa_res.citations.invalid),
                        "citation_validity_rate": cit_valid,
                        "citation_evidence_support_rate": cit_supp,
                        "refusal_correct": (qa_res.mode == "abstained") if not is_answerable else None,
                        "false_abstention": false_abstention if is_answerable else None,
                        "qa_latency_ms": round(ms, 2),
                    }
                )
            else:
                row = per_query[q_idx]
                row["qa_latency_ms"] = round((row["qa_latency_ms"] * rep + ms) / (rep + 1), 2)

    answerable = [r for r in per_query if r["answerable"]]
    non_abstained = [r for r in answerable if r["mode"] != "abstained"]
    multi_target = [r for r in answerable if (r["total_targets"] or 0) > 1]
    unanswerable = [r for r in per_query if not r["answerable"]]
    false_complete_cases = [r["question_id"] for r in answerable if r["false_complete"]]
    false_abstention_cases = [r["question_id"] for r in answerable if r["false_abstention"]]
    incomplete_actual_cases = [r["question_id"] for r in answerable if not r["actual_complete_coverage"]]

    return {
        "enable_multi_hop": enable_multi_hop,
        "denominators": {
            "answerable_questions": len(answerable),
            "non_abstained_answerable": len(non_abstained),
            "multi_target_questions": len(multi_target),
            "unanswerable_questions": len(unanswerable),
        },
        "deterministic_metrics": {
            "citation_validity_rate": _mean_or_none(
                [r["citation_validity_rate"] for r in non_abstained]
            ),
            "citation_evidence_support_rate": _mean_or_none(
                [r["citation_evidence_support_rate"] for r in non_abstained]
            ),
            "refusal_accuracy": _mean_or_none(
                [1.0 if r["refusal_correct"] else 0.0 for r in unanswerable]
            ),
            "false_abstention_rate": _mean_or_none(
                [1.0 if r["false_abstention"] else 0.0 for r in answerable]
            ),
            "ground_truth_complete_coverage_rate": _mean_or_none(
                [1.0 if r["actual_complete_coverage"] else 0.0 for r in answerable]
            ),
            "ground_truth_multi_target_complete_rate": _mean_or_none(
                [1.0 if r["actual_complete_coverage"] else 0.0 for r in multi_target]
            ),
            "runtime_complete_status_rate": _mean_or_none(
                [1.0 if r["coverage_status"] == "complete" else 0.0 for r in answerable]
            ),
            "false_complete_rate": _mean_or_none(
                [1.0 if r["false_complete"] else 0.0 for r in answerable]
            ),
        },
        "coverage_audit_breakdown": {
            "false_complete_count": len(false_complete_cases),
            "false_complete_cases": false_complete_cases,
            "false_abstention_count": len(false_abstention_cases),
            "false_abstention_cases": false_abstention_cases,
            "incomplete_actual_cases": incomplete_actual_cases,
        },
        "latency_ms": _latency_summary(latencies),
        "per_query": per_query,
    }


def _compute_deltas(single_res: dict[str, Any], mh_res: dict[str, Any]) -> dict[str, Any]:
    s_by_id = {r["question_id"]: r for r in single_res["per_query"]}
    m_by_id = {r["question_id"]: r for r in mh_res["per_query"]}

    single_hop_regressions: list[dict[str, Any]] = []
    single_hop_improvements: list[dict[str, Any]] = []
    multihop_comparison_changes: list[dict[str, Any]] = []

    for qid, sr in s_by_id.items():
        mr = m_by_id[qid]
        if not sr["answerable"]:
            continue
        d_r5 = round((mr["recall_at_5"] or 0.0) - (sr["recall_at_5"] or 0.0), 4)
        d_r10 = round((mr["recall_at_10"] or 0.0) - (sr["recall_at_10"] or 0.0), 4)
        d_mrr = round((mr["mrr_at_10"] or 0.0) - (sr["mrr_at_10"] or 0.0), 4)
        d_ndcg = round((mr["ndcg_at_10"] or 0.0) - (sr["ndcg_at_10"] or 0.0), 4)

        entry = {
            "question_id": qid,
            "category": sr["category"],
            "single_pass": {
                "recall_at_5": sr["recall_at_5"],
                "recall_at_10": sr["recall_at_10"],
                "mrr_at_10": sr["mrr_at_10"],
                "ndcg_at_10": sr["ndcg_at_10"],
            },
            "multi_hop": {
                "recall_at_5": mr["recall_at_5"],
                "recall_at_10": mr["recall_at_10"],
                "mrr_at_10": mr["mrr_at_10"],
                "ndcg_at_10": mr["ndcg_at_10"],
                "strategy": mr["strategy"],
                "bridge_terms": mr["bridge_terms"],
                "subqueries": mr["subqueries"],
            },
            "delta": {
                "recall_at_5": d_r5,
                "recall_at_10": d_r10,
                "mrr_at_10": d_mrr,
                "ndcg_at_10": d_ndcg,
            },
        }
        if sr["category"] == "single_hop":
            if d_r10 < 0 or d_r5 < 0 or d_mrr < 0 or d_ndcg < 0:
                single_hop_regressions.append(entry)
            elif d_r10 > 0 or d_r5 > 0 or d_mrr > 0 or d_ndcg > 0:
                single_hop_improvements.append(entry)
        else:
            multihop_comparison_changes.append(entry)

    return {
        "single_hop_regressions": single_hop_regressions,
        "single_hop_improvements": single_hop_improvements,
        "multi_hop_and_comparison_deltas": multihop_comparison_changes,
    }


def run_multihop_benchmark(
    *,
    settings: Settings,
    dataset_path: Path,
    corpus_pdf_dir: Path,
    split: str = "dev",
    output_dir: Path | None = None,
    embedder: EmbedderProtocol | None = None,
    reranker: FlashRankReranker | None = None,
    llm_provider: LLMProviderProtocol | None = None,
) -> dict[str, Any]:
    """Compare Single-Pass vs Phase 4A Multi-Hop on the Phase 3 v1.0.0 dataset without altering v1.0.0 artifacts."""
    dataset: EvalDataset = load_eval_dataset(dataset_path, split=split)
    db = Database(settings.resolved_database_path())
    db.init_db()

    ws_repo = WorkspaceRepository(db)
    paper_repo = PaperRepository(db)
    chunk_repo = ChunkRepository(db)
    idx_status_repo = IndexStatusRepository(db)
    conv_repo = ConversationRepository(db)

    active_embedder = embedder or FastEmbedder(
        model_name=settings.fastembed_model,
        cache_dir=settings.resolved_model_cache_dir() / "fastembed",
    )
    active_reranker = reranker or FlashRankReranker(
        model_name=settings.flashrank_model,
        cache_dir=settings.resolved_model_cache_dir() / "flashrank",
    )
    bm25_cache = BM25WorkspaceCache()

    ws = ws_repo.create(
        name=f"Phase4A-Eval-{split}",
        description=f"Phase 4A single-pass vs multi-hop benchmark ({split})",
    )
    workspace_id = ws["id"]

    pipeline = IngestionPipeline(
        settings=settings,
        workspace_repo=ws_repo,
        paper_repo=paper_repo,
        chunk_repo=chunk_repo,
    )
    for fname in dataset.corpus_files:
        pipeline.ingest_pdf(
            workspace_id=workspace_id,
            raw_filename=fname,
            file_bytes=(corpus_pdf_dir / fname).read_bytes(),
        )

    indexing_service = IndexingService(
        settings=settings,
        workspace_repo=ws_repo,
        chunk_repo=chunk_repo,
        index_status_repo=idx_status_repo,
        embedder=active_embedder,
    )
    indexing_service.index_workspace(workspace_id, force_reindex=True)

    retriever = HybridRetriever(
        embedder=active_embedder,
        vector_store=FaissVectorStore(settings.resolved_index_dir() / workspace_id),
        chunk_repo=chunk_repo,
        bm25_cache=bm25_cache,
    )
    mh_retriever = MultiHopRetriever(
        settings=settings,
        hybrid_retriever=retriever,
        reranker=active_reranker,
        llm_provider=llm_provider,
    )
    qa_service = GroundedQAService(
        settings=settings,
        workspace_repo=ws_repo,
        conversation_repo=conv_repo,
        hybrid_retriever=retriever,
        reranker=active_reranker,
        llm_router=LLMRouter(llm_provider),
        query_rewriter=QueryRewriter(llm_provider),
        multi_hop_retriever=mh_retriever,
    )

    # Warm models & BM25 cache before latency-measured repetitions
    active_embedder.embed_query("warmup query")
    all_chunks = chunk_repo.list_by_workspace_with_papers(workspace_id)
    if all_chunks:
        dummy = RetrievalCandidate(
            chunk_id=all_chunks[0]["id"],
            paper_id=all_chunks[0]["paper_id"],
            paper_title="warmup",
            paper_filename="warmup.pdf",
            section="warmup",
            page_start=1,
            page_end=1,
            text=all_chunks[0]["text"][:200],
            injection_flagged=False,
        )
        active_reranker.rerank(query="warmup query", candidates=[dummy], top_k=1)
    bm25_cache.get_or_build(
        db=db,
        workspace_id=workspace_id,
        chunks_loader=lambda: chunk_repo.list_by_workspace_with_papers(workspace_id),
    )

    single_ret = _evaluate_retrieval_mode(
        label="single_pass_hybrid_rerank",
        enable_multi_hop=False,
        mh_retriever=mh_retriever,
        workspace_id=workspace_id,
        questions=dataset.questions,
        eval_top_k=10,
        repetitions=3,
    )
    multi_ret = _evaluate_retrieval_mode(
        label="multi_hop_hybrid_rerank",
        enable_multi_hop=True,
        mh_retriever=mh_retriever,
        workspace_id=workspace_id,
        questions=dataset.questions,
        eval_top_k=10,
        repetitions=3,
    )
    deltas = _compute_deltas(single_ret, multi_ret)

    qa_single = _evaluate_qa_mode(
        qa_service=qa_service,
        workspace_id=workspace_id,
        questions=dataset.questions,
        enable_multi_hop=False,
        repetitions=2,
    )
    qa_multi = _evaluate_qa_mode(
        qa_service=qa_service,
        workspace_id=workspace_id,
        questions=dataset.questions,
        enable_multi_hop=True,
        repetitions=2,
    )

    report = {
        "run_id": str(uuid4()),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "4A_multi_hop",
        "dataset": {
            "name": dataset.dataset_name,
            "version": dataset.version,
            "split": split,
            "total_questions": len(dataset.questions),
            "corpus_chunks": len(all_chunks),
        },
        "retrieval_comparison": {
            "single_pass": {k: v for k, v in single_ret.items() if k != "per_query"},
            "multi_hop": {k: v for k, v in multi_ret.items() if k != "per_query"},
            "deltas": deltas,
        },
        "retrieval_per_query": {
            "single_pass": single_ret["per_query"],
            "multi_hop": multi_ret["per_query"],
        },
        "answer_generation_comparison": {
            "mode": "evidence_only",
            "single_pass": {k: v for k, v in qa_single.items() if k != "per_query"},
            "multi_hop": {k: v for k, v in qa_multi.items() if k != "per_query"},
            "per_query": {
                "single_pass": qa_single["per_query"],
                "multi_hop": qa_multi["per_query"],
            },
        },
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"multihop_{split}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        csv_path = output_dir / f"multihop_{split}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "mode",
                    "question_id",
                    "category",
                    "answerable",
                    "multi_hop_triggered",
                    "strategy",
                    "hops_executed",
                    "targets_covered_at_5",
                    "targets_covered_at_10",
                    "total_targets",
                    "recall_at_5",
                    "recall_at_10",
                    "precision_at_5",
                    "mrr_at_10",
                    "ndcg_at_10",
                    "latency_ms",
                ]
            )
            for mode_name, rows in (
                ("single_pass", single_ret["per_query"]),
                ("multi_hop", multi_ret["per_query"]),
            ):
                for row in rows:
                    writer.writerow(
                        [
                            mode_name,
                            row["question_id"],
                            row["category"],
                            row["answerable"],
                            row["multi_hop_triggered"],
                            row["strategy"],
                            row["hops_executed"],
                            row["targets_covered_at_5"],
                            row["targets_covered_at_10"],
                            row["total_targets"],
                            row["recall_at_5"],
                            row["recall_at_10"],
                            row["precision_at_5"],
                            row["mrr_at_10"],
                            row["ndcg_at_10"],
                            row["latency_ms"],
                        ]
                    )

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ScholarGPT Phase 4A Multi-Hop vs Single-Pass evaluation.")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "backend" / "eval_corpus" / "results_phase4a",
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        tmp = Path(tmp_dir)
        settings = Settings(
            app_env="eval",
            database_path=tmp / "eval.db",
            upload_dir=tmp / "uploads",
            index_dir=tmp / "indexes",
            model_cache_dir=PROJECT_ROOT / "backend" / "data" / "models",
            gemini_api_key=None,
        )
        report = run_multihop_benchmark(
            settings=settings,
            dataset_path=PROJECT_ROOT / "backend" / "eval_corpus" / "eval_dataset.json",
            corpus_pdf_dir=PROJECT_ROOT / "backend" / "eval_corpus" / "pdfs",
            split=args.split,
            output_dir=args.output_dir,
        )

    print(
        json.dumps(
            {
                "split": args.split,
                "retrieval_comparison": report["retrieval_comparison"],
                "answer_generation_comparison": {
                    "mode": report["answer_generation_comparison"]["mode"],
                    "single_pass": report["answer_generation_comparison"]["single_pass"],
                    "multi_hop": report["answer_generation_comparison"]["multi_hop"],
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
