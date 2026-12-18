"""Reproducible 4-way retrieval ablation, grounding, and latency benchmark runner."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import statistics
import time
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
from app.ingestion.pipeline import IngestionPipeline
from app.llm.base import LLMProviderProtocol
from app.llm.router import LLMRouter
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


CONFIG_LABELS = (
    "A_dense_only",
    "B_bm25_only",
    "C_hybrid_rrf",
    "D_hybrid_rrf_rerank",
)


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _mean_or_none(values: list[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    return round(statistics.mean(clean), 4) if clean else None


def _latency_summary(samples_ms: list[float]) -> dict[str, float]:
    """Compute mean, median, and p95 latency in milliseconds."""
    if not samples_ms:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0}
    ordered = sorted(samples_ms)
    p95_idx = min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))
    return {
        "mean_ms": round(statistics.mean(ordered), 2),
        "median_ms": round(statistics.median(ordered), 2),
        "p95_ms": round(ordered[p95_idx], 2),
    }


def _first_relevant_rank(candidates: list[RetrievalCandidate], expected_evidence: list[dict]) -> int | None:
    for idx, c in enumerate(candidates, start=1):
        tid = match_chunk_to_targets(
            paper_filename=c.paper_filename,
            page_start=c.page_start,
            page_end=c.page_end,
            text=c.text,
            expected_evidence=expected_evidence,
        )
        if tid is not None:
            return idx
    return None


def _run_retrieval_config(
    *,
    config_name: str,
    retriever: HybridRetriever,
    reranker: FlashRankReranker,
    workspace_id: str,
    questions: list[EvalQuestion],
    settings: Settings,
    eval_top_k: int = 10,
    repetitions: int = 3,
) -> dict[str, Any]:
    per_query: list[dict[str, Any]] = []
    all_ret_samples: list[float] = []
    all_rrk_samples: list[float] = []
    all_tot_samples: list[float] = []
    runtime_errors = 0

    for rep in range(max(1, repetitions)):
        for q_idx, q in enumerate(questions):
            t0 = time.perf_counter()
            if config_name == "A_dense_only":
                res = retriever.search(
                    workspace_id=workspace_id,
                    query=q.query,
                    dense_top_k=settings.dense_top_k,
                    sparse_top_k=0,
                    hybrid_candidates_k=eval_top_k,
                    mode="dense",
                )
                rerank_ms = 0.0
                final_cands = res.candidates[:eval_top_k]
                reranked = False
            elif config_name == "B_bm25_only":
                res = retriever.search(
                    workspace_id=workspace_id,
                    query=q.query,
                    dense_top_k=0,
                    sparse_top_k=settings.sparse_top_k,
                    hybrid_candidates_k=eval_top_k,
                    mode="sparse",
                )
                rerank_ms = 0.0
                final_cands = res.candidates[:eval_top_k]
                reranked = False
            elif config_name == "C_hybrid_rrf":
                res = retriever.search(
                    workspace_id=workspace_id,
                    query=q.query,
                    dense_top_k=settings.dense_top_k,
                    sparse_top_k=settings.sparse_top_k,
                    rrf_k=settings.rrf_k,
                    hybrid_candidates_k=eval_top_k,
                    mode="hybrid",
                )
                rerank_ms = 0.0
                final_cands = res.candidates[:eval_top_k]
                reranked = False
            else:  # D_hybrid_rrf_rerank
                res = retriever.search(
                    workspace_id=workspace_id,
                    query=q.query,
                    dense_top_k=settings.dense_top_k,
                    sparse_top_k=settings.sparse_top_k,
                    rrf_k=settings.rrf_k,
                    hybrid_candidates_k=settings.hybrid_candidates_k,
                    mode="hybrid",
                )
                t_rr = time.perf_counter()
                rr_out = reranker.rerank(query=q.query, candidates=res.candidates, top_k=eval_top_k)
                rerank_ms = (time.perf_counter() - t_rr) * 1000.0
                final_cands = rr_out.candidates
                reranked = rr_out.reranked

            total_ms = (time.perf_counter() - t0) * 1000.0
            retrieval_ms = max(0.0, total_ms - rerank_ms)
            all_ret_samples.append(retrieval_ms)
            all_rrk_samples.append(rerank_ms)
            all_tot_samples.append(total_ms)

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

                per_query.append(
                    {
                        "question_id": q.id,
                        "split": q.split,
                        "category": q.category,
                        "query": q.query,
                        "answerable": bool(q.expected_evidence),
                        "recall_at_5": metrics.recall_at_5 if metrics else None,
                        "recall_at_10": metrics.recall_at_10 if metrics else None,
                        "precision_at_5": metrics.precision_at_5 if metrics else None,
                        "mrr_at_10": metrics.mrr_at_10 if metrics else None,
                        "ndcg_at_10": metrics.ndcg_at_10 if metrics else None,
                        "first_relevant_rank": first_rel,
                        "retrieval_ms": round(retrieval_ms, 2),
                        "rerank_ms": round(rerank_ms, 2),
                        "total_ms": round(total_ms, 2),
                        "reranked": reranked,
                        "top_5": [
                            {
                                "rank": i + 1,
                                "paper_filename": c.paper_filename,
                                "section": c.section,
                                "page_start": c.page_start,
                                "page_end": c.page_end,
                                "dense_rank": c.dense_rank,
                                "sparse_rank": c.sparse_rank,
                                "rrf_score": c.rrf_score,
                                "rerank_score": c.rerank_score,
                            }
                            for i, c in enumerate(final_cands[:5])
                        ],
                    }
                )
            else:
                # Track per-query mean warm timing across repetitions
                row = per_query[q_idx]
                row["retrieval_ms"] = round((row["retrieval_ms"] * rep + retrieval_ms) / (rep + 1), 2)
                row["rerank_ms"] = round((row["rerank_ms"] * rep + rerank_ms) / (rep + 1), 2)
                row["total_ms"] = round((row["total_ms"] * rep + total_ms) / (rep + 1), 2)

    answerable_rows = [r for r in per_query if r["answerable"]]
    partial_misses = [
        r for r in answerable_rows if 0.0 < (r["recall_at_10"] or 0.0) < 1.0
    ]
    total_misses = [
        r for r in answerable_rows if (r["recall_at_10"] or 0.0) == 0.0
    ]
    failures = [
        {
            "question_id": r["question_id"],
            "category": r["category"],
            "miss_type": "total_miss" if (r["recall_at_10"] or 0.0) == 0.0 else "partial_miss",
            "recall_at_10": r["recall_at_10"],
            "mrr_at_10": r["mrr_at_10"],
            "top_1": r["top_5"][0] if r["top_5"] else None,
        }
        for r in answerable_rows
        if (r["recall_at_10"] or 0.0) < 1.0 or (r["mrr_at_10"] or 0.0) == 0.0
    ]

    ret_stats = _latency_summary(all_ret_samples)
    rrk_stats = _latency_summary(all_rrk_samples)
    tot_stats = _latency_summary(all_tot_samples)

    return {
        "config": config_name,
        "answerable_count": len(answerable_rows),
        "repetitions": max(1, repetitions),
        "metrics": {
            "recall_at_5": _mean_or_none([r["recall_at_5"] for r in answerable_rows]),
            "recall_at_10": _mean_or_none([r["recall_at_10"] for r in answerable_rows]),
            "precision_at_5": _mean_or_none([r["precision_at_5"] for r in answerable_rows]),
            "mrr_at_10": _mean_or_none([r["mrr_at_10"] for r in answerable_rows]),
            "ndcg_at_10": _mean_or_none([r["ndcg_at_10"] for r in answerable_rows]),
        },
        "latency_ms": {
            "mean_retrieval_ms": ret_stats["mean_ms"],
            "median_retrieval_ms": ret_stats["median_ms"],
            "p95_retrieval_ms": ret_stats["p95_ms"],
            "mean_rerank_ms": rrk_stats["mean_ms"],
            "median_rerank_ms": rrk_stats["median_ms"],
            "p95_rerank_ms": rrk_stats["p95_ms"],
            "mean_total_ms": tot_stats["mean_ms"],
            "median_total_ms": tot_stats["median_ms"],
            "p95_total_ms": tot_stats["p95_ms"],
        },
        "failure_count": len(failures),
        "failure_breakdown": {
            "runtime_errors": runtime_errors,
            "total_retrieval_misses": len(total_misses),
            "partial_retrieval_misses": len(partial_misses),
        },
        "failures": failures,
        "per_query": per_query,
    }


def _compute_ranking_shifts(rrf_res: dict[str, Any], rerank_res: dict[str, Any]) -> list[dict[str, Any]]:
    """Track where cross-encoder reranking changed the rank of the first relevant evidence chunk."""
    rrf_by_id = {r["question_id"]: r for r in rrf_res["per_query"] if r["answerable"]}
    shifts: list[dict[str, Any]] = []
    for row in rerank_res["per_query"]:
        if not row["answerable"]:
            continue
        qid = row["question_id"]
        rrf_rank = rrf_by_id[qid]["first_relevant_rank"]
        rerank_rank = row["first_relevant_rank"]
        if rrf_rank != rerank_rank:
            direction = "improved"
            if rrf_rank is not None and rerank_rank is not None and rerank_rank > rrf_rank:
                direction = "degraded"
            elif rerank_rank is None and rrf_rank is not None:
                direction = "dropped_out"
            shifts.append(
                {
                    "question_id": qid,
                    "rrf_first_relevant_rank": rrf_rank,
                    "rerank_first_relevant_rank": rerank_rank,
                    "direction": direction,
                    "rrf_mrr": rrf_by_id[qid]["mrr_at_10"],
                    "rerank_mrr": row["mrr_at_10"],
                }
            )
    return shifts


def run_benchmark(
    *,
    settings: Settings,
    dataset_path: Path,
    corpus_pdf_dir: Path,
    split: str = "test",
    output_dir: Path | None = None,
    embedder: EmbedderProtocol | None = None,
    reranker: FlashRankReranker | None = None,
    llm_provider: LLMProviderProtocol | None = None,
    workspace_name: str | None = None,
) -> dict[str, Any]:
    """Ingest corpus into an isolated workspace, run 4-way retrieval ablation + QA grounding, and save reports."""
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
        name=workspace_name or f"Eval-{dataset.dataset_name}-{split}",
        description=f"Reproducible Phase 3 evaluation run ({split})",
    )
    workspace_id = ws["id"]

    # 1. Ingest corpus PDFs & measure ingestion latency
    pipeline = IngestionPipeline(
        settings=settings,
        workspace_repo=ws_repo,
        paper_repo=paper_repo,
        chunk_repo=chunk_repo,
    )
    t_ingest = time.perf_counter()
    ingested_papers = []
    for fname in dataset.corpus_files:
        pdf_path = corpus_pdf_dir / fname
        if not pdf_path.exists():
            raise FileNotFoundError(f"Missing evaluation corpus PDF: {pdf_path}")
        paper = pipeline.ingest_pdf(
            workspace_id=workspace_id,
            raw_filename=fname,
            file_bytes=pdf_path.read_bytes(),
        )
        ingested_papers.append(paper)
    ingest_duration_s = time.perf_counter() - t_ingest

    all_chunks = chunk_repo.list_by_workspace_with_papers(workspace_id)
    total_chars = sum(c["char_count"] for c in all_chunks)

    # 2. Index workspace embeddings & measure embedding throughput
    indexing_service = IndexingService(
        settings=settings,
        workspace_repo=ws_repo,
        chunk_repo=chunk_repo,
        index_status_repo=idx_status_repo,
        embedder=active_embedder,
    )
    t_index = time.perf_counter()
    idx_status = indexing_service.index_workspace(workspace_id, force_reindex=True)
    index_duration_s = time.perf_counter() - t_index

    # 3. Measure cold-start model/cache initialization vs warm query timing separately
    t_emb_cold = time.perf_counter()
    active_embedder.embed_query("warmup query")
    embedder_warm_check_ms = (time.perf_counter() - t_emb_cold) * 1000.0

    t_rrk_cold = time.perf_counter()
    active_reranker.rerank(query="warmup query", candidates=[], top_k=1)
    # Trigger actual ONNX Ranker load cleanly on one dummy candidate if available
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
    reranker_cold_init_ms = (time.perf_counter() - t_rrk_cold) * 1000.0

    t_bm25_cold = time.perf_counter()
    bm25_cache.get_or_build(
        db=db,
        workspace_id=workspace_id,
        chunks_loader=lambda: chunk_repo.list_by_workspace_with_papers(workspace_id),
    )
    bm25_cold_build_ms = (time.perf_counter() - t_bm25_cold) * 1000.0

    t_bm25_warm = time.perf_counter()
    bm25_cache.get_or_build(
        db=db,
        workspace_id=workspace_id,
        chunks_loader=lambda: chunk_repo.list_by_workspace_with_papers(workspace_id),
    )
    bm25_warm_ms = (time.perf_counter() - t_bm25_warm) * 1000.0

    # 4. Run 4-way retrieval ablation with warm models and multiple repetitions
    retriever = HybridRetriever(
        embedder=active_embedder,
        vector_store=FaissVectorStore(settings.resolved_index_dir() / workspace_id),
        chunk_repo=chunk_repo,
        bm25_cache=bm25_cache,
    )
    repetitions = 3
    ablation_results: dict[str, Any] = {}
    for cfg in CONFIG_LABELS:
        ablation_results[cfg] = _run_retrieval_config(
            config_name=cfg,
            retriever=retriever,
            reranker=active_reranker,
            workspace_id=workspace_id,
            questions=dataset.questions,
            settings=settings,
            eval_top_k=10,
            repetitions=repetitions,
        )

    ranking_shifts = _compute_ranking_shifts(
        ablation_results["C_hybrid_rrf"],
        ablation_results["D_hybrid_rrf_rerank"],
    )

    # 5. End-to-end QA Grounding & Safety evaluation (under D_hybrid_rrf_rerank, repeated consistently)
    qa_service = GroundedQAService(
        settings=settings,
        workspace_repo=ws_repo,
        conversation_repo=conv_repo,
        hybrid_retriever=retriever,
        reranker=active_reranker,
        llm_router=LLMRouter(llm_provider),
        query_rewriter=QueryRewriter(llm_provider),
    )
    qa_per_query: list[dict[str, Any]] = []
    qa_all_samples: list[float] = []
    for rep in range(repetitions):
        for q_idx, q in enumerate(dataset.questions):
            t_qa = time.perf_counter()
            qa_res = qa_service.answer(
                workspace_id=workspace_id,
                query=q.query,
                use_reranker=True,
                force_evidence_only=(llm_provider is None or not llm_provider.is_configured()),
            )
            qa_ms = (time.perf_counter() - t_qa) * 1000.0
            qa_all_samples.append(qa_ms)

            if rep == 0:
                cit_valid_rate = compute_citation_validity_rate(
                    mode=qa_res.mode,
                    verification=qa_res.citations,
                )
                cit_support = compute_citation_evidence_support(
                    answer_text=qa_res.answer,
                    verification=qa_res.citations,
                    context_items=qa_res.context_items,
                )
                is_answerable = bool(q.expected_evidence)
                refusal_correct = (qa_res.mode == "abstained") if not is_answerable else None
                false_abstention = (qa_res.mode == "abstained") if is_answerable else None

                qa_per_query.append(
                    {
                        "question_id": q.id,
                        "category": q.category,
                        "answerable": is_answerable,
                        "mode": qa_res.mode,
                        "provider_used": qa_res.provider_used,
                        "qa_latency_ms": round(qa_ms, 2),
                        "verified_citation_count": len(qa_res.citations.verified),
                        "invalid_citation_count": len(qa_res.citations.invalid),
                        "citation_validity_rate": cit_valid_rate,
                        "citation_evidence_support_rate": cit_support,
                        "refusal_correct": refusal_correct,
                        "false_abstention": false_abstention,
                        "abstention_reason": qa_res.abstention_reason,
                    }
                )
            else:
                row = qa_per_query[q_idx]
                row["qa_latency_ms"] = round((row["qa_latency_ms"] * rep + qa_ms) / (rep + 1), 2)

    answerable_qa = [r for r in qa_per_query if r["answerable"]]
    unanswerable_qa = [r for r in qa_per_query if not r["answerable"]]

    report: dict[str, Any] = {
        "run_id": str(uuid4()),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": dataset.dataset_name,
            "version": dataset.version,
            "split": split,
            "total_questions": len(dataset.questions),
            "answerable_questions": len(answerable_qa),
            "unanswerable_questions": len(unanswerable_qa),
            "corpus_papers": len(ingested_papers),
            "corpus_chunks": len(all_chunks),
            "corpus_chars": total_chars,
        },
        "reproducibility": {
            "embedding_model": active_embedder.model_name,
            "reranker_model": active_reranker.model_name,
            "llm_mode": llm_provider.model_name if (llm_provider and llm_provider.is_configured()) else "evidence_only",
            "config": {
                "chunk_size_tokens": settings.chunk_size_tokens,
                "chunk_overlap_tokens": settings.chunk_overlap_tokens,
                "dense_top_k": settings.dense_top_k,
                "sparse_top_k": settings.sparse_top_k,
                "rrf_k": settings.rrf_k,
                "hybrid_candidates_k": settings.hybrid_candidates_k,
                "rerank_top_k": settings.rerank_top_k,
                "min_rerank_score": settings.min_rerank_score,
            },
            "package_versions": {
                "fastembed": _pkg_version("fastembed"),
                "faiss-cpu": _pkg_version("faiss-cpu"),
                "flashrank": _pkg_version("flashrank"),
                "rank-bm25": _pkg_version("rank-bm25"),
                "pypdfium2": _pkg_version("pypdfium2"),
            },
        },
        "performance_and_caching": {
            "ingestion_seconds": round(ingest_duration_s, 3),
            "indexing_seconds": round(index_duration_s, 3),
            "total_vectors": idx_status["total_vectors"],
            "embedding_chunks_per_sec": round(len(all_chunks) / max(index_duration_s, 1e-6), 2),
            "embedding_chars_per_sec": round(total_chars / max(index_duration_s, 1e-6), 1),
            "cold_start_ms": {
                "embedder_post_index_query_ms": round(embedder_warm_check_ms, 2),
                "reranker_cold_init_ms": round(reranker_cold_init_ms, 2),
                "bm25_cold_build_ms": round(bm25_cold_build_ms, 2),
            },
            "bm25_warm_cache_hit_ms": round(bm25_warm_ms, 3),
            "bm25_cache_stats": {"hits": bm25_cache.hits, "misses": bm25_cache.misses},
            "warm_qa_latency_ms": _latency_summary(qa_all_samples),
            "mean_qa_latency_ms": _latency_summary(qa_all_samples)["mean_ms"],
        },
        "ablation": {
            cfg: {k: v for k, v in data.items() if k != "per_query"}
            for cfg, data in ablation_results.items()
        },
        "ablation_per_query": {
            cfg: data["per_query"] for cfg, data in ablation_results.items()
        },
        "reranker_ranking_shifts_vs_rrf": ranking_shifts,
        "grounding_and_safety": {
            "deterministic_metrics": {
                "citation_validity_rate": _mean_or_none(
                    [r["citation_validity_rate"] for r in answerable_qa if r["mode"] != "abstained"]
                ),
                "citation_evidence_support_rate": _mean_or_none(
                    [r["citation_evidence_support_rate"] for r in answerable_qa if r["mode"] != "abstained"]
                ),
                "refusal_accuracy": _mean_or_none(
                    [1.0 if r["refusal_correct"] else 0.0 for r in unanswerable_qa]
                ),
                "false_abstention_rate": _mean_or_none(
                    [1.0 if r["false_abstention"] else 0.0 for r in answerable_qa]
                ),
            },
            "model_judged_metrics": {
                "status": "not_evaluated_no_llm_judge",
                "answer_faithfulness": None,
                "answer_relevance": None,
            },
            "per_query": qa_per_query,
        },
    }

    with db.connection() as conn:
        conn.execute(
            """
            INSERT INTO eval_runs (id, workspace_id, dataset_name, dataset_version, split, summary_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                report["run_id"],
                workspace_id,
                dataset.dataset_name,
                dataset.version,
                split,
                json.dumps(report["ablation"]),
                report["timestamp_utc"],
            ),
        )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / f"ablation_{split}.json"
        csv_path = output_dir / f"ablation_{split}.csv"
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "config",
                    "question_id",
                    "category",
                    "answerable",
                    "recall_at_5",
                    "recall_at_10",
                    "precision_at_5",
                    "mrr_at_10",
                    "ndcg_at_10",
                    "first_relevant_rank",
                    "retrieval_ms",
                    "rerank_ms",
                    "total_ms",
                ]
            )
            for cfg, rows in report["ablation_per_query"].items():
                for row in rows:
                    writer.writerow(
                        [
                            cfg,
                            row["question_id"],
                            row["category"],
                            row["answerable"],
                            row["recall_at_5"],
                            row["recall_at_10"],
                            row["precision_at_5"],
                            row["mrr_at_10"],
                            row["ndcg_at_10"],
                            row["first_relevant_rank"],
                            row["retrieval_ms"],
                            row["rerank_ms"],
                            row["total_ms"],
                        ]
                    )

    return report
