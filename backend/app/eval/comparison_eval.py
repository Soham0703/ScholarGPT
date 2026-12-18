"""Phase 4B evaluation runner for evidence-grounded Research Paper Comparison."""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.config import PROJECT_ROOT, Settings
from app.eval.runner import _latency_summary
from app.ingestion.pipeline import IngestionPipeline
from app.llm.base import LLMProviderProtocol
from app.llm.router import LLMRouter
from app.reasoning.citation_verifier import verify_citations
from app.reasoning.comparison_service import (
    PaperComparisonService,
    audit_claim_support,
)
from app.retrieval.embedder import EmbedderProtocol, FastEmbedder
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.indexing_service import IndexingService
from app.retrieval.reranker import FlashRankReranker
from app.retrieval.sparse_store import BM25WorkspaceCache
from app.retrieval.vector_store import FaissVectorStore
from app.storage.database import Database
from app.storage.repositories import (
    ChunkRepository,
    ComparisonRepository,
    IndexStatusRepository,
    PaperRepository,
    WorkspaceRepository,
)
from tests.conftest import build_pdf_bytes


def run_comparison_evaluation(
    *,
    settings: Settings,
    dataset_path: Path,
    corpus_pdf_dir: Path,
    output_dir: Path | None = None,
    embedder: EmbedderProtocol | None = None,
    reranker: FlashRankReranker | None = None,
    llm_provider: LLMProviderProtocol | None = None,
) -> dict[str, Any]:
    """Run Phase 4B comparison evaluation over real CC BY 4.0 PDFs and synthetic incomplete case."""
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    db = Database(settings.resolved_database_path())
    db.init_db()

    ws_repo = WorkspaceRepository(db)
    paper_repo = PaperRepository(db)
    chunk_repo = ChunkRepository(db)
    idx_repo = IndexStatusRepository(db)
    comp_repo = ComparisonRepository(db)

    active_embedder = embedder or FastEmbedder(
        model_name=settings.fastembed_model,
        cache_dir=settings.resolved_model_cache_dir() / "fastembed",
    )
    active_reranker = reranker or FlashRankReranker(
        model_name=settings.flashrank_model,
        cache_dir=settings.resolved_model_cache_dir() / "flashrank",
    )
    bm25_cache = BM25WorkspaceCache()

    ws = ws_repo.create(name="Phase4B-Comparison-Eval", description="Evidence-grounded comparison eval")
    workspace_id = ws["id"]

    pipeline = IngestionPipeline(
        settings=settings,
        workspace_repo=ws_repo,
        paper_repo=paper_repo,
        chunk_repo=chunk_repo,
    )
    papers_by_filename: dict[str, dict[str, Any]] = {}
    for pdf_path in sorted(corpus_pdf_dir.glob("*.pdf")):
        paper = pipeline.ingest_pdf(
            workspace_id=workspace_id,
            raw_filename=pdf_path.name,
            file_bytes=pdf_path.read_bytes(),
        )
        papers_by_filename[pdf_path.name] = paper

    # Ingest any synthetic incomplete paper defined strictly in the eval suite
    for case in raw["cases"]:
        synth = case.get("synthetic_incomplete_paper")
        if synth and synth["filename"] not in papers_by_filename:
            pdf_bytes = build_pdf_bytes(synth["pages"], title=synth["title"], author="Eval Harness")
            paper = pipeline.ingest_pdf(
                workspace_id=workspace_id,
                raw_filename=synth["filename"],
                file_bytes=pdf_bytes,
            )
            papers_by_filename[synth["filename"]] = paper

    IndexingService(
        settings=settings,
        workspace_repo=ws_repo,
        chunk_repo=chunk_repo,
        index_status_repo=idx_repo,
        embedder=active_embedder,
    ).index_workspace(workspace_id, force_reindex=True)

    retriever = HybridRetriever(
        embedder=active_embedder,
        vector_store=FaissVectorStore(settings.resolved_index_dir() / workspace_id),
        chunk_repo=chunk_repo,
        bm25_cache=bm25_cache,
    )
    comp_service = PaperComparisonService(
        settings=settings,
        workspace_repo=ws_repo,
        paper_repo=paper_repo,
        chunk_repo=chunk_repo,
        comparison_repo=comp_repo,
        hybrid_retriever=retriever,
        reranker=active_reranker,
        llm_router=LLMRouter(llm_provider),
    )

    latencies_ms: list[float] = []
    supported_checks_passed = 0
    supported_checks_total = 0
    not_reported_passed = 0
    not_reported_total = 0
    total_verified_cites = 0
    total_invalid_cites = 0
    total_uncited_claims = 0
    total_cited_sentences = 0
    total_cited_lexically_supported = 0
    total_cited_but_unsupported = 0
    attribution_slots_ok = 0
    attribution_slots_total = 0
    three_paper_slots_ok = 0
    three_paper_slots_total = 0
    claim_audit_samples: list[dict[str, Any]] = []
    case_reports: list[dict[str, Any]] = []

    for case in raw["cases"]:
        target_files = list(case["paper_files"])
        if case.get("synthetic_incomplete_paper"):
            target_files.append(case["synthetic_incomplete_paper"]["filename"])
        paper_ids = [papers_by_filename[fname]["id"] for fname in target_files]
        id_to_file = {papers_by_filename[fname]["id"]: fname for fname in target_files}

        t0 = time.perf_counter()
        result = comp_service.compare(
            workspace_id=workspace_id,
            paper_ids=paper_ids,
            dimensions=case["dimensions"],
            per_paper_top_k=3,
            use_reranker=True,
            force_evidence_only=(llm_provider is None or not llm_provider.is_configured()),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        dim_by_key = {d["dimension_key"]: d for d in result["dimensions"]}
        case_uncited = 0
        case_cited_sents = 0
        case_cited_supported = 0
        case_cited_unsupported = 0
        case_verified = 0
        case_invalid = 0

        for dim in result["dimensions"]:
            all_dim_evidence: list[dict[str, Any]] = []
            for finding in dim["paper_findings"]:
                all_dim_evidence.extend(finding["evidence"])

            case_verified += len(dim["comparative_verified_citations"])
            case_invalid += len(dim["comparative_invalid_citations"])
            comp_audit = audit_claim_support(
                text=dim["comparative_analysis"],
                verified_citations=dim["comparative_verified_citations"],
                context_items=all_dim_evidence,
                is_not_reported=(dim["status"] == "not_reported"),
            )
            case_uncited += comp_audit["uncited_claim_count"]
            case_cited_sents += comp_audit["cited_sentence_count"]
            case_cited_supported += comp_audit["cited_lexically_supported"]
            case_cited_unsupported += comp_audit["cited_but_unsupported_count"]

            for finding in dim["paper_findings"]:
                attribution_slots_total += 1
                pid = finding["paper_id"]
                ev_ok = all(ev["paper_id"] == pid for ev in finding["evidence"])
                cit_ok = all(c["paper_id"] == pid for c in finding["verified_citations"])
                slot_attrib_ok = ev_ok and cit_ok and not finding["invalid_citations"]
                if slot_attrib_ok:
                    attribution_slots_ok += 1
                if len(target_files) >= 3:
                    three_paper_slots_total += 1
                    if slot_attrib_ok:
                        three_paper_slots_ok += 1

                case_verified += len(finding["verified_citations"])
                case_invalid += len(finding["invalid_citations"])
                slot_audit = audit_claim_support(
                    text=finding["summary"],
                    verified_citations=finding["verified_citations"],
                    context_items=finding["evidence"],
                    is_not_reported=(finding["status"] != "supported"),
                )
                case_uncited += slot_audit["uncited_claim_count"]
                case_cited_sents += slot_audit["cited_sentence_count"]
                case_cited_supported += slot_audit["cited_lexically_supported"]
                case_cited_unsupported += slot_audit["cited_but_unsupported_count"]

                if (
                    len(claim_audit_samples) < 4
                    and finding["status"] == "supported"
                    and finding["verified_citations"]
                    and finding["evidence"]
                ):
                    cite0 = finding["verified_citations"][0]
                    ev0 = next(
                        (e for e in finding["evidence"] if e["chunk_id"] == cite0["chunk_id"]),
                        finding["evidence"][0],
                    )
                    claim_audit_samples.append(
                        {
                            "case_id": case["id"],
                            "dimension": dim["dimension_key"],
                            "paper_file": id_to_file[pid],
                            "claim_excerpt": finding["summary"][:220],
                            "verified_citation": cite0["raw_citation"],
                            "source_chunk_id": cite0["chunk_id"],
                            "source_section": cite0["section"],
                            "source_excerpt": ev0["text"][:180],
                            "lexical_supported": slot_audit["cited_but_unsupported_count"] == 0,
                        }
                    )

        total_verified_cites += case_verified
        total_invalid_cites += case_invalid
        total_uncited_claims += case_uncited
        total_cited_sentences += case_cited_sents
        total_cited_lexically_supported += case_cited_supported
        total_cited_but_unsupported += case_cited_unsupported

        slot_outcomes: list[dict[str, Any]] = []
        for exp in case.get("expected_slots", []):
            dim_obj = dim_by_key[exp["dimension"]]
            finding = next(
                f for f in dim_obj["paper_findings"] if id_to_file[f["paper_id"]] == exp["paper_file"]
            )
            actual_status = finding["status"]
            if exp["expected_status"] == "not_reported":
                not_reported_total += 1
                ok = actual_status == "not_reported"
                if ok:
                    not_reported_passed += 1
            else:
                supported_checks_total += 1
                combined_text = " ".join(ev["text"].lower() for ev in finding["evidence"])
                phrase_hit = any(ph.lower() in combined_text for ph in exp.get("required_any_phrases", []))
                ok = actual_status == "supported" and phrase_hit
                if ok:
                    supported_checks_passed += 1

            slot_outcomes.append(
                {
                    "dimension": exp["dimension"],
                    "paper_file": exp["paper_file"],
                    "expected_status": exp["expected_status"],
                    "actual_status": actual_status,
                    "passed": ok,
                }
            )

        case_reports.append(
            {
                "case_id": case["id"],
                "scenario": case["scenario"],
                "papers": target_files,
                "mode": result["mode"],
                "cross_paper_attribution_valid": result["cross_paper_attribution_valid"],
                "citations_valid": result["citations_valid"],
                "coverage_summary": result["coverage_summary"],
                "uncited_claim_count": case_uncited,
                "cited_sentence_count": case_cited_sents,
                "cited_but_unsupported_count": case_cited_unsupported,
                "cited_lexical_support_rate": (
                    round(case_cited_supported / case_cited_sents, 4) if case_cited_sents > 0 else None
                ),
                "verified_citation_count": case_verified,
                "invalid_citation_count": case_invalid,
                "latency_ms": round(elapsed_ms, 2),
                "expected_slot_outcomes": slot_outcomes,
            }
        )

    # Negative probe: verify audit detects a valid-format, valid-page citation paired with an unsupported claim
    dpr_id = papers_by_filename["dpr_2020.pdf"]["id"]
    dpr_chunks = chunk_repo.list_by_paper(dpr_id)
    negative_probe_report: dict[str, Any] = {}
    if dpr_chunks:
        c0 = dpr_chunks[0]
        from app.reasoning.context_builder import ContextItem

        probe_item = ContextItem(
            source_id="C1",
            chunk_id=c0["id"],
            paper_id=dpr_id,
            paper_title="Dense Passage Retrieval for Open-Domain Question Answering",
            paper_filename="dpr_2020.pdf",
            section=c0["section"],
            page_start=c0["page_start"],
            page_end=c0["page_end"],
            text=c0["text"],
            injection_flagged=False,
            rrf_score=0.03,
            rerank_score=0.9,
            dense_score=0.8,
            sparse_score=2.0,
        )
        probe_text = (
            "Dense Passage Retrieval achieves 99.9% accuracy on aerospace turbine metallurgy "
            f"[{probe_item.paper_title}, p. {probe_item.page_start}]."
        )
        probe_ver = verify_citations(probe_text, [probe_item])
        probe_audit = audit_claim_support(
            text=probe_text,
            verified_citations=probe_ver.verified,
            context_items=[probe_item],
        )
        negative_probe_report = {
            "description": "Format-valid and page-valid citation paired with fabricated claim.",
            "citation_validity_all_valid": probe_ver.all_valid,
            "uncited_claim_count": probe_audit["uncited_claim_count"],
            "cited_but_unsupported_count": probe_audit["cited_but_unsupported_count"],
            "cited_lexical_support_rate": probe_audit["cited_lexical_support_rate"],
        }

    total_cites = total_verified_cites + total_invalid_cites
    report = {
        "run_id": str(uuid4()),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "4B_paper_comparison",
        "dataset": {
            "name": raw["dataset_name"],
            "version": raw["version"],
            "total_cases": len(raw["cases"]),
        },
        "summary_metrics": {
            "dimension_evidence_coverage": round(
                supported_checks_passed / max(1, supported_checks_total), 4
            ),
            "dimension_checks_passed": f"{supported_checks_passed}/{supported_checks_total}",
            "citation_validity_rate": round(total_verified_cites / max(1, total_cites), 4),
            "total_verified_citations": total_verified_cites,
            "total_invalid_citations": total_invalid_cites,
            "uncited_claim_count": total_uncited_claims,
            "cited_sentence_count": total_cited_sentences,
            "cited_but_unsupported_count": total_cited_but_unsupported,
            "cited_lexical_support_rate": (
                round(total_cited_lexically_supported / total_cited_sentences, 4)
                if total_cited_sentences > 0
                else None
            ),
            "not_reported_accuracy": round(
                not_reported_passed / max(1, not_reported_total), 4
            ),
            "not_reported_checks_passed": f"{not_reported_passed}/{not_reported_total}",
            "paper_attribution_accuracy": round(
                attribution_slots_ok / max(1, attribution_slots_total), 4
            ),
            "attribution_slots_passed": f"{attribution_slots_ok}/{attribution_slots_total}",
            "three_paper_attribution_slots": f"{three_paper_slots_ok}/{three_paper_slots_total}",
            "end_to_end_latency_ms": _latency_summary(latencies_ms),
            "metric_definitions": {
                "dimension_evidence_coverage": f"Fraction of {supported_checks_total} manually labeled supported (case, dimension, paper) slots matched.",
                "citation_validity_rate": "Format + paper + page-span attribution check only; does NOT imply semantic entailment.",
                "uncited_claim_count": "Declarative factual sentences lacking a verified inline citation.",
                "cited_lexical_support_rate": "Deterministic lexical token overlap between each cited sentence and its exact cited chunk_id; NOT semantic entailment.",
                "not_reported_accuracy": f"Fraction of {not_reported_total} independent expected Not-Reported slots returning not_reported.",
                "paper_attribution_accuracy": f"Fraction of {attribution_slots_total} total paper slots (across 2- and 3-paper cases) with zero cross-paper leaks.",
            },
        },
        "claim_support_audit": {
            "positive_samples": claim_audit_samples,
            "negative_cited_but_unsupported_probe": negative_probe_report,
        },
        "cases": case_reports,
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "comparison_eval.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ScholarGPT Phase 4B Comparison Evaluation.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "backend" / "eval_corpus" / "results_phase4b",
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
        report = run_comparison_evaluation(
            settings=settings,
            dataset_path=PROJECT_ROOT / "backend" / "eval_corpus" / "comparison_eval_dataset.json",
            corpus_pdf_dir=PROJECT_ROOT / "backend" / "eval_corpus" / "pdfs",
            output_dir=args.output_dir,
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
