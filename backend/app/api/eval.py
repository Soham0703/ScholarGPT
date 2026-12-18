"""Evaluation run history and read-only benchmark artifact API endpoints."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Request

from app.api.dependencies import get_database, get_workspace_repo
from app.exceptions import InvalidDocumentError, NotFoundError
from app.storage.database import Database
from app.storage.repositories import WorkspaceRepository


router = APIRouter(tags=["evaluation"])

_DEFAULT_EVAL_CORPUS_DIR = Path(__file__).resolve().parents[2] / "eval_corpus"
_ARTIFACT_ID_RE = re.compile(r"^[a-z0-9_]{3,64}$")


@dataclass(frozen=True, slots=True)
class _EvalArtifactSpec:
    artifact_id: str
    phase: str
    eval_type: str
    title: str
    relative_path: str
    default_split: str
    caveats: tuple[str, ...]


_ARTIFACT_CATALOG: tuple[_EvalArtifactSpec, ...] = (
    _EvalArtifactSpec(
        artifact_id="phase3_dev",
        phase="Phase 3",
        eval_type="retrieval_ablation",
        title="4-Way Retrieval Ablation (Dev Split)",
        relative_path="results/ablation_dev.json",
        default_split="dev",
        caveats=(
            "Original Phase 3 timing boundary: single-run latency without cold-start vs warm-run repetition breakdown (addressed in Phase 3.1).",
            "Small 8-question dev split over 5 CC BY 4.0 NLP/RAG papers; model-judged Answer Faithfulness & Relevance are unmeasured (no external LLM judge).",
        ),
    ),
    _EvalArtifactSpec(
        artifact_id="phase3_test",
        phase="Phase 3",
        eval_type="retrieval_ablation",
        title="4-Way Retrieval Ablation (Held-Out Test Split)",
        relative_path="results/ablation_test.json",
        default_split="test",
        caveats=(
            "Original Phase 3 single-run timing benchmark; see Phase 3.1 Audit for repeated mean/median/p95 and cold-start measurements.",
            "Test set (16 total / 14 answerable / 2 unanswerable) contains lexical entity/terminology overlap with source passages; do not generalize broadly.",
        ),
    ),
    _EvalArtifactSpec(
        artifact_id="phase3_1_audit_dev",
        phase="Phase 3.1",
        eval_type="integrity_latency_audit",
        title="Integrity & Latency Audit (Dev Split)",
        relative_path="results_audit/ablation_dev.json",
        default_split="dev",
        caveats=(
            "3-repetition warm-query latency audit separating embedder/reranker/BM25 cold-start overhead from warm queries.",
            "Citation validity confirms format + paper + page-span attribution only, not semantic entailment; citation_evidence_support_rate is a lexical proxy.",
        ),
    ),
    _EvalArtifactSpec(
        artifact_id="phase3_1_audit_test",
        phase="Phase 3.1",
        eval_type="integrity_latency_audit",
        title="Integrity & Latency Audit (Held-Out Test Split)",
        relative_path="results_audit/ablation_test.json",
        default_split="test",
        caveats=(
            "Audited 3-repetition test measurements; distinguishes runtime errors from total and partial retrieval misses.",
            "Dataset v1.0.0 relies partially on exact lexical phrasing from papers; model-judged faithfulness/relevance are marked not_evaluated_no_llm_judge.",
        ),
    ),
    _EvalArtifactSpec(
        artifact_id="phase4a_multihop_dev",
        phase="Phase 4A",
        eval_type="multi_hop_retrieval",
        title="Multi-Hop Retrieval & Coverage Audit (Dev Split)",
        relative_path="results_phase4a/multihop_dev.json",
        default_split="dev",
        caveats=(
            "Dev split used for Phase 4A multi-hop development and Coverage Integrity Audit.",
            "Answer-generation metrics reflect Evidence-Only mode and separate runtime_complete_status_rate from ground_truth_complete_coverage_rate.",
        ),
    ),
    _EvalArtifactSpec(
        artifact_id="phase4a_multihop_test",
        phase="Phase 4A",
        eval_type="multi_hop_retrieval",
        title="Multi-Hop Retrieval & Coverage Audit (Held-Out Test Split)",
        relative_path="results_phase4a/multihop_test.json",
        default_split="test",
        caveats=(
            "Held-out 16-question test evaluation comparing single-pass vs bounded 2-hop retrieval (3 multi-target questions in test split).",
            "Distinguishes deterministic citation validity from ground-truth multi-target coverage completeness (e.g., partial coverage on test-13).",
        ),
    ),
    _EvalArtifactSpec(
        artifact_id="phase4b_comparison",
        phase="Phase 4B",
        eval_type="paper_comparison",
        title="Paper Comparison & Claim-Support Audit",
        relative_path="results_phase4b/comparison_eval.json",
        default_split="benchmark",
        caveats=(
            "6-case curated comparison suite over the 5-paper corpus in Evidence-Only mode.",
            "cited_lexical_support_rate measures deterministic token overlap against each exact cited chunk_id, NOT semantic entailment.",
        ),
    ),
    _EvalArtifactSpec(
        artifact_id="phase4c_contradiction_kg",
        phase="Phase 4C",
        eval_type="contradiction_and_kg",
        title="Contradiction Discovery & Knowledge Graph Eval",
        relative_path="results_phase4c/phase4c_eval.json",
        default_split="benchmark",
        caveats=(
            "The 5 CC BY 4.0 papers contain 0 genuine direct contradictions under identical experimental conditions.",
            "1.00 scores on controlled cases c4c-01..c4c-08 verify deterministic rule/contract boundaries on small synthetic inputs, not broad unseen generalization.",
            "Contradiction confidence scores use deterministic_heuristic_uncalibrated scoring, not calibrated probabilities.",
        ),
    ),
)

_ARTIFACT_BY_ID: dict[str, _EvalArtifactSpec] = {
    item.artifact_id: item for item in _ARTIFACT_CATALOG
}


def _resolve_eval_corpus_dir(request: Request) -> Path:
    custom = getattr(request.app.state, "eval_corpus_dir", None)
    return Path(custom) if custom is not None else _DEFAULT_EVAL_CORPUS_DIR


def _safe_artifact_file(corpus_dir: Path, spec: _EvalArtifactSpec) -> Path | None:
    root = corpus_dir.resolve()
    candidate = (root / spec.relative_path).resolve()
    if not candidate.is_relative_to(root):
        return None
    if not candidate.is_file():
        return None
    return candidate


def _extract_metadata(spec: _EvalArtifactSpec, file_path: Path | None) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "artifact_id": spec.artifact_id,
        "phase": spec.phase,
        "eval_type": spec.eval_type,
        "title": spec.title,
        "relative_path": spec.relative_path,
        "available": file_path is not None,
        "file_size_bytes": file_path.stat().st_size if file_path is not None else 0,
        "dataset_name": None,
        "dataset_version": None,
        "split": spec.default_split,
        "run_id": None,
        "timestamp_utc": None,
        "caveats": list(spec.caveats),
    }
    if file_path is None:
        return meta

    try:
        raw = json.loads(file_path.read_text(encoding="utf-8"))
    except Exception:
        meta["available"] = False
        return meta

    if isinstance(raw, dict):
        dataset_block = raw.get("dataset") if isinstance(raw.get("dataset"), dict) else {}
        meta["dataset_name"] = raw.get("dataset_name") or dataset_block.get("name")
        meta["dataset_version"] = raw.get("dataset_version") or dataset_block.get("version")
        meta["split"] = dataset_block.get("split") or spec.default_split
        meta["run_id"] = raw.get("run_id")
        meta["timestamp_utc"] = raw.get("timestamp_utc")
    return meta


@router.get("/api/workspaces/{workspace_id}/eval/runs")
def list_eval_runs(
    workspace_id: str,
    workspace_repo: WorkspaceRepository = Depends(get_workspace_repo),
    db: Database = Depends(get_database),
) -> list[dict[str, Any]]:
    """Return recorded evaluation runs for a workspace."""
    if not workspace_repo.get(workspace_id):
        raise NotFoundError(f"Workspace '{workspace_id}' not found.")

    with db.connection() as conn:
        rows = conn.execute(
            """
            SELECT id, workspace_id, dataset_name, dataset_version, split, summary_json, created_at
            FROM eval_runs
            WHERE workspace_id = ?
            ORDER BY created_at DESC
            """,
            (workspace_id,),
        ).fetchall()

    return [
        {
            "id": r["id"],
            "workspace_id": r["workspace_id"],
            "dataset_name": r["dataset_name"],
            "dataset_version": r["dataset_version"],
            "split": r["split"],
            "summary": json.loads(r["summary_json"]),
            "created_at": r["created_at"],
        }
        for r in rows
    ]


@router.get("/api/eval/artifacts")
def list_eval_artifacts(request: Request) -> list[dict[str, Any]]:
    """List allowlisted read-only saved evaluation artifacts with version and dataset metadata."""
    corpus_dir = _resolve_eval_corpus_dir(request)
    return [
        _extract_metadata(spec, _safe_artifact_file(corpus_dir, spec))
        for spec in _ARTIFACT_CATALOG
    ]


@router.get("/api/eval/artifacts/{artifact_id}")
def get_eval_artifact(artifact_id: str, request: Request) -> dict[str, Any]:
    """Read one allowlisted evaluation JSON artifact cleanly without altering disk state."""
    if not _ARTIFACT_ID_RE.match(artifact_id):
        raise InvalidDocumentError("Invalid artifact_id format.")
    spec = _ARTIFACT_BY_ID.get(artifact_id)
    if spec is None:
        raise NotFoundError(f"Evaluation artifact '{artifact_id}' is not in the allowlist.")

    corpus_dir = _resolve_eval_corpus_dir(request)
    file_path = _safe_artifact_file(corpus_dir, spec)
    if file_path is None:
        raise NotFoundError(f"Evaluation artifact '{artifact_id}' file is not available on disk.")

    data = json.loads(file_path.read_text(encoding="utf-8"))
    metadata = _extract_metadata(spec, file_path)
    return {
        "metadata": metadata,
        "data": data,
    }
