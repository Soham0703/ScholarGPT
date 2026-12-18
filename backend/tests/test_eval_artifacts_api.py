"""API and security tests for the read-only evaluation artifact endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _build_test_client(tmp_path: Path, eval_corpus_dir: Path | None = None) -> TestClient:
    settings = Settings(
        app_env="test",
        database_path=tmp_path / "eval_api.db",
        upload_dir=tmp_path / "uploads",
        index_dir=tmp_path / "indexes",
        gemini_api_key=None,
    )
    app = create_app(settings)
    if eval_corpus_dir is not None:
        app.state.eval_corpus_dir = eval_corpus_dir
    return TestClient(app)


def test_eval_artifacts_list_and_load_real_saved_phases(tmp_path: Path) -> None:
    """Verify all 8 Phase 3/3.1/4A/4B/4C artifacts load with metadata and intact data."""
    with _build_test_client(tmp_path) as client:
        res = client.get("/api/eval/artifacts")
        assert res.status_code == 200
        items = res.json()
        assert len(items) == 8
        assert all(item["available"] is True for item in items)

        by_id = {item["artifact_id"]: item for item in items}
        assert set(by_id.keys()) == {
            "phase3_dev",
            "phase3_test",
            "phase3_1_audit_dev",
            "phase3_1_audit_test",
            "phase4a_multihop_dev",
            "phase4a_multihop_test",
            "phase4b_comparison",
            "phase4c_contradiction_kg",
        }
        assert by_id["phase3_1_audit_test"]["dataset_version"] == "1.0.0"
        assert by_id["phase4b_comparison"]["dataset_version"] == "1.0.0"
        assert by_id["phase4c_contradiction_kg"]["dataset_version"] == "1.0.0"

        for artifact_id in by_id:
            detail_res = client.get(f"/api/eval/artifacts/{artifact_id}")
            assert detail_res.status_code == 200
            body = detail_res.json()
            assert body["metadata"]["artifact_id"] == artifact_id
            assert isinstance(body["data"], dict)


def test_eval_artifacts_rejects_traversal_and_non_allowlisted_ids(tmp_path: Path) -> None:
    """Ensure arbitrary filesystem reads, path traversal, and unknown IDs are blocked."""
    # Place sensitive sentinel outside/inside to confirm never readable via artifact API
    (tmp_path / ".env").write_text("GEMINI_API_KEY=super-secret-value\n", encoding="utf-8")

    with _build_test_client(tmp_path, eval_corpus_dir=tmp_path) as client:
        for bad in (
            "..%2F.env",
            "../.env",
            ".env",
            "eval_dataset.json",
            "unknown_artifact",
            "PHASE3",
        ):
            r = client.get(f"/api/eval/artifacts/{bad}")
            assert r.status_code in {400, 404}
            assert "super-secret-value" not in r.text

        # Missing catalog files on an empty corpus dir return available=False and 404 on detail
        list_res = client.get("/api/eval/artifacts")
        assert list_res.status_code == 200
        assert all(item["available"] is False for item in list_res.json())
        missing = client.get("/api/eval/artifacts/phase3_test")
        assert missing.status_code == 404
