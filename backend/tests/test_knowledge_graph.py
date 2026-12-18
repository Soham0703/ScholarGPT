"""Deterministic unit and integration tests for Phase 4C Research Knowledge Graph."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.reasoning.knowledge_graph import normalize_entity_name
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.sparse_store import BM25WorkspaceCache
from app.retrieval.vector_store import FaissVectorStore
from app.storage.database import Database
from app.storage.repositories import ChunkRepository
from tests.conftest import build_pdf_bytes
from tests.test_qa_and_llm import DeterministicStubEmbedder


@contextmanager
def _make_client(tmp_path) -> Iterator[TestClient]:
    settings = Settings(
        app_env="test",
        database_path=tmp_path / "kg_test.db",
        upload_dir=tmp_path / "uploads",
        index_dir=tmp_path / "indexes",
        gemini_api_key=None,
    )
    app = create_app(settings, embedder=DeterministicStubEmbedder(), llm_provider=None)
    with TestClient(app) as test_client:
        yield test_client


def test_node_creation_and_entity_normalization(tmp_path) -> None:
    # Curated canonical normalization without collapsing distinct concepts
    assert normalize_entity_name("DPR", "Method") == normalize_entity_name("Dense Passage Retrieval", "Method")
    assert normalize_entity_name("NQ", "Dataset") == normalize_entity_name("Natural Questions", "Dataset")
    assert normalize_entity_name("Prefix-Tuning", "Method")[0] != normalize_entity_name("Fine-Tuning", "Method")[0]
    assert normalize_entity_name("Exact Match", "EvaluationMetric")[0] != normalize_entity_name("F1 Score", "EvaluationMetric")[0]
    assert normalize_entity_name("SQuAD v1.1", "Dataset")[0] != normalize_entity_name("SQuAD 2.0", "Dataset")[0]

    with _make_client(tmp_path) as client:
        ws = client.post("/api/workspaces", json={"name": "KG Norm WS"}).json()["id"]

        client.post(
            f"/api/workspaces/{ws}/documents",
            files={
                "file": (
                    "paper_a.pdf",
                    build_pdf_bytes(
                        [
                            [
                                "Abstract",
                                "We evaluate DPR on Natural Questions (NQ) using Exact Match (EM) and BERT-base.",
                                "Results show DPR outperforms BM25 on Natural Questions with 41.5% EM.",
                            ]
                        ],
                        title="DPR Paper A",
                        author="Vladimir Karpukhin",
                    ),
                    "application/pdf",
                )
            },
        )
        client.post(
            f"/api/workspaces/{ws}/documents",
            files={
                "file": (
                    "paper_b.pdf",
                    build_pdf_bytes(
                        [
                            [
                                "Experiments",
                                "We build on Dense Passage Retrieval (Karpukhin et al., 2020) and Prefix-Tuning compared to Fine-Tuning on NQ.",
                                "Unlike DPR, Prefix-Tuning freezes model weights and keeps 0.1% parameters, though it struggles on unseen domains.",
                            ]
                        ],
                        title="Extension Study B",
                    ),
                    "application/pdf",
                )
            },
        )

        stats = client.post(f"/api/workspaces/{ws}/graph/build", json={"rebuild": True}).json()
        assert stats["node_provenance_completeness"] == 1.0
        assert stats["edge_provenance_completeness"] == 1.0
        assert stats["nodes_by_type"]["Paper"] == 2
        assert "Method" in stats["nodes_by_type"]
        assert "Dataset" in stats["nodes_by_type"]
        assert "EvaluationMetric" in stats["nodes_by_type"]
        assert "ResearchFinding" in stats["nodes_by_type"]
        assert "Limitation" in stats["nodes_by_type"]

        datasets = client.get(f"/api/workspaces/{ws}/graph/nodes", params={"entity_type": "Dataset"}).json()
        nq_nodes = [n for n in datasets if n["canonical_key"] == "dataset:natural_questions"]
        assert len(nq_nodes) == 1
        assert len(nq_nodes[0]["provenance"]) >= 2


def test_relationship_provenance_citations_and_no_string_sim_edges(tmp_path) -> None:
    with _make_client(tmp_path) as client:
        ws = client.post("/api/workspaces", json={"name": "KG Provenance WS"}).json()["id"]

        p1 = client.post(
            f"/api/workspaces/{ws}/documents",
            files={
                "file": (
                    "dpr_2020.pdf",
                    build_pdf_bytes(
                        [["Introduction", "Dense Passage Retrieval uses bi-encoder BERT-base and outperforms BM25 on Natural Questions."]],
                        title="Dense Passage Retrieval for Open-Domain QA",
                        author="Vladimir Karpukhin",
                    ),
                    "application/pdf",
                )
            },
        ).json()["id"]
        p2 = client.post(
            f"/api/workspaces/{ws}/documents",
            files={
                "file": (
                    "fid_2021.pdf",
                    build_pdf_bytes(
                        [["Related Work", "Fusion-in-Decoder extends Dense Passage Retrieval (Karpukhin et al., 2020) using T5-base on Natural Questions."]],
                        title="Leveraging Passage Retrieval with Generative Models",
                    ),
                    "application/pdf",
                )
            },
        ).json()["id"]
        client.post(
            f"/api/workspaces/{ws}/documents",
            files={
                "file": (
                    "unrelated_2022.pdf",
                    build_pdf_bytes(
                        [["Introduction", "Prefix-Tuning and Fine-Tuning have similar names yet differ completely in parameter updates."]],
                        title="Unrelated Adaptation Paper",
                    ),
                    "application/pdf",
                )
            },
        )

        client.post(f"/api/workspaces/{ws}/graph/build", json={"rebuild": True})

        cites = client.get(f"/api/workspaces/{ws}/graph/edges", params={"relation_type": "PAPER_CITES_PAPER"}).json()
        assert len(cites) == 1
        ev_resp = client.get(f"/api/workspaces/{ws}/graph/edges/{cites[0]['id']}/evidence").json()
        assert ev_resp["source_node"]["paper_id"] == p2
        assert ev_resp["target_node"]["paper_id"] == p1
        assert ev_resp["edge"]["provenance"][0]["page_start"] == 1

        sim_edges = client.get(f"/api/workspaces/{ws}/graph/edges", params={"relation_type": "METHOD_SIMILAR_TO_METHOD"}).json()
        assert all(e["provenance"] and e["supporting_paper_ids"] for e in sim_edges)

        nb = client.get(f"/api/workspaces/{ws}/graph/papers/{p1}/neighborhood", params={"hops": 1}).json()
        assert nb["center_node"]["paper_id"] == p1
        assert len(nb["nodes"]) >= 3

        conns = client.get(
            f"/api/workspaces/{ws}/graph/connections",
            params={"paper_a_id": p1, "paper_b_id": p2, "max_depth": 2},
        ).json()
        assert conns["shared_entities"]
        assert conns["paths"]

        stats_before = client.get(f"/api/workspaces/{ws}/graph/stats").json()
        stats_after = client.post(f"/api/workspaces/{ws}/graph/build", json={"rebuild": False}).json()
        assert stats_before["node_count"] == stats_after["node_count"]
        assert stats_before["edge_count"] == stats_after["edge_count"]


def test_incremental_updates_and_paper_deletion_cleanup(tmp_path) -> None:
    with _make_client(tmp_path) as client:
        ws = client.post("/api/workspaces", json={"name": "KG Cleanup WS"}).json()["id"]

        p1 = client.post(
            f"/api/workspaces/{ws}/documents",
            files={
                "file": (
                    "p1.pdf",
                    build_pdf_bytes([["Method", "Dense Passage Retrieval evaluates on Natural Questions with Exact Match (EM)."]], title="Paper One"),
                    "application/pdf",
                )
            },
        ).json()["id"]
        client.post(f"/api/workspaces/{ws}/graph/build", json={"paper_ids": [p1]})
        s1 = client.get(f"/api/workspaces/{ws}/graph/stats").json()
        assert s1["nodes_by_type"]["Paper"] == 1

        p2 = client.post(
            f"/api/workspaces/{ws}/documents",
            files={
                "file": (
                    "p2.pdf",
                    build_pdf_bytes([["Method", "Prefix-Tuning evaluates on WebNLG and Natural Questions using BLEU."]], title="Paper Two"),
                    "application/pdf",
                )
            },
        ).json()["id"]
        s2 = client.post(f"/api/workspaces/{ws}/graph/build", json={"paper_ids": [p2]}).json()
        assert s2["nodes_by_type"]["Paper"] == 2
        ds_keys = {n["canonical_key"] for n in client.get(f"/api/workspaces/{ws}/graph/nodes", params={"entity_type": "Dataset"}).json()}
        assert {"dataset:natural_questions", "dataset:webnlg"}.issubset(ds_keys)

        del_resp = client.delete(f"/api/workspaces/{ws}/documents/{p2}")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True

        s3 = client.get(f"/api/workspaces/{ws}/graph/stats").json()
        assert s3["nodes_by_type"]["Paper"] == 1
        ds_after = client.get(f"/api/workspaces/{ws}/graph/nodes", params={"entity_type": "Dataset"}).json()
        keys_after = {n["canonical_key"] for n in ds_after}
        assert "dataset:natural_questions" in keys_after
        assert "dataset:webnlg" not in keys_after
        nq_prov_pids = {prov["paper_id"] for prov in ds_after[0]["provenance"]}
        assert nq_prov_pids == {p1}


def test_workspace_graph_isolation_and_contradiction_edges(tmp_path) -> None:
    with _make_client(tmp_path) as client:
        ws_a = client.post("/api/workspaces", json={"name": "WS A"}).json()["id"]
        ws_b = client.post("/api/workspaces", json={"name": "WS B"}).json()["id"]

        client.post(
            f"/api/workspaces/{ws_a}/documents",
            files={
                "file": (
                    "ca.pdf",
                    build_pdf_bytes([["Results", "Dense Passage Retrieval on Natural Questions outperforms BM25 and improves Exact Match (EM) to 41.5%."]], title="Conflict A"),
                    "application/pdf",
                )
            },
        )
        client.post(
            f"/api/workspaces/{ws_a}/documents",
            files={
                "file": (
                    "cb.pdf",
                    build_pdf_bytes([["Results", "Dense Passage Retrieval on Natural Questions underperforms BM25 and degrades Exact Match (EM) to 28.0%."]], title="Conflict B"),
                    "application/pdf",
                )
            },
        )
        client.post(
            f"/api/workspaces/{ws_b}/documents",
            files={
                "file": (
                    "wb.pdf",
                    build_pdf_bytes([["Method", "Prefix-Tuning evaluates on E2E using BLEU."]], title="WS B Only"),
                    "application/pdf",
                )
            },
        )

        assert client.post(f"/api/workspaces/{ws_a}/contradictions/discover", json={"force_evidence_only": True}).status_code == 201
        stats_a = client.post(f"/api/workspaces/{ws_a}/graph/build", json={"rebuild": True, "include_contradictions": True}).json()
        client.post(f"/api/workspaces/{ws_b}/graph/build", json={"rebuild": True})

        assert stats_a["edges_by_type"].get("FINDING_CONTRADICTS_FINDING", 0) >= 1
        assert stats_a["edges_by_type"].get("PAPER_DISAGREES_WITH_FINDING", 0) >= 1

        nodes_a = {n["id"] for n in client.get(f"/api/workspaces/{ws_a}/graph/nodes").json()}
        nodes_b = {n["id"] for n in client.get(f"/api/workspaces/{ws_b}/graph/nodes").json()}
        assert nodes_a.isdisjoint(nodes_b)
        edges_a = client.get(f"/api/workspaces/{ws_a}/graph/edges").json()
        assert client.get(f"/api/workspaces/{ws_b}/graph/edges/{edges_a[0]['id']}/evidence").status_code == 404


def test_negative_misleading_keyword_and_ambiguous_citation_guards(tmp_path) -> None:
    with _make_client(tmp_path) as client:
        ws = client.post("/api/workspaces", json={"name": "KG Negative Guards WS"}).json()["id"]

        client.post(
            f"/api/workspaces/{ws}/documents",
            files={
                "file": (
                    "short_author.pdf",
                    build_pdf_bytes(
                        [
                            [
                                "Introduction",
                                "Earlier work mentioned BART without proposing a new architecture.",
                                "P-tuning (Liu et al., 2021) shows that updating prompt embeddings improves GPT-2 accuracy.",
                            ]
                        ],
                        title="Study on Short Title",
                        author="Bo Li",
                    ),
                    "application/pdf",
                )
            },
        )
        client.post(
            f"/api/workspaces/{ws}/documents",
            files={
                "file": (
                    "contrast_paper.pdf",
                    build_pdf_bytes(
                        [
                            [
                                "Experiments",
                                "Unlike Fine-Tuning, Prefix-Tuning freezes backbone weights completely; our DPR outperforms BM25 cleanly.",
                                "We cite unrelated author Smith (2021) and discuss a short title without referencing any paper.",
                            ]
                        ],
                        title="Contrastive Analysis Paper",
                    ),
                    "application/pdf",
                )
            },
        )

        stats = client.post(f"/api/workspaces/{ws}/graph/build", json={"rebuild": True}).json()
        # No false PAPER_CITES_PAPER from short surname ("Li") or generic short title
        assert stats["edges_by_type"].get("PAPER_CITES_PAPER", 0) == 0
        # No false METHOD_SIMILAR_TO_METHOD from "Unlike..." or "outperforms" contrast
        assert stats["edges_by_type"].get("METHOD_SIMILAR_TO_METHOD", 0) == 0
        # No false PAPER_PROPOSES_MODEL from merely mentioning BART
        assert stats["edges_by_type"].get("PAPER_PROPOSES_MODEL", 0) == 0
        # No false PAPER_SUPPORTS_FINDING from third-party "P-tuning (Liu et al., 2021) shows..."
        assert stats["edges_by_type"].get("PAPER_SUPPORTS_FINDING", 0) == 0


def test_deletion_index_bm25_and_reindex_consistency(tmp_path) -> None:
    settings = Settings(
        app_env="test",
        database_path=tmp_path / "del_consistency.db",
        upload_dir=tmp_path / "uploads",
        index_dir=tmp_path / "indexes",
        gemini_api_key=None,
    )
    bm25_cache = BM25WorkspaceCache()
    embedder = DeterministicStubEmbedder()
    app = create_app(settings, embedder=embedder, llm_provider=None)
    with TestClient(app) as client:
        ws = client.post("/api/workspaces", json={"name": "Deletion Consistency WS"}).json()["id"]
        p1 = client.post(
            f"/api/workspaces/{ws}/documents",
            files={
                "file": (
                    "alpha.pdf",
                    build_pdf_bytes([["Results", "Alpha method on Natural Questions improves Exact Match (EM) to 45.0%."]], title="Alpha Paper"),
                    "application/pdf",
                )
            },
        ).json()["id"]
        p2 = client.post(
            f"/api/workspaces/{ws}/documents",
            files={
                "file": (
                    "beta.pdf",
                    build_pdf_bytes([["Results", "Beta method on Natural Questions degrades Exact Match (EM) to 20.0% and uses WebNLG."]], title="Beta Paper"),
                    "application/pdf",
                )
            },
        ).json()["id"]

        assert client.post(f"/api/workspaces/{ws}/index").status_code == 200
        assert client.post(f"/api/workspaces/{ws}/contradictions/discover", json={"force_evidence_only": True}).status_code == 201
        assert client.post(f"/api/workspaces/{ws}/graph/build", json={"rebuild": True}).status_code == 200

        store = FaissVectorStore(settings.resolved_index_dir() / ws)
        meta_before = store.get_metadata()
        assert meta_before["vector_count"] >= 2

        db = Database(settings.resolved_database_path())
        retriever = HybridRetriever(
            embedder=embedder,
            vector_store=store,
            chunk_repo=ChunkRepository(db),
            bm25_cache=bm25_cache,
        )
        # Warm BM25 cache before deletion
        res_before = retriever.search(workspace_id=ws, query="Beta method WebNLG")
        assert any(c.paper_id == p2 for c in res_before.candidates)

        # Delete Paper p2
        del1 = client.delete(f"/api/workspaces/{ws}/documents/{p2}")
        assert del1.status_code == 200
        assert del1.json()["removed_contradiction_reports"] >= 1

        # Repeated deletion returns clean 404 without corrupting workspace
        del2 = client.delete(f"/api/workspaces/{ws}/documents/{p2}")
        assert del2.status_code == 404
        assert client.get(f"/api/workspaces/{ws}/contradictions/reports").json() == []
        assert client.get(f"/api/workspaces/{ws}/contradictions/candidates").json() == []

        # Even before FAISS force_reindex, stale FAISS vectors NEVER surface deleted p2 chunks & BM25 cache invalidates
        res_after_del = retriever.search(workspace_id=ws, query="Beta method WebNLG")
        assert res_after_del.bm25_cache_hit is False
        assert all(c.paper_id == p1 for c in res_after_del.candidates)

        # Force reindex cleanly reconstructs exact vector count for surviving p1 chunks only
        idx_rebuilt = client.post(f"/api/workspaces/{ws}/index", json={"force_reindex": True}).json()
        assert idx_rebuilt["total_vectors"] == len(ChunkRepository(db).list_by_paper(p1))

        # Deleting the last remaining paper + force_reindex clears FAISS cleanly
        assert client.delete(f"/api/workspaces/{ws}/documents/{p1}").status_code == 200
        assert client.post(f"/api/workspaces/{ws}/index", json={"force_reindex": True}).json()["total_vectors"] == 0
        assert store.exists() is False
