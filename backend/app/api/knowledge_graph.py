"""API endpoints for workspace-scoped Research Knowledge Graph exploration."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.api.dependencies import get_knowledge_graph_service
from app.reasoning.knowledge_graph import KnowledgeGraphService
from app.schemas.knowledge_graph import (
    KGBuildRequest,
    KGEdgeEvidenceResponse,
    KGEdgeSchema,
    KGNeighborhoodResponse,
    KGNodeSchema,
    KGPaperConnectionsResponse,
    KGStatsResponse,
)


router = APIRouter(prefix="/api/workspaces/{workspace_id}/graph", tags=["knowledge-graph"])


@router.post("/build", response_model=KGStatsResponse)
def build_or_update_graph(
    workspace_id: str,
    payload: KGBuildRequest = KGBuildRequest(),
    service: KnowledgeGraphService = Depends(get_knowledge_graph_service),
) -> KGStatsResponse:
    """Build or incrementally update the workspace knowledge graph."""
    stats = service.build_or_update_graph(
        workspace_id,
        paper_ids=payload.paper_ids,
        rebuild=payload.rebuild,
        include_contradictions=payload.include_contradictions,
    )
    return KGStatsResponse(**stats)


@router.get("/stats", response_model=KGStatsResponse)
def get_graph_stats(
    workspace_id: str,
    service: KnowledgeGraphService = Depends(get_knowledge_graph_service),
) -> KGStatsResponse:
    """Retrieve node/edge counts and provenance completeness for a workspace graph."""
    return KGStatsResponse(**service.get_statistics(workspace_id))


@router.get("/nodes", response_model=list[KGNodeSchema])
def list_graph_nodes(
    workspace_id: str,
    entity_type: str | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=2000),
    service: KnowledgeGraphService = Depends(get_knowledge_graph_service),
) -> list[KGNodeSchema]:
    """List workspace knowledge graph nodes optionally filtered by entity type."""
    nodes = service.list_nodes(workspace_id, entity_type=entity_type, limit=limit)
    return [KGNodeSchema(**n) for n in nodes]


@router.get("/edges", response_model=list[KGEdgeSchema])
def list_graph_edges(
    workspace_id: str,
    relation_type: str | None = Query(default=None),
    node_id: str | None = Query(default=None),
    limit: int = Query(default=500, ge=1, le=5000),
    service: KnowledgeGraphService = Depends(get_knowledge_graph_service),
) -> list[KGEdgeSchema]:
    """List workspace knowledge graph edges optionally filtered by relation or endpoint."""
    edges = service.list_edges(workspace_id, relation_type=relation_type, node_id=node_id, limit=limit)
    return [KGEdgeSchema(**e) for e in edges]


@router.get("/edges/{edge_id}/evidence", response_model=KGEdgeEvidenceResponse)
def get_edge_evidence(
    workspace_id: str,
    edge_id: str,
    service: KnowledgeGraphService = Depends(get_knowledge_graph_service),
) -> KGEdgeEvidenceResponse:
    """Inspect verified paper/page provenance supporting a graph relationship."""
    payload = service.get_edge_evidence(workspace_id, edge_id)
    return KGEdgeEvidenceResponse(**payload)


@router.get("/papers/{paper_id}/neighborhood", response_model=KGNeighborhoodResponse)
def get_paper_neighborhood(
    workspace_id: str,
    paper_id: str,
    hops: int = Query(default=1, ge=1, le=3),
    service: KnowledgeGraphService = Depends(get_knowledge_graph_service),
) -> KGNeighborhoodResponse:
    """Explore a paper's multi-hop NetworkX ego subgraph."""
    payload = service.explore_paper_neighborhood(workspace_id, paper_id, hops=hops)
    return KGNeighborhoodResponse(**payload)


@router.get("/connections", response_model=KGPaperConnectionsResponse)
def get_paper_connections(
    workspace_id: str,
    paper_a_id: str = Query(...),
    paper_b_id: str = Query(...),
    max_depth: int = Query(default=3, ge=1, le=4),
    service: KnowledgeGraphService = Depends(get_knowledge_graph_service),
) -> KGPaperConnectionsResponse:
    """Find shared entities and bounded graph paths connecting two papers."""
    payload = service.find_paper_connections(
        workspace_id,
        paper_a_id,
        paper_b_id,
        max_depth=max_depth,
    )
    return KGPaperConnectionsResponse(**payload)
