"""Pydantic schemas for the workspace-scoped Research Knowledge Graph API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class KGProvenanceSchema(BaseModel):
    """Exact paper/page/chunk provenance record attached to graph entities and edges."""

    paper_id: str
    paper_title: str = ""
    paper_filename: str = ""
    chunk_id: str = ""
    page_start: int = 1
    page_end: int = 1
    section: str | None = None
    excerpt: str = ""
    citation: str = ""


class KGNodeSchema(BaseModel):
    """Serialized knowledge graph entity node."""

    id: str
    workspace_id: str
    entity_type: str
    canonical_key: str
    label: str
    aliases: list[str] = Field(default_factory=list)
    description: str | None = None
    paper_id: str | None = None
    provenance: list[KGProvenanceSchema] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str
    updated_at: str


class KGEdgeSchema(BaseModel):
    """Serialized knowledge graph relationship edge."""

    id: str
    workspace_id: str
    source_node_id: str
    target_node_id: str
    relation_type: str
    confidence: float
    extraction_method: str
    rationale: str
    provenance: list[KGProvenanceSchema] = Field(default_factory=list)
    supporting_paper_ids: list[str] = Field(default_factory=list)
    created_at: str
    updated_at: str


class KGBuildRequest(BaseModel):
    """Trigger incremental extraction or full workspace graph rebuild."""

    paper_ids: list[str] | None = None
    rebuild: bool = False
    include_contradictions: bool = True


class KGStatsResponse(BaseModel):
    """Summary statistics and provenance completeness for a workspace graph."""

    workspace_id: str
    node_count: int
    edge_count: int
    nodes_by_type: dict[str, int] = Field(default_factory=dict)
    edges_by_type: dict[str, int] = Field(default_factory=dict)
    node_provenance_completeness: float
    edge_provenance_completeness: float


class KGNeighborhoodResponse(BaseModel):
    """Local ego subgraph surrounding a paper node."""

    workspace_id: str
    center_node: KGNodeSchema
    hops: int
    nodes: list[KGNodeSchema] = Field(default_factory=list)
    edges: list[KGEdgeSchema] = Field(default_factory=list)


class KGPathStepSchema(BaseModel):
    """Single traversal step along a path between two papers."""

    from_node: KGNodeSchema
    to_node: KGNodeSchema
    edge: KGEdgeSchema | dict[str, Any] = Field(default_factory=dict)


class KGPathSchema(BaseModel):
    """One bounded simple path connecting two papers."""

    length: int
    steps: list[KGPathStepSchema] = Field(default_factory=list)


class KGPaperConnectionsResponse(BaseModel):
    """Shared entities and connecting paths between two papers."""

    workspace_id: str
    paper_a: KGNodeSchema
    paper_b: KGNodeSchema
    shared_entities: list[KGNodeSchema] = Field(default_factory=list)
    paths: list[KGPathSchema] = Field(default_factory=list)


class KGEdgeEvidenceResponse(BaseModel):
    """Detailed provenance inspection payload for a single graph edge."""

    edge: KGEdgeSchema
    source_node: KGNodeSchema | None = None
    target_node: KGNodeSchema | None = None
