import { useCallback, useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertTriangle,
  ArrowRight,
  BookOpen,
  FileSearch,
  Filter,
  GitBranch,
  Network,
  RefreshCw,
  Search,
  Share2,
} from "lucide-react";

import { ApiClientError } from "../api/client";
import { api } from "../api/endpoints";
import type {
  KGEdgeEvidenceResponse,
  KGEdgeSchema,
  KGNodeSchema,
  KGPaperConnectionsResponse,
  KGProvenanceSchema,
  KGStatsResponse,
} from "../api/types";
import {
  SourceInspectorDrawer,
  type InspectorPayload,
  type SourcePassageItem,
} from "../components/evidence/SourceInspectorDrawer";
import { GraphCanvas, getEntityStyle } from "../components/graph/GraphCanvas";
import { Badge } from "../components/ui/Badge";
import { Button } from "../components/ui/Button";
import { Card, CardHeader } from "../components/ui/Card";
import { ToastBanner } from "../components/ui/ToastBanner";
import { useWorkspace } from "../context/WorkspaceContext";

type GraphExploreMode = "full" | "neighborhood" | "connections";

const ALL_ENTITY_TYPES = [
  "Paper",
  "Method",
  "Model",
  "Dataset",
  "EvaluationMetric",
  "ResearchConcept",
  "ResearchFinding",
  "Limitation",
];

function provenanceToSourceItems(provs: KGProvenanceSchema[]): SourcePassageItem[] {
  return provs.map((p, idx) => ({
    chunk_id: p.chunk_id || `prov-${idx}`,
    paper_id: p.paper_id,
    paper_title: p.paper_title || p.paper_filename || "Source Paper",
    paper_filename: p.paper_filename,
    section: p.section,
    page_start: p.page_start,
    page_end: p.page_end,
    text: p.excerpt || p.citation || "Provenance citation record.",
    citation: p.citation,
  }));
}

export function KnowledgeGraphPage() {
  const { selectedWorkspaceId, selectedWorkspace, papers } = useWorkspace();
  const completedPapers = useMemo(
    () => papers.filter((p) => p.status === "completed"),
    [papers]
  );

  // Graph data & stats
  const [stats, setStats] = useState<KGStatsResponse | null>(null);
  const [allNodes, setAllNodes] = useState<KGNodeSchema[]>([]);
  const [allEdges, setAllEdges] = useState<KGEdgeSchema[]>([]);
  const [loadingGraph, setLoadingGraph] = useState(false);
  const [buildingGraph, setBuildingGraph] = useState(false);
  const [includeContradictions, setIncludeContradictions] = useState(true);
  const [graphError, setGraphError] = useState<string | null>(null);
  const [graphSuccess, setGraphSuccess] = useState<string | null>(null);

  // Mode & filters
  const [mode, setMode] = useState<GraphExploreMode>("full");
  const [enabledTypes, setEnabledTypes] = useState<string[]>(ALL_ENTITY_TYPES);
  const [relationFilter, setRelationFilter] = useState<string>("");
  const [paperFilterId, setPaperFilterId] = useState<string>("");
  const [searchQuery, setSearchQuery] = useState("");
  const [hideVerboseLeaves, setHideVerboseLeaves] = useState(false);

  // Paper Neighborhood state
  const [neighborhoodPaperId, setNeighborhoodPaperId] = useState<string>("");
  const [neighborhoodHops, setNeighborhoodHops] = useState<number>(1);
  const [neighborhoodNodes, setNeighborhoodNodes] = useState<KGNodeSchema[]>([]);
  const [neighborhoodEdges, setNeighborhoodEdges] = useState<KGEdgeSchema[]>([]);
  const [loadingNeighborhood, setLoadingNeighborhood] = useState(false);

  // Paper Connections state
  const [connPaperA, setConnPaperA] = useState<string>("");
  const [connPaperB, setConnPaperB] = useState<string>("");
  const [connMaxDepth, setConnMaxDepth] = useState<number>(3);
  const [connectionsData, setConnectionsData] = useState<KGPaperConnectionsResponse | null>(null);
  const [loadingConnections, setLoadingConnections] = useState(false);

  // Selection & details inspector
  const [selectedNode, setSelectedNode] = useState<KGNodeSchema | null>(null);
  const [selectedEdgeEvidence, setSelectedEdgeEvidence] = useState<KGEdgeEvidenceResponse | null>(
    null
  );
  const [loadingEdgeEvidence, setLoadingEdgeEvidence] = useState(false);
  const [sourceDrawer, setSourceDrawer] = useState<InspectorPayload | null>(null);

  const loadWorkspaceGraph = useCallback(async (wsId: string, signal?: AbortSignal) => {
    setLoadingGraph(true);
    setGraphError(null);
    try {
      const [s, nodes, edges] = await Promise.all([
        api.getGraphStats(wsId, signal),
        api.listGraphNodes(wsId, { limit: 1500 }, signal),
        api.listGraphEdges(wsId, { limit: 3000 }, signal),
      ]);
      if (signal?.aborted) return;
      setStats(s);
      setAllNodes(nodes);
      setAllEdges(edges);
    } catch (err) {
      if (signal?.aborted) return;
      setGraphError(
        err instanceof ApiClientError ? err.message : "Failed to load workspace knowledge graph."
      );
      setStats(null);
      setAllNodes([]);
      setAllEdges([]);
    } finally {
      if (!signal?.aborted) setLoadingGraph(false);
    }
  }, []);

  // Reset safely when active workspace changes
  useEffect(() => {
    setSelectedNode(null);
    setSelectedEdgeEvidence(null);
    setSourceDrawer(null);
    setGraphError(null);
    setGraphSuccess(null);
    setMode("full");
    setRelationFilter("");
    setPaperFilterId("");
    setSearchQuery("");
    setNeighborhoodPaperId("");
    setNeighborhoodNodes([]);
    setNeighborhoodEdges([]);
    setConnPaperA("");
    setConnPaperB("");
    setConnectionsData(null);

    if (!selectedWorkspaceId) {
      setStats(null);
      setAllNodes([]);
      setAllEdges([]);
      return;
    }
    const controller = new AbortController();
    void loadWorkspaceGraph(selectedWorkspaceId, controller.signal);
    return () => controller.abort();
  }, [selectedWorkspaceId, loadWorkspaceGraph]);

  // Default paper pickers when completedPapers arrive
  useEffect(() => {
    if (completedPapers.length > 0 && !neighborhoodPaperId) {
      setNeighborhoodPaperId(completedPapers[0].id);
    }
    if (completedPapers.length >= 2 && (!connPaperA || !connPaperB)) {
      setConnPaperA(completedPapers[0].id);
      setConnPaperB(completedPapers[1].id);
    }
  }, [completedPapers, neighborhoodPaperId, connPaperA, connPaperB]);

  async function handleBuildGraph(rebuild: boolean) {
    if (!selectedWorkspaceId || buildingGraph) return;
    if (completedPapers.length === 0) {
      setGraphError("Upload and complete at least one paper in Library before building the graph.");
      return;
    }
    setBuildingGraph(true);
    setGraphError(null);
    setGraphSuccess(null);
    try {
      const nextStats = await api.buildKnowledgeGraph(selectedWorkspaceId, {
        rebuild,
        include_contradictions: includeContradictions,
      });
      await loadWorkspaceGraph(selectedWorkspaceId);
      setGraphSuccess(
        `Knowledge graph ${rebuild ? "rebuilt" : "updated"}: ${nextStats.node_count} node(s), ${nextStats.edge_count} edge(s).`
      );
    } catch (err) {
      setGraphError(
        err instanceof ApiClientError ? err.message : "Failed to build knowledge graph."
      );
    } finally {
      setBuildingGraph(false);
    }
  }

  async function handleLoadNeighborhood(targetPaperId?: string, targetHops?: number) {
    if (!selectedWorkspaceId) return;
    const pid = targetPaperId ?? neighborhoodPaperId;
    const hops = targetHops ?? neighborhoodHops;
    if (!pid) return;
    setLoadingNeighborhood(true);
    setGraphError(null);
    try {
      const res = await api.getPaperNeighborhood(selectedWorkspaceId, pid, hops);
      setNeighborhoodNodes(res.nodes);
      setNeighborhoodEdges(res.edges);
      setSelectedNode(res.center_node);
      setSelectedEdgeEvidence(null);
    } catch (err) {
      setGraphError(
        err instanceof ApiClientError
          ? err.message
          : "Failed to load paper neighborhood. Build the graph first."
      );
    } finally {
      setLoadingNeighborhood(false);
    }
  }

  async function handleFindConnections() {
    if (!selectedWorkspaceId || !connPaperA || !connPaperB) return;
    if (connPaperA === connPaperB) {
      setGraphError("Select two distinct papers to compute shared entities and paths.");
      return;
    }
    setLoadingConnections(true);
    setGraphError(null);
    try {
      const res = await api.getPaperConnections(
        selectedWorkspaceId,
        connPaperA,
        connPaperB,
        connMaxDepth
      );
      setConnectionsData(res);
    } catch (err) {
      setGraphError(
        err instanceof ApiClientError
          ? err.message
          : "Failed to query paper connections. Ensure both papers are in the built graph."
      );
    } finally {
      setLoadingConnections(false);
    }
  }

  async function handleInspectEdge(edge: KGEdgeSchema) {
    if (!selectedWorkspaceId) return;
    setLoadingEdgeEvidence(true);
    try {
      const detail = await api.getGraphEdgeEvidence(selectedWorkspaceId, edge.id);
      setSelectedEdgeEvidence(detail);
      setSelectedNode(null);
    } catch (err) {
      setGraphError(
        err instanceof ApiClientError ? err.message : "Failed to load edge evidence."
      );
    } finally {
      setLoadingEdgeEvidence(false);
    }
  }

  function openProvenanceDrawer(title: string, subtitle: string, provs: KGProvenanceSchema[]) {
    if (!selectedWorkspaceId) return;
    setSourceDrawer({
      title,
      subtitle,
      workspaceId: selectedWorkspaceId,
      passages: provenanceToSourceItems(provs),
      verifiedCitations: [],
      invalidCitations: [],
    });
  }

  // Visible subgraph for Full vs Neighborhood mode
  const availableRelationTypes = useMemo(() => {
    const base = mode === "neighborhood" ? neighborhoodEdges : allEdges;
    return Array.from(new Set(base.map((e) => e.relation_type))).sort();
  }, [mode, neighborhoodEdges, allEdges]);

  const { visibleNodes, visibleEdges, truncatedCount } = useMemo(() => {
    const baseNodes = mode === "neighborhood" ? neighborhoodNodes : allNodes;
    const baseEdges = mode === "neighborhood" ? neighborhoodEdges : allEdges;
    const q = searchQuery.trim().toLowerCase();

    let nodeSubset = baseNodes.filter((n) => {
      if (hideVerboseLeaves && (n.entity_type === "ResearchFinding" || n.entity_type === "Limitation")) {
        return false;
      }
      if (!enabledTypes.includes(n.entity_type)) return false;
      if (paperFilterId) {
        const ownsPaper =
          n.paper_id === paperFilterId ||
          n.provenance.some((p) => p.paper_id === paperFilterId);
        if (!ownsPaper) return false;
      }
      if (q) {
        const hay = `${n.label} ${n.canonical_key} ${n.aliases.join(" ")}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    const MAX_CANVAS_NODES = 160;
    let truncated = 0;
    if (nodeSubset.length > MAX_CANVAS_NODES) {
      // Prioritize Papers + higher-degree shared entities so graph stays readable
      const deg = new Map<string, number>();
      for (const e of baseEdges) {
        deg.set(e.source_node_id, (deg.get(e.source_node_id) ?? 0) + 1);
        deg.set(e.target_node_id, (deg.get(e.target_node_id) ?? 0) + 1);
      }
      truncated = nodeSubset.length - MAX_CANVAS_NODES;
      nodeSubset = [...nodeSubset]
        .sort((a, b) => {
          if (a.entity_type === "Paper" && b.entity_type !== "Paper") return -1;
          if (b.entity_type === "Paper" && a.entity_type !== "Paper") return 1;
          return (deg.get(b.id) ?? 0) - (deg.get(a.id) ?? 0);
        })
        .slice(0, MAX_CANVAS_NODES);
    }

    const visibleIds = new Set(nodeSubset.map((n) => n.id));
    const edgeSubset = baseEdges.filter((e) => {
      if (!visibleIds.has(e.source_node_id) || !visibleIds.has(e.target_node_id)) return false;
      if (relationFilter && e.relation_type !== relationFilter) return false;
      return true;
    });

    return { visibleNodes: nodeSubset, visibleEdges: edgeSubset, truncatedCount: truncated };
  }, [
    mode,
    neighborhoodNodes,
    neighborhoodEdges,
    allNodes,
    allEdges,
    enabledTypes,
    paperFilterId,
    searchQuery,
    relationFilter,
    hideVerboseLeaves,
  ]);

  const nodeById = useMemo(() => {
    const m = new Map<string, KGNodeSchema>();
    for (const n of allNodes) m.set(n.id, n);
    for (const n of neighborhoodNodes) m.set(n.id, n);
    return m;
  }, [allNodes, neighborhoodNodes]);

  const selectedNodeEdges = useMemo(() => {
    if (!selectedNode) return [];
    const base = mode === "neighborhood" ? neighborhoodEdges : allEdges;
    return base.filter(
      (e) => e.source_node_id === selectedNode.id || e.target_node_id === selectedNode.id
    );
  }, [selectedNode, mode, neighborhoodEdges, allEdges]);

  if (!selectedWorkspaceId || !selectedWorkspace) {
    return (
      <Card className="p-10 text-center">
        <Network className="mx-auto mb-3 h-7 w-7 text-slate-500" />
        <h1 className="text-base font-semibold text-slate-100">No Workspace Selected</h1>
        <p className="mt-1 text-xs text-slate-400">
          Select or create a workspace in Library to build and explore its persistent Research Knowledge Graph.
        </p>
        <div className="mt-4">
          <Link to="/library">
            <Button variant="primary" size="sm">
              Open Library
            </Button>
          </Link>
        </div>
      </Card>
    );
  }

  return (
    <div className="space-y-6">
      {/* Page Header & Build Controls */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <Network className="h-5 w-5 text-[#38BDF8]" />
            <h1 className="text-xl font-semibold tracking-tight text-slate-100">
              Research Knowledge Graph
            </h1>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Workspace-scoped graph connecting papers, methods, models, datasets, metrics, findings, limitations, and verified citations with chunk-level provenance.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-[#232B3A] bg-[#121721] px-2.5 py-1.5 text-xs text-slate-300">
            <input
              type="checkbox"
              checked={includeContradictions}
              onChange={(e) => setIncludeContradictions(e.target.checked)}
            />
            <span>Include Contradiction Links</span>
          </label>
          <Button
            variant="secondary"
            size="sm"
            loading={buildingGraph}
            disabled={completedPapers.length === 0}
            icon={<RefreshCw className="h-3.5 w-3.5" />}
            onClick={() => void handleBuildGraph(false)}
          >
            Update Graph
          </Button>
          <Button
            variant="primary"
            size="sm"
            loading={buildingGraph}
            disabled={completedPapers.length === 0}
            icon={<Network className="h-3.5 w-3.5" />}
            onClick={() => void handleBuildGraph(true)}
          >
            Rebuild Graph
          </Button>
        </div>
      </div>

      {graphError && (
        <ToastBanner tone="error" message={graphError} onDismiss={() => setGraphError(null)} />
      )}
      {graphSuccess && (
        <ToastBanner tone="success" message={graphSuccess} onDismiss={() => setGraphSuccess(null)} />
      )}

      {/* Backend Graph Statistics */}
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Card className="p-4">
          <p className="text-[11px] text-slate-400">Total Nodes</p>
          <p className="mt-1 font-mono text-2xl font-semibold text-slate-100 tabular-nums">
            {loadingGraph ? "—" : stats?.node_count ?? 0}
          </p>
          <p className="mt-0.5 font-mono text-[10px] text-slate-500">
            {Object.keys(stats?.nodes_by_type ?? {}).length} entity types populated
          </p>
        </Card>
        <Card className="p-4">
          <p className="text-[11px] text-slate-400">Total Relationships</p>
          <p className="mt-1 font-mono text-2xl font-semibold text-slate-100 tabular-nums">
            {loadingGraph ? "—" : stats?.edge_count ?? 0}
          </p>
          <p className="mt-0.5 font-mono text-[10px] text-slate-500">
            {Object.keys(stats?.edges_by_type ?? {}).length} relation types
          </p>
        </Card>
        <Card className="p-4">
          <p className="text-[11px] text-slate-400">Node Provenance</p>
          <p className="mt-1 font-mono text-2xl font-semibold text-[#6EE7B7] tabular-nums">
            {stats ? `${Math.round(stats.node_provenance_completeness * 100)}%` : "—"}
          </p>
          <p className="mt-0.5 font-mono text-[10px] text-slate-500">
            Backed by paper chunks
          </p>
        </Card>
        <Card className="p-4">
          <p className="text-[11px] text-slate-400">Edge Provenance</p>
          <p className="mt-1 font-mono text-2xl font-semibold text-[#38BDF8] tabular-nums">
            {stats ? `${Math.round(stats.edge_provenance_completeness * 100)}%` : "—"}
          </p>
          <p className="mt-0.5 font-mono text-[10px] text-slate-500">
            Verified source spans
          </p>
        </Card>
      </div>

      {/* Empty graph state */}
      {!loadingGraph && (stats?.node_count ?? 0) === 0 ? (
        <Card className="p-10 text-center">
          <Network className="mx-auto mb-3 h-8 w-8 text-slate-500" />
          <h2 className="text-sm font-semibold text-slate-100">
            Workspace Knowledge Graph Is Empty
          </h2>
          <p className="mx-auto mt-1 max-w-lg text-xs leading-relaxed text-slate-400">
            {completedPapers.length === 0
              ? `No completed papers are available in "${selectedWorkspace.name}" yet. Upload and index PDFs in Library first.`
              : `"${selectedWorkspace.name}" has ${completedPapers.length} completed paper(s). Click "Build / Update Graph" above to extract curated scientific entities, findings, and verified citations into SQLite.`}
          </p>
          {completedPapers.length > 0 && (
            <div className="mt-4">
              <Button
                variant="primary"
                size="sm"
                loading={buildingGraph}
                onClick={() => void handleBuildGraph(false)}
              >
                Build Knowledge Graph
              </Button>
            </div>
          )}
        </Card>
      ) : (
        <>
          {/* Exploration Mode Switcher & Filters */}
          <Card className="p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-1.5">
                {(
                  [
                    { id: "full", label: "Workspace Graph", icon: Network },
                    { id: "neighborhood", label: "Paper Neighborhood", icon: GitBranch },
                    { id: "connections", label: "Paper-to-Paper Paths", icon: Share2 },
                  ] as const
                ).map((tab) => {
                  const Icon = tab.icon;
                  return (
                    <button
                      key={tab.id}
                      type="button"
                      onClick={() => {
                        setMode(tab.id);
                        if (tab.id === "neighborhood" && neighborhoodPaperId) {
                          void handleLoadNeighborhood(neighborhoodPaperId, neighborhoodHops);
                        }
                      }}
                      className={`inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-xs font-medium transition-colors ${
                        mode === tab.id
                          ? "border-[#38BDF8]/50 bg-[#3B82F6]/15 text-slate-100"
                          : "border-[#232B3A] bg-[#0B0E14] text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      <Icon className="h-3.5 w-3.5" />
                      {tab.label}
                    </button>
                  );
                })}
              </div>

              {mode !== "connections" && (
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <label className="inline-flex cursor-pointer items-center gap-1.5 rounded border border-[#232B3A] bg-[#0B0E14] px-2.5 py-1 text-slate-300">
                    <input
                      type="checkbox"
                      checked={hideVerboseLeaves}
                      onChange={(e) => setHideVerboseLeaves(e.target.checked)}
                    />
                    <span>Declutter (hide Finding/Limitation leaves)</span>
                  </label>
                  <span className="font-mono text-[11px] text-slate-400">
                    {visibleNodes.length} nodes · {visibleEdges.length} edges
                  </span>
                </div>
              )}
            </div>

            {/* Mode-specific filter controls */}
            {mode === "neighborhood" && (
              <div className="flex flex-wrap items-center gap-2 border-t border-[#232B3A] pt-3 text-xs">
                <span className="text-slate-400">Center Paper:</span>
                <select
                  aria-label="Center paper for neighborhood"
                  value={neighborhoodPaperId}
                  onChange={(e) => {
                    setNeighborhoodPaperId(e.target.value);
                    void handleLoadNeighborhood(e.target.value, neighborhoodHops);
                  }}
                  className="h-8 max-w-sm rounded-md border border-[#232B3A] bg-[#0B0E14] px-2.5 text-xs text-slate-100"
                >
                  {completedPapers.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.title || p.original_filename}
                    </option>
                  ))}
                </select>
                <span className="text-slate-400">Hops:</span>
                <select
                  aria-label="Neighborhood hops"
                  value={neighborhoodHops}
                  onChange={(e) => {
                    const h = Number(e.target.value);
                    setNeighborhoodHops(h);
                    void handleLoadNeighborhood(neighborhoodPaperId, h);
                  }}
                  className="h-8 rounded-md border border-[#232B3A] bg-[#0B0E14] px-2 font-mono text-xs text-slate-100"
                >
                  <option value={1}>1 hop</option>
                  <option value={2}>2 hops</option>
                  <option value={3}>3 hops</option>
                </select>
                <Button
                  variant="secondary"
                  size="sm"
                  loading={loadingNeighborhood}
                  onClick={() => void handleLoadNeighborhood()}
                >
                  Refresh Subgraph
                </Button>
              </div>
            )}

            {mode === "connections" && (
              <div className="flex flex-wrap items-center gap-2 border-t border-[#232B3A] pt-3 text-xs">
                <select
                  aria-label="Paper A"
                  value={connPaperA}
                  onChange={(e) => setConnPaperA(e.target.value)}
                  className="h-8 max-w-xs rounded-md border border-[#232B3A] bg-[#0B0E14] px-2.5 text-xs text-slate-100"
                >
                  {completedPapers.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.title || p.original_filename}
                    </option>
                  ))}
                </select>
                <ArrowRight className="h-3.5 w-3.5 text-slate-500" />
                <select
                  aria-label="Paper B"
                  value={connPaperB}
                  onChange={(e) => setConnPaperB(e.target.value)}
                  className="h-8 max-w-xs rounded-md border border-[#232B3A] bg-[#0B0E14] px-2.5 text-xs text-slate-100"
                >
                  {completedPapers.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.title || p.original_filename}
                    </option>
                  ))}
                </select>
                <select
                  aria-label="Maximum path depth"
                  value={connMaxDepth}
                  onChange={(e) => setConnMaxDepth(Number(e.target.value))}
                  className="h-8 rounded-md border border-[#232B3A] bg-[#0B0E14] px-2 font-mono text-xs text-slate-100"
                >
                  <option value={2}>max 2 steps</option>
                  <option value={3}>max 3 steps</option>
                  <option value={4}>max 4 steps</option>
                </select>
                <Button
                  variant="primary"
                  size="sm"
                  loading={loadingConnections}
                  disabled={!connPaperA || !connPaperB || connPaperA === connPaperB}
                  onClick={() => void handleFindConnections()}
                >
                  Find Connections
                </Button>
              </div>
            )}

            {/* Graph node/edge filters (Workspace Graph & Neighborhood modes) */}
            {mode !== "connections" && (
              <div className="space-y-2.5 border-t border-[#232B3A] pt-3">
                <div className="flex flex-wrap items-center gap-2">
                  <div className="relative flex-1 min-w-[200px] max-w-sm">
                    <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
                    <input
                      type="text"
                      value={searchQuery}
                      onChange={(e) => setSearchQuery(e.target.value)}
                      placeholder="Filter nodes by label or alias..."
                      className="h-8 w-full rounded-md border border-[#232B3A] bg-[#0B0E14] pl-8 pr-3 text-xs text-slate-100 placeholder:text-slate-500 focus:border-[#3B82F6] focus:outline-none"
                    />
                  </div>

                  <select
                    aria-label="Filter by relation type"
                    value={relationFilter}
                    onChange={(e) => setRelationFilter(e.target.value)}
                    className="h-8 rounded-md border border-[#232B3A] bg-[#0B0E14] px-2.5 font-mono text-[11px] text-slate-200"
                  >
                    <option value="">All relations ({availableRelationTypes.length})</option>
                    {availableRelationTypes.map((rel) => (
                      <option key={rel} value={rel}>
                        {rel}
                      </option>
                    ))}
                  </select>

                  {mode === "full" && (
                    <select
                      aria-label="Filter by paper"
                      value={paperFilterId}
                      onChange={(e) => setPaperFilterId(e.target.value)}
                      className="h-8 max-w-xs rounded-md border border-[#232B3A] bg-[#0B0E14] px-2.5 text-xs text-slate-200"
                    >
                      <option value="">All papers</option>
                      {completedPapers.map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.title || p.original_filename}
                        </option>
                      ))}
                    </select>
                  )}
                </div>

                {/* Entity type filter chips */}
                <div className="flex flex-wrap items-center gap-1.5">
                  <Filter className="mr-1 h-3.5 w-3.5 text-slate-400" />
                  {ALL_ENTITY_TYPES.map((etype) => {
                    const active = enabledTypes.includes(etype);
                    const count = stats?.nodes_by_type?.[etype] ?? 0;
                    const st = getEntityStyle(etype);
                    return (
                      <button
                        key={etype}
                        type="button"
                        onClick={() =>
                          setEnabledTypes((prev) =>
                            prev.includes(etype)
                              ? prev.filter((x) => x !== etype)
                              : [...prev, etype]
                          )
                        }
                        className={`inline-flex items-center gap-1.5 rounded px-2 py-0.5 text-[11px] border transition-colors ${
                          active
                            ? st.badgeClass
                            : "border-[#232B3A] bg-[#0B0E14] text-slate-500"
                        }`}
                      >
                        <span>{st.shortLabel}</span>
                        <span className="font-mono text-[10px] opacity-80">{count}</span>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </Card>

          {truncatedCount > 0 && (
            <ToastBanner
              tone="info"
              message={`Showing top 160 connected nodes (${truncatedCount} lower-degree nodes hidden to prevent visual overlap). Use entity/relation filters or Paper Neighborhood to inspect specific subgraphs.`}
            />
          )}

          {/* Main Content Area */}
          {mode === "connections" ? (
            <Card className="p-5 space-y-4">
              {!connectionsData ? (
                <p className="py-10 text-center text-xs text-slate-400">
                  Select two papers above and click <span className="text-slate-200">Find Connections</span> to inspect shared entities and bounded graph paths.
                </p>
              ) : (
                <>
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#232B3A] pb-3">
                    <div className="flex flex-wrap items-center gap-2 text-xs">
                      <Badge tone="accent">{connectionsData.paper_a.label}</Badge>
                      <ArrowRight className="h-3.5 w-3.5 text-slate-500" />
                      <Badge tone="accent">{connectionsData.paper_b.label}</Badge>
                    </div>
                    <span className="font-mono text-xs text-slate-400">
                      {connectionsData.shared_entities.length} shared entities ·{" "}
                      {connectionsData.paths.length} path(s)
                    </span>
                  </div>

                  {/* Shared Entities */}
                  <div>
                    <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                      Shared Entities ({connectionsData.shared_entities.length})
                    </h3>
                    {connectionsData.shared_entities.length === 0 ? (
                      <p className="text-xs text-slate-500">No direct 1-hop shared entities found.</p>
                    ) : (
                      <div className="flex flex-wrap gap-2">
                        {connectionsData.shared_entities.map((ent) => {
                          const st = getEntityStyle(ent.entity_type);
                          return (
                            <button
                              key={ent.id}
                              type="button"
                              onClick={() => {
                                setSelectedNode(ent);
                                setSelectedEdgeEvidence(null);
                              }}
                              className={`inline-flex items-center gap-1.5 rounded border px-2.5 py-1 text-xs ${st.badgeClass}`}
                            >
                              <span className="font-mono text-[10px] opacity-80">
                                {st.shortLabel}
                              </span>
                              <span>{ent.label}</span>
                            </button>
                          );
                        })}
                      </div>
                    )}
                  </div>

                  {/* Connecting Paths */}
                  <div>
                    <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                      Bounded Paths ({connectionsData.paths.length})
                    </h3>
                    {connectionsData.paths.length === 0 ? (
                      <p className="text-xs text-slate-500">
                        No simple paths connecting these papers within depth {connMaxDepth}.
                      </p>
                    ) : (
                      <div className="space-y-2">
                        {connectionsData.paths.map((p, idx) => (
                          <div
                            key={idx}
                            className="flex flex-wrap items-center gap-1.5 rounded-md border border-[#232B3A] bg-[#0B0E14] p-3 text-xs"
                          >
                            <Badge tone="neutral" mono>
                              len {p.length}
                            </Badge>
                            {p.steps.map((step, sIdx) => {
                              const edgeObj = step.edge as Partial<KGEdgeSchema>;
                              return (
                                <span key={sIdx} className="inline-flex items-center gap-1.5">
                                  {sIdx === 0 && (
                                    <span className="font-medium text-slate-200">
                                      {step.from_node.label}
                                    </span>
                                  )}
                                  <button
                                    type="button"
                                    disabled={!edgeObj.id}
                                    onClick={() => {
                                      if (edgeObj.id) void handleInspectEdge(edgeObj as KGEdgeSchema);
                                    }}
                                    className="rounded border border-[#3B82F6]/40 bg-[#3B82F6]/10 px-1.5 py-0.5 font-mono text-[10px] text-[#93C5FD] hover:bg-[#3B82F6]/20"
                                  >
                                    --{String(edgeObj.relation_type || "LINK")}--&gt;
                                  </button>
                                  <span className="font-medium text-slate-100">
                                    {step.to_node.label}
                                  </span>
                                </span>
                              );
                            })}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </>
              )}
            </Card>
          ) : (
            <div className="grid gap-5 lg:grid-cols-12">
              {/* Interactive Canvas */}
              <div className="lg:col-span-8">
                <GraphCanvas
                  nodes={visibleNodes}
                  edges={visibleEdges}
                  selectedNodeId={selectedNode?.id ?? null}
                  selectedEdgeId={selectedEdgeEvidence?.edge.id ?? null}
                  highlightCenterPaperId={mode === "neighborhood" ? neighborhoodPaperId : null}
                  onSelectNode={(n) => {
                    setSelectedNode(n);
                    setSelectedEdgeEvidence(null);
                  }}
                  onSelectEdge={(edge) => void handleInspectEdge(edge)}
                />
              </div>

              {/* Right Node & Edge Details Inspector */}
              <Card className="lg:col-span-4 flex flex-col max-h-[620px]">
                <CardHeader
                  title={
                    selectedEdgeEvidence
                      ? "Relationship Provenance"
                      : selectedNode
                      ? "Entity Details & Provenance"
                      : "Inspector"
                  }
                  subtitle={
                    selectedEdgeEvidence
                      ? "Click supporting citation passages to read source chunks."
                      : selectedNode
                      ? `key: ${selectedNode.canonical_key}`
                      : "Click any node or edge in the canvas."
                  }
                />

                <div className="flex-1 space-y-4 overflow-y-auto p-4 text-xs">
                  {loadingEdgeEvidence && (
                    <p className="py-6 text-center text-slate-400">
                      Loading relationship provenance...
                    </p>
                  )}

                  {/* Edge Details View */}
                  {!loadingEdgeEvidence && selectedEdgeEvidence && (
                    <div className="space-y-3">
                      <div className="rounded-md border border-[#232B3A] bg-[#0B0E14] p-3">
                        <Badge tone="accent" mono>
                          {selectedEdgeEvidence.edge.relation_type}
                        </Badge>
                        <div className="mt-2 flex flex-wrap items-center gap-1.5 text-slate-100 font-medium">
                          <span>{selectedEdgeEvidence.source_node?.label ?? "Source"}</span>
                          <ArrowRight className="h-3.5 w-3.5 text-[#38BDF8]" />
                          <span>{selectedEdgeEvidence.target_node?.label ?? "Target"}</span>
                        </div>
                        <div className="mt-2 flex flex-wrap gap-2 font-mono text-[10px] text-slate-400">
                          <span>conf:{selectedEdgeEvidence.edge.confidence.toFixed(2)}</span>
                          <span>method:{selectedEdgeEvidence.edge.extraction_method}</span>
                          <span>
                            papers:{selectedEdgeEvidence.edge.supporting_paper_ids.length}
                          </span>
                        </div>
                      </div>

                      <div className="rounded-md border border-[#232B3A] bg-[#0B0E14] p-3">
                        <p className="mb-1 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                          Rationale
                        </p>
                        <p className="leading-relaxed text-slate-200">
                          {selectedEdgeEvidence.edge.rationale}
                        </p>
                      </div>

                      <ProvenanceSection
                        title="Edge Source Provenance"
                        provenance={selectedEdgeEvidence.edge.provenance}
                        onInspect={() =>
                          openProvenanceDrawer(
                            `${selectedEdgeEvidence.edge.relation_type} — Provenance`,
                            `${selectedEdgeEvidence.source_node?.label ?? ""} -> ${
                              selectedEdgeEvidence.target_node?.label ?? ""
                            }`,
                            selectedEdgeEvidence.edge.provenance
                          )
                        }
                      />
                    </div>
                  )}

                  {/* Node Details View */}
                  {!loadingEdgeEvidence && !selectedEdgeEvidence && selectedNode && (
                    <div className="space-y-4">
                      <div>
                        <div className="flex flex-wrap items-center gap-2">
                          <span
                            className={`inline-flex items-center rounded border px-2 py-0.5 text-xs font-medium ${
                              getEntityStyle(selectedNode.entity_type).badgeClass
                            }`}
                          >
                            {selectedNode.entity_type}
                          </span>
                          {selectedNode.paper_id && (
                            <Badge tone="neutral" mono>
                              paper:{selectedNode.paper_id.slice(0, 8)}
                            </Badge>
                          )}
                        </div>
                        <h3 className="mt-2 text-sm font-semibold text-slate-100">
                          {selectedNode.label}
                        </h3>
                        {selectedNode.description && (
                          <p className="mt-1 leading-relaxed text-slate-300">
                            {selectedNode.description}
                          </p>
                        )}
                        {selectedNode.aliases.length > 0 && (
                          <div className="mt-2 flex flex-wrap gap-1">
                            {selectedNode.aliases.map((a) => (
                              <span
                                key={a}
                                className="rounded border border-[#232B3A] bg-[#0B0E14] px-1.5 py-0.5 font-mono text-[10px] text-slate-400"
                              >
                                {a}
                              </span>
                            ))}
                          </div>
                        )}
                      </div>

                      {/* Connected relationships */}
                      <div>
                        <p className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                          Connected Relationships ({selectedNodeEdges.length})
                        </p>
                        {selectedNodeEdges.length === 0 ? (
                          <p className="text-slate-500">No visible edges under active filters.</p>
                        ) : (
                          <div className="space-y-1.5 max-h-48 overflow-y-auto pr-1">
                            {selectedNodeEdges.map((edge) => {
                              const outgoing = edge.source_node_id === selectedNode.id;
                              const other = nodeById.get(
                                outgoing ? edge.target_node_id : edge.source_node_id
                              );
                              return (
                                <button
                                  key={edge.id}
                                  type="button"
                                  onClick={() => void handleInspectEdge(edge)}
                                  className="w-full rounded border border-[#232B3A] bg-[#0B0E14] px-2.5 py-2 text-left transition-colors hover:border-[#38BDF8]"
                                >
                                  <div className="flex items-center justify-between gap-2">
                                    <span className="font-mono text-[10px] text-[#38BDF8]">
                                      {outgoing ? "OUT" : "IN"} · {edge.relation_type}
                                    </span>
                                    <span className="font-mono text-[10px] text-slate-500">
                                      inspect
                                    </span>
                                  </div>
                                  <p className="mt-0.5 truncate text-slate-200">
                                    {other?.label ?? (outgoing ? edge.target_node_id : edge.source_node_id)}
                                  </p>
                                </button>
                              );
                            })}
                          </div>
                        )}
                      </div>

                      <ProvenanceSection
                        title="Node Source Provenance"
                        provenance={selectedNode.provenance}
                        onInspect={() =>
                          openProvenanceDrawer(
                            `${selectedNode.label} (${selectedNode.entity_type})`,
                            `${selectedNode.provenance.length} provenance record(s)`,
                            selectedNode.provenance
                          )
                        }
                      />
                    </div>
                  )}

                  {!loadingEdgeEvidence && !selectedEdgeEvidence && !selectedNode && (
                    <div className="py-12 text-center text-slate-500">
                      <AlertTriangle className="mx-auto mb-2 h-5 w-5 text-slate-600" />
                      Click any node or connecting line in the Knowledge Graph canvas to inspect its canonical key, connected entities, citations, and source chunks.
                    </div>
                  )}
                </div>
              </Card>
            </div>
          )}
        </>
      )}

      <SourceInspectorDrawer
        payload={sourceDrawer}
        onClose={() => setSourceDrawer(null)}
      />
    </div>
  );
}

function ProvenanceSection({
  title,
  provenance,
  onInspect,
}: {
  title: string;
  provenance: KGProvenanceSchema[];
  onInspect: () => void;
}) {
  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between gap-2">
        <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          {title} ({provenance.length})
        </p>
        {provenance.length > 0 && (
          <Button
            variant="ghost"
            size="sm"
            icon={<FileSearch className="h-3 w-3" />}
            onClick={onInspect}
          >
            Inspect Chunks
          </Button>
        )}
      </div>

      {provenance.length === 0 ? (
        <p className="text-slate-500">No source provenance records attached.</p>
      ) : (
        provenance.slice(0, 6).map((prov, idx) => (
          <div
            key={`${prov.chunk_id}-${idx}`}
            className="rounded border border-[#232B3A] bg-[#0B0E14] p-2.5 space-y-1"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1 font-medium text-slate-200 truncate">
                <BookOpen className="h-3 w-3 shrink-0 text-[#38BDF8]" />
                <span className="truncate">{prov.paper_title || prov.paper_filename}</span>
              </span>
              <Badge tone="neutral" mono className="shrink-0">
                {prov.page_start === prov.page_end
                  ? `p. ${prov.page_start}`
                  : `pp. ${prov.page_start}-${prov.page_end}`}
              </Badge>
            </div>
            {prov.section && (
              <p className="font-mono text-[10px] text-slate-500">{prov.section}</p>
            )}
            {prov.excerpt && (
              <p className="line-clamp-3 text-[11px] leading-relaxed text-slate-300">
                {prov.excerpt}
              </p>
            )}
          </div>
        ))
      )}
    </div>
  );
}
