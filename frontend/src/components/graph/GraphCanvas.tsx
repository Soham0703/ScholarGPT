import React, { useMemo, useRef, useState } from "react";
import { Maximize2, ZoomIn, ZoomOut } from "lucide-react";

import type { KGEdgeSchema, KGNodeSchema } from "../../api/types";

export const ENTITY_STYLE: Record<
  string,
  { fill: string; stroke: string; badgeClass: string; shortLabel: string }
> = {
  Paper: {
    fill: "#0EA5E9",
    stroke: "#7DD3FC",
    badgeClass: "border-[#38BDF8]/40 bg-[#38BDF8]/15 text-[#7DD3FC]",
    shortLabel: "Paper",
  },
  Method: {
    fill: "#3B82F6",
    stroke: "#93C5FD",
    badgeClass: "border-[#3B82F6]/40 bg-[#3B82F6]/15 text-[#93C5FD]",
    shortLabel: "Method",
  },
  Model: {
    fill: "#6366F1",
    stroke: "#A5B4FC",
    badgeClass: "border-[#6366F1]/40 bg-[#6366F1]/15 text-[#C7D2FE]",
    shortLabel: "Model",
  },
  Dataset: {
    fill: "#10B981",
    stroke: "#6EE7B7",
    badgeClass: "border-[#10B981]/40 bg-[#10B981]/15 text-[#6EE7B7]",
    shortLabel: "Dataset",
  },
  EvaluationMetric: {
    fill: "#14B8A6",
    stroke: "#5EEAD4",
    badgeClass: "border-[#14B8A6]/40 bg-[#14B8A6]/15 text-[#5EEAD4]",
    shortLabel: "Metric",
  },
  ResearchConcept: {
    fill: "#F59E0B",
    stroke: "#FCD34D",
    badgeClass: "border-[#F59E0B]/40 bg-[#F59E0B]/15 text-[#FCD34D]",
    shortLabel: "Concept",
  },
  ResearchFinding: {
    fill: "#8B5CF6",
    stroke: "#C4B5FD",
    badgeClass: "border-[#8B5CF6]/40 bg-[#8B5CF6]/15 text-[#DDD6FE]",
    shortLabel: "Finding",
  },
  Limitation: {
    fill: "#EF4444",
    stroke: "#FCA5A5",
    badgeClass: "border-[#EF4444]/40 bg-[#EF4444]/15 text-[#FCA5A5]",
    shortLabel: "Limitation",
  },
};

export function getEntityStyle(entityType: string) {
  return (
    ENTITY_STYLE[entityType] ?? {
      fill: "#64748B",
      stroke: "#CBD5E1",
      badgeClass: "border-slate-600 bg-slate-800 text-slate-300",
      shortLabel: entityType,
    }
  );
}

interface PositionedNode {
  node: KGNodeSchema;
  x: number;
  y: number;
  degree: number;
  radius: number;
}

function hashSeed(input: string): number {
  let h = 2166136261;
  for (let i = 0; i < input.length; i += 1) {
    h ^= input.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0) / 4294967295;
}

function computeDeterministicLayout(
  nodes: KGNodeSchema[],
  edges: KGEdgeSchema[]
): Map<string, PositionedNode> {
  const width = 960;
  const height = 600;
  const cx = width / 2;
  const cy = height / 2;

  const degree = new Map<string, number>();
  const adj = new Map<string, string[]>();
  for (const n of nodes) {
    degree.set(n.id, 0);
    adj.set(n.id, []);
  }
  for (const e of edges) {
    if (!degree.has(e.source_node_id) || !degree.has(e.target_node_id)) continue;
    degree.set(e.source_node_id, (degree.get(e.source_node_id) ?? 0) + 1);
    degree.set(e.target_node_id, (degree.get(e.target_node_id) ?? 0) + 1);
    adj.get(e.source_node_id)!.push(e.target_node_id);
    adj.get(e.target_node_id)!.push(e.source_node_id);
  }

  const pos = new Map<string, { x: number; y: number; vx: number; vy: number }>();
  const papers = nodes.filter((n) => n.entity_type === "Paper");
  const paperRingR = Math.min(185, Math.max(85, papers.length * 36));

  papers.forEach((p, idx) => {
    const angle = (2 * Math.PI * idx) / Math.max(1, papers.length) - Math.PI / 2;
    pos.set(p.id, {
      x: cx + paperRingR * Math.cos(angle),
      y: cy + paperRingR * Math.sin(angle),
      vx: 0,
      vy: 0,
    });
  });

  // Initial deterministic coordinates for non-Paper nodes near connected hubs or outer ring
  for (const n of nodes) {
    if (pos.has(n.id)) continue;
    const neighbors = adj.get(n.id) ?? [];
    const anchorPts = neighbors
      .map((nb) => pos.get(nb))
      .filter((pt): pt is { x: number; y: number; vx: number; vy: number } => Boolean(pt));
    const angle = hashSeed(n.canonical_key || n.id) * 2 * Math.PI;
    const jitterR = 110 + hashSeed(`${n.id}-r`) * 145;
    if (anchorPts.length >= 2) {
      const mx = anchorPts.reduce((acc, a) => acc + a.x, 0) / anchorPts.length;
      const my = anchorPts.reduce((acc, a) => acc + a.y, 0) / anchorPts.length;
      pos.set(n.id, {
        x: mx + 48 * Math.cos(angle),
        y: my + 48 * Math.sin(angle),
        vx: 0,
        vy: 0,
      });
    } else if (anchorPts.length === 1) {
      const a = anchorPts[0];
      const outwardAngle = Math.atan2(a.y - cy, a.x - cx) + (hashSeed(n.id) - 0.5) * 1.4;
      pos.set(n.id, {
        x: a.x + jitterR * 0.85 * Math.cos(outwardAngle),
        y: a.y + jitterR * 0.85 * Math.sin(outwardAngle),
        vx: 0,
        vy: 0,
      });
    } else {
      pos.set(n.id, {
        x: cx + jitterR * Math.cos(angle),
        y: cy + jitterR * Math.sin(angle),
        vx: 0,
        vy: 0,
      });
    }
  }

  // Deterministic force relaxation (fast for <= 250 visible nodes)
  const ids = nodes.map((n) => n.id);
  const iterations = nodes.length > 150 ? 45 : 75;
  const repulsionK = nodes.length > 100 ? 3400 : 4800;

  for (let step = 0; step < iterations; step += 1) {
    for (let i = 0; i < ids.length; i += 1) {
      const idA = ids[i];
      const pA = pos.get(idA)!;
      for (let j = i + 1; j < ids.length; j += 1) {
        const idB = ids[j];
        const pB = pos.get(idB)!;
        const dx = pA.x - pB.x;
        const dy = pA.y - pB.y;
        const distSq = Math.max(48, dx * dx + dy * dy);
        const dist = Math.sqrt(distSq);
        const force = repulsionK / distSq;
        const fx = (dx / dist) * force;
        const fy = (dy / dist) * force;
        pA.vx += fx;
        pA.vy += fy;
        pB.vx -= fx;
        pB.vy -= fy;
      }
    }

    for (const e of edges) {
      const pSrc = pos.get(e.source_node_id);
      const pTgt = pos.get(e.target_node_id);
      if (!pSrc || !pTgt) continue;
      const dx = pTgt.x - pSrc.x;
      const dy = pTgt.y - pSrc.y;
      const dist = Math.max(1, Math.sqrt(dx * dx + dy * dy));
      const ideal = e.relation_type === "PAPER_CITES_PAPER" ? 190 : 125;
      const spring = (dist - ideal) * 0.032;
      const fx = (dx / dist) * spring;
      const fy = (dy / dist) * spring;
      pSrc.vx += fx;
      pSrc.vy += fy;
      pTgt.vx -= fx;
      pTgt.vy -= fy;
    }

    for (const n of nodes) {
      const p = pos.get(n.id)!;
      // Gentle center gravity
      p.vx += (cx - p.x) * 0.008;
      p.vy += (cy - p.y) * 0.008;

      const damp = n.entity_type === "Paper" ? 0.25 : 0.45;
      p.x = Math.max(48, Math.min(width - 48, p.x + Math.max(-18, Math.min(18, p.vx * damp))));
      p.y = Math.max(44, Math.min(height - 44, p.y + Math.max(-18, Math.min(18, p.vy * damp))));
      p.vx *= 0.2;
      p.vy *= 0.2;
    }
  }

  const out = new Map<string, PositionedNode>();
  for (const n of nodes) {
    const pt = pos.get(n.id)!;
    const deg = degree.get(n.id) ?? 0;
    const radius =
      n.entity_type === "Paper"
        ? 17
        : Math.min(14, 7.5 + Math.sqrt(deg) * 1.6);
    out.set(n.id, { node: n, x: pt.x, y: pt.y, degree: deg, radius });
  }
  return out;
}

interface GraphCanvasProps {
  nodes: KGNodeSchema[];
  edges: KGEdgeSchema[];
  selectedNodeId: string | null;
  selectedEdgeId: string | null;
  onSelectNode: (node: KGNodeSchema) => void;
  onSelectEdge: (edge: KGEdgeSchema) => void;
  highlightCenterPaperId?: string | null;
}

export function GraphCanvas({
  nodes,
  edges,
  selectedNodeId,
  selectedEdgeId,
  onSelectNode,
  onSelectEdge,
  highlightCenterPaperId,
}: GraphCanvasProps) {
  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null);
  const [zoom, setZoom] = useState<number>(1);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const dragRef = useRef<{ startX: number; startY: number; origX: number; origY: number } | null>(
    null
  );

  const layout = useMemo(() => computeDeterministicLayout(nodes, edges), [nodes, edges]);

  const activeFocusNodeId = hoveredNodeId ?? selectedNodeId;
  const focusNeighbors = useMemo(() => {
    const set = new Set<string>();
    if (!activeFocusNodeId) return set;
    set.add(activeFocusNodeId);
    for (const e of edges) {
      if (e.source_node_id === activeFocusNodeId) set.add(e.target_node_id);
      if (e.target_node_id === activeFocusNodeId) set.add(e.source_node_id);
    }
    return set;
  }, [activeFocusNodeId, edges]);

  function handlePointerDown(e: React.PointerEvent<SVGSVGElement>) {
    if ((e.target as HTMLElement).closest("[data-graph-interactive='true']")) return;
    dragRef.current = {
      startX: e.clientX,
      startY: e.clientY,
      origX: pan.x,
      origY: pan.y,
    };
  }

  function handlePointerMove(e: React.PointerEvent<SVGSVGElement>) {
    if (!dragRef.current) return;
    const dx = e.clientX - dragRef.current.startX;
    const dy = e.clientY - dragRef.current.startY;
    setPan({ x: dragRef.current.origX + dx, y: dragRef.current.origY + dy });
  }

  function handlePointerUp() {
    dragRef.current = null;
  }

  function handleWheel(e: React.WheelEvent<SVGSVGElement>) {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.12 : 0.9;
    setZoom((prev) => Math.max(0.4, Math.min(2.8, Number((prev * factor).toFixed(2)))));
  }

  function resetView() {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }

  const presentEntityTypes = useMemo(() => {
    const seen = new Set<string>();
    for (const n of nodes) seen.add(n.entity_type);
    return Array.from(seen);
  }, [nodes]);

  return (
    <div className="relative flex flex-col overflow-hidden rounded-lg border border-[#232B3A] bg-[#0B0E14]">
      {/* Canvas Controls & Legend Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#232B3A] bg-[#121721] px-3.5 py-2">
        <div className="flex flex-wrap items-center gap-2 text-[11px]">
          {presentEntityTypes.map((etype) => {
            const st = getEntityStyle(etype);
            return (
              <span key={etype} className="inline-flex items-center gap-1.5 text-slate-300">
                <span
                  className="inline-block h-2.5 w-2.5 rounded-full border"
                  style={{ backgroundColor: st.fill, borderColor: st.stroke }}
                />
                <span>{st.shortLabel}</span>
              </span>
            );
          })}
        </div>

        <div className="flex items-center gap-1">
          <button
            type="button"
            title="Zoom out"
            onClick={() => setZoom((z) => Math.max(0.4, Number((z - 0.15).toFixed(2))))}
            className="rounded border border-[#232B3A] bg-[#0B0E14] p-1.5 text-slate-300 hover:bg-[#181F2C]"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <span className="min-w-[44px] text-center font-mono text-[11px] text-slate-400">
            {Math.round(zoom * 100)}%
          </span>
          <button
            type="button"
            title="Zoom in"
            onClick={() => setZoom((z) => Math.min(2.8, Number((z + 0.15).toFixed(2))))}
            className="rounded border border-[#232B3A] bg-[#0B0E14] p-1.5 text-slate-300 hover:bg-[#181F2C]"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            title="Reset view"
            onClick={resetView}
            className="ml-1 inline-flex items-center gap-1 rounded border border-[#232B3A] bg-[#0B0E14] px-2 py-1 font-mono text-[10px] text-slate-300 hover:bg-[#181F2C]"
          >
            <Maximize2 className="h-3 w-3" />
            Fit
          </button>
        </div>
      </div>

      {/* Interactive SVG Canvas */}
      <div className="relative h-[460px] sm:h-[560px] w-full select-none overflow-hidden">
        <svg
          viewBox="0 0 960 600"
          className="h-full w-full cursor-grab active:cursor-grabbing"
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerLeave={handlePointerUp}
          onWheel={handleWheel}
        >
          <defs>
            <marker
              id="kg-arrow"
              viewBox="0 0 10 10"
              refX="18"
              refY="5"
              markerWidth="5"
              markerHeight="5"
              orient="auto-start-reverse"
            >
              <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#475569" />
            </marker>
            <marker
              id="kg-arrow-active"
              viewBox="0 0 10 10"
              refX="18"
              refY="5"
              markerWidth="5.5"
              markerHeight="5.5"
              orient="auto-start-reverse"
            >
              <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#38BDF8" />
            </marker>
          </defs>

          <g transform={`translate(${pan.x}, ${pan.y}) scale(${zoom})`}>
            {/* Edges */}
            {edges.map((edge) => {
              const src = layout.get(edge.source_node_id);
              const tgt = layout.get(edge.target_node_id);
              if (!src || !tgt) return null;

              const isSelectedEdge = selectedEdgeId === edge.id;
              const isConnectedToFocus =
                Boolean(activeFocusNodeId) &&
                (edge.source_node_id === activeFocusNodeId ||
                  edge.target_node_id === activeFocusNodeId);
              const dimmed = Boolean(activeFocusNodeId) && !isConnectedToFocus && !isSelectedEdge;
              const isCitation = edge.relation_type === "PAPER_CITES_PAPER";
              const isContradiction =
                edge.relation_type === "FINDING_CONTRADICTS_FINDING" ||
                edge.relation_type === "PAPER_DISAGREES_WITH_FINDING";

              const strokeColor = isSelectedEdge || isConnectedToFocus
                ? "#38BDF8"
                : isContradiction
                ? "#F59E0B"
                : isCitation
                ? "#0EA5E9"
                : "#334155";

              return (
                <g
                  key={edge.id}
                  data-graph-interactive="true"
                  className="cursor-pointer"
                  onClick={() => onSelectEdge(edge)}
                >
                  {/* Invisible wider hit-area */}
                  <line
                    x1={src.x}
                    y1={src.y}
                    x2={tgt.x}
                    y2={tgt.y}
                    stroke="transparent"
                    strokeWidth={10}
                  />
                  <line
                    x1={src.x}
                    y1={src.y}
                    x2={tgt.x}
                    y2={tgt.y}
                    stroke={strokeColor}
                    strokeWidth={isSelectedEdge || isConnectedToFocus ? 2.2 : isCitation ? 1.8 : 1.15}
                    strokeDasharray={isCitation ? "5 3" : undefined}
                    opacity={dimmed ? 0.14 : isSelectedEdge || isConnectedToFocus ? 0.95 : 0.65}
                    markerEnd={
                      isSelectedEdge || isConnectedToFocus
                        ? "url(#kg-arrow-active)"
                        : "url(#kg-arrow)"
                    }
                  />
                  {(isSelectedEdge || isConnectedToFocus) && (
                    <text
                      x={(src.x + tgt.x) / 2}
                      y={(src.y + tgt.y) / 2 - 4}
                      textAnchor="middle"
                      fill="#93C5FD"
                      fontSize="8.5"
                      fontFamily="monospace"
                      className="pointer-events-none"
                    >
                      {edge.relation_type.replace(/^PAPER_/, "")}
                    </text>
                  )}
                </g>
              );
            })}

            {/* Nodes */}
            {Array.from(layout.values()).map(({ node, x, y, degree, radius }) => {
              const st = getEntityStyle(node.entity_type);
              const isSelected = selectedNodeId === node.id;
              const isHovered = hoveredNodeId === node.id;
              const isCenter = highlightCenterPaperId && node.paper_id === highlightCenterPaperId && node.entity_type === "Paper";
              const inFocus = !activeFocusNodeId || focusNeighbors.has(node.id);
              const showLabel =
                node.entity_type === "Paper" ||
                isSelected ||
                isHovered ||
                Boolean(activeFocusNodeId && focusNeighbors.has(node.id)) ||
                (nodes.length <= 55 && degree >= 2) ||
                nodes.length <= 28;

              const shortText =
                node.label.length > 26 ? `${node.label.slice(0, 24)}…` : node.label;

              return (
                <g
                  key={node.id}
                  data-graph-interactive="true"
                  transform={`translate(${x}, ${y})`}
                  className="cursor-pointer"
                  opacity={inFocus ? 1 : 0.2}
                  onMouseEnter={() => setHoveredNodeId(node.id)}
                  onMouseLeave={() => setHoveredNodeId((prev) => (prev === node.id ? null : prev))}
                  onClick={() => onSelectNode(node)}
                >
                  {(isSelected || isCenter) && (
                    <circle
                      r={radius + 5}
                      fill="none"
                      stroke="#38BDF8"
                      strokeWidth={1.75}
                      strokeDasharray={isCenter && !isSelected ? "3 2" : undefined}
                    />
                  )}
                  <circle
                    r={radius}
                    fill={st.fill}
                    stroke={isSelected || isHovered ? "#FFFFFF" : st.stroke}
                    strokeWidth={isSelected || isHovered ? 2 : 1.2}
                  />
                  {node.entity_type === "Paper" && (
                    <text
                      y={3}
                      textAnchor="middle"
                      fill="#0B0E14"
                      fontSize="9"
                      fontWeight="700"
                      fontFamily="monospace"
                      className="pointer-events-none"
                    >
                      P
                    </text>
                  )}
                  {showLabel && (
                    <g className="pointer-events-none">
                      <rect
                        x={-(shortText.length * 3.1 + 6)}
                        y={radius + 5}
                        width={shortText.length * 6.2 + 12}
                        height={14}
                        rx={3}
                        fill="#0B0E14"
                        fillOpacity={0.86}
                        stroke="#232B3A"
                        strokeWidth={0.75}
                      />
                      <text
                        y={radius + 14.5}
                        textAnchor="middle"
                        fill={isSelected ? "#FFFFFF" : "#CBD5E1"}
                        fontSize="9.5"
                        fontWeight={node.entity_type === "Paper" ? "600" : "400"}
                      >
                        {shortText}
                      </text>
                    </g>
                  )}
                </g>
              );
            })}
          </g>
        </svg>

        <div className="pointer-events-none absolute bottom-2.5 left-3 rounded border border-[#232B3A] bg-[#121721]/90 px-2.5 py-1 font-mono text-[10px] text-slate-400">
          Drag background to pan · Scroll to zoom · Click nodes or edges for provenance
        </div>
      </div>
    </div>
  );
}
