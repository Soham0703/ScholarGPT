import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Clock,
  Database,
  FileJson,
  Filter,
  Info,
  ShieldCheck,
} from "lucide-react";

import { ApiClientError } from "../api/client";
import { api } from "../api/endpoints";
import type {
  EvalArtifactMetadata,
  EvalArtifactResponse,
  WorkspaceEvalRunSchema,
} from "../api/types";
import {
  GroupedBarChart,
  HorizontalDistribution,
  type ChartSeries,
} from "../components/eval/MetricCharts";
import { Badge } from "../components/ui/Badge";
import { Card, CardHeader } from "../components/ui/Card";
import { ToastBanner } from "../components/ui/ToastBanner";
import { useWorkspace } from "../context/WorkspaceContext";

const ABLATION_ORDER = [
  "A_dense_only",
  "B_bm25_only",
  "C_hybrid_rrf",
  "D_hybrid_rrf_rerank",
] as const;

const ABLATION_SERIES: ChartSeries[] = [
  { key: "A_dense_only", label: "A · Dense Only", color: "#64748B" },
  { key: "B_bm25_only", label: "B · BM25 Only", color: "#10B981" },
  { key: "C_hybrid_rrf", label: "C · Hybrid RRF", color: "#3B82F6" },
  { key: "D_hybrid_rrf_rerank", label: "D · Hybrid + Rerank", color: "#38BDF8" },
];

const MULTIHOP_SERIES: ChartSeries[] = [
  { key: "single_pass", label: "Single-Pass Hybrid+Rerank", color: "#64748B" },
  { key: "multi_hop", label: "Bounded Multi-Hop (max 2)", color: "#38BDF8" },
];

function asRecord(val: unknown): Record<string, unknown> {
  return val && typeof val === "object" && !Array.isArray(val)
    ? (val as Record<string, unknown>)
    : {};
}

function asArray(val: unknown): Array<Record<string, unknown>> {
  return Array.isArray(val) ? (val as Array<Record<string, unknown>>) : [];
}

function fmtPct(val: unknown): string {
  return typeof val === "number" ? `${(val * 100).toFixed(2)}%` : "N/A";
}

function fmtNum(val: unknown, digits = 4): string {
  return typeof val === "number" ? val.toFixed(digits) : "N/A";
}

function fmtMs(val: unknown): string {
  return typeof val === "number" ? `${val.toFixed(2)} ms` : "N/A";
}

export function EvaluationLabPage() {
  const { selectedWorkspaceId, selectedWorkspace } = useWorkspace();

  const [catalog, setCatalog] = useState<EvalArtifactMetadata[]>([]);
  const [catalogLoading, setCatalogLoading] = useState(true);
  const [catalogError, setCatalogError] = useState<string | null>(null);

  const [selectedArtifactId, setSelectedArtifactId] = useState<string>("");
  const [artifactDetail, setArtifactDetail] = useState<EvalArtifactResponse | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState<string | null>(null);

  // Filters
  const [phaseFilter, setPhaseFilter] = useState<string>("all");
  const [splitFilter, setSplitFilter] = useState<string>("all");
  const [evalTypeFilter, setEvalTypeFilter] = useState<string>("all");

  // Workspace SQLite eval runs
  const [workspaceRuns, setWorkspaceRuns] = useState<WorkspaceEvalRunSchema[]>([]);
  const [runsLoading, setRunsLoading] = useState(false);

  const loadCatalog = useCallback(async () => {
    setCatalogLoading(true);
    setCatalogError(null);
    try {
      const items = await api.listEvalArtifacts();
      setCatalog(items);
      const preferred =
        items.find((i) => i.artifact_id === "phase3_1_audit_test" && i.available) ??
        items.find((i) => i.available);
      if (preferred) {
        setSelectedArtifactId(preferred.artifact_id);
      }
    } catch (err) {
      setCatalogError(
        err instanceof ApiClientError ? err.message : "Failed to load evaluation catalog."
      );
    } finally {
      setCatalogLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadCatalog();
  }, [loadCatalog]);

  useEffect(() => {
    if (!selectedArtifactId) {
      setArtifactDetail(null);
      return;
    }
    const meta = catalog.find((c) => c.artifact_id === selectedArtifactId);
    if (meta && !meta.available) {
      setArtifactDetail(null);
      setDetailError(`Artifact "${meta.relative_path}" is not present on disk.`);
      return;
    }
    let cancelled = false;
    setDetailLoading(true);
    setDetailError(null);
    api
      .getEvalArtifact(selectedArtifactId)
      .then((res) => {
        if (!cancelled) setArtifactDetail(res);
      })
      .catch((err) => {
        if (!cancelled) {
          setDetailError(
            err instanceof ApiClientError ? err.message : "Failed to read evaluation artifact."
          );
          setArtifactDetail(null);
        }
      })
      .finally(() => {
        if (!cancelled) setDetailLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedArtifactId, catalog]);

  // Workspace SQLite runs reset cleanly on workspace switch
  useEffect(() => {
    if (!selectedWorkspaceId) {
      setWorkspaceRuns([]);
      return;
    }
    let cancelled = false;
    setRunsLoading(true);
    api
      .listWorkspaceEvalRuns(selectedWorkspaceId)
      .then((rows) => {
        if (!cancelled) setWorkspaceRuns(rows);
      })
      .catch(() => {
        if (!cancelled) setWorkspaceRuns([]);
      })
      .finally(() => {
        if (!cancelled) setRunsLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedWorkspaceId]);

  const phases = useMemo(
    () => Array.from(new Set(catalog.map((c) => c.phase))),
    [catalog]
  );
  const splits = useMemo(
    () => Array.from(new Set(catalog.map((c) => c.split))),
    [catalog]
  );
  const evalTypes = useMemo(
    () => Array.from(new Set(catalog.map((c) => c.eval_type))),
    [catalog]
  );

  const filteredCatalog = useMemo(() => {
    return catalog.filter((item) => {
      if (phaseFilter !== "all" && item.phase !== phaseFilter) return false;
      if (splitFilter !== "all" && item.split !== splitFilter) return false;
      if (evalTypeFilter !== "all" && item.eval_type !== evalTypeFilter) return false;
      return true;
    });
  }, [catalog, phaseFilter, splitFilter, evalTypeFilter]);

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div>
        <div className="flex items-center gap-2">
          <BarChart3 className="h-5 w-5 text-[#38BDF8]" />
          <h1 className="text-xl font-semibold tracking-tight text-slate-100">
            RAG Evaluation Lab
          </h1>
        </div>
        <p className="mt-1 text-xs text-slate-400">
          Reproducible benchmark inspection across Phase 3, Phase 3.1, Phase 4A, Phase 4B, and Phase 4C saved evaluation artifacts with explicit metric provenance and methodological caveats.
        </p>
      </div>

      {/* Integrity Banner */}
      <ToastBanner
        tone="info"
        title="Direct Read-Only Artifact Inspection"
        message="All metrics, latencies, and per-query traces below are read unmodified from allowlisted benchmark artifacts under eval_corpus/. Deterministic lexical checks, uncalibrated heuristics, and unmeasured LLM-judge metrics are explicitly separated."
      />

      {catalogError && (
        <ToastBanner tone="error" message={catalogError} />
      )}

      {/* Artifact Catalog + Filters */}
      <Card>
        <CardHeader
          title="Benchmark Artifacts (Phase 3 -> Phase 4C)"
          subtitle="Filter by evaluation phase, split, or benchmark type."
          actions={
            <Badge tone="neutral" mono>
              <FileJson className="h-3 w-3" />
              {filteredCatalog.length} / {catalog.length}
            </Badge>
          }
        />

        <div className="space-y-4 p-5">
          {/* Filters */}
          <div className="flex flex-wrap items-center gap-2.5 text-xs">
            <span className="inline-flex items-center gap-1 text-slate-400">
              <Filter className="h-3.5 w-3.5 text-[#38BDF8]" />
              Filter:
            </span>

            <select
              aria-label="Filter by phase"
              value={phaseFilter}
              onChange={(e) => setPhaseFilter(e.target.value)}
              className="h-8 rounded-md border border-[#232B3A] bg-[#0B0E14] px-2.5 text-xs text-slate-200"
            >
              <option value="all">All Phases</option>
              {phases.map((p) => (
                <option key={p} value={p}>
                  {p}
                </option>
              ))}
            </select>

            <select
              aria-label="Filter by split"
              value={splitFilter}
              onChange={(e) => setSplitFilter(e.target.value)}
              className="h-8 rounded-md border border-[#232B3A] bg-[#0B0E14] px-2.5 text-xs text-slate-200"
            >
              <option value="all">All Splits</option>
              {splits.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>

            <select
              aria-label="Filter by evaluation type"
              value={evalTypeFilter}
              onChange={(e) => setEvalTypeFilter(e.target.value)}
              className="h-8 rounded-md border border-[#232B3A] bg-[#0B0E14] px-2.5 text-xs text-slate-200"
            >
              <option value="all">All Eval Types</option>
              {evalTypes.map((et) => (
                <option key={et} value={et}>
                  {et}
                </option>
              ))}
            </select>
          </div>

          {catalogLoading ? (
            <p className="py-6 text-center text-xs text-slate-400">
              Discovering saved evaluation artifacts...
            </p>
          ) : filteredCatalog.length === 0 ? (
            <p className="py-6 text-center text-xs text-slate-500">
              No evaluation artifacts match the active filters.
            </p>
          ) : (
            <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
              {filteredCatalog.map((item) => {
                const isSelected = selectedArtifactId === item.artifact_id;
                return (
                  <button
                    key={item.artifact_id}
                    type="button"
                    onClick={() => setSelectedArtifactId(item.artifact_id)}
                    className={`flex flex-col justify-between rounded-md border p-3 text-left text-xs transition-colors ${
                      isSelected
                        ? "border-[#38BDF8] bg-[#3B82F6]/12"
                        : "border-[#232B3A] bg-[#0B0E14] hover:border-slate-600"
                    }`}
                  >
                    <div>
                      <div className="flex items-center justify-between gap-1.5">
                        <Badge tone="accent" mono>
                          {item.phase}
                        </Badge>
                        <Badge tone={item.available ? "success" : "danger"} mono>
                          {item.split}
                        </Badge>
                      </div>
                      <p className="mt-2 font-semibold text-slate-100">{item.title}</p>
                      <p className="mt-0.5 truncate font-mono text-[10px] text-slate-500">
                        {item.relative_path}
                      </p>
                    </div>
                    <div className="mt-2.5 flex items-center justify-between font-mono text-[10px] text-slate-400">
                      <span>{item.dataset_version ? `v${item.dataset_version}` : "—"}</span>
                      <span>{item.available ? `${(item.file_size_bytes / 1024).toFixed(1)} KB` : "Missing"}</span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </Card>

      {/* Selected Artifact Metadata & Caveats + Phase-Specific Renderer */}
      {detailLoading && (
        <Card className="p-8 text-center text-xs text-slate-400">
          Loading saved evaluation artifact...
        </Card>
      )}
      {detailError && <ToastBanner tone="error" message={detailError} />}

      {!detailLoading && artifactDetail && (
        <section className="space-y-5">
          {/* Artifact Provenance & Caveats Card */}
          <Card className="p-5 space-y-3">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <Badge tone="accent" mono>
                    {artifactDetail.metadata.phase}
                  </Badge>
                  <Badge tone="neutral" mono>
                    type:{artifactDetail.metadata.eval_type}
                  </Badge>
                  <Badge tone="neutral" mono>
                    split:{artifactDetail.metadata.split}
                  </Badge>
                  {artifactDetail.metadata.dataset_version && (
                    <Badge tone="success" mono>
                      dataset v{artifactDetail.metadata.dataset_version}
                    </Badge>
                  )}
                </div>
                <h2 className="mt-2 text-base font-semibold text-slate-100">
                  {artifactDetail.metadata.title}
                </h2>
                <p className="mt-0.5 font-mono text-[11px] text-slate-400">
                  dataset: {artifactDetail.metadata.dataset_name ?? "unknown"} · run_id:{" "}
                  {artifactDetail.metadata.run_id ?? "N/A"} · file:{" "}
                  {artifactDetail.metadata.relative_path}
                </p>
              </div>
              {artifactDetail.metadata.timestamp_utc && (
                <span className="inline-flex items-center gap-1 font-mono text-[11px] text-slate-400">
                  <Clock className="h-3.5 w-3.5" />
                  {artifactDetail.metadata.timestamp_utc}
                </span>
              )}
            </div>

            {artifactDetail.metadata.caveats.length > 0 && (
              <div className="rounded-md border border-[#F59E0B]/40 bg-[#F59E0B]/10 p-3 text-xs text-[#FEF3C7]">
                <p className="inline-flex items-center gap-1.5 font-semibold text-[#FCD34D]">
                  <AlertTriangle className="h-3.5 w-3.5" />
                  Measurement Scope & Methodological Caveats
                </p>
                <ul className="mt-1.5 list-disc space-y-1 pl-4 text-[11px] leading-relaxed">
                  {artifactDetail.metadata.caveats.map((c, idx) => (
                    <li key={idx}>{c}</li>
                  ))}
                </ul>
              </div>
            )}
          </Card>

          {(artifactDetail.metadata.eval_type === "retrieval_ablation" ||
            artifactDetail.metadata.eval_type === "integrity_latency_audit") && (
            <Phase3View data={artifactDetail.data} />
          )}

          {artifactDetail.metadata.eval_type === "multi_hop_retrieval" && (
            <Phase4AView data={artifactDetail.data} />
          )}

          {artifactDetail.metadata.eval_type === "paper_comparison" && (
            <Phase4BView data={artifactDetail.data} />
          )}

          {artifactDetail.metadata.eval_type === "contradiction_and_kg" && (
            <Phase4CView data={artifactDetail.data} />
          )}
        </section>
      )}

      {/* Workspace SQLite Eval Runs (GET /api/workspaces/{ws}/eval/runs) */}
      <Card>
        <CardHeader
          title="Workspace SQLite Evaluation Runs"
          subtitle={
            selectedWorkspace
              ? `Recorded runs in SQLite table eval_runs for "${selectedWorkspace.name}".`
              : "Select a workspace to check workspace-specific SQLite eval runs."
          }
          actions={
            <Badge tone="neutral" mono>
              <Database className="h-3 w-3" />
              {workspaceRuns.length}
            </Badge>
          }
        />
        <div className="p-5 text-xs">
          {!selectedWorkspaceId ? (
            <p className="text-slate-500">No workspace selected.</p>
          ) : runsLoading ? (
            <p className="text-slate-400">Loading workspace eval_runs...</p>
          ) : workspaceRuns.length === 0 ? (
            <p className="text-slate-500">
              No workspace-scoped rows persisted in <span className="font-mono">eval_runs</span>{" "}
              for this workspace. Static benchmark runs above reflect the canonical Phase 3–4C corpus artifacts.
            </p>
          ) : (
            <div className="space-y-2">
              {workspaceRuns.map((run) => (
                <div
                  key={run.id}
                  className="flex flex-wrap items-center justify-between gap-2 rounded border border-[#232B3A] bg-[#0B0E14] px-3 py-2 font-mono text-[11px]"
                >
                  <span className="text-slate-100">
                    {run.dataset_name} v{run.dataset_version} ({run.split})
                  </span>
                  <span className="text-slate-400">{run.created_at}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      </Card>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Phase 3 & Phase 3.1 Renderer                                               */
/* -------------------------------------------------------------------------- */

function Phase3View({ data }: { data: Record<string, unknown> }) {
  const dataset = asRecord(data.dataset);
  const repro = asRecord(data.reproducibility);
  const perf = asRecord(data.performance_and_caching);
  const ablation = asRecord(data.ablation);
  const grounding = asRecord(data.grounding_and_safety);
  const detMetrics = asRecord(grounding.deterministic_metrics);
  const judgedMetrics = asRecord(grounding.model_judged_metrics);
  const perQueryByConfig = asRecord(data.ablation_per_query);
  const shifts = asArray(data.reranker_ranking_shifts_vs_rrf);
  const groundingPerQuery = asArray(grounding.per_query);

  const [selectedConfig, setSelectedConfig] = useState<string>("D_hybrid_rrf_rerank");
  const [selectedQueryId, setSelectedQueryId] = useState<string>("");

  const chartGroups = useMemo(() => {
    const metricDefs = [
      { key: "recall_at_5", label: "Recall@5" },
      { key: "recall_at_10", label: "Recall@10" },
      { key: "precision_at_5", label: "Precision@5" },
      { key: "mrr_at_10", label: "MRR@10" },
      { key: "ndcg_at_10", label: "NDCG@10" },
    ];
    return metricDefs.map((m) => {
      const values: Record<string, number | null> = {};
      for (const cfg of ABLATION_ORDER) {
        const cfgMetrics = asRecord(asRecord(ablation[cfg]).metrics);
        const v = cfgMetrics[m.key];
        values[cfg] = typeof v === "number" ? v : null;
      }
      return { category: m.label, values };
    });
  }, [ablation]);

  const queryRows = asArray(perQueryByConfig[selectedConfig]);
  const activeQuery =
    queryRows.find((q) => String(q.question_id) === selectedQueryId) ?? queryRows[0] ?? null;
  const activeGroundingRow = activeQuery
    ? groundingPerQuery.find((g) => g.question_id === activeQuery.question_id)
    : undefined;

  const coldStart = asRecord(perf.cold_start_ms);
  const warmQa = asRecord(perf.warm_qa_latency_ms);
  const cacheStats = asRecord(perf.bm25_cache_stats);

  return (
    <div className="space-y-5">
      {/* Dataset & Config Summary */}
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Card className="p-4">
          <p className="text-[11px] text-slate-400">Questions (Answerable / Unans.)</p>
          <p className="mt-1 font-mono text-xl font-semibold text-slate-100">
            {String(dataset.total_questions ?? "—")}{" "}
            <span className="text-xs font-normal text-slate-400">
              ({String(dataset.answerable_questions ?? "?")} /{" "}
              {String(dataset.unanswerable_questions ?? "?")})
            </span>
          </p>
          <p className="mt-0.5 font-mono text-[10px] text-slate-500">
            {String(dataset.corpus_papers ?? "?")} papers · {String(dataset.corpus_chunks ?? "?")} chunks
          </p>
        </Card>
        <Card className="p-4">
          <p className="text-[11px] text-slate-400">Citation Validity Rate (Det.)</p>
          <p className="mt-1 font-mono text-xl font-semibold text-[#6EE7B7]">
            {fmtPct(detMetrics.citation_validity_rate)}
          </p>
          <p className="mt-0.5 font-mono text-[10px] text-slate-500">
            Refusal acc: {fmtPct(detMetrics.refusal_accuracy)}
          </p>
        </Card>
        <Card className="p-4">
          <p className="text-[11px] text-slate-400">Citation Support (Lexical Proxy)</p>
          <p className="mt-1 font-mono text-xl font-semibold text-[#38BDF8]">
            {fmtPct(detMetrics.citation_evidence_support_rate)}
          </p>
          <p className="mt-0.5 font-mono text-[10px] text-slate-500">
            LLM Faithfulness: {judgedMetrics.answer_faithfulness === null ? "N/A (no judge)" : String(judgedMetrics.answer_faithfulness)}
          </p>
        </Card>
        <Card className="p-4">
          <p className="text-[11px] text-slate-400">Warm QA Latency / Cold Indexing</p>
          <p className="mt-1 font-mono text-xl font-semibold text-slate-100">
            {warmQa.median_ms !== undefined
              ? fmtMs(warmQa.median_ms)
              : fmtMs(perf.mean_qa_latency_ms)}
          </p>
          <p className="mt-0.5 font-mono text-[10px] text-slate-500">
            {warmQa.median_ms !== undefined
              ? `median (p95 ${fmtMs(warmQa.p95_ms)})`
              : "mean single-run QA"}
          </p>
        </Card>
      </div>

      {/* 4-Way Retrieval Ablation Chart */}
      <GroupedBarChart
        title="4-Way Retrieval Ablation Comparison"
        subtitle={`Embedding: ${String(repro.embedding_model ?? "")} · Reranker: ${String(
          repro.reranker_model ?? ""
        )}`}
        groups={chartGroups}
        series={ABLATION_SERIES}
      />

      {/* Ablation Metrics & Latency Table */}
      <Card>
        <CardHeader title="4-Way Ablation Metrics & Latency Breakdown" />
        <div className="overflow-x-auto">
          <table className="w-full text-left font-mono text-xs">
            <thead>
              <tr className="border-b border-[#232B3A] bg-[#0B0E14] text-slate-400">
                <th className="px-4 py-2.5">Config</th>
                <th className="px-3 py-2.5">Recall@5</th>
                <th className="px-3 py-2.5">Recall@10</th>
                <th className="px-3 py-2.5">Prec@5</th>
                <th className="px-3 py-2.5">MRR@10</th>
                <th className="px-3 py-2.5">NDCG@10</th>
                <th className="px-3 py-2.5">Total Latency</th>
                <th className="px-4 py-2.5">Misses</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#232B3A]">
              {ABLATION_ORDER.map((cfgKey) => {
                const row = asRecord(ablation[cfgKey]);
                const m = asRecord(row.metrics);
                const lat = asRecord(row.latency_ms);
                const breakdown = asRecord(row.failure_breakdown);
                return (
                  <tr key={cfgKey} className="hover:bg-[#181F2C]/50">
                    <td className="px-4 py-2.5 font-semibold text-slate-100">{cfgKey}</td>
                    <td className="px-3 py-2.5 text-slate-200">{fmtNum(m.recall_at_5)}</td>
                    <td className="px-3 py-2.5 text-slate-200">{fmtNum(m.recall_at_10)}</td>
                    <td className="px-3 py-2.5 text-slate-300">{fmtNum(m.precision_at_5)}</td>
                    <td className="px-3 py-2.5 text-[#38BDF8]">{fmtNum(m.mrr_at_10)}</td>
                    <td className="px-3 py-2.5 text-slate-200">{fmtNum(m.ndcg_at_10)}</td>
                    <td className="px-3 py-2.5 text-slate-300">
                      {lat.median_total_ms !== undefined
                        ? `med ${fmtMs(lat.median_total_ms)} (p95 ${fmtMs(lat.p95_total_ms)})`
                        : `mean ${fmtMs(lat.mean_total_ms)}`}
                    </td>
                    <td className="px-4 py-2.5 text-slate-300">
                      {Object.keys(breakdown).length > 0
                        ? `${String(breakdown.total_retrieval_misses ?? 0)} total / ${String(
                            breakdown.partial_retrieval_misses ?? 0
                          )} partial`
                        : String(row.failure_count ?? 0)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>

      {/* Cold-Start vs Warm Caching + Grounding */}
      <div className="grid gap-5 lg:grid-cols-2">
        <Card className="p-4 space-y-2.5">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Indexing Throughput & Cold-Start vs Warm Timing
          </h3>
          <div className="grid grid-cols-2 gap-2 font-mono text-xs">
            <div className="rounded border border-[#232B3A] bg-[#0B0E14] p-2.5">
              <p className="text-[10px] text-slate-400">Indexing Time</p>
              <p className="text-slate-100">{String(perf.indexing_seconds ?? "N/A")} s</p>
            </div>
            <div className="rounded border border-[#232B3A] bg-[#0B0E14] p-2.5">
              <p className="text-[10px] text-slate-400">Embed Throughput</p>
              <p className="text-slate-100">{String(perf.embedding_chunks_per_sec ?? "N/A")} ch/s</p>
            </div>
            <div className="rounded border border-[#232B3A] bg-[#0B0E14] p-2.5">
              <p className="text-[10px] text-slate-400">BM25 Cold / Warm Cache</p>
              <p className="text-slate-100">
                {fmtMs(coldStart.bm25_cold_build_ms ?? perf.bm25_cold_build_ms)} /{" "}
                {fmtMs(perf.bm25_warm_cache_hit_ms)}
              </p>
            </div>
            <div className="rounded border border-[#232B3A] bg-[#0B0E14] p-2.5">
              <p className="text-[10px] text-slate-400">BM25 Cache Hits / Misses</p>
              <p className="text-slate-100">
                {String(cacheStats.hits ?? 0)} hits / {String(cacheStats.misses ?? 0)} miss
              </p>
            </div>
          </div>
          {Object.keys(coldStart).length > 0 && (
            <p className="font-mono text-[11px] text-slate-400">
              Cold init: reranker {fmtMs(coldStart.reranker_cold_init_ms)} · post-index query{" "}
              {fmtMs(coldStart.embedder_post_index_query_ms)}
            </p>
          )}
        </Card>

        <Card className="p-4 space-y-2.5">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Reranker Ranking Shifts vs RRF ({shifts.length})
          </h3>
          {shifts.length === 0 ? (
            <p className="text-xs text-slate-500">No rank shifts recorded on this split.</p>
          ) : (
            <div className="max-h-44 overflow-y-auto space-y-1.5">
              {shifts.map((sh) => (
                <div
                  key={String(sh.question_id)}
                  className="flex flex-wrap items-center justify-between gap-2 rounded border border-[#232B3A] bg-[#0B0E14] px-3 py-1.5 font-mono text-[11px]"
                >
                  <span className="text-slate-100">{String(sh.question_id)}</span>
                  <Badge
                    tone={sh.direction === "improved" ? "success" : "warning"}
                    mono
                  >
                    {String(sh.direction)}
                  </Badge>
                  <span className="text-slate-400">
                    rank {String(sh.rrf_first_relevant_rank ?? "miss")} -&gt;{" "}
                    {String(sh.rerank_first_relevant_rank ?? "miss")} (MRR{" "}
                    {String(sh.rrf_mrr)} -&gt; {String(sh.rerank_mrr)})
                  </span>
                </div>
              ))}
            </div>
          )}
        </Card>
      </div>

      {/* Per-Query Inspector */}
      <Card>
        <CardHeader
          title="Per-Query Retrieval & Grounding Inspector"
          actions={
            <select
              aria-label="Inspect ablation configuration"
              value={selectedConfig}
              onChange={(e) => setSelectedConfig(e.target.value)}
              className="h-8 rounded-md border border-[#232B3A] bg-[#0B0E14] px-2.5 font-mono text-xs text-slate-200"
            >
              {ABLATION_ORDER.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          }
        />
        <div className="grid gap-4 p-5 lg:grid-cols-12">
          <div className="space-y-1.5 max-h-80 overflow-y-auto lg:col-span-5">
            {queryRows.map((q) => {
              const qid = String(q.question_id);
              const isSelected = activeQuery?.question_id === qid;
              return (
                <button
                  key={qid}
                  type="button"
                  onClick={() => setSelectedQueryId(qid)}
                  className={`w-full rounded border px-3 py-2 text-left text-xs ${
                    isSelected
                      ? "border-[#38BDF8] bg-[#3B82F6]/12"
                      : "border-[#232B3A] bg-[#0B0E14] hover:border-slate-600"
                  }`}
                >
                  <div className="flex items-center justify-between font-mono text-[11px]">
                    <span className="font-semibold text-slate-100">{qid}</span>
                    <span className="text-slate-400">
                      {q.answerable
                        ? `R@10=${fmtNum(q.recall_at_10, 2)} · MRR=${fmtNum(q.mrr_at_10, 2)}`
                        : "unanswerable"}
                    </span>
                  </div>
                  <p className="mt-0.5 line-clamp-1 text-slate-300">{String(q.query)}</p>
                </button>
              );
            })}
          </div>

          <div className="lg:col-span-7">
            {!activeQuery ? (
              <p className="text-xs text-slate-500">Select a query row to inspect details.</p>
            ) : (
              <div className="space-y-3 rounded-md border border-[#232B3A] bg-[#0B0E14] p-4 text-xs">
                <div className="flex flex-wrap items-center gap-2">
                  <Badge tone="accent" mono>
                    {String(activeQuery.question_id)}
                  </Badge>
                  <Badge tone="neutral" mono>
                    {String(activeQuery.category)}
                  </Badge>
                  <Badge tone="neutral" mono>
                    total {fmtMs(activeQuery.total_ms)}
                  </Badge>
                </div>
                <p className="font-medium text-slate-100">{String(activeQuery.query)}</p>
                {activeGroundingRow && (
                  <p className="font-mono text-[11px] text-slate-400">
                    QA mode: {String(activeGroundingRow.mode)} · verified citations:{" "}
                    {String(activeGroundingRow.verified_citation_count)} · lexical support:{" "}
                    {fmtPct(activeGroundingRow.citation_evidence_support_rate)}
                  </p>
                )}
                <div className="space-y-1.5">
                  <p className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
                    Top-5 Ranked Passages
                  </p>
                  {asArray(activeQuery.top_5).map((hit, idx) => (
                    <div
                      key={idx}
                      className="flex flex-wrap items-center justify-between gap-2 rounded border border-[#232B3A] bg-[#121721] px-2.5 py-1.5 font-mono text-[11px]"
                    >
                      <span className="text-slate-200">
                        #{String(hit.rank)} {String(hit.paper_filename)} (pp.{" "}
                        {String(hit.page_start)}-{String(hit.page_end)})
                      </span>
                      <span className="text-slate-400">{String(hit.section)}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      </Card>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Phase 4A Renderer                                                          */
/* -------------------------------------------------------------------------- */

function Phase4AView({ data }: { data: Record<string, unknown> }) {
  const comp = asRecord(data.retrieval_comparison);
  const single = asRecord(comp.single_pass);
  const multi = asRecord(comp.multi_hop);
  const singleMetrics = asRecord(single.metrics);
  const multiMetrics = asRecord(multi.metrics);
  const singleLat = asRecord(single.latency_ms);
  const multiLat = asRecord(multi.latency_ms);

  const qaComp = asRecord(data.answer_generation_comparison);
  const qaSingle = asRecord(qaComp.single_pass);
  const qaMulti = asRecord(qaComp.multi_hop);
  const qaSingleMetrics = asRecord(qaSingle.deterministic_metrics);
  const qaMultiMetrics = asRecord(qaMulti.deterministic_metrics);

  const perQueryMap = asRecord(data.retrieval_per_query);
  const [selectedMode, setSelectedMode] = useState<"single_pass" | "multi_hop">("multi_hop");
  const rows = asArray(perQueryMap[selectedMode]);
  const [selectedQid, setSelectedQid] = useState<string>("");
  const activeRow = rows.find((r) => String(r.question_id) === selectedQid) ?? rows[0] ?? null;

  const chartGroups = [
    {
      category: "Target Cov@10",
      values: {
        single_pass: singleMetrics.micro_target_coverage_at_10 as number,
        multi_hop: multiMetrics.micro_target_coverage_at_10 as number,
      },
    },
    {
      category: "Recall@5",
      values: {
        single_pass: singleMetrics.recall_at_5 as number,
        multi_hop: multiMetrics.recall_at_5 as number,
      },
    },
    {
      category: "Recall@10",
      values: {
        single_pass: singleMetrics.recall_at_10 as number,
        multi_hop: multiMetrics.recall_at_10 as number,
      },
    },
    {
      category: "MRR@10",
      values: {
        single_pass: singleMetrics.mrr_at_10 as number,
        multi_hop: multiMetrics.mrr_at_10 as number,
      },
    },
    {
      category: "NDCG@10",
      values: {
        single_pass: singleMetrics.ndcg_at_10 as number,
        multi_hop: multiMetrics.ndcg_at_10 as number,
      },
    },
  ];

  return (
    <div className="space-y-5">
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Card className="p-4">
          <p className="text-[11px] text-slate-400">Targets Covered@10</p>
          <p className="mt-1 font-mono text-xl font-semibold text-[#6EE7B7]">
            {String(singleMetrics.targets_covered_at_10 ?? "?")} -&gt;{" "}
            {String(multiMetrics.targets_covered_at_10 ?? "?")}
          </p>
          <p className="mt-0.5 font-mono text-[10px] text-slate-500">
            Single-pass vs Multi-hop
          </p>
        </Card>
        <Card className="p-4">
          <p className="text-[11px] text-slate-400">GT Complete Coverage Rate</p>
          <p className="mt-1 font-mono text-xl font-semibold text-[#38BDF8]">
            {fmtPct(qaSingleMetrics.ground_truth_complete_coverage_rate)} -&gt;{" "}
            {fmtPct(qaMultiMetrics.ground_truth_complete_coverage_rate)}
          </p>
          <p className="mt-0.5 font-mono text-[10px] text-slate-500">
            Multi-target: {fmtPct(qaSingleMetrics.ground_truth_multi_target_complete_rate)} -&gt;{" "}
            {fmtPct(qaMultiMetrics.ground_truth_multi_target_complete_rate)}
          </p>
        </Card>
        <Card className="p-4">
          <p className="text-[11px] text-slate-400">False-Complete Rate (Audit)</p>
          <p className="mt-1 font-mono text-xl font-semibold text-[#FCD34D]">
            {fmtPct(qaSingleMetrics.false_complete_rate)} -&gt;{" "}
            {fmtPct(qaMultiMetrics.false_complete_rate)}
          </p>
          <p className="mt-0.5 font-mono text-[10px] text-slate-500">
            Citations valid: {fmtPct(qaMultiMetrics.citation_validity_rate)}
          </p>
        </Card>
        <Card className="p-4">
          <p className="text-[11px] text-slate-400">Retrieval Median Latency</p>
          <p className="mt-1 font-mono text-xl font-semibold text-slate-100">
            {fmtMs(singleLat.median_ms)} -&gt; {fmtMs(multiLat.median_ms)}
          </p>
          <p className="mt-0.5 font-mono text-[10px] text-slate-500">
            Multi-hop p95: {fmtMs(multiLat.p95_ms)}
          </p>
        </Card>
      </div>

      <GroupedBarChart
        title="Single-Pass vs Bounded 2-Hop Retrieval"
        subtitle="Separates retrieval improvements from answer-generation coverage integrity."
        groups={chartGroups}
        series={MULTIHOP_SERIES}
      />

      <Card>
        <CardHeader
          title="Per-Query Multi-Hop Execution Inspector"
          actions={
            <select
              aria-label="Inspect Phase 4A retrieval mode"
              value={selectedMode}
              onChange={(e) => setSelectedMode(e.target.value as "single_pass" | "multi_hop")}
              className="h-8 rounded-md border border-[#232B3A] bg-[#0B0E14] px-2.5 font-mono text-xs text-slate-200"
            >
              <option value="multi_hop">multi_hop</option>
              <option value="single_pass">single_pass</option>
            </select>
          }
        />
        <div className="grid gap-4 p-5 lg:grid-cols-12">
          <div className="space-y-1.5 max-h-80 overflow-y-auto lg:col-span-5">
            {rows.map((r) => {
              const qid = String(r.question_id);
              return (
                <button
                  key={qid}
                  type="button"
                  onClick={() => setSelectedQid(qid)}
                  className={`w-full rounded border px-3 py-2 text-left text-xs ${
                    activeRow?.question_id === qid
                      ? "border-[#38BDF8] bg-[#3B82F6]/12"
                      : "border-[#232B3A] bg-[#0B0E14] hover:border-slate-600"
                  }`}
                >
                  <div className="flex items-center justify-between font-mono text-[11px]">
                    <span className="font-semibold text-slate-100">{qid}</span>
                    <span className="text-slate-400">
                      {String(r.targets_covered_at_10 ?? 0)}/{String(r.total_targets ?? 0)} targets ·{" "}
                      {String(r.hops_executed ?? 1)} hop(s)
                    </span>
                  </div>
                  <p className="mt-0.5 line-clamp-1 text-slate-300">{String(r.query)}</p>
                </button>
              );
            })}
          </div>
          <div className="lg:col-span-7">
            {activeRow && (
              <div className="space-y-3 rounded-md border border-[#232B3A] bg-[#0B0E14] p-4 text-xs">
                <div className="flex flex-wrap gap-2">
                  <Badge tone="accent" mono>
                    strategy:{String(activeRow.strategy)}
                  </Badge>
                  <Badge tone="neutral" mono>
                    hops:{String(activeRow.hops_executed)}
                  </Badge>
                  <Badge tone="neutral" mono>
                    {fmtMs(activeRow.latency_ms)}
                  </Badge>
                </div>
                <p className="font-medium text-slate-100">{String(activeRow.query)}</p>
                {Array.isArray(activeRow.subqueries) && (
                  <div className="space-y-1 font-mono text-[11px] text-slate-300">
                    <p className="text-[10px] uppercase text-slate-400">Subqueries Executed</p>
                    {(activeRow.subqueries as string[]).map((sq, i) => (
                      <div key={i} className="rounded bg-[#121721] px-2.5 py-1">
                        Hop {i + 1}: {sq}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </Card>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Phase 4B Renderer                                                          */
/* -------------------------------------------------------------------------- */

function Phase4BView({ data }: { data: Record<string, unknown> }) {
  const sm = asRecord(data.summary_metrics);
  const defs = asRecord(sm.metric_definitions);
  const lat = asRecord(sm.end_to_end_latency_ms);
  const audit = asRecord(data.claim_support_audit);
  const probe = asRecord(audit.negative_cited_but_unsupported_probe);
  const cases = asArray(data.cases);

  return (
    <div className="space-y-5">
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Card className="p-4">
          <p className="text-[11px] text-slate-400">Dimension Evidence Coverage</p>
          <p className="mt-1 font-mono text-xl font-semibold text-[#6EE7B7]">
            {String(sm.dimension_checks_passed ?? "—")} ({fmtPct(sm.dimension_evidence_coverage)})
          </p>
          <p className="mt-0.5 font-mono text-[10px] text-slate-500">
            Not reported acc: {String(sm.not_reported_checks_passed ?? "—")}
          </p>
        </Card>
        <Card className="p-4">
          <p className="text-[11px] text-slate-400">Paper Attribution Accuracy</p>
          <p className="mt-1 font-mono text-xl font-semibold text-[#6EE7B7]">
            {String(sm.attribution_slots_passed ?? "—")} (3-paper: {String(sm.three_paper_attribution_slots ?? "—")})
          </p>
          <p className="mt-0.5 font-mono text-[10px] text-slate-500">
            Verified citations: {String(sm.total_verified_citations ?? 0)} / invalid {String(sm.total_invalid_citations ?? 0)}
          </p>
        </Card>
        <Card className="p-4">
          <p className="text-[11px] text-slate-400">Cited Lexical Support (Proxy)</p>
          <p className="mt-1 font-mono text-xl font-semibold text-[#38BDF8]">
            {fmtPct(sm.cited_lexical_support_rate)}
          </p>
          <p className="mt-0.5 font-mono text-[10px] text-slate-500">
            Cited-but-unsupported: {String(sm.cited_but_unsupported_count ?? 0)} /{" "}
            {String(sm.cited_sentence_count ?? 0)}
          </p>
        </Card>
        <Card className="p-4">
          <p className="text-[11px] text-slate-400">End-to-End Comparison Latency</p>
          <p className="mt-1 font-mono text-xl font-semibold text-slate-100">
            {fmtMs(lat.median_ms)}
          </p>
          <p className="mt-0.5 font-mono text-[10px] text-slate-500">
            mean {fmtMs(lat.mean_ms)} · p95 {fmtMs(lat.p95_ms)}
          </p>
        </Card>
      </div>

      {/* Negative probe + metric definitions */}
      <div className="grid gap-5 lg:grid-cols-2">
        <Card className="p-4 space-y-2 text-xs">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Metric Provenance Definitions
          </h3>
          {Object.entries(defs).map(([k, v]) => (
            <div key={k} className="rounded border border-[#232B3A] bg-[#0B0E14] px-3 py-2">
              <span className="font-mono font-semibold text-[#38BDF8]">{k}: </span>
              <span className="text-slate-300">{String(v)}</span>
            </div>
          ))}
        </Card>

        <Card className="p-4 space-y-2.5 text-xs">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Negative Probe: Cited-but-Unsupported Claim Detection
          </h3>
          <p className="text-slate-300">{String(probe.description ?? "")}</p>
          <div className="flex flex-wrap gap-2 font-mono text-[11px]">
            <Badge tone="warning" mono>
              citation_validity:{String(probe.citation_validity_all_valid)}
            </Badge>
            <Badge tone="danger" mono>
              cited_but_unsupported:{String(probe.cited_but_unsupported_count)}
            </Badge>
            <Badge tone="neutral" mono>
              lexical_support:{fmtPct(probe.cited_lexical_support_rate)}
            </Badge>
          </div>
          <p className="text-[11px] text-slate-400">
            Demonstrates that valid inline citation format/page attribution does not prove semantic or lexical entailment.
          </p>
        </Card>
      </div>

      {/* Cases table */}
      <Card>
        <CardHeader title={`Comparison Evaluation Cases (${cases.length})`} />
        <div className="overflow-x-auto">
          <table className="w-full text-left font-mono text-xs">
            <thead>
              <tr className="border-b border-[#232B3A] bg-[#0B0E14] text-slate-400">
                <th className="px-4 py-2.5">Case</th>
                <th className="px-3 py-2.5">Scenario</th>
                <th className="px-3 py-2.5">Papers</th>
                <th className="px-3 py-2.5">Verified Cit</th>
                <th className="px-3 py-2.5">Lexical Support</th>
                <th className="px-3 py-2.5">Attribution</th>
                <th className="px-4 py-2.5">Latency</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#232B3A]">
              {cases.map((c) => (
                <tr key={String(c.case_id)} className="hover:bg-[#181F2C]/50">
                  <td className="px-4 py-2.5 font-semibold text-slate-100">{String(c.case_id)}</td>
                  <td className="px-3 py-2.5 text-slate-300">{String(c.scenario)}</td>
                  <td className="px-3 py-2.5 text-slate-400">
                    {Array.isArray(c.papers) ? (c.papers as string[]).join(", ") : "—"}
                  </td>
                  <td className="px-3 py-2.5 text-[#6EE7B7]">{String(c.verified_citation_count ?? 0)}</td>
                  <td className="px-3 py-2.5 text-[#38BDF8]">{fmtPct(c.cited_lexical_support_rate)}</td>
                  <td className="px-3 py-2.5">
                    {c.cross_paper_attribution_valid ? (
                      <CheckCircle2 className="h-4 w-4 text-[#10B981]" />
                    ) : (
                      <AlertTriangle className="h-4 w-4 text-[#EF4444]" />
                    )}
                  </td>
                  <td className="px-4 py-2.5 text-slate-300">{fmtMs(c.latency_ms)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Phase 4C Renderer                                                          */
/* -------------------------------------------------------------------------- */

function Phase4CView({ data }: { data: Record<string, unknown> }) {
  const s = asRecord(data.summary);
  const cm = asRecord(s.controlled_discovery_confusion_matrix);
  const realCounts = asRecord(s.real_corpus_classification_counts);
  const nodesByType = asRecord(s.kg_nodes_by_type);
  const edgesByType = asRecord(s.kg_edges_by_type);
  const controlled = asArray(data.controlled_results);

  return (
    <div className="space-y-5">
      {typeof data.honest_corpus_note === "string" && (
        <ToastBanner tone="info" title="Real-Corpus Contradiction Finding" message={data.honest_corpus_note} />
      )}
      {typeof data.evaluation_independence_limitations === "string" && (
        <ToastBanner
          tone="warning"
          title="Evaluation Independence & Heuristic Confidence Note"
          message={data.evaluation_independence_limitations}
        />
      )}

      {/* Dual Summary Strip: Real Corpus vs Controlled Synthetic Suite + KG Quality */}
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Card className="p-4">
          <p className="text-[11px] text-slate-400">Real 5-Paper Corpus Candidates</p>
          <p className="mt-1 font-mono text-xl font-semibold text-slate-100">
            {String(s.real_corpus_candidate_count ?? 0)}
          </p>
          <p className="mt-0.5 font-mono text-[10px] text-slate-500">
            False direct contradictions: {String(s.real_corpus_false_direct_contradictions ?? 0)}
          </p>
        </Card>
        <Card className="p-4">
          <p className="text-[11px] text-slate-400">Controlled Suite (c4c-01..08)</p>
          <p className="mt-1 font-mono text-xl font-semibold text-[#38BDF8]">
            {fmtPct(s.controlled_classification_accuracy)}
          </p>
          <p className="mt-0.5 font-mono text-[10px] text-slate-500">
            TP:{String(cm.tp ?? 0)} FP:{String(cm.fp ?? 0)} FN:{String(cm.fn ?? 0)} TN:{String(cm.tn ?? 0)} (synthetic)
          </p>
        </Card>
        <Card className="p-4">
          <p className="text-[11px] text-slate-400">Knowledge Graph Nodes / Edges</p>
          <p className="mt-1 font-mono text-xl font-semibold text-[#6EE7B7]">
            {String(s.kg_node_count ?? 0)} / {String(s.kg_edge_count ?? 0)}
          </p>
          <p className="mt-0.5 font-mono text-[10px] text-slate-500">
            Provenance: {fmtPct(s.kg_node_provenance_completeness)} · Dup rate:{" "}
            {fmtPct(s.kg_duplicate_entity_rate)}
          </p>
        </Card>
        <Card className="p-4">
          <p className="text-[11px] text-slate-400">Phase 4C Execution Latencies</p>
          <p className="mt-1 font-mono text-xl font-semibold text-slate-100">
            {fmtMs(s.kg_build_latency_ms)}
          </p>
          <p className="mt-0.5 font-mono text-[10px] text-slate-500">
            KG build · Contradictions: {fmtMs(s.real_contradiction_latency_ms)}
          </p>
        </Card>
      </div>

      {/* Distributions */}
      <div className="grid gap-5 lg:grid-cols-3">
        <HorizontalDistribution
          title="Real Corpus Classifications"
          entries={Object.entries(realCounts).map(([label, v]) => ({
            label,
            value: Number(v ?? 0),
            color: label === "direct_contradiction" ? "#EF4444" : "#38BDF8",
          }))}
        />
        <HorizontalDistribution
          title="Knowledge Graph Nodes by Type"
          entries={Object.entries(nodesByType).map(([label, v]) => ({
            label,
            value: Number(v ?? 0),
            color: "#10B981",
          }))}
        />
        <HorizontalDistribution
          title="Knowledge Graph Edges by Relation"
          entries={Object.entries(edgesByType).map(([label, v]) => ({
            label,
            value: Number(v ?? 0),
            color: "#3B82F6",
          }))}
        />
      </div>

      {/* Controlled Cases Table */}
      <Card>
        <CardHeader
          title={`Controlled Benchmark Cases (${controlled.length})`}
          subtitle="Synthetic rule/contract cases (separated from real-corpus evaluation)."
          actions={
            <Badge tone="neutral" mono>
              <Info className="h-3 w-3" />
              {String(s.confidence_methodology ?? "deterministic_heuristic_uncalibrated")}
            </Badge>
          }
        />
        <div className="overflow-x-auto">
          <table className="w-full text-left font-mono text-xs">
            <thead>
              <tr className="border-b border-[#232B3A] bg-[#0B0E14] text-slate-400">
                <th className="px-4 py-2.5">ID</th>
                <th className="px-3 py-2.5">Scenario</th>
                <th className="px-3 py-2.5">Expected</th>
                <th className="px-3 py-2.5">Predicted</th>
                <th className="px-3 py-2.5">Heuristic Conf</th>
                <th className="px-4 py-2.5">Citations / Attr</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#232B3A]">
              {controlled.map((row) => (
                <tr key={String(row.id)} className="hover:bg-[#181F2C]/50">
                  <td className="px-4 py-2.5 font-semibold text-slate-100">{String(row.id)}</td>
                  <td className="px-3 py-2.5 text-slate-300">{String(row.scenario)}</td>
                  <td className="px-3 py-2.5 text-slate-300">
                    {String(row.expected_classification)}
                  </td>
                  <td className="px-3 py-2.5 text-[#38BDF8]">
                    {String(row.predicted_classification)}
                  </td>
                  <td className="px-3 py-2.5 text-slate-300">
                    {typeof row.confidence === "number"
                      ? `${row.confidence.toFixed(2)} (${String(row.confidence_level)})`
                      : "N/A (0 cand)"}
                  </td>
                  <td className="px-4 py-2.5 text-[#6EE7B7]">
                    <ShieldCheck className="mr-1 inline h-3.5 w-3.5" />
                    {String(row.citations_valid)} / {String(row.paper_attribution_valid)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
