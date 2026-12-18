import { useCallback, useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Clock,
  FileSearch,
  GitCompare,
  History,
  Layers,
  ShieldCheck,
  SlidersHorizontal,
} from "lucide-react";

import { ApiClientError } from "../api/client";
import { api } from "../api/endpoints";
import type {
  ComparisonDimensionSchema,
  ComparisonResponse,
  ComparisonSummarySchema,
  ContextEvidenceSchema,
  PaperDimensionEvidenceSchema,
  VerifiedCitationSchema,
} from "../api/types";
import { CitationMarkdown } from "../components/chat/CitationMarkdown";
import {
  SourceInspectorDrawer,
  type InspectorPayload,
  type SourcePassageItem,
} from "../components/evidence/SourceInspectorDrawer";
import { Badge } from "../components/ui/Badge";
import { Button } from "../components/ui/Button";
import { Card, CardHeader } from "../components/ui/Card";
import { ToastBanner } from "../components/ui/ToastBanner";
import { useWorkspace } from "../context/WorkspaceContext";

interface DimensionOption {
  key: string;
  label: string;
  shortLabel: string;
}

const BACKEND_DIMENSIONS: DimensionOption[] = [
  { key: "research_problem", label: "Research Problem and Objectives", shortLabel: "Research Problem" },
  { key: "methodology", label: "Proposed Methodology", shortLabel: "Methodology" },
  { key: "architecture", label: "Model or System Architecture", shortLabel: "Architecture" },
  { key: "datasets_setup", label: "Datasets and Experimental Setup", shortLabel: "Datasets & Setup" },
  { key: "metrics_results", label: "Evaluation Metrics and Reported Results", shortLabel: "Metrics & Results" },
  { key: "key_findings", label: "Key Findings and Contributions", shortLabel: "Key Findings" },
  { key: "limitations_assumptions", label: "Limitations and Assumptions", shortLabel: "Limitations" },
  { key: "similarities_differences", label: "Similarities and Differences", shortLabel: "Similarities & Diffs" },
];

type DimensionStatusFilter = "all" | "supported" | "partial" | "not_reported";

function toSourcePassages(
  items: ContextEvidenceSchema[],
  filenameById: Record<string, string>
): SourcePassageItem[] {
  return items.map((item) => ({
    chunk_id: item.chunk_id,
    paper_id: item.paper_id,
    paper_title: item.paper_title,
    paper_filename: filenameById[item.paper_id],
    section: item.section,
    page_start: item.page_start,
    page_end: item.page_end,
    text: item.text,
    source_id: item.source_id,
    injection_flagged: item.injection_flagged,
    rrf_score: item.rrf_score,
    rerank_score: item.rerank_score,
  }));
}

function statusBadgeTone(status: string): "success" | "warning" | "neutral" {
  if (status === "supported") return "success";
  if (status === "partial") return "warning";
  return "neutral";
}

function statusDisplayLabel(status: string): string {
  if (status === "not_reported") return "Not reported";
  if (status === "partial") return "Partial";
  if (status === "supported") return "Supported";
  return status;
}

export function ComparePage() {
  const { selectedWorkspaceId, selectedWorkspace, papers, indexStatus } = useWorkspace();

  const completedPapers = useMemo(
    () => papers.filter((p) => p.status === "completed"),
    [papers]
  );

  const paperLookup = useMemo(() => {
    const map: Record<string, { title: string; filename: string }> = {};
    for (const p of papers) {
      map[p.id] = {
        title: p.title || p.original_filename,
        filename: p.original_filename,
      };
    }
    return map;
  }, [papers]);

  // Selection & config state
  const [selectedPaperIds, setSelectedPaperIds] = useState<string[]>([]);
  const [selectedDimensions, setSelectedDimensions] = useState<string[]>(
    BACKEND_DIMENSIONS.map((d) => d.key)
  );
  const [perPaperTopK, setPerPaperTopK] = useState<number>(3);
  const [useReranker, setUseReranker] = useState<boolean>(true);
  const [forceEvidenceOnly, setForceEvidenceOnly] = useState<boolean>(false);

  // History & active comparison
  const [history, setHistory] = useState<ComparisonSummarySchema[]>([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState<string | null>(null);

  const [activeReport, setActiveReport] = useState<ComparisonResponse | null>(null);
  const [runningCompare, setRunningCompare] = useState(false);
  const [loadingReportId, setLoadingReportId] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [actionSuccess, setActionSuccess] = useState<string | null>(null);

  // View filters & inspector
  const [statusFilter, setStatusFilter] = useState<DimensionStatusFilter>("all");
  const [inspectorPayload, setInspectorPayload] = useState<InspectorPayload | null>(null);

  const loadHistory = useCallback(async (wsId: string, signal?: AbortSignal) => {
    setHistoryLoading(true);
    setHistoryError(null);
    try {
      const rows = await api.listComparisons(wsId, signal);
      if (!signal?.aborted) setHistory(rows);
    } catch (err) {
      if (signal?.aborted) return;
      setHistoryError(
        err instanceof ApiClientError ? err.message : "Failed to load comparison history."
      );
    } finally {
      if (!signal?.aborted) setHistoryLoading(false);
    }
  }, []);

  // Reset state safely on workspace switch
  useEffect(() => {
    setSelectedPaperIds([]);
    setActiveReport(null);
    setActionError(null);
    setActionSuccess(null);
    setInspectorPayload(null);
    setStatusFilter("all");
    if (!selectedWorkspaceId) {
      setHistory([]);
      return;
    }
    const controller = new AbortController();
    void loadHistory(selectedWorkspaceId, controller.signal);
    return () => controller.abort();
  }, [selectedWorkspaceId, loadHistory]);

  function togglePaper(paperId: string) {
    setActionError(null);
    setSelectedPaperIds((prev) => {
      if (prev.includes(paperId)) {
        return prev.filter((id) => id !== paperId);
      }
      if (prev.length >= 6) {
        setActionError("A single comparison supports at most 6 papers.");
        return prev;
      }
      return [...prev, paperId];
    });
  }

  function toggleDimension(key: string) {
    setSelectedDimensions((prev) =>
      prev.includes(key) ? prev.filter((k) => k !== key) : [...prev, key]
    );
  }

  async function handleRunComparison() {
    if (!selectedWorkspaceId || runningCompare) return;
    if (selectedPaperIds.length < 2) {
      setActionError("Select at least 2 completed papers to run a structured comparison.");
      return;
    }
    if (selectedDimensions.length === 0) {
      setActionError("Select at least 1 comparison dimension.");
      return;
    }

    setRunningCompare(true);
    setActionError(null);
    setActionSuccess(null);
    try {
      const report = await api.comparePapers(selectedWorkspaceId, {
        paper_ids: selectedPaperIds,
        dimensions: selectedDimensions,
        per_paper_top_k: perPaperTopK,
        use_reranker: useReranker,
        force_evidence_only: forceEvidenceOnly,
      });
      setActiveReport(report);
      setStatusFilter("all");
      setActionSuccess(
        `Comparison generated across ${report.papers.length} papers (${report.dimensions.length} dimension(s), mode=${report.mode}).`
      );
      void loadHistory(selectedWorkspaceId);
    } catch (err) {
      setActionError(
        err instanceof ApiClientError
          ? err.message
          : "Comparison failed. Verify selected papers are indexed."
      );
    } finally {
      setRunningCompare(false);
    }
  }

  async function handleOpenSavedComparison(comparisonId: string) {
    if (!selectedWorkspaceId || loadingReportId || runningCompare) return;
    setLoadingReportId(comparisonId);
    setActionError(null);
    setActionSuccess(null);
    try {
      const report = await api.getComparison(selectedWorkspaceId, comparisonId);
      setActiveReport(report);
      setStatusFilter("all");
    } catch (err) {
      setActionError(
        err instanceof ApiClientError ? err.message : "Failed to load saved comparison."
      );
    } finally {
      setLoadingReportId(null);
    }
  }

  function openCellInspector(
    dim: ComparisonDimensionSchema,
    finding: PaperDimensionEvidenceSchema,
    focusedCitation?: VerifiedCitationSchema
  ) {
    if (!selectedWorkspaceId) return;
    const filenameById: Record<string, string> = {
      [finding.paper_id]: finding.paper_filename,
    };
    setInspectorPayload({
      title: `${dim.dimension_label} — ${finding.paper_title}`,
      subtitle: `Status: ${statusDisplayLabel(finding.status)} · ${finding.evidence.length} passage(s)`,
      workspaceId: selectedWorkspaceId,
      passages: toSourcePassages(finding.evidence, filenameById),
      verifiedCitations: finding.verified_citations,
      invalidCitations: finding.invalid_citations,
      focusedCitation: focusedCitation ?? null,
    });
  }

  function openComparativeInspector(
    dim: ComparisonDimensionSchema,
    focusedCitation?: VerifiedCitationSchema
  ) {
    if (!selectedWorkspaceId) return;
    const filenameById: Record<string, string> = {};
    const combinedEvidence: ContextEvidenceSchema[] = [];
    const seenChunkIds = new Set<string>();
    const combinedVerified = [...dim.comparative_verified_citations];
    const combinedInvalid = [...dim.comparative_invalid_citations];

    for (const pf of dim.paper_findings) {
      filenameById[pf.paper_id] = pf.paper_filename;
      for (const ev of pf.evidence) {
        if (!seenChunkIds.has(ev.chunk_id)) {
          seenChunkIds.add(ev.chunk_id);
          combinedEvidence.push(ev);
        }
      }
    }

    setInspectorPayload({
      title: `${dim.dimension_label} — Comparative Sources`,
      subtitle: `Cross-paper evidence pool (${combinedEvidence.length} retrieved passage(s))`,
      workspaceId: selectedWorkspaceId,
      passages: toSourcePassages(combinedEvidence, filenameById),
      verifiedCitations: combinedVerified,
      invalidCitations: combinedInvalid,
      focusedCitation: focusedCitation ?? null,
    });
  }

  const filteredDimensions = useMemo(() => {
    if (!activeReport) return [];
    if (statusFilter === "all") return activeReport.dimensions;
    return activeReport.dimensions.filter((d) => d.status === statusFilter);
  }, [activeReport, statusFilter]);

  if (!selectedWorkspaceId || !selectedWorkspace) {
    return (
      <Card className="p-10 text-center">
        <GitCompare className="mx-auto mb-3 h-7 w-7 text-slate-500" />
        <h1 className="text-base font-semibold text-slate-100">No Workspace Selected</h1>
        <p className="mt-1 text-xs text-slate-400">
          Select or create a workspace with at least 2 indexed papers to run structured comparisons.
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
      {/* Page Header */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <GitCompare className="h-5 w-5 text-[#38BDF8]" />
            <h1 className="text-xl font-semibold tracking-tight text-slate-100">
              Research Paper Comparison
            </h1>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Paper-scoped multi-document comparison grounded in retrieved passages with explicit{" "}
            <span className="font-mono text-slate-300">Not reported</span> tracking and cross-paper attribution checks.
          </p>
        </div>
      </div>

      {/* Notices */}
      {completedPapers.length < 2 && (
        <ToastBanner
          tone="warning"
          title="At least 2 completed papers required"
          message={`Workspace "${selectedWorkspace.name}" currently has ${completedPapers.length} completed paper(s). Upload and index at least 2 PDFs in Library to compare them.`}
          action={
            <Link to="/library">
              <Button variant="secondary" size="sm">
                Go to Library
              </Button>
            </Link>
          }
        />
      )}

      {completedPapers.length >= 2 && !indexStatus?.vector_index_ready && (
        <ToastBanner
          tone="warning"
          title="Workspace index pending"
          message="Build the workspace vector index in Library before running comparisons so dense + sparse retrieval can execute reliably."
          action={
            <Link to="/library">
              <Button variant="secondary" size="sm">
                Open Library
              </Button>
            </Link>
          }
        />
      )}

      {actionError && (
        <ToastBanner tone="error" message={actionError} onDismiss={() => setActionError(null)} />
      )}
      {actionSuccess && (
        <ToastBanner
          tone="success"
          message={actionSuccess}
          onDismiss={() => setActionSuccess(null)}
        />
      )}

      {/* Top Grid: Configuration Builder + Saved Comparison History */}
      <div className="grid gap-6 xl:grid-cols-12">
        {/* Builder */}
        <Card className="xl:col-span-8">
          <CardHeader
            title="Configure Comparison"
            subtitle="Select 2 to 6 completed papers and the scientific dimensions to compare."
            actions={
              <Badge tone={selectedPaperIds.length >= 2 ? "accent" : "neutral"} mono>
                {selectedPaperIds.length}/6 papers selected
              </Badge>
            }
          />
          <div className="space-y-5 p-5">
            {/* Papers selection */}
            <div>
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-medium text-slate-200">
                  1. Papers in {selectedWorkspace.name}
                </span>
                <div className="flex items-center gap-2 text-[11px]">
                  {completedPapers.length >= 2 && (
                    <button
                      type="button"
                      onClick={() =>
                        setSelectedPaperIds(completedPapers.slice(0, 6).map((p) => p.id))
                      }
                      className="text-[#38BDF8] hover:underline"
                    >
                      Select up to 6
                    </button>
                  )}
                  {selectedPaperIds.length > 0 && (
                    <button
                      type="button"
                      onClick={() => setSelectedPaperIds([])}
                      className="text-slate-400 hover:text-slate-200"
                    >
                      Clear
                    </button>
                  )}
                </div>
              </div>

              {completedPapers.length === 0 ? (
                <div className="rounded-md border border-dashed border-[#232B3A] px-4 py-6 text-center text-xs text-slate-500">
                  No completed papers available in this workspace.
                </div>
              ) : (
                <div className="grid gap-2 sm:grid-cols-2">
                  {completedPapers.map((paper) => {
                    const checked = selectedPaperIds.includes(paper.id);
                    const orderIdx = selectedPaperIds.indexOf(paper.id);
                    return (
                      <label
                        key={paper.id}
                        className={`flex cursor-pointer items-start gap-2.5 rounded-md border p-2.5 text-xs transition-colors ${
                          checked
                            ? "border-[#3B82F6]/60 bg-[#3B82F6]/10"
                            : "border-[#232B3A] bg-[#0B0E14] hover:border-slate-600"
                        }`}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => togglePaper(paper.id)}
                          className="mt-0.5 rounded border-[#232B3A] bg-[#0B0E14]"
                        />
                        <div className="min-w-0 flex-1">
                          <div className="flex items-center justify-between gap-2">
                            <span className="truncate font-medium text-slate-100">
                              {paper.title || paper.original_filename}
                            </span>
                            {checked && (
                              <Badge tone="accent" mono className="shrink-0">
                                #{orderIdx + 1}
                              </Badge>
                            )}
                          </div>
                          <p className="mt-0.5 truncate font-mono text-[10px] text-slate-400">
                            {paper.original_filename} · {paper.page_count} pp · {paper.chunk_count} chunks
                          </p>
                        </div>
                      </label>
                    );
                  })}
                </div>
              )}
            </div>

            {/* Dimensions selection */}
            <div>
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-medium text-slate-200">
                  2. Comparison Dimensions ({selectedDimensions.length}/8)
                </span>
                <div className="flex items-center gap-3 text-[11px]">
                  <button
                    type="button"
                    onClick={() => setSelectedDimensions(BACKEND_DIMENSIONS.map((d) => d.key))}
                    className="text-[#38BDF8] hover:underline"
                  >
                    All 8
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      setSelectedDimensions([
                        "methodology",
                        "datasets_setup",
                        "metrics_results",
                        "similarities_differences",
                      ])
                    }
                    className="text-slate-300 hover:underline"
                  >
                    Core 4
                  </button>
                </div>
              </div>
              <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
                {BACKEND_DIMENSIONS.map((dim) => {
                  const active = selectedDimensions.includes(dim.key);
                  return (
                    <label
                      key={dim.key}
                      className={`flex cursor-pointer items-center gap-2 rounded-md border px-2.5 py-2 text-xs transition-colors ${
                        active
                          ? "border-[#38BDF8]/45 bg-[#181F2C] text-slate-100"
                          : "border-[#232B3A] bg-[#0B0E14] text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={active}
                        onChange={() => toggleDimension(dim.key)}
                        className="rounded border-[#232B3A] bg-[#0B0E14]"
                      />
                      <span className="truncate">{dim.shortLabel}</span>
                    </label>
                  );
                })}
              </div>
            </div>

            {/* Options & Submit */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[#232B3A] pt-4">
              <div className="flex flex-wrap items-center gap-3 text-xs text-slate-300">
                <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-[#232B3A] bg-[#0B0E14] px-2.5 py-1.5">
                  <input
                    type="checkbox"
                    checked={forceEvidenceOnly}
                    onChange={(e) => setForceEvidenceOnly(e.target.checked)}
                  />
                  <span>Evidence-Only</span>
                </label>

                <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-[#232B3A] bg-[#0B0E14] px-2.5 py-1.5">
                  <input
                    type="checkbox"
                    checked={useReranker}
                    onChange={(e) => setUseReranker(e.target.checked)}
                  />
                  <span>FlashRank Reranker</span>
                </label>

                <label className="inline-flex items-center gap-1.5 rounded-md border border-[#232B3A] bg-[#0B0E14] px-2.5 py-1.5">
                  <SlidersHorizontal className="h-3 w-3 text-[#38BDF8]" />
                  <span>Top-K / paper:</span>
                  <select
                    aria-label="Passages per paper"
                    value={perPaperTopK}
                    onChange={(e) => setPerPaperTopK(Number(e.target.value))}
                    className="bg-transparent font-mono text-xs text-slate-100 focus:outline-none"
                  >
                    <option value={2} className="bg-[#0B0E14]">2</option>
                    <option value={3} className="bg-[#0B0E14]">3</option>
                    <option value={4} className="bg-[#0B0E14]">4</option>
                    <option value={6} className="bg-[#0B0E14]">6</option>
                  </select>
                </label>
              </div>

              <Button
                variant="primary"
                loading={runningCompare}
                disabled={selectedPaperIds.length < 2 || selectedDimensions.length === 0}
                icon={<GitCompare className="h-4 w-4" />}
                onClick={() => void handleRunComparison()}
              >
                {runningCompare ? "Comparing Papers..." : "Generate Comparison"}
              </Button>
            </div>
          </div>
        </Card>

        {/* Persisted Comparison History */}
        <Card className="xl:col-span-4 flex flex-col">
          <CardHeader
            title="Comparison History"
            subtitle="Reopen saved comparisons for this workspace."
            actions={
              <Badge tone="neutral" mono>
                <History className="h-3 w-3" />
                {history.length}
              </Badge>
            }
          />
          <div className="flex-1 space-y-2 overflow-y-auto p-4 max-h-[380px]">
            {historyLoading ? (
              <p className="py-8 text-center text-xs text-slate-400">Loading saved comparisons...</p>
            ) : historyError ? (
              <ToastBanner tone="error" message={historyError} />
            ) : history.length === 0 ? (
              <div className="rounded-md border border-dashed border-[#232B3A] px-3 py-10 text-center text-xs text-slate-500">
                No comparisons saved yet in this workspace.
              </div>
            ) : (
              history.map((item) => {
                const isSelected = activeReport?.comparison_id === item.comparison_id;
                const titles = item.paper_ids
                  .map((pid) => paperLookup[pid]?.title || `Paper ${pid.slice(0, 6)}`)
                  .join(" vs ");
                return (
                  <button
                    key={item.comparison_id}
                    type="button"
                    disabled={loadingReportId === item.comparison_id}
                    onClick={() => void handleOpenSavedComparison(item.comparison_id)}
                    className={`w-full rounded-md border p-3 text-left text-xs transition-colors ${
                      isSelected
                        ? "border-[#38BDF8] bg-[#3B82F6]/12"
                        : "border-[#232B3A] bg-[#0B0E14] hover:border-slate-600"
                    }`}
                  >
                    <p className="line-clamp-2 font-medium text-slate-100">{titles}</p>
                    <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
                      <Badge tone={item.mode === "grounded_llm" ? "success" : "accent"} mono>
                        {item.mode}
                      </Badge>
                      <Badge tone="neutral" mono>
                        {item.dimensions.length} dim
                      </Badge>
                      <span className="ml-auto inline-flex items-center gap-1 font-mono text-[10px] text-slate-500">
                        <Clock className="h-2.5 w-2.5" />
                        {new Date(item.created_at).toLocaleDateString()}
                      </span>
                    </div>
                  </button>
                );
              })
            )}
          </div>
        </Card>
      </div>

      {/* Active Comparison Matrix */}
      {activeReport && (
        <section className="space-y-4">
          {/* Report Integrity & Coverage Strip */}
          <Card>
            <div className="flex flex-wrap items-start justify-between gap-4 px-5 py-4">
              <div className="space-y-1.5">
                <div className="flex flex-wrap items-center gap-2">
                  <Badge tone={activeReport.mode === "grounded_llm" ? "success" : "accent"} mono>
                    mode:{activeReport.mode}
                  </Badge>
                  <Badge tone="neutral" mono>
                    {activeReport.provider_used}:{activeReport.model_used}
                  </Badge>
                  <Badge tone={activeReport.citations_valid ? "success" : "danger"} mono>
                    <ShieldCheck className="h-3 w-3" />
                    citations_valid:{String(activeReport.citations_valid)}
                  </Badge>
                  <Badge
                    tone={activeReport.cross_paper_attribution_valid ? "success" : "danger"}
                    mono
                  >
                    attribution_ok:{String(activeReport.cross_paper_attribution_valid)}
                  </Badge>
                  {typeof activeReport.trace?.latency_ms === "number" && (
                    <Badge tone="neutral" mono>
                      {activeReport.trace.latency_ms.toFixed(0)} ms
                    </Badge>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-2 text-xs text-slate-300">
                  <span className="font-mono text-[11px] text-slate-400">Compared Papers:</span>
                  {activeReport.papers.map((p, idx) => (
                    <span
                      key={p.paper_id}
                      className="inline-flex items-center gap-1 rounded border border-[#232B3A] bg-[#0B0E14] px-2 py-0.5 text-[11px]"
                    >
                      <BookOpen className="h-3 w-3 text-[#38BDF8]" />
                      <span className="font-medium text-slate-100">
                        [{idx + 1}] {p.paper_title}
                      </span>
                      <span className="font-mono text-[10px] text-slate-500">
                        ({p.page_count}p)
                      </span>
                    </span>
                  ))}
                </div>
              </div>

              {/* Coverage counts */}
              <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
                <span className="rounded border border-[#10B981]/30 bg-[#10B981]/10 px-2 py-1 text-[#6EE7B7]">
                  Supported: {String(activeReport.coverage_summary?.supported_dimensions ?? 0)}
                </span>
                <span className="rounded border border-[#F59E0B]/30 bg-[#F59E0B]/10 px-2 py-1 text-[#FCD34D]">
                  Partial: {String(activeReport.coverage_summary?.partial_dimensions ?? 0)}
                </span>
                <span className="rounded border border-[#232B3A] bg-[#0B0E14] px-2 py-1 text-slate-400">
                  Not reported: {String(activeReport.coverage_summary?.not_reported_dimensions ?? 0)}
                </span>
                <span className="rounded border border-[#3B82F6]/30 bg-[#3B82F6]/10 px-2 py-1 text-[#93C5FD]">
                  Verified cit: {String(activeReport.coverage_summary?.total_verified_citations ?? 0)}
                </span>
              </div>
            </div>

            {activeReport.fallback_reason && (
              <div className="border-t border-[#232B3A] px-5 py-2.5">
                <ToastBanner tone="info" message={`Mode notice: ${activeReport.fallback_reason}`} />
              </div>
            )}

            {/* Dimension status filter tabs */}
            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#232B3A] bg-[#0B0E14]/50 px-5 py-2.5">
              <div className="flex flex-wrap items-center gap-1.5 text-xs">
                <Layers className="mr-1 h-3.5 w-3.5 text-slate-400" />
                {(["all", "supported", "partial", "not_reported"] as DimensionStatusFilter[]).map(
                  (tab) => (
                    <button
                      key={tab}
                      type="button"
                      onClick={() => setStatusFilter(tab)}
                      className={`rounded px-2.5 py-1 font-mono text-[11px] transition-colors ${
                        statusFilter === tab
                          ? "bg-[#3B82F6]/20 text-[#93C5FD] border border-[#3B82F6]/40"
                          : "text-slate-400 hover:bg-[#181F2C] hover:text-slate-200 border border-transparent"
                      }`}
                    >
                      {tab === "not_reported" ? "Not reported" : tab}
                    </button>
                  )
                )}
              </div>
              <span className="font-mono text-[11px] text-slate-500">
                Showing {filteredDimensions.length} of {activeReport.dimensions.length} dimensions
              </span>
            </div>
          </Card>

          {/* Dimension Rows */}
          {filteredDimensions.length === 0 ? (
            <Card className="p-8 text-center text-xs text-slate-400">
              No dimensions match the selected status filter.
            </Card>
          ) : (
            <div className="space-y-4">
              {filteredDimensions.map((dim) => (
                <Card key={dim.dimension_key} className="overflow-hidden">
                  {/* Dimension Header */}
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#232B3A] bg-[#181F2C]/70 px-5 py-3">
                    <div className="flex items-center gap-2.5">
                      <h3 className="text-sm font-semibold text-slate-100">
                        {dim.dimension_label}
                      </h3>
                      <Badge tone={statusBadgeTone(dim.status)} mono>
                        {statusDisplayLabel(dim.status)}
                      </Badge>
                    </div>
                    <span className="font-mono text-[11px] text-slate-500">
                      key:{dim.dimension_key}
                    </span>
                  </div>

                  {/* Per-Paper Matrix Columns (responsive grid + safe overflow for 4-6 papers) */}
                  <div className="overflow-x-auto">
                    <div
                      className={`grid gap-4 p-5 ${
                        dim.paper_findings.length === 2
                          ? "grid-cols-1 lg:grid-cols-2"
                          : dim.paper_findings.length === 3
                          ? "grid-cols-1 lg:grid-cols-3"
                          : "grid-cols-1 md:grid-cols-2 xl:min-w-[1040px] xl:grid-cols-3"
                      }`}
                    >
                      {dim.paper_findings.map((pf) => {
                        const isNotReported = pf.status !== "supported";
                        return (
                          <div
                            key={pf.paper_id}
                            className={`flex flex-col justify-between rounded-md border p-4 ${
                              isNotReported
                                ? "border-dashed border-[#232B3A] bg-[#0B0E14]/60"
                                : "border-[#232B3A] bg-[#0B0E14]"
                            }`}
                          >
                            <div className="space-y-2.5">
                              {/* Cell header */}
                              <div className="flex items-start justify-between gap-2 border-b border-[#232B3A]/80 pb-2">
                                <div className="min-w-0">
                                  <p className="truncate text-xs font-semibold text-slate-100">
                                    {pf.paper_title}
                                  </p>
                                  <p className="truncate font-mono text-[10px] text-slate-500">
                                    {pf.paper_filename}
                                  </p>
                                </div>
                                <Badge
                                  tone={isNotReported ? "neutral" : "success"}
                                  mono
                                  className="shrink-0"
                                >
                                  {isNotReported ? (
                                    "Not reported"
                                  ) : (
                                    <>
                                      <CheckCircle2 className="h-3 w-3" />
                                      Supported
                                    </>
                                  )}
                                </Badge>
                              </div>

                              {/* Cell Body */}
                              {isNotReported ? (
                                <div className="space-y-1.5 text-xs text-slate-400">
                                  <p className="font-mono text-[11px] text-slate-300">
                                    Not reported in retrieved non-reference passages.
                                  </p>
                                  {pf.missing_reason && (
                                    <p className="text-[11px] leading-relaxed text-slate-500">
                                      {pf.missing_reason}
                                    </p>
                                  )}
                                </div>
                              ) : (
                                <CitationMarkdown
                                  content={pf.summary}
                                  verifiedCitations={pf.verified_citations}
                                  invalidCitations={pf.invalid_citations}
                                  onSelectCitation={(cit) => openCellInspector(dim, pf, cit)}
                                />
                              )}

                              {pf.invalid_citations.length > 0 && (
                                <div className="rounded border border-[#EF4444]/40 bg-[#EF4444]/10 px-2.5 py-1.5 text-[11px] text-[#FCA5A5]">
                                  <AlertTriangle className="mr-1 inline h-3 w-3" />
                                  {pf.invalid_citations.length} unverified citation(s) flagged.
                                </div>
                              )}
                            </div>

                            {/* Cell Footer provenance */}
                            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[#232B3A]/70 pt-2.5">
                              <span className="font-mono text-[10px] text-slate-500">
                                {pf.verified_citations.length} cited · {pf.evidence.length} retrieved
                              </span>
                              {(pf.evidence.length > 0 || pf.verified_citations.length > 0) && (
                                <Button
                                  variant="ghost"
                                  size="sm"
                                  icon={<FileSearch className="h-3 w-3" />}
                                  onClick={() => openCellInspector(dim, pf)}
                                >
                                  Inspect Evidence ({pf.evidence.length})
                                </Button>
                              )}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  {/* Comparative Analysis Synthesis Row */}
                  <div className="border-t border-[#232B3A] bg-[#121721] px-5 py-4">
                    <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                      <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[#38BDF8]">
                        Comparative Analysis
                      </span>
                      <Button
                        variant="ghost"
                        size="sm"
                        icon={<FileSearch className="h-3 w-3" />}
                        onClick={() => openComparativeInspector(dim)}
                      >
                        Inspect Joint Sources ({dim.comparative_verified_citations.length} cited)
                      </Button>
                    </div>
                    <CitationMarkdown
                      content={dim.comparative_analysis}
                      verifiedCitations={dim.comparative_verified_citations}
                      invalidCitations={dim.comparative_invalid_citations}
                      onSelectCitation={(cit) => openComparativeInspector(dim, cit)}
                    />
                    {dim.comparative_invalid_citations.length > 0 && (
                      <p className="mt-2 font-mono text-[11px] text-[#FCA5A5]">
                        Notice: {dim.comparative_invalid_citations.length} unverified comparative
                        citation(s) removed by citation verification.
                      </p>
                    )}
                  </div>
                </Card>
              ))}
            </div>
          )}
        </section>
      )}

      {/* Evidence Inspector Drawer */}
      <SourceInspectorDrawer
        payload={inspectorPayload}
        onClose={() => setInspectorPayload(null)}
      />
    </div>
  );
}
