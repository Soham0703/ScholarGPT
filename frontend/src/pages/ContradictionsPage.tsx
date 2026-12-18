import { useCallback, useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Clock,
  FileSearch,
  Filter,
  GitBranch,
  History,
  Info,
  Scale,
  Search,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";

import { ApiClientError } from "../api/client";
import { api } from "../api/endpoints";
import type {
  ContradictionCandidateSchema,
  ContradictionClassification,
  ContradictionDiscoveryResponse,
  ContradictionPaperClaimSchema,
  ContradictionReportSummarySchema,
  VerifiedCitationSchema,
} from "../api/types";
import { CitationMarkdown } from "../components/chat/CitationMarkdown";
import {
  SourceInspectorDrawer,
  type InspectorPayload,
  type SourcePassageItem,
} from "../components/evidence/SourceInspectorDrawer";
import { Badge, type BadgeTone } from "../components/ui/Badge";
import { Button } from "../components/ui/Button";
import { Card, CardHeader } from "../components/ui/Card";
import { ToastBanner } from "../components/ui/ToastBanner";
import { useWorkspace } from "../context/WorkspaceContext";

interface ClassificationMeta {
  key: ContradictionClassification;
  label: string;
  shortDesc: string;
  tone: BadgeTone;
}

const CLASSIFICATION_META: ClassificationMeta[] = [
  {
    key: "direct_contradiction",
    label: "Direct Contradiction",
    shortDesc: "Incompatible claims under comparable dataset, method, and metric conditions.",
    tone: "danger",
  },
  {
    key: "contextual_disagreement",
    label: "Contextual Disagreement",
    shortDesc: "Divergent findings plausibly explained by differing datasets, corpora, or metrics.",
    tone: "warning",
  },
  {
    key: "methodological_disagreement",
    label: "Methodological Disagreement",
    shortDesc: "Different methods or architectures yield different empirical outcomes.",
    tone: "accent",
  },
  {
    key: "apparent_contradiction",
    label: "Apparent Contradiction",
    shortDesc: "Superficially opposing statements compatible under stated setup assumptions.",
    tone: "accent",
  },
  {
    key: "insufficient_evidence",
    label: "Insufficient Evidence",
    shortDesc: "Cannot establish comparability or conflict without unstated experimental context.",
    tone: "neutral",
  },
];

const CLASSIFICATION_MAP: Record<string, ClassificationMeta> = Object.fromEntries(
  CLASSIFICATION_META.map((item) => [item.key, item])
);

function getClassificationMeta(cls: string): ClassificationMeta {
  return (
    CLASSIFICATION_MAP[cls] ?? {
      key: "insufficient_evidence",
      label: cls,
      shortDesc: "Classification reported by contradiction analyzer.",
      tone: "neutral",
    }
  );
}

function toContradictionPassages(side: ContradictionPaperClaimSchema): SourcePassageItem[] {
  return side.evidence.map((ev) => ({
    chunk_id: ev.chunk_id,
    paper_id: ev.paper_id,
    paper_title: ev.paper_title,
    paper_filename: ev.paper_filename,
    section: ev.section,
    page_start: ev.page_start,
    page_end: ev.page_end,
    text: ev.excerpt,
    citation: ev.citation,
  }));
}

function flattenEntries(record: Record<string, string[]> | undefined): Array<[string, string[]]> {
  if (!record) return [];
  return Object.entries(record).filter(([, vals]) => Array.isArray(vals) && vals.length > 0);
}

export function ContradictionsPage() {
  const { selectedWorkspaceId, selectedWorkspace, papers, indexStatus } = useWorkspace();

  const completedPapers = useMemo(
    () => papers.filter((p) => p.status === "completed"),
    [papers]
  );

  // Discovery configuration
  const [useAllPapersScope, setUseAllPapersScope] = useState(true);
  const [selectedPaperIds, setSelectedPaperIds] = useState<string[]>([]);
  const [maxCandidates, setMaxCandidates] = useState<number>(12);
  const [selectedClassFilters, setSelectedClassFilters] = useState<ContradictionClassification[]>(
    []
  );
  const [useReranker, setUseReranker] = useState(true);
  const [forceEvidenceOnly, setForceEvidenceOnly] = useState(false);

  // Saved Reports & Candidates Pool
  const [viewTab, setViewTab] = useState<"report" | "pool">("report");
  const [reports, setReports] = useState<ContradictionReportSummarySchema[]>([]);
  const [reportsLoading, setReportsLoading] = useState(false);
  const [reportsError, setReportsError] = useState<string | null>(null);
  const [activeReport, setActiveReport] = useState<ContradictionDiscoveryResponse | null>(null);
  const [reportClassFilter, setReportClassFilter] = useState<string>("all");

  // Workspace candidate query state (GET /candidates)
  const [poolCandidates, setPoolCandidates] = useState<ContradictionCandidateSchema[]>([]);
  const [poolLoading, setPoolLoading] = useState(false);
  const [poolError, setPoolError] = useState<string | null>(null);
  const [poolClassFilter, setPoolClassFilter] = useState<string>("");
  const [poolConfidenceLevel, setPoolConfidenceLevel] = useState<string>("");
  const [poolPaperId, setPoolPaperId] = useState<string>("");

  // Action states
  const [runningDiscovery, setRunningDiscovery] = useState(false);
  const [loadingReportId, setLoadingReportId] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [actionSuccess, setActionSuccess] = useState<string | null>(null);

  // Source evidence drawer
  const [inspectorPayload, setInspectorPayload] = useState<InspectorPayload | null>(null);

  const loadReports = useCallback(async (wsId: string, signal?: AbortSignal) => {
    setReportsLoading(true);
    setReportsError(null);
    try {
      const list = await api.listContradictionReports(wsId, 50, signal);
      if (!signal?.aborted) setReports(list);
    } catch (err) {
      if (signal?.aborted) return;
      setReportsError(
        err instanceof ApiClientError ? err.message : "Failed to load contradiction discovery runs."
      );
    } finally {
      if (!signal?.aborted) setReportsLoading(false);
    }
  }, []);

  const loadCandidatePool = useCallback(
    async (
      wsId: string,
      filters?: { classification?: string; confidence_level?: string; paper_id?: string },
      signal?: AbortSignal
    ) => {
      setPoolLoading(true);
      setPoolError(null);
      try {
        const list = await api.listContradictionCandidates(
          wsId,
          {
            classification: filters?.classification || undefined,
            confidence_level: filters?.confidence_level || undefined,
            paper_id: filters?.paper_id || undefined,
            limit: 100,
          },
          signal
        );
        if (!signal?.aborted) setPoolCandidates(list);
      } catch (err) {
        if (signal?.aborted) return;
        setPoolError(
          err instanceof ApiClientError ? err.message : "Failed to query persisted candidates."
        );
      } finally {
        if (!signal?.aborted) setPoolLoading(false);
      }
    },
    []
  );

  // Reset safely on workspace switch
  useEffect(() => {
    setSelectedPaperIds([]);
    setUseAllPapersScope(true);
    setActiveReport(null);
    setReportClassFilter("all");
    setPoolClassFilter("");
    setPoolConfidenceLevel("");
    setPoolPaperId("");
    setActionError(null);
    setActionSuccess(null);
    setInspectorPayload(null);

    if (!selectedWorkspaceId) {
      setReports([]);
      setPoolCandidates([]);
      return;
    }
    const controller = new AbortController();
    void loadReports(selectedWorkspaceId, controller.signal);
    void loadCandidatePool(selectedWorkspaceId, undefined, controller.signal);
    return () => controller.abort();
  }, [selectedWorkspaceId, loadReports, loadCandidatePool]);

  function togglePaper(paperId: string) {
    setActionError(null);
    setSelectedPaperIds((prev) => {
      if (prev.includes(paperId)) return prev.filter((id) => id !== paperId);
      if (prev.length >= 6) {
        setActionError("Contradiction discovery supports up to 6 selected papers per run.");
        return prev;
      }
      return [...prev, paperId];
    });
  }

  function toggleClassificationFilter(cls: ContradictionClassification) {
    setSelectedClassFilters((prev) =>
      prev.includes(cls) ? prev.filter((c) => c !== cls) : [...prev, cls]
    );
  }

  async function handleRunDiscovery() {
    if (!selectedWorkspaceId || runningDiscovery) return;
    if (completedPapers.length < 2) {
      setActionError("At least 2 completed papers are required for contradiction discovery.");
      return;
    }
    if (!useAllPapersScope && selectedPaperIds.length < 2) {
      setActionError("Select at least 2 completed papers or switch to All Completed Papers.");
      return;
    }

    setRunningDiscovery(true);
    setActionError(null);
    setActionSuccess(null);
    try {
      const report = await api.discoverContradictions(selectedWorkspaceId, {
        paper_ids: useAllPapersScope ? null : selectedPaperIds,
        max_candidates: maxCandidates,
        classification_filter: selectedClassFilters.length > 0 ? selectedClassFilters : null,
        use_reranker: useReranker,
        force_evidence_only: forceEvidenceOnly,
      });
      setActiveReport(report);
      setReportClassFilter("all");
      setViewTab("report");
      setActionSuccess(
        `Discovery run completed in ${report.latency_ms.toFixed(0)} ms: ${report.candidate_count} candidate(s) across ${report.analyzed_papers.length} paper(s).`
      );
      void loadReports(selectedWorkspaceId);
      void loadCandidatePool(selectedWorkspaceId, {
        classification: poolClassFilter,
        confidence_level: poolConfidenceLevel,
        paper_id: poolPaperId,
      });
    } catch (err) {
      setActionError(
        err instanceof ApiClientError ? err.message : "Failed to execute contradiction discovery."
      );
    } finally {
      setRunningDiscovery(false);
    }
  }

  async function handleOpenReport(reportId: string) {
    if (!selectedWorkspaceId || loadingReportId || runningDiscovery) return;
    setLoadingReportId(reportId);
    setActionError(null);
    try {
      const report = await api.getContradictionReport(selectedWorkspaceId, reportId);
      setActiveReport(report);
      setReportClassFilter("all");
      setViewTab("report");
    } catch (err) {
      setActionError(
        err instanceof ApiClientError ? err.message : "Failed to load contradiction report."
      );
    } finally {
      setLoadingReportId(null);
    }
  }

  function handleApplyPoolFilters(nextCls: string, nextLevel: string, nextPaper: string) {
    setPoolClassFilter(nextCls);
    setPoolConfidenceLevel(nextLevel);
    setPoolPaperId(nextPaper);
    if (selectedWorkspaceId) {
      void loadCandidatePool(selectedWorkspaceId, {
        classification: nextCls,
        confidence_level: nextLevel,
        paper_id: nextPaper,
      });
    }
  }

  function openPairInspector(
    candidate: ContradictionCandidateSchema,
    side?: "a" | "b",
    focusedCitation?: VerifiedCitationSchema
  ) {
    if (!selectedWorkspaceId) return;
    const sides =
      side === "a"
        ? [candidate.paper_a]
        : side === "b"
        ? [candidate.paper_b]
        : [candidate.paper_a, candidate.paper_b];

    const passages = sides.flatMap(toContradictionPassages);
    const verified = sides.flatMap((s) => s.verified_citations);
    const invalid = sides.flatMap((s) => s.invalid_citations);

    setInspectorPayload({
      title: `Source Evidence — ${candidate.topic}`,
      subtitle: `${getClassificationMeta(candidate.classification).label} · ${passages.length} excerpt(s)`,
      workspaceId: selectedWorkspaceId,
      passages,
      verifiedCitations: verified,
      invalidCitations: invalid,
      focusedCitation: focusedCitation ?? null,
    });
  }

  async function handleInspectSavedCandidateById(candidateId: string) {
    if (!selectedWorkspaceId) return;
    try {
      const detail = await api.getContradictionCandidate(selectedWorkspaceId, candidateId);
      openPairInspector(detail);
    } catch (err) {
      setActionError(
        err instanceof ApiClientError ? err.message : "Failed to fetch candidate details."
      );
    }
  }

  const displayedReportCandidates = useMemo(() => {
    if (!activeReport) return [];
    if (reportClassFilter === "all") return activeReport.candidates;
    return activeReport.candidates.filter((c) => c.classification === reportClassFilter);
  }, [activeReport, reportClassFilter]);

  if (!selectedWorkspaceId || !selectedWorkspace) {
    return (
      <Card className="p-10 text-center">
        <AlertTriangle className="mx-auto mb-3 h-7 w-7 text-slate-500" />
        <h1 className="text-base font-semibold text-slate-100">No Workspace Selected</h1>
        <p className="mt-1 text-xs text-slate-400">
          Select or create a workspace with at least 2 completed papers to discover and inspect cross-paper contradictions.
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
      <div>
        <div className="flex items-center gap-2">
          <Scale className="h-5 w-5 text-[#38BDF8]" />
          <h1 className="text-xl font-semibold tracking-tight text-slate-100">
            Contradiction Discovery & Audit
          </h1>
        </div>
        <p className="mt-1 text-xs text-slate-400">
          Identify cross-paper tensions while separating compatible contextual or methodological differences from direct contradictions.
        </p>
      </div>

      {/* Scientific Integrity Disclaimer */}
      <ToastBanner
        tone="info"
        title="Algorithmic Candidates Require Human Researcher Review"
        message="Detected pairs are candidate disagreements surfaced from retrieved chunks—never automatically established scientific contradictions. Confidence values come from deterministic heuristic scoring (deterministic_heuristic_uncalibrated) and are not calibrated probabilities."
      />

      {completedPapers.length < 2 && (
        <ToastBanner
          tone="warning"
          title="At least 2 completed papers required"
          message={`Workspace "${selectedWorkspace.name}" has ${completedPapers.length} completed paper(s). Upload at least 2 papers in Library before running discovery.`}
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
          title="Vector index pending"
          message="Build the workspace vector index in Library for hybrid retrieval probe coverage during contradiction discovery (chunk-level fallback still applies)."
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

      {/* Configuration & Discovery Runs */}
      <div className="grid gap-6 xl:grid-cols-12">
        <Card className="xl:col-span-8">
          <CardHeader
            title="Run Contradiction Discovery"
            subtitle="Analyze pairwise claims across workspace papers with comparability guardrails."
          />
          <div className="space-y-4 p-5">
            {/* Paper Scope */}
            <div>
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-medium text-slate-200">1. Paper Scope</span>
                <div className="flex items-center gap-2 text-xs">
                  <button
                    type="button"
                    onClick={() => setUseAllPapersScope(true)}
                    className={`rounded px-2.5 py-1 text-[11px] font-medium border ${
                      useAllPapersScope
                        ? "border-[#3B82F6]/50 bg-[#3B82F6]/15 text-[#93C5FD]"
                        : "border-[#232B3A] bg-[#0B0E14] text-slate-400"
                    }`}
                  >
                    All Workspace Papers (up to 6)
                  </button>
                  <button
                    type="button"
                    onClick={() => setUseAllPapersScope(false)}
                    className={`rounded px-2.5 py-1 text-[11px] font-medium border ${
                      !useAllPapersScope
                        ? "border-[#3B82F6]/50 bg-[#3B82F6]/15 text-[#93C5FD]"
                        : "border-[#232B3A] bg-[#0B0E14] text-slate-400"
                    }`}
                  >
                    Select Specific Papers ({selectedPaperIds.length}/6)
                  </button>
                </div>
              </div>

              {!useAllPapersScope && (
                <div className="grid gap-2 sm:grid-cols-2">
                  {completedPapers.map((p) => {
                    const checked = selectedPaperIds.includes(p.id);
                    return (
                      <label
                        key={p.id}
                        className={`flex cursor-pointer items-start gap-2 rounded-md border p-2.5 text-xs ${
                          checked
                            ? "border-[#3B82F6]/60 bg-[#3B82F6]/10"
                            : "border-[#232B3A] bg-[#0B0E14] hover:border-slate-600"
                        }`}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => togglePaper(p.id)}
                          className="mt-0.5 rounded border-[#232B3A] bg-[#0B0E14]"
                        />
                        <div className="min-w-0">
                          <p className="truncate font-medium text-slate-100">
                            {p.title || p.original_filename}
                          </p>
                          <p className="truncate font-mono text-[10px] text-slate-400">
                            {p.original_filename} · {p.page_count} pp
                          </p>
                        </div>
                      </label>
                    );
                  })}
                </div>
              )}
            </div>

            {/* Classification Filter (optional) */}
            <div>
              <p className="mb-2 text-xs font-medium text-slate-200">
                2. Classification Filter{" "}
                <span className="font-normal text-slate-400">
                  (leave unchecked to include all 5 categories)
                </span>
              </p>
              <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
                {CLASSIFICATION_META.map((meta) => {
                  const active = selectedClassFilters.includes(meta.key);
                  return (
                    <label
                      key={meta.key}
                      title={meta.shortDesc}
                      className={`flex cursor-pointer items-center gap-2 rounded-md border px-2.5 py-2 text-xs transition-colors ${
                        active
                          ? "border-[#38BDF8]/50 bg-[#181F2C] text-slate-100"
                          : "border-[#232B3A] bg-[#0B0E14] text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={active}
                        onChange={() => toggleClassificationFilter(meta.key)}
                        className="rounded border-[#232B3A] bg-[#0B0E14]"
                      />
                      <span className="truncate">{meta.label}</span>
                    </label>
                  );
                })}
              </div>
            </div>

            {/* Options & Action */}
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
                  <span>Max candidates:</span>
                  <select
                    aria-label="Maximum contradiction candidates"
                    value={maxCandidates}
                    onChange={(e) => setMaxCandidates(Number(e.target.value))}
                    className="bg-transparent font-mono text-xs text-slate-100 focus:outline-none"
                  >
                    <option value={6} className="bg-[#0B0E14]">6</option>
                    <option value={12} className="bg-[#0B0E14]">12</option>
                    <option value={20} className="bg-[#0B0E14]">20</option>
                    <option value={30} className="bg-[#0B0E14]">30</option>
                  </select>
                </label>
              </div>

              <Button
                variant="primary"
                loading={runningDiscovery}
                disabled={
                  completedPapers.length < 2 ||
                  (!useAllPapersScope && selectedPaperIds.length < 2)
                }
                icon={<Search className="h-4 w-4" />}
                onClick={() => void handleRunDiscovery()}
              >
                {runningDiscovery ? "Analyzing Claims..." : "Discover Contradictions"}
              </Button>
            </div>
          </div>
        </Card>

        {/* Persisted Discovery Reports History */}
        <Card className="xl:col-span-4 flex flex-col">
          <CardHeader
            title="Discovery Runs"
            subtitle="Saved contradiction discovery reports."
            actions={
              <Badge tone="neutral" mono>
                <History className="h-3 w-3" />
                {reports.length}
              </Badge>
            }
          />
          <div className="flex-1 space-y-2 overflow-y-auto p-4 max-h-[360px]">
            {reportsLoading ? (
              <p className="py-8 text-center text-xs text-slate-400">Loading discovery runs...</p>
            ) : reportsError ? (
              <ToastBanner tone="error" message={reportsError} />
            ) : reports.length === 0 ? (
              <div className="rounded-md border border-dashed border-[#232B3A] px-3 py-10 text-center text-xs text-slate-500">
                No contradiction discovery runs yet.
              </div>
            ) : (
              reports.map((rep) => {
                const isSelected = activeReport?.report_id === rep.id && viewTab === "report";
                return (
                  <button
                    key={rep.id}
                    type="button"
                    disabled={loadingReportId === rep.id}
                    onClick={() => void handleOpenReport(rep.id)}
                    className={`w-full rounded-md border p-3 text-left text-xs transition-colors ${
                      isSelected
                        ? "border-[#38BDF8] bg-[#3B82F6]/12"
                        : "border-[#232B3A] bg-[#0B0E14] hover:border-slate-600"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-[11px] font-semibold text-slate-100">
                        Report {rep.id.slice(0, 8)}
                      </span>
                      <Badge tone="accent" mono>
                        {rep.candidate_count} cand
                      </Badge>
                    </div>
                    <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
                      <Badge tone={rep.mode === "grounded_llm" ? "success" : "neutral"} mono>
                        {rep.mode}
                      </Badge>
                      <Badge tone="neutral" mono>
                        {rep.paper_ids.length} papers
                      </Badge>
                      <span className="ml-auto inline-flex items-center gap-1 font-mono text-[10px] text-slate-500">
                        <Clock className="h-2.5 w-2.5" />
                        {new Date(rep.created_at).toLocaleDateString()}
                      </span>
                    </div>
                  </button>
                );
              })
            )}
          </div>
        </Card>
      </div>

      {/* Classification Reference Legend (all 5 categories always visible cleanly) */}
      <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-5">
        {CLASSIFICATION_META.map((meta) => (
          <div
            key={meta.key}
            className="rounded-md border border-[#232B3A] bg-[#121721] px-3 py-2.5"
          >
            <div className="flex items-center justify-between gap-2">
              <Badge tone={meta.tone}>{meta.label}</Badge>
              {activeReport && (
                <span className="font-mono text-xs font-semibold text-slate-200 tabular-nums">
                  {activeReport.classification_counts?.[meta.key] ?? 0}
                </span>
              )}
            </div>
            <p className="mt-1.5 text-[11px] leading-relaxed text-slate-400">{meta.shortDesc}</p>
          </div>
        ))}
      </div>

      {/* Report View vs Filterable Workspace Candidate Pool */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#232B3A] pb-2">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setViewTab("report")}
            className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
              viewTab === "report"
                ? "bg-[#181F2C] text-slate-100 border border-[#232B3A]"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            Active Report {activeReport ? `(${activeReport.candidate_count})` : ""}
          </button>
          <button
            type="button"
            onClick={() => setViewTab("pool")}
            className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
              viewTab === "pool"
                ? "bg-[#181F2C] text-slate-100 border border-[#232B3A]"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            Workspace Candidate Pool ({poolCandidates.length})
          </button>
        </div>

        {viewTab === "report" && activeReport && (
          <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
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
            <Badge tone={activeReport.paper_attribution_valid ? "success" : "danger"} mono>
              attribution_ok:{String(activeReport.paper_attribution_valid)}
            </Badge>
            <Badge tone="neutral" mono>
              {activeReport.latency_ms.toFixed(0)} ms
            </Badge>
          </div>
        )}
      </div>

      {/* VIEW A: Active Discovery Report */}
      {viewTab === "report" && (
        <section className="space-y-4">
          {!activeReport ? (
            <Card className="p-10 text-center">
              <Scale className="mx-auto mb-3 h-7 w-7 text-slate-500" />
              <h2 className="text-sm font-semibold text-slate-100">
                No Discovery Report Selected
              </h2>
              <p className="mt-1 text-xs text-slate-400">
                Run contradiction discovery above or select a saved discovery run from the right panel.
              </p>
            </Card>
          ) : (
            <>
              {activeReport.fallback_reason && (
                <ToastBanner
                  tone="info"
                  message={`Mode notice: ${activeReport.fallback_reason}`}
                />
              )}

              {/* Report classification filter bar */}
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-[#232B3A] bg-[#121721] px-4 py-2.5">
                <div className="flex flex-wrap items-center gap-1.5 text-xs">
                  <Filter className="mr-1 h-3.5 w-3.5 text-slate-400" />
                  <button
                    type="button"
                    onClick={() => setReportClassFilter("all")}
                    className={`rounded px-2.5 py-1 font-mono text-[11px] ${
                      reportClassFilter === "all"
                        ? "border border-[#3B82F6]/40 bg-[#3B82F6]/20 text-[#93C5FD]"
                        : "text-slate-400 hover:bg-[#181F2C]"
                    }`}
                  >
                    all ({activeReport.candidates.length})
                  </button>
                  {CLASSIFICATION_META.map((m) => (
                    <button
                      key={m.key}
                      type="button"
                      onClick={() => setReportClassFilter(m.key)}
                      className={`rounded px-2.5 py-1 font-mono text-[11px] ${
                        reportClassFilter === m.key
                          ? "border border-[#3B82F6]/40 bg-[#3B82F6]/20 text-[#93C5FD]"
                          : "text-slate-400 hover:bg-[#181F2C]"
                      }`}
                    >
                      {m.key} ({activeReport.classification_counts?.[m.key] ?? 0})
                    </button>
                  ))}
                </div>
              </div>

              {displayedReportCandidates.length === 0 ? (
                <Card className="p-8 text-center text-xs text-slate-400">
                  No candidates match this classification filter in the active report.
                </Card>
              ) : (
                <div className="space-y-4">
                  {displayedReportCandidates.map((cand) => (
                    <CandidateCard
                      key={cand.candidate_id}
                      candidate={cand}
                      onInspectPair={(side, cit) => openPairInspector(cand, side, cit)}
                    />
                  ))}
                </div>
              )}
            </>
          )}
        </section>
      )}

      {/* VIEW B: Server-Filtered Persisted Candidate Pool */}
      {viewTab === "pool" && (
        <section className="space-y-4">
          <Card className="p-4">
            <div className="flex flex-wrap items-center gap-3 text-xs">
              <div className="flex items-center gap-1.5 text-slate-300">
                <Filter className="h-3.5 w-3.5 text-[#38BDF8]" />
                <span className="font-medium">Filter persisted candidates:</span>
              </div>

              <select
                aria-label="Filter candidate classification"
                value={poolClassFilter}
                onChange={(e) =>
                  handleApplyPoolFilters(e.target.value, poolConfidenceLevel, poolPaperId)
                }
                className="h-8 rounded-md border border-[#232B3A] bg-[#0B0E14] px-2.5 text-xs text-slate-200 focus:border-[#3B82F6] focus:outline-none"
              >
                <option value="">All classifications</option>
                {CLASSIFICATION_META.map((m) => (
                  <option key={m.key} value={m.key}>
                    {m.label}
                  </option>
                ))}
              </select>

              <select
                aria-label="Filter candidate confidence level"
                value={poolConfidenceLevel}
                onChange={(e) =>
                  handleApplyPoolFilters(poolClassFilter, e.target.value, poolPaperId)
                }
                className="h-8 rounded-md border border-[#232B3A] bg-[#0B0E14] px-2.5 text-xs text-slate-200 focus:border-[#3B82F6] focus:outline-none"
              >
                <option value="">All confidence levels</option>
                <option value="high">high</option>
                <option value="medium">medium</option>
                <option value="low">low</option>
              </select>

              <select
                aria-label="Filter candidate paper"
                value={poolPaperId}
                onChange={(e) =>
                  handleApplyPoolFilters(poolClassFilter, poolConfidenceLevel, e.target.value)
                }
                className="h-8 max-w-xs rounded-md border border-[#232B3A] bg-[#0B0E14] px-2.5 text-xs text-slate-200 focus:border-[#3B82F6] focus:outline-none"
              >
                <option value="">All papers</option>
                {completedPapers.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.title || p.original_filename}
                  </option>
                ))}
              </select>

              {(poolClassFilter || poolConfidenceLevel || poolPaperId) && (
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => handleApplyPoolFilters("", "", "")}
                >
                  Reset filters
                </Button>
              )}
            </div>
          </Card>

          {poolLoading ? (
            <Card className="p-8 text-center text-xs text-slate-400">
              Querying persisted contradiction candidates...
            </Card>
          ) : poolError ? (
            <ToastBanner tone="error" message={poolError} />
          ) : poolCandidates.length === 0 ? (
            <Card className="p-8 text-center text-xs text-slate-400">
              No persisted candidates match these filters in {selectedWorkspace.name}.
            </Card>
          ) : (
            <div className="space-y-4">
              {poolCandidates.map((cand) => (
                <CandidateCard
                  key={cand.candidate_id}
                  candidate={cand}
                  onInspectPair={(side, cit) => openPairInspector(cand, side, cit)}
                  onRefreshDetail={() => void handleInspectSavedCandidateById(cand.candidate_id)}
                />
              ))}
            </div>
          )}
        </section>
      )}

      <SourceInspectorDrawer
        payload={inspectorPayload}
        onClose={() => setInspectorPayload(null)}
      />
    </div>
  );
}

interface CandidateCardProps {
  candidate: ContradictionCandidateSchema;
  onInspectPair: (side?: "a" | "b", focusedCitation?: VerifiedCitationSchema) => void;
  onRefreshDetail?: () => void;
}

function CandidateCard({ candidate, onInspectPair, onRefreshDetail }: CandidateCardProps) {
  const meta = getClassificationMeta(candidate.classification);
  const diffEntries = flattenEntries(candidate.differences);
  const anchorEntries = flattenEntries(candidate.shared_anchors);

  return (
    <Card className="overflow-hidden">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[#232B3A] bg-[#181F2C]/60 px-5 py-3.5">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <Badge tone={meta.tone}>{meta.label}</Badge>
            <Badge tone="neutral" mono>
              score:{candidate.confidence.toFixed(2)} ({candidate.confidence_level})
            </Badge>
            <span
              title="Confidence is an uncalibrated deterministic heuristic score combining anchor overlap and guardrail checks."
              className="inline-flex items-center gap-1 rounded border border-[#232B3A] bg-[#0B0E14] px-2 py-0.5 font-mono text-[10px] text-slate-400"
            >
              <Info className="h-2.5 w-2.5 text-[#38BDF8]" />
              {candidate.confidence_methodology}
            </span>
            <Badge tone={candidate.paper_attribution_valid ? "success" : "danger"} mono>
              {candidate.paper_attribution_valid ? "attribution:valid" : "attribution:flagged"}
            </Badge>
          </div>
          <h3 className="text-sm font-semibold text-slate-100">
            Topic: <span className="text-[#38BDF8]">{candidate.topic}</span>
          </h3>
        </div>

        <div className="flex items-center gap-2">
          {onRefreshDetail && (
            <Button variant="ghost" size="sm" onClick={onRefreshDetail}>
              Verify API Record
            </Button>
          )}
          <Button
            variant="secondary"
            size="sm"
            icon={<FileSearch className="h-3.5 w-3.5" />}
            onClick={() => onInspectPair(undefined)}
          >
            Inspect Both Passages
          </Button>
        </div>
      </div>

      {/* Classification Rationale */}
      <div className="space-y-3 border-b border-[#232B3A] px-5 py-4 text-xs">
        <p className="leading-relaxed text-slate-200">{candidate.explanation}</p>

        {candidate.guardrail_notes.length > 0 && (
          <div className="rounded border border-[#F59E0B]/40 bg-[#F59E0B]/10 px-3 py-2 text-[11px] text-[#FCD34D]">
            <p className="font-semibold inline-flex items-center gap-1.5">
              <ShieldAlert className="h-3.5 w-3.5" />
              Verification Guardrail Notes
            </p>
            <ul className="mt-1 list-disc pl-4 space-y-0.5">
              {candidate.guardrail_notes.map((note, idx) => (
                <li key={idx}>{note}</li>
              ))}
            </ul>
          </div>
        )}

        {candidate.missing_information.length > 0 && (
          <div className="rounded border border-[#232B3A] bg-[#0B0E14] px-3 py-2 text-[11px] text-slate-300">
            <p className="font-semibold text-slate-200">Missing Experimental Context:</p>
            <ul className="mt-1 list-disc pl-4 space-y-0.5 text-slate-400">
              {candidate.missing_information.map((m, idx) => (
                <li key={idx}>{m}</li>
              ))}
            </ul>
          </div>
        )}

        {/* Shared anchors & differences */}
        {(anchorEntries.length > 0 || diffEntries.length > 0) && (
          <div className="grid gap-3 pt-1 md:grid-cols-2">
            {anchorEntries.length > 0 && (
              <div className="rounded border border-[#232B3A] bg-[#0B0E14] p-3">
                <p className="mb-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                  Shared Anchors
                </p>
                <div className="space-y-1 text-[11px]">
                  {anchorEntries.map(([k, vals]) => (
                    <div key={k} className="text-slate-300">
                      <span className="font-mono text-slate-400">{k}:</span>{" "}
                      <span>{vals.join(", ")}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {diffEntries.length > 0 && (
              <div className="rounded border border-[#232B3A] bg-[#0B0E14] p-3">
                <p className="mb-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                  Contextual / Methodological Differences
                </p>
                <div className="space-y-1 text-[11px]">
                  {diffEntries.map(([k, vals]) => (
                    <div key={k} className="text-slate-300">
                      <span className="font-mono text-[#FCD34D]">{k}:</span>{" "}
                      <span>{vals.join(" ")}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Side-by-side Paper A & Paper B Claims */}
      <div className="grid gap-4 p-5 lg:grid-cols-2">
        {[
          { label: "Paper A", sideKey: "a" as const, data: candidate.paper_a },
          { label: "Paper B", sideKey: "b" as const, data: candidate.paper_b },
        ].map(({ label, sideKey, data }) => (
          <div
            key={data.paper_id + sideKey}
            className="flex flex-col justify-between rounded-md border border-[#232B3A] bg-[#0B0E14] p-4"
          >
            <div className="space-y-2.5">
              <div className="flex flex-wrap items-start justify-between gap-2 border-b border-[#232B3A]/80 pb-2">
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5">
                    <Badge tone="neutral" mono>
                      {label}
                    </Badge>
                    <Badge
                      tone={
                        data.polarity === "positive"
                          ? "success"
                          : data.polarity === "negative"
                          ? "danger"
                          : "neutral"
                      }
                      mono
                    >
                      polarity:{data.polarity}
                    </Badge>
                  </div>
                  <p className="mt-1.5 flex items-center gap-1.5 text-xs font-semibold text-slate-100">
                    <BookOpen className="h-3.5 w-3.5 shrink-0 text-[#38BDF8]" />
                    <span className="truncate">{data.paper_title}</span>
                  </p>
                  <p className="truncate font-mono text-[10px] text-slate-500">
                    {data.paper_filename}
                  </p>
                </div>

                <div className="flex flex-col items-end gap-1">
                  <Badge tone={data.citations_valid ? "success" : "danger"} mono>
                    <CheckCircle2 className="h-3 w-3" />
                    cit:{String(data.citations_valid)}
                  </Badge>
                  <Badge tone={data.claims_supported ? "success" : "warning"} mono>
                    support:{String(data.claims_supported)}
                  </Badge>
                </div>
              </div>

              {/* Claim text with clickable citations */}
              <CitationMarkdown
                content={data.claim}
                verifiedCitations={data.verified_citations}
                invalidCitations={data.invalid_citations}
                onSelectCitation={(cit) => onInspectPair(sideKey, cit)}
              />

              {/* Extracted context tags */}
              {(data.datasets.length > 0 ||
                data.methods.length > 0 ||
                data.metrics.length > 0 ||
                data.assumptions.length > 0) && (
                <div className="flex flex-wrap gap-1.5 pt-1 text-[10px] font-mono">
                  {data.datasets.map((d) => (
                    <span
                      key={`ds-${d}`}
                      className="rounded border border-[#232B3A] bg-[#121721] px-1.5 py-0.5 text-slate-300"
                    >
                      ds:{d}
                    </span>
                  ))}
                  {data.methods.map((m) => (
                    <span
                      key={`m-${m}`}
                      className="rounded border border-[#232B3A] bg-[#121721] px-1.5 py-0.5 text-[#93C5FD]"
                    >
                      method:{m}
                    </span>
                  ))}
                  {data.metrics.map((m) => (
                    <span
                      key={`met-${m}`}
                      className="rounded border border-[#232B3A] bg-[#121721] px-1.5 py-0.5 text-[#6EE7B7]"
                    >
                      metric:{m}
                    </span>
                  ))}
                  {data.assumptions.map((a) => (
                    <span
                      key={`as-${a}`}
                      className="rounded border border-[#F59E0B]/30 bg-[#F59E0B]/10 px-1.5 py-0.5 text-[#FCD34D]"
                    >
                      setup:{a}
                    </span>
                  ))}
                </div>
              )}
            </div>

            {/* Evidence footer */}
            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[#232B3A]/70 pt-2.5">
              <div className="flex items-center gap-1.5 font-mono text-[10px] text-slate-400">
                <GitBranch className="h-3 w-3 text-[#38BDF8]" />
                {data.evidence.length > 0
                  ? `${
                      data.evidence[0].page_start === data.evidence[0].page_end
                        ? `p. ${data.evidence[0].page_start}`
                        : `pp. ${data.evidence[0].page_start}-${data.evidence[0].page_end}`
                    } · ${data.evidence[0].section || "Unheaded"}`
                  : "No excerpt attached"}
              </div>
              <Button
                variant="ghost"
                size="sm"
                icon={<FileSearch className="h-3 w-3" />}
                onClick={() => onInspectPair(sideKey)}
              >
                Inspect Source ({data.evidence.length})
              </Button>
            </div>
          </div>
        ))}
      </div>
    </Card>
  );
}
