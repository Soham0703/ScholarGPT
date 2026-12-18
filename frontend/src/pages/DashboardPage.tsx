import { useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  ArrowRight,
  BarChart3,
  BookOpen,
  Database,
  FileText,
  FolderPlus,
  Folders,
  GitCompare,
  MessageSquare,
  Network,
  Scale,
  ShieldAlert,
  Upload,
} from "lucide-react";

import { useWorkspace } from "../context/WorkspaceContext";
import { PaperInspectorModal } from "../components/library/PaperInspectorModal";
import { Badge } from "../components/ui/Badge";
import { Button } from "../components/ui/Button";
import { Card, CardHeader } from "../components/ui/Card";
import { ToastBanner } from "../components/ui/ToastBanner";

export function DashboardPage() {
  const {
    health,
    healthLoading,
    healthError,
    workspaces,
    workspacesLoading,
    workspacesError,
    selectedWorkspaceId,
    selectedWorkspace,
    selectWorkspace,
    papers,
    papersLoading,
    papersError,
    indexStatus,
    setCreateWorkspaceModalOpen,
  } = useWorkspace();

  const [inspectPaperId, setInspectPaperId] = useState<string | null>(null);

  const recentPapers = papers.slice(0, 5);
  const completedCount = papers.filter((p) => p.status === "completed").length;
  const flaggedCount = papers.filter((p) => p.injection_flagged).length;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-100 sm:text-2xl">
            Research Workspace Overview
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Manage isolated paper corpora, hybrid vector/BM25 indexes, and evidence provenance.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Button
            variant="secondary"
            size="sm"
            icon={<FolderPlus className="h-3.5 w-3.5" />}
            onClick={() => setCreateWorkspaceModalOpen(true)}
          >
            New Workspace
          </Button>
          <Link to="/library">
            <Button variant="primary" size="sm" icon={<Upload className="h-3.5 w-3.5" />}>
              Upload Papers
            </Button>
          </Link>
        </div>
      </div>

      {/* Global API / Workspace errors */}
      {(healthError || workspacesError || papersError) && (
        <ToastBanner
          tone="error"
          title="Backend communication error"
          message={healthError || workspacesError || papersError || "Unable to reach backend."}
        />
      )}

      {/* Workspace Selector Panel */}
      <Card>
        <div className="flex flex-wrap items-center justify-between gap-4 px-5 py-4">
          <div className="min-w-0 flex-1">
            <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
              Selected Workspace
            </p>
            {selectedWorkspace ? (
              <div className="mt-1">
                <p className="text-base font-semibold text-slate-100">
                  {selectedWorkspace.name}
                </p>
                {selectedWorkspace.description && (
                  <p className="mt-0.5 text-xs text-slate-400">
                    {selectedWorkspace.description}
                  </p>
                )}
              </div>
            ) : (
              <p className="mt-1 text-sm text-slate-400">
                {workspacesLoading
                  ? "Loading workspaces..."
                  : "No workspaces exist yet. Create your first workspace to ingest PDFs."}
              </p>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="Dashboard workspace switcher"
              disabled={workspacesLoading || workspaces.length === 0}
              value={selectedWorkspaceId ?? ""}
              onChange={(e) => selectWorkspace(e.target.value)}
              className="h-9 min-w-[220px] rounded-md border border-[#232B3A] bg-[#0B0E14] px-3 text-xs font-medium text-slate-100 focus:border-[#3B82F6] focus:outline-none disabled:opacity-50"
            >
              {workspaces.length === 0 ? (
                <option value="">No workspaces available</option>
              ) : (
                workspaces.map((ws) => (
                  <option key={ws.id} value={ws.id}>
                    {ws.name} ({ws.paper_count} papers)
                  </option>
                ))
              )}
            </select>
          </div>
        </div>
      </Card>

      {/* Real API Metric Grid */}
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Card className="p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Total Workspaces</span>
            <Folders className="h-4 w-4 text-[#38BDF8]" />
          </div>
          <p className="mt-2 font-mono text-2xl font-semibold text-slate-100 tabular-nums">
            {workspacesLoading ? "—" : workspaces.length}
          </p>
          <p className="mt-1 text-xs text-slate-500">Isolated SQLite + FAISS scopes</p>
        </Card>

        <Card className="p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Workspace Papers</span>
            <BookOpen className="h-4 w-4 text-[#38BDF8]" />
          </div>
          <p className="mt-2 font-mono text-2xl font-semibold text-slate-100 tabular-nums">
            {!selectedWorkspaceId ? "—" : papersLoading ? "…" : papers.length}
          </p>
          <p className="mt-1 text-xs text-slate-500 tabular-nums">
            {selectedWorkspaceId
              ? `${completedCount} completed${flaggedCount > 0 ? ` · ${flaggedCount} flagged` : ""}`
              : "Select a workspace"}
          </p>
        </Card>

        <Card className="p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Index Readiness</span>
            <Database className="h-4 w-4 text-[#10B981]" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <p className="font-mono text-2xl font-semibold text-slate-100 tabular-nums">
              {selectedWorkspaceId ? indexStatus?.total_vectors ?? 0 : "—"}
            </p>
            <span className="text-xs text-slate-400">vectors</span>
          </div>
          <p className="mt-1 truncate font-mono text-xs text-slate-500">
            {!selectedWorkspaceId
              ? "Select a workspace"
              : indexStatus?.vector_index_ready
              ? `${indexStatus.embedding_model} · ${indexStatus.vector_dim}d`
              : "Not yet indexed"}
          </p>
        </Card>

        <Card className="p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Backend Health</span>
            <Activity className="h-4 w-4 text-[#10B981]" />
          </div>
          <div className="mt-2 flex items-center gap-2">
            <Badge
              tone={
                healthLoading
                  ? "neutral"
                  : healthError || !health?.database_ok
                  ? "danger"
                  : "success"
              }
            >
              {healthLoading
                ? "Checking"
                : healthError || !health?.database_ok
                ? "Unavailable"
                : "Healthy · SQLite OK"}
            </Badge>
          </div>
          <p className="mt-2 font-mono text-xs text-slate-500 tabular-nums">
            {health
              ? `Max ${health.max_upload_mb} MB / ${health.max_pages_per_pdf} pages`
              : "No connection to /api/health"}
          </p>
        </Card>
      </div>

      {/* Main Two-Column Content */}
      <div className="grid gap-6 lg:grid-cols-3">
        {/* Recent Uploaded Papers */}
        <Card className="lg:col-span-2">
          <CardHeader
            title="Recent Uploaded Papers"
            subtitle={
              selectedWorkspace
                ? `Showing latest papers in "${selectedWorkspace.name}"`
                : "Select or create a workspace to view ingested papers"
            }
            actions={
              <Link to="/library">
                <Button variant="ghost" size="sm">
                  Open Library
                  <ArrowRight className="ml-1 h-3.5 w-3.5" />
                </Button>
              </Link>
            }
          />

          <div className="p-5">
            {!selectedWorkspaceId ? (
              <div className="rounded-md border border-dashed border-[#232B3A] py-10 text-center">
                <p className="text-sm text-slate-300">No workspace selected</p>
                <p className="mt-1 text-xs text-slate-500">
                  Create a workspace to start uploading and inspecting scientific PDFs.
                </p>
                <div className="mt-4">
                  <Button
                    variant="primary"
                    size="sm"
                    icon={<FolderPlus className="h-3.5 w-3.5" />}
                    onClick={() => setCreateWorkspaceModalOpen(true)}
                  >
                    Create Workspace
                  </Button>
                </div>
              </div>
            ) : papersLoading ? (
              <p className="py-8 text-center text-xs text-slate-400">
                Loading papers from SQLite...
              </p>
            ) : recentPapers.length === 0 ? (
              <div className="rounded-md border border-dashed border-[#232B3A] py-10 text-center">
                <FileText className="mx-auto mb-2 h-6 w-6 text-slate-500" />
                <p className="text-sm font-medium text-slate-300">
                  No papers uploaded in this workspace yet
                </p>
                <p className="mt-1 text-xs text-slate-500">
                  Upload a scientific PDF in the Library to inspect page-level chunks and build the index.
                </p>
                <div className="mt-4">
                  <Link to="/library">
                    <Button variant="primary" size="sm" icon={<Upload className="h-3.5 w-3.5" />}>
                      Go to Library
                    </Button>
                  </Link>
                </div>
              </div>
            ) : (
              <div className="divide-y divide-[#232B3A]">
                {recentPapers.map((paper) => (
                  <div
                    key={paper.id}
                    className="flex flex-wrap items-center justify-between gap-3 py-3 first:pt-0 last:pb-0"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          type="button"
                          onClick={() => setInspectPaperId(paper.id)}
                          className="truncate text-left text-sm font-medium text-slate-100 hover:text-[#38BDF8]"
                        >
                          {paper.title || paper.original_filename}
                        </button>
                        {paper.injection_flagged && (
                          <Badge tone="warning">
                            <ShieldAlert className="h-3 w-3" />
                            Flagged
                          </Badge>
                        )}
                      </div>
                      <p className="mt-0.5 truncate font-mono text-xs text-slate-500">
                        {paper.original_filename} · {paper.page_count} pp · {paper.chunk_count} chunks ·{" "}
                        {new Date(paper.created_at).toLocaleDateString()}
                      </p>
                    </div>
                    <div className="flex items-center gap-2">
                      <Badge tone={paper.status === "completed" ? "success" : "warning"}>
                        {paper.status}
                      </Badge>
                      <Button
                        variant="ghost"
                        size="sm"
                        onClick={() => setInspectPaperId(paper.id)}
                      >
                        Inspect
                      </Button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </Card>

        {/* Quick Actions */}
        <Card>
          <CardHeader
            title="Research Workflows"
            subtitle="Direct navigation across ScholarGPT intelligence modules"
          />
          <div className="space-y-2 p-5">
            <button
              type="button"
              onClick={() => setCreateWorkspaceModalOpen(true)}
              className="flex w-full items-center justify-between rounded-md border border-[#232B3A] bg-[#0B0E14] px-3.5 py-2.5 text-left transition-colors hover:border-slate-600 hover:bg-[#181F2C]"
            >
              <div className="flex items-center gap-3 min-w-0">
                <FolderPlus className="h-4 w-4 shrink-0 text-[#38BDF8]" />
                <div className="min-w-0">
                  <p className="text-xs font-semibold text-slate-200">Create Workspace</p>
                  <p className="text-[11px] text-slate-400">Isolate a new corpus &amp; index</p>
                </div>
              </div>
              <ArrowRight className="h-3.5 w-3.5 text-slate-500" />
            </button>

            <Link
              to="/library"
              className="flex w-full items-center justify-between rounded-md border border-[#232B3A] bg-[#0B0E14] px-3.5 py-2.5 transition-colors hover:border-slate-600 hover:bg-[#181F2C]"
            >
              <div className="flex items-center gap-3 min-w-0">
                <Upload className="h-4 w-4 shrink-0 text-[#3B82F6]" />
                <div className="min-w-0">
                  <p className="text-xs font-semibold text-slate-200">Upload &amp; Index PDFs</p>
                  <p className="text-[11px] text-slate-400">Parse pages, inspect chunks, embed FAISS</p>
                </div>
              </div>
              <ArrowRight className="h-3.5 w-3.5 text-slate-500" />
            </Link>

            <Link
              to="/chat"
              className="flex w-full items-center justify-between rounded-md border border-[#232B3A] bg-[#0B0E14] px-3.5 py-2.5 transition-colors hover:border-slate-600 hover:bg-[#181F2C]"
            >
              <div className="flex items-center gap-3 min-w-0">
                <MessageSquare className="h-4 w-4 shrink-0 text-[#10B981]" />
                <div className="min-w-0">
                  <p className="text-xs font-semibold text-slate-200">Research Chat</p>
                  <p className="text-[11px] text-slate-400">Multi-hop QA &amp; citation verification</p>
                </div>
              </div>
              <ArrowRight className="h-3.5 w-3.5 text-slate-500" />
            </Link>

            <Link
              to="/compare"
              className="flex w-full items-center justify-between rounded-md border border-[#232B3A] bg-[#0B0E14] px-3.5 py-2.5 transition-colors hover:border-slate-600 hover:bg-[#181F2C]"
            >
              <div className="flex items-center gap-3 min-w-0">
                <GitCompare className="h-4 w-4 shrink-0 text-[#38BDF8]" />
                <div className="min-w-0">
                  <p className="text-xs font-semibold text-slate-200">Paper Comparison</p>
                  <p className="text-[11px] text-slate-400">8-dimension matrix &amp; Not reported audit</p>
                </div>
              </div>
              <ArrowRight className="h-3.5 w-3.5 text-slate-500" />
            </Link>

            <Link
              to="/contradictions"
              className="flex w-full items-center justify-between rounded-md border border-[#232B3A] bg-[#0B0E14] px-3.5 py-2.5 transition-colors hover:border-slate-600 hover:bg-[#181F2C]"
            >
              <div className="flex items-center gap-3 min-w-0">
                <Scale className="h-4 w-4 shrink-0 text-[#F59E0B]" />
                <div className="min-w-0">
                  <p className="text-xs font-semibold text-slate-200">Contradiction Discovery</p>
                  <p className="text-[11px] text-slate-400">Cross-paper tension classification</p>
                </div>
              </div>
              <ArrowRight className="h-3.5 w-3.5 text-slate-500" />
            </Link>

            <Link
              to="/graph"
              className="flex w-full items-center justify-between rounded-md border border-[#232B3A] bg-[#0B0E14] px-3.5 py-2.5 transition-colors hover:border-slate-600 hover:bg-[#181F2C]"
            >
              <div className="flex items-center gap-3 min-w-0">
                <Network className="h-4 w-4 shrink-0 text-[#6366F1]" />
                <div className="min-w-0">
                  <p className="text-xs font-semibold text-slate-200">Knowledge Graph</p>
                  <p className="text-[11px] text-slate-400">Explore entities, paths &amp; provenance</p>
                </div>
              </div>
              <ArrowRight className="h-3.5 w-3.5 text-slate-500" />
            </Link>

            <Link
              to="/eval"
              className="flex w-full items-center justify-between rounded-md border border-[#232B3A] bg-[#0B0E14] px-3.5 py-2.5 transition-colors hover:border-slate-600 hover:bg-[#181F2C]"
            >
              <div className="flex items-center gap-3 min-w-0">
                <BarChart3 className="h-4 w-4 shrink-0 text-slate-300" />
                <div className="min-w-0">
                  <p className="text-xs font-semibold text-slate-200">Evaluation Lab</p>
                  <p className="text-[11px] text-slate-400">Phase 3–4C ablations &amp; audit metrics</p>
                </div>
              </div>
              <ArrowRight className="h-3.5 w-3.5 text-slate-500" />
            </Link>
          </div>
        </Card>
      </div>

      {selectedWorkspaceId && (
        <PaperInspectorModal
          workspaceId={selectedWorkspaceId}
          paperId={inspectPaperId}
          onClose={() => setInspectPaperId(null)}
        />
      )}
    </div>
  );
}
