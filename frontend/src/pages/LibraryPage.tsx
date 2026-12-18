import { useState } from "react";
import {
  Database,
  Eye,
  FileText,
  FolderPlus,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  Trash2,
} from "lucide-react";

import { ApiClientError } from "../api/client";
import { api } from "../api/endpoints";
import type { PaperResponse } from "../api/types";
import { DeletePaperModal } from "../components/library/DeletePaperModal";
import { PaperInspectorModal } from "../components/library/PaperInspectorModal";
import { UploadDropzone } from "../components/library/UploadDropzone";
import { Badge } from "../components/ui/Badge";
import { Button } from "../components/ui/Button";
import { Card, CardHeader } from "../components/ui/Card";
import { ToastBanner } from "../components/ui/ToastBanner";
import { useWorkspace } from "../context/WorkspaceContext";

export function LibraryPage() {
  const {
    health,
    selectedWorkspaceId,
    selectedWorkspace,
    papers,
    papersLoading,
    papersError,
    indexStatus,
    indexingInProgress,
    setCreateWorkspaceModalOpen,
    refreshWorkspaces,
    refreshWorkspaceData,
    triggerIndexing,
  } = useWorkspace();

  const [inspectPaperId, setInspectPaperId] = useState<string | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<PaperResponse | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const [actionFeedback, setActionFeedback] = useState<{
    tone: "success" | "warning" | "error" | "info";
    title: string;
    message: string;
  } | null>(null);

  if (!selectedWorkspaceId || !selectedWorkspace) {
    return (
      <div className="space-y-6">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-100">
            PDF Library & Indexing
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Upload scientific PDFs, inspect page-level chunks, and manage workspace vector indexes.
          </p>
        </div>

        <Card className="p-10 text-center">
          <FileText className="mx-auto mb-3 h-7 w-7 text-slate-500" />
          <p className="text-sm font-medium text-slate-200">No active workspace selected</p>
          <p className="mt-1 text-xs text-slate-400">
            Create or select a workspace first to upload and inspect PDF documents.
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
        </Card>
      </div>
    );
  }

  const indexMap = new Map(
    (indexStatus?.papers ?? []).map((item) => [item.paper_id, item])
  );
  const pendingPaperCount = papers.filter((p) => {
    const idx = indexMap.get(p.id);
    return !idx || idx.status !== "indexed";
  }).length;

  async function handleIndex(forceReindex: boolean) {
    if (indexingInProgress) return;
    setActionFeedback(null);
    try {
      const res = await triggerIndexing(forceReindex);
      if (res) {
        setActionFeedback({
          tone: "success",
          title: forceReindex ? "Workspace force-reindexed" : "Workspace indexed",
          message: `Added ${res.last_added_vectors} vector(s). FAISS index now tracks ${res.total_vectors} live vector(s) (${res.embedding_model || "embeddings ready"}).`,
        });
      }
    } catch (err) {
      setActionFeedback({
        tone: "error",
        title: "Indexing failed",
        message: err instanceof ApiClientError ? err.message : "Failed to embed workspace chunks.",
      });
    }
  }

  async function handleConfirmDelete() {
    if (!deleteTarget || !selectedWorkspaceId || deleting) return;
    setDeleting(true);
    setDeleteError(null);
    try {
      const res = await api.deleteDocument(selectedWorkspaceId, deleteTarget.id);
      const deletedName = deleteTarget.title || deleteTarget.original_filename;
      setDeleteTarget(null);
      if (inspectPaperId === deleteTarget.id) {
        setInspectPaperId(null);
      }
      await Promise.all([refreshWorkspaces(), refreshWorkspaceData(selectedWorkspaceId)]);
      setActionFeedback({
        tone: "info",
        title: "Paper deleted",
        message: `Removed "${deletedName}" (cleaned ${res.kg_cleanup?.removed_nodes ?? 0} KG node(s) and ${
          res.removed_contradiction_reports ?? 0
        } contradiction report(s)). Run Force Reindex if you want to reclaim stale FAISS vector slots immediately.`,
      });
    } catch (err) {
      setDeleteError(
        err instanceof ApiClientError ? err.message : "Failed to delete document."
      );
    } finally {
      setDeleting(false);
    }
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-100 sm:text-2xl">
            PDF Library & Indexing
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Workspace:{" "}
            <span className="font-medium text-slate-200">{selectedWorkspace.name}</span>
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Button
            variant="secondary"
            size="sm"
            loading={indexingInProgress}
            disabled={papers.length === 0}
            icon={<Database className="h-3.5 w-3.5" />}
            onClick={() => void handleIndex(false)}
          >
            Index Workspace{pendingPaperCount > 0 ? ` (${pendingPaperCount} pending)` : ""}
          </Button>
          <Button
            variant="ghost"
            size="sm"
            loading={indexingInProgress}
            icon={<RotateCcw className="h-3.5 w-3.5" />}
            onClick={() => void handleIndex(true)}
            title="Rebuild FAISS index cleanly from surviving SQLite chunks"
          >
            Force Reindex
          </Button>
        </div>
      </div>

      {actionFeedback && (
        <ToastBanner
          tone={actionFeedback.tone}
          title={actionFeedback.title}
          message={actionFeedback.message}
          onDismiss={() => setActionFeedback(null)}
        />
      )}

      {papersError && <ToastBanner tone="error" message={papersError} />}

      {/* Index Summary Bar */}
      <Card elevated className="px-5 py-3.5">
        <div className="flex flex-wrap items-center justify-between gap-3 text-xs">
          <div className="flex flex-wrap items-center gap-3">
            <Badge tone={indexStatus?.vector_index_ready ? "success" : "warning"} mono>
              {indexStatus?.vector_index_ready ? "FAISS READY" : "INDEX PENDING"}
            </Badge>
            <span className="font-mono text-slate-300 tabular-nums">
              {indexStatus?.total_vectors ?? 0} vector(s)
              {indexStatus?.vector_dim ? ` · ${indexStatus.vector_dim}d` : ""}
            </span>
            {indexStatus?.embedding_model && (
              <span className="font-mono text-slate-400">
                model: {indexStatus.embedding_model}
              </span>
            )}
          </div>
          {indexingInProgress && (
            <span className="inline-flex items-center gap-1.5 font-mono text-[#38BDF8]">
              <RefreshCw className="h-3 w-3 animate-spin" />
              Generating embeddings & writing FAISS index...
            </span>
          )}
        </div>
      </Card>

      {/* Upload Section */}
      <Card>
        <CardHeader
          title="Ingest Research Paper"
          subtitle="Validates PDF file header, computes SHA-256 hash, extracts text by page, and flags suspicious instruction patterns."
        />
        <div className="p-5">
          <UploadDropzone
            workspaceId={selectedWorkspaceId}
            maxUploadMb={health?.max_upload_mb ?? 20}
            maxPagesPerPdf={health?.max_pages_per_pdf ?? 100}
            onUploaded={async () => {
              await Promise.all([
                refreshWorkspaces(),
                refreshWorkspaceData(selectedWorkspaceId),
              ]);
            }}
            onInspectExisting={(existingId) => setInspectPaperId(existingId)}
          />
        </div>
      </Card>

      {/* Papers List */}
      <Card>
        <CardHeader
          title={`Ingested Documents (${papers.length})`}
          subtitle="Click any paper to inspect chronological ingestion events and page-level chunks."
        />

        {papersLoading ? (
          <div className="py-12 text-center text-xs text-slate-400">
            Loading workspace documents...
          </div>
        ) : papers.length === 0 ? (
          <div className="py-12 text-center">
            <FileText className="mx-auto mb-2 h-6 w-6 text-slate-500" />
            <p className="text-sm font-medium text-slate-300">No documents in this workspace</p>
            <p className="mt-1 text-xs text-slate-500">
              Upload one or more scientific PDFs above to get started.
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[#232B3A] bg-[#0B0E14]/60 text-[11px] uppercase tracking-wider text-slate-400">
                  <th className="px-5 py-3 font-medium">Paper / Filename</th>
                  <th className="px-4 py-3 font-medium">Pages</th>
                  <th className="px-4 py-3 font-medium">Chunks</th>
                  <th className="px-4 py-3 font-medium">Ingestion</th>
                  <th className="px-4 py-3 font-medium">Index</th>
                  <th className="px-4 py-3 font-medium">Uploaded</th>
                  <th className="px-5 py-3 text-right font-medium">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#232B3A]">
                {papers.map((paper) => {
                  const pIdx = indexMap.get(paper.id);
                  const isIndexed = pIdx?.status === "indexed";
                  return (
                    <tr
                      key={paper.id}
                      className="transition-colors hover:bg-[#181F2C]/50"
                    >
                      <td className="px-5 py-3.5 max-w-md">
                        <div className="flex flex-wrap items-center gap-2">
                          <button
                            type="button"
                            onClick={() => setInspectPaperId(paper.id)}
                            className="text-left text-sm font-medium text-slate-100 hover:text-[#38BDF8]"
                          >
                            {paper.title || paper.original_filename}
                          </button>
                          {paper.injection_flagged && (
                            <Badge tone="warning">
                              <ShieldAlert className="h-3 w-3" />
                              Injection Flagged
                            </Badge>
                          )}
                        </div>
                        <p className="mt-0.5 truncate font-mono text-[11px] text-slate-500">
                          {paper.original_filename}
                          {paper.authors.length > 0 ? ` · ${paper.authors.slice(0, 2).join(", ")}${paper.authors.length > 2 ? " et al." : ""}` : ""}
                        </p>
                      </td>
                      <td className="px-4 py-3.5 font-mono text-slate-300 tabular-nums">
                        {paper.page_count}
                      </td>
                      <td className="px-4 py-3.5 font-mono text-slate-300 tabular-nums">
                        {paper.chunk_count}
                      </td>
                      <td className="px-4 py-3.5">
                        <Badge
                          tone={
                            paper.status === "completed"
                              ? "success"
                              : paper.status === "failed"
                              ? "danger"
                              : "warning"
                          }
                        >
                          {paper.status}
                        </Badge>
                      </td>
                      <td className="px-4 py-3.5">
                        <Badge tone={isIndexed ? "success" : "warning"} mono>
                          {isIndexed
                            ? `indexed (${pIdx?.indexed_chunk_count ?? paper.chunk_count})`
                            : "pending"}
                        </Badge>
                      </td>
                      <td className="px-4 py-3.5 font-mono text-[11px] text-slate-400">
                        {new Date(paper.created_at).toLocaleDateString()}
                      </td>
                      <td className="px-5 py-3.5 text-right">
                        <div className="inline-flex items-center gap-1.5">
                          <Button
                            variant="ghost"
                            size="sm"
                            icon={<Eye className="h-3.5 w-3.5" />}
                            onClick={() => setInspectPaperId(paper.id)}
                          >
                            Inspect
                          </Button>
                          <Button
                            variant="danger"
                            size="sm"
                            aria-label={`Delete ${paper.original_filename}`}
                            icon={<Trash2 className="h-3.5 w-3.5" />}
                            onClick={() => {
                              setDeleteError(null);
                              setDeleteTarget(paper);
                            }}
                          />
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      <PaperInspectorModal
        workspaceId={selectedWorkspaceId}
        paperId={inspectPaperId}
        onClose={() => setInspectPaperId(null)}
      />

      <DeletePaperModal
        paper={deleteTarget}
        deleting={deleting}
        error={deleteError}
        onCancel={() => setDeleteTarget(null)}
        onConfirm={() => void handleConfirmDelete()}
      />
    </div>
  );
}
