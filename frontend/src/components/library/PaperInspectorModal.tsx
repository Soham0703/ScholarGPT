import { useEffect, useMemo, useState } from "react";
import { AlertTriangle, FileText, Loader2, Search, ShieldAlert } from "lucide-react";

import { ApiClientError } from "../../api/client";
import { api } from "../../api/endpoints";
import type { ChunkResponse, PaperDetailResponse } from "../../api/types";
import { Badge } from "../ui/Badge";
import { Modal } from "../ui/Modal";
import { ToastBanner } from "../ui/ToastBanner";

interface PaperInspectorModalProps {
  workspaceId: string;
  paperId: string | null;
  onClose: () => void;
}

export function PaperInspectorModal({
  workspaceId,
  paperId,
  onClose,
}: PaperInspectorModalProps) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [detail, setDetail] = useState<PaperDetailResponse | null>(null);
  const [chunks, setChunks] = useState<ChunkResponse[]>([]);
  const [chunkFilter, setChunkFilter] = useState("");
  const [flaggedOnly, setFlaggedOnly] = useState(false);

  useEffect(() => {
    if (!paperId) {
      setDetail(null);
      setChunks([]);
      setError(null);
      setChunkFilter("");
      setFlaggedOnly(false);
      return;
    }

    const controller = new AbortController();
    setLoading(true);
    setError(null);

    Promise.all([
      api.getDocumentDetail(workspaceId, paperId, controller.signal),
      api.listDocumentChunks(workspaceId, paperId, controller.signal),
    ])
      .then(([docDetail, docChunks]) => {
        setDetail(docDetail);
        setChunks(docChunks);
      })
      .catch((err) => {
        if (controller.signal.aborted) return;
        setError(
          err instanceof ApiClientError ? err.message : "Failed to inspect paper chunks."
        );
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });

    return () => controller.abort();
  }, [workspaceId, paperId]);

  const filteredChunks = useMemo(() => {
    const q = chunkFilter.trim().toLowerCase();
    return chunks.filter((c) => {
      if (flaggedOnly && !c.injection_flagged) return false;
      if (!q) return true;
      return (
        c.section.toLowerCase().includes(q) ||
        c.text.toLowerCase().includes(q) ||
        String(c.page_start).includes(q)
      );
    });
  }, [chunks, chunkFilter, flaggedOnly]);

  return (
    <Modal
      open={Boolean(paperId)}
      onClose={onClose}
      title={detail?.title || detail?.original_filename || "Inspect Document"}
      subtitle={
        detail
          ? `${detail.original_filename} · ${detail.page_count} pages · ${detail.chunk_count} chunks`
          : "Loading metadata, ingestion timeline, and extracted chunks..."
      }
      maxWidthClass="max-w-4xl"
    >
      {loading && (
        <div className="flex items-center justify-center gap-2 py-12 text-sm text-slate-400">
          <Loader2 className="h-4 w-4 animate-spin text-[#38BDF8]" />
          Loading paper details and chunk provenance...
        </div>
      )}

      {error && <ToastBanner tone="error" message={error} />}

      {!loading && !error && detail && (
        <div className="space-y-5">
          {/* Untrusted data security banner */}
          {detail.injection_flagged ? (
            <ToastBanner
              tone="warning"
              title="Suspicious instruction-like patterns flagged during ingestion"
              message={`ScholarGPT preserved the original scientific text verbatim while flagging potentially adversarial Unicode or instruction-like content (${JSON.stringify(
                detail.injection_summary
              )}). Document text below is rendered as inert untrusted data.`}
            />
          ) : (
            <ToastBanner
              tone="info"
              message="Document excerpts are rendered verbatim as untrusted source data and are never interpreted as HTML or system instructions."
            />
          )}

          {/* Metadata summary */}
          <div className="grid gap-3 rounded-md border border-[#232B3A] bg-[#0B0E14] p-3.5 sm:grid-cols-2 lg:grid-cols-4">
            <div>
              <p className="text-[11px] text-slate-400">Status</p>
              <div className="mt-1">
                <Badge tone={detail.status === "completed" ? "success" : "warning"}>
                  {detail.status}
                </Badge>
              </div>
            </div>
            <div>
              <p className="text-[11px] text-slate-400">Pages / Chunks</p>
              <p className="mt-1 font-mono text-xs text-slate-200 tabular-nums">
                {detail.page_count} pages · {detail.chunk_count} chunks
              </p>
            </div>
            <div>
              <p className="text-[11px] text-slate-400">Size</p>
              <p className="mt-1 font-mono text-xs text-slate-200 tabular-nums">
                {(detail.file_size_bytes / 1024).toFixed(1)} KB
              </p>
            </div>
            <div>
              <p className="text-[11px] text-slate-400">SHA-256 Digest</p>
              <p className="mt-1 truncate font-mono text-xs text-slate-400" title={detail.sha256}>
                {detail.sha256.slice(0, 18)}…
              </p>
            </div>
            {detail.authors.length > 0 && (
              <div className="sm:col-span-2 lg:col-span-4">
                <p className="text-[11px] text-slate-400">Authors</p>
                <p className="mt-0.5 text-xs text-slate-200">{detail.authors.join(", ")}</p>
              </div>
            )}
          </div>

          {/* Chronological ingestion timeline */}
          <div>
            <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
              Ingestion Audit Timeline ({detail.events.length})
            </h4>
            <div className="space-y-1.5 rounded-md border border-[#232B3A] bg-[#0B0E14] p-3">
              {detail.events.length === 0 ? (
                <p className="text-xs text-slate-500">No ingestion events recorded.</p>
              ) : (
                detail.events.map((ev) => (
                  <div
                    key={ev.id}
                    className="flex flex-wrap items-center justify-between gap-2 text-xs"
                  >
                    <div className="flex items-center gap-2 min-w-0">
                      <Badge
                        tone={
                          ev.status === "completed" || ev.status === "ok"
                            ? "success"
                            : ev.status === "failed"
                            ? "danger"
                            : "neutral"
                        }
                        mono
                      >
                        {ev.stage}:{ev.status}
                      </Badge>
                      {ev.detail && <span className="text-slate-300">{ev.detail}</span>}
                    </div>
                    <span className="font-mono text-[11px] text-slate-500">
                      {new Date(ev.created_at).toLocaleString()}
                    </span>
                  </div>
                ))
              )}
            </div>
          </div>

          {/* Chunks inspector */}
          <div>
            <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Page-Attributed Chunks ({filteredChunks.length} of {chunks.length})
              </h4>
              <div className="flex flex-wrap items-center gap-2">
                {detail.injection_flagged && (
                  <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-[#FCD34D]">
                    <input
                      type="checkbox"
                      checked={flaggedOnly}
                      onChange={(e) => setFlaggedOnly(e.target.checked)}
                      className="rounded border-[#232B3A] bg-[#0B0E14]"
                    />
                    Flagged only
                  </label>
                )}
                <div className="relative">
                  <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
                  <input
                    type="text"
                    value={chunkFilter}
                    onChange={(e) => setChunkFilter(e.target.value)}
                    placeholder="Filter section, text, page..."
                    className="h-8 rounded-md border border-[#232B3A] bg-[#0B0E14] pl-8 pr-3 text-xs text-slate-200 placeholder:text-slate-500 focus:border-[#3B82F6] focus:outline-none"
                  />
                </div>
              </div>
            </div>

            {filteredChunks.length === 0 ? (
              <div className="rounded-md border border-[#232B3A] bg-[#0B0E14] py-8 text-center text-xs text-slate-500">
                <FileText className="mx-auto mb-2 h-5 w-5 opacity-50" />
                No chunks match the current filter.
              </div>
            ) : (
              <div className="space-y-2.5">
                {filteredChunks.map((chunk) => {
                  const pageLabel =
                    chunk.page_start === chunk.page_end
                      ? `p. ${chunk.page_start}`
                      : `pp. ${chunk.page_start}-${chunk.page_end}`;
                  return (
                    <div
                      key={chunk.id}
                      className={`rounded-md border p-3 ${
                        chunk.injection_flagged
                          ? "border-[#F59E0B]/40 bg-[#F59E0B]/5"
                          : "border-[#232B3A] bg-[#0B0E14]"
                      }`}
                    >
                      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <Badge tone="accent" mono>
                            #{chunk.chunk_index}
                          </Badge>
                          <Badge tone="neutral" mono>
                            {pageLabel}
                          </Badge>
                          <Badge tone="neutral">{chunk.section || "Unheaded"}</Badge>
                          {chunk.injection_flagged && (
                            <Badge tone="warning">
                              <ShieldAlert className="h-3 w-3" />
                              Injection Flagged
                            </Badge>
                          )}
                        </div>
                        <span className="font-mono text-[11px] text-slate-500 tabular-nums">
                          {chunk.token_estimate} tok · {chunk.char_count} chars
                        </span>
                      </div>

                      {chunk.injection_flagged && chunk.injection_findings.length > 0 && (
                        <div className="mb-2 flex items-start gap-1.5 rounded border border-[#F59E0B]/30 bg-[#0B0E14] px-2.5 py-1.5 text-[11px] text-[#FCD34D]">
                          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                          <span>
                            Findings: {JSON.stringify(chunk.injection_findings)}
                          </span>
                        </div>
                      )}

                      <pre className="whitespace-pre-wrap break-words font-sans text-xs leading-relaxed text-slate-300">
                        {chunk.text}
                      </pre>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      )}
    </Modal>
  );
}
