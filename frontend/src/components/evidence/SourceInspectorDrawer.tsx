import { useEffect, useState } from "react";
import {
  AlertTriangle,
  BookOpenCheck,
  FileSearch,
  Loader2,
  ShieldAlert,
  X,
} from "lucide-react";

import { ApiClientError } from "../../api/client";
import { api } from "../../api/endpoints";
import type {
  ChunkResponse,
  InvalidCitationSchema,
  VerifiedCitationSchema,
} from "../../api/types";
import { Badge } from "../ui/Badge";
import { Button } from "../ui/Button";
import { ToastBanner } from "../ui/ToastBanner";

export interface SourcePassageItem {
  chunk_id: string;
  paper_id: string;
  paper_title: string;
  paper_filename?: string;
  section: string | null;
  page_start: number;
  page_end: number;
  text: string;
  source_id?: string;
  citation?: string;
  injection_flagged?: boolean;
  rrf_score?: number;
  rerank_score?: number | null;
}

export interface InspectorPayload {
  title: string;
  subtitle?: string;
  workspaceId: string;
  passages: SourcePassageItem[];
  verifiedCitations: VerifiedCitationSchema[];
  invalidCitations: InvalidCitationSchema[];
  focusedCitation?: VerifiedCitationSchema | null;
  focusedChunkId?: string | null;
}

interface SourceInspectorDrawerProps {
  payload: InspectorPayload | null;
  onClose: () => void;
}

function isPassageCited(
  passage: SourcePassageItem,
  verified: VerifiedCitationSchema[]
): boolean {
  return verified.some(
    (c) =>
      c.chunk_id === passage.chunk_id ||
      (c.paper_id === passage.paper_id &&
        passage.page_start <= c.page_end &&
        c.page_start <= passage.page_end)
  );
}

export function SourceInspectorDrawer({ payload, onClose }: SourceInspectorDrawerProps) {
  const [expandedChunks, setExpandedChunks] = useState<Record<string, ChunkResponse>>({});
  const [loadingChunkId, setLoadingChunkId] = useState<string | null>(null);
  const [chunkError, setChunkError] = useState<string | null>(null);

  useEffect(() => {
    setExpandedChunks({});
    setLoadingChunkId(null);
    setChunkError(null);
  }, [payload]);

  useEffect(() => {
    if (!payload) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [payload, onClose]);

  if (!payload) return null;

  const focusedChunkId = payload.focusedCitation?.chunk_id ?? payload.focusedChunkId ?? null;
  const orderedPassages =
    focusedChunkId && payload.passages.some((p) => p.chunk_id === focusedChunkId)
      ? [
          ...payload.passages.filter((p) => p.chunk_id === focusedChunkId),
          ...payload.passages.filter((p) => p.chunk_id !== focusedChunkId),
        ]
      : payload.passages;

  const citedCount = payload.passages.filter((p) =>
    isPassageCited(p, payload.verifiedCitations)
  ).length;

  async function handleLoadFullChunk(paperId: string, chunkId: string) {
    if (!payload) return;
    setLoadingChunkId(chunkId);
    setChunkError(null);
    try {
      const chunks = await api.listDocumentChunks(payload.workspaceId, paperId);
      const match = chunks.find((c) => c.id === chunkId);
      if (match) {
        setExpandedChunks((prev) => ({ ...prev, [chunkId]: match }));
      } else {
        setChunkError(`Chunk ${chunkId.slice(0, 8)} was not found in persisted paper chunks.`);
      }
    } catch (err) {
      setChunkError(err instanceof ApiClientError ? err.message : "Failed to load full chunk.");
    } finally {
      setLoadingChunkId(null);
    }
  }

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end"
      role="dialog"
      aria-modal="true"
      aria-label="Source Evidence Inspector"
    >
      <div className="fixed inset-0 bg-black/70" onClick={onClose} />

      <aside className="relative z-10 flex h-full w-full max-w-xl flex-col border-l border-[#232B3A] bg-[#121721] shadow-2xl">
        {/* Header */}
        <div className="flex items-start justify-between gap-3 border-b border-[#232B3A] px-5 py-4">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <FileSearch className="h-4 w-4 text-[#38BDF8] shrink-0" />
              <h2 className="truncate text-sm font-semibold text-slate-100">{payload.title}</h2>
            </div>
            {payload.subtitle && (
              <p className="mt-0.5 truncate text-xs text-slate-400">{payload.subtitle}</p>
            )}
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close evidence inspector"
            className="rounded p-1 text-slate-400 hover:bg-[#181F2C] hover:text-slate-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 space-y-4 overflow-y-auto p-5">
          <ToastBanner
            tone="info"
            message="Retrieved passages are untrusted paper text preserved verbatim for verification. Cited & Verified badges require an exact inline paper/page match."
          />

          {/* Summary distinction */}
          <div className="grid grid-cols-3 gap-2 rounded-md border border-[#232B3A] bg-[#0B0E14] p-3 text-center">
            <div>
              <p className="font-mono text-sm font-semibold text-slate-100 tabular-nums">
                {payload.passages.length}
              </p>
              <p className="text-[11px] text-slate-400">Source Passages</p>
            </div>
            <div>
              <p className="font-mono text-sm font-semibold text-[#6EE7B7] tabular-nums">
                {payload.verifiedCitations.length}
              </p>
              <p className="text-[11px] text-slate-400">
                Verified Citations ({citedCount} matched)
              </p>
            </div>
            <div>
              <p
                className={`font-mono text-sm font-semibold tabular-nums ${
                  payload.invalidCitations.length > 0 ? "text-[#FCA5A5]" : "text-slate-400"
                }`}
              >
                {payload.invalidCitations.length}
              </p>
              <p className="text-[11px] text-slate-400">Invalid Citations</p>
            </div>
          </div>

          {chunkError && (
            <ToastBanner tone="error" message={chunkError} onDismiss={() => setChunkError(null)} />
          )}

          {/* Focused citation callout */}
          {payload.focusedCitation && (
            <div className="rounded-md border border-[#38BDF8]/40 bg-[#3B82F6]/10 p-3 text-xs">
              <p className="font-mono text-[11px] font-semibold text-[#38BDF8]">
                Focused Verified Citation: {payload.focusedCitation.raw_citation}
              </p>
              <p className="mt-1 text-slate-200">{payload.focusedCitation.paper_title}</p>
              <p className="mt-0.5 font-mono text-[11px] text-slate-400">
                {payload.focusedCitation.section} ·{" "}
                {payload.focusedCitation.page_start === payload.focusedCitation.page_end
                  ? `p. ${payload.focusedCitation.page_start}`
                  : `pp. ${payload.focusedCitation.page_start}-${payload.focusedCitation.page_end}`}{" "}
                · chunk {payload.focusedCitation.chunk_id.slice(0, 8)}
              </p>
            </div>
          )}

          {/* Rejected / Invalid citations */}
          {payload.invalidCitations.length > 0 && (
            <div className="space-y-1.5 rounded-md border border-[#EF4444]/40 bg-[#EF4444]/10 p-3 text-xs">
              <p className="inline-flex items-center gap-1.5 font-semibold text-[#FCA5A5]">
                <AlertTriangle className="h-3.5 w-3.5" />
                Rejected / Unverified Citations ({payload.invalidCitations.length})
              </p>
              {payload.invalidCitations.map((inv, idx) => (
                <div
                  key={idx}
                  className="rounded border border-[#EF4444]/30 bg-[#0B0E14] px-2.5 py-1.5 text-[11px]"
                >
                  <p className="font-mono text-[#FCA5A5]">{inv.raw_citation}</p>
                  <p className="mt-0.5 text-slate-300">{inv.reason}</p>
                </div>
              ))}
            </div>
          )}

          {/* Passages */}
          {orderedPassages.length === 0 ? (
            <div className="rounded-md border border-dashed border-[#232B3A] px-4 py-8 text-center text-xs text-slate-500">
              No retrieved source passages attached to this item.
              {payload.focusedCitation && (
                <div className="mt-3">
                  <Button
                    variant="secondary"
                    size="sm"
                    loading={loadingChunkId === payload.focusedCitation.chunk_id}
                    onClick={() =>
                      void handleLoadFullChunk(
                        payload.focusedCitation!.paper_id,
                        payload.focusedCitation!.chunk_id
                      )
                    }
                  >
                    Load Cited Chunk from Paper
                  </Button>
                </div>
              )}
            </div>
          ) : (
            orderedPassages.map((item) => {
              const isFocused = focusedChunkId === item.chunk_id;
              const cited = isPassageCited(item, payload.verifiedCitations);
              const fullChunk = expandedChunks[item.chunk_id];
              const displayFlagged = fullChunk ? fullChunk.injection_flagged : Boolean(item.injection_flagged);
              const displayText = fullChunk ? fullChunk.text : item.text;
              const pageLabel =
                item.page_start === item.page_end
                  ? `p. ${item.page_start}`
                  : `pp. ${item.page_start}-${item.page_end}`;

              return (
                <article
                  key={`${item.paper_id}-${item.chunk_id}`}
                  className={`rounded-md border p-3.5 transition-colors ${
                    displayFlagged
                      ? "border-[#F59E0B]/50 bg-[#F59E0B]/5"
                      : isFocused
                      ? "border-[#38BDF8] bg-[#3B82F6]/10"
                      : "border-[#232B3A] bg-[#0B0E14]"
                  }`}
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-1.5">
                        {item.source_id && (
                          <Badge tone="accent" mono>
                            {item.source_id}
                          </Badge>
                        )}
                        <Badge tone={cited ? "success" : "neutral"}>
                          {cited && <BookOpenCheck className="h-3 w-3" />}
                          {cited ? "Cited & Verified" : "Retrieved Context"}
                        </Badge>
                        <Badge tone="neutral" mono>
                          {pageLabel}
                        </Badge>
                        {displayFlagged && (
                          <Badge tone="warning">
                            <ShieldAlert className="h-3 w-3" />
                            Flagged
                          </Badge>
                        )}
                      </div>
                      <h4 className="mt-1.5 text-xs font-semibold text-slate-100">
                        {item.paper_title}
                      </h4>
                      <p className="mt-0.5 font-mono text-[11px] text-slate-400">
                        {item.section || "Unheaded"} · chunk:{item.chunk_id.slice(0, 8)}
                      </p>
                    </div>

                    <div className="text-right font-mono text-[10px] text-slate-400 tabular-nums">
                      {item.rrf_score !== undefined && <div>RRF {item.rrf_score.toFixed(4)}</div>}
                      {item.rerank_score !== null && item.rerank_score !== undefined && (
                        <div className="text-[#38BDF8]">Rerank {item.rerank_score.toFixed(3)}</div>
                      )}
                    </div>
                  </div>

                  {displayFlagged && (
                    <div className="mt-2 rounded border border-[#F59E0B]/40 bg-[#0B0E14] px-2.5 py-1.5 text-[11px] text-[#FCD34D]">
                      Untrusted content notice: Suspicious instruction-like or invisible Unicode text flagged during ingestion.
                    </div>
                  )}

                  <pre className="mt-2.5 whitespace-pre-wrap break-words font-sans text-xs leading-relaxed text-slate-200">
                    {displayText}
                  </pre>

                  {!fullChunk && item.paper_id && item.chunk_id && (
                    <div className="mt-2.5 flex justify-end border-t border-[#232B3A]/70 pt-2">
                      <Button
                        variant="ghost"
                        size="sm"
                        disabled={loadingChunkId === item.chunk_id}
                        onClick={() => void handleLoadFullChunk(item.paper_id, item.chunk_id)}
                      >
                        {loadingChunkId === item.chunk_id ? (
                          <>
                            <Loader2 className="h-3 w-3 animate-spin" />
                            Loading chunk...
                          </>
                        ) : (
                          "Load full persisted chunk"
                        )}
                      </Button>
                    </div>
                  )}
                </article>
              );
            })
          )}
        </div>
      </aside>
    </div>
  );
}
