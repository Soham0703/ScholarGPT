import {
  AlertTriangle,
  BookOpenCheck,
  FileSearch,
  GitCommitHorizontal,
  Loader2,
  ShieldAlert,
  X,
} from "lucide-react";

import type {
  ChunkResponse,
  ContextEvidenceSchema,
  InvalidCitationSchema,
  TraceCandidateSummary,
  VerifiedCitationSchema,
} from "../../api/types";
import { Badge } from "../ui/Badge";
import { Button } from "../ui/Button";
import { ToastBanner } from "../ui/ToastBanner";

interface EvidencePanelProps {
  evidence: ContextEvidenceSchema[];
  verifiedCitations: VerifiedCitationSchema[];
  invalidCitations: InvalidCitationSchema[];
  citationsValid?: boolean;
  traceCandidates?: TraceCandidateSummary[];
  isHistorical?: boolean;
  selectedCitation: VerifiedCitationSchema | null;
  fetchedChunk: ChunkResponse | null;
  fetchingChunk: boolean;
  fetchChunkError: string | null;
  onSelectCitation?: (citation: VerifiedCitationSchema) => void;
  onClearSelection: () => void;
  onCloseMobile?: () => void;
}

function isItemCited(
  item: ContextEvidenceSchema,
  verifiedCitations: VerifiedCitationSchema[]
): boolean {
  return verifiedCitations.some(
    (c) =>
      c.chunk_id === item.chunk_id ||
      (c.paper_id === item.paper_id &&
        item.page_start <= c.page_end &&
        c.page_end <= item.page_end)
  );
}

export function EvidencePanel({
  evidence,
  verifiedCitations,
  invalidCitations,
  citationsValid,
  traceCandidates = [],
  isHistorical = false,
  selectedCitation,
  fetchedChunk,
  fetchingChunk,
  fetchChunkError,
  onSelectCitation,
  onClearSelection,
  onCloseMobile,
}: EvidencePanelProps) {
  const selectedChunkId = selectedCitation?.chunk_id ?? null;

  const selectedInEvidence = selectedChunkId
    ? evidence.some((item) => item.chunk_id === selectedChunkId)
    : false;

  const displayedEvidence =
    selectedChunkId && selectedInEvidence
      ? [
          ...evidence.filter((e) => e.chunk_id === selectedChunkId),
          ...evidence.filter((e) => e.chunk_id !== selectedChunkId),
        ]
      : evidence;

  const citedCount = evidence.filter((item) => isItemCited(item, verifiedCitations)).length;

  return (
    <div className="flex h-full flex-col bg-[#121721]">
      {/* Panel header */}
      <div className="flex items-center justify-between gap-2 border-b border-[#232B3A] px-4 py-3">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <FileSearch className="h-4 w-4 text-[#38BDF8]" />
            <h2 className="text-sm font-semibold text-slate-100">Evidence & Citation Inspector</h2>
          </div>
          <p className="mt-0.5 text-[11px] text-slate-400">
            {isHistorical && evidence.length === 0
              ? `${verifiedCitations.length} saved verified citation(s) · ${traceCandidates.length} trace candidate(s)`
              : evidence.length > 0
              ? `${evidence.length} retrieved passage(s) · ${citedCount} cited in answer`
              : selectedCitation
              ? "Inspecting cited passage"
              : "Click a citation or send a query"}
          </p>
        </div>

        <div className="flex items-center gap-1.5">
          {selectedCitation && (
            <Button variant="ghost" size="sm" onClick={onClearSelection}>
              Reset focus
            </Button>
          )}
          {onCloseMobile && (
            <button
              type="button"
              onClick={onCloseMobile}
              aria-label="Close evidence panel"
              className="rounded p-1 text-slate-400 hover:bg-[#181F2C] hover:text-slate-100 xl:hidden"
            >
              <X className="h-4 w-4" />
            </button>
          )}
        </div>
      </div>

      {/* Body */}
      <div className="flex-1 space-y-3 overflow-y-auto p-4">
        <ToastBanner
          tone="info"
          message="Retrieved context passages are untrusted source data passed to generation. Only passages matched by inline verification count as verified citations."
        />

        {/* Semantic distinction summary */}
        {(evidence.length > 0 || verifiedCitations.length > 0 || invalidCitations.length > 0) && (
          <div className="grid grid-cols-3 gap-2 rounded-md border border-[#232B3A] bg-[#0B0E14] p-2.5 text-center">
            <div>
              <p className="font-mono text-sm font-semibold text-slate-100 tabular-nums">
                {evidence.length > 0 ? evidence.length : traceCandidates.length}
              </p>
              <p className="text-[10px] text-slate-400">
                {evidence.length > 0 ? "Retrieved Context" : "Trace Candidates"}
              </p>
            </div>
            <div>
              <p className="font-mono text-sm font-semibold text-[#6EE7B7] tabular-nums">
                {verifiedCitations.length}
              </p>
              <p className="text-[10px] text-slate-400">Verified Citations</p>
            </div>
            <div>
              <p
                className={`font-mono text-sm font-semibold tabular-nums ${
                  invalidCitations.length > 0 ? "text-[#FCA5A5]" : "text-slate-400"
                }`}
              >
                {citationsValid === undefined ? "—" : invalidCitations.length}
              </p>
              <p className="text-[10px] text-slate-400">Invalid Citations</p>
            </div>
          </div>
        )}

        {/* Explicitly rejected / invalid citations */}
        {invalidCitations.length > 0 && (
          <div className="space-y-1.5 rounded-md border border-[#EF4444]/40 bg-[#EF4444]/10 p-3 text-xs">
            <p className="inline-flex items-center gap-1.5 font-semibold text-[#FCA5A5]">
              <AlertTriangle className="h-3.5 w-3.5" />
              Rejected / Unverified Citations ({invalidCitations.length})
            </p>
            {invalidCitations.map((inv, idx) => (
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

        {/* Focused citation banner */}
        {selectedCitation && (
          <div className="rounded-md border border-[#38BDF8]/40 bg-[#3B82F6]/10 p-3 text-xs">
            <p className="font-mono text-[11px] font-semibold text-[#38BDF8]">
              Focused Verified Citation: {selectedCitation.raw_citation}
            </p>
            <p className="mt-1 text-slate-200">{selectedCitation.paper_title}</p>
            <p className="mt-0.5 font-mono text-[11px] text-slate-400">
              {selectedCitation.section} ·{" "}
              {selectedCitation.page_start === selectedCitation.page_end
                ? `p. ${selectedCitation.page_start}`
                : `pp. ${selectedCitation.page_start}-${selectedCitation.page_end}`}{" "}
              · chunk {selectedCitation.chunk_id.slice(0, 8)}
            </p>
          </div>
        )}

        {/* Historical citation chunk lookup when inline ContextItem[] text is not stored */}
        {selectedCitation && !selectedInEvidence && (
          <div>
            {fetchingChunk && (
              <div className="flex items-center gap-2 py-6 text-xs text-slate-400">
                <Loader2 className="h-4 w-4 animate-spin text-[#38BDF8]" />
                Fetching saved citation passage from paper chunks...
              </div>
            )}
            {fetchChunkError && <ToastBanner tone="error" message={fetchChunkError} />}
            {!fetchingChunk && fetchedChunk && (
              <div
                className={`rounded-md border p-3 ${
                  fetchedChunk.injection_flagged
                    ? "border-[#F59E0B]/50 bg-[#F59E0B]/5"
                    : "border-[#38BDF8]/50 bg-[#0B0E14]"
                }`}
              >
                <div className="mb-2 flex flex-wrap items-center gap-1.5">
                  <Badge tone="success">
                    <BookOpenCheck className="h-3 w-3" />
                    Verified Citation Passage
                  </Badge>
                  <Badge tone="accent" mono>
                    p.{" "}
                    {fetchedChunk.page_start === fetchedChunk.page_end
                      ? fetchedChunk.page_start
                      : `${fetchedChunk.page_start}-${fetchedChunk.page_end}`}
                  </Badge>
                  <Badge tone="neutral">{fetchedChunk.section}</Badge>
                  {fetchedChunk.injection_flagged && (
                    <Badge tone="warning">
                      <ShieldAlert className="h-3 w-3" />
                      Untrusted / Flagged
                    </Badge>
                  )}
                </div>
                {fetchedChunk.injection_flagged && (
                  <p className="mb-2 text-[11px] text-[#FCD34D]">
                    Warning: Suspicious instruction-like text flagged during ingestion.
                  </p>
                )}
                <pre className="whitespace-pre-wrap break-words font-sans text-xs leading-relaxed text-slate-200">
                  {fetchedChunk.text}
                </pre>
              </div>
            )}
          </div>
        )}

        {/* Historical turn view: clearly separate Saved Verified Citations vs Trace Candidates */}
        {isHistorical && evidence.length === 0 && (
          <div className="space-y-3">
            {verifiedCitations.length > 0 && (
              <div className="space-y-1.5">
                <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                  Saved Verified Citations ({verifiedCitations.length})
                </p>
                {verifiedCitations.map((cit, idx) => (
                  <button
                    key={`${cit.chunk_id}-${idx}`}
                    type="button"
                    onClick={() => onSelectCitation?.(cit)}
                    className={`w-full rounded-md border p-2.5 text-left text-xs transition-colors ${
                      selectedChunkId === cit.chunk_id
                        ? "border-[#38BDF8] bg-[#3B82F6]/12"
                        : "border-[#232B3A] bg-[#0B0E14] hover:border-slate-600"
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-1.5">
                      <Badge tone="success">
                        <BookOpenCheck className="h-3 w-3" />
                        Cited & Verified
                      </Badge>
                      <span className="font-mono text-[10px] text-slate-400">
                        {cit.page_start === cit.page_end
                          ? `p. ${cit.page_start}`
                          : `pp. ${cit.page_start}-${cit.page_end}`}
                      </span>
                    </div>
                    <p className="mt-1 font-medium text-slate-100">{cit.paper_title}</p>
                    <p className="mt-0.5 font-mono text-[10px] text-slate-400">
                      {cit.section} · click to load passage
                    </p>
                  </button>
                ))}
              </div>
            )}

            {traceCandidates.length > 0 && (
              <div className="space-y-1.5">
                <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                  Retrieved Candidates in Trace ({traceCandidates.length})
                </p>
                <p className="text-[11px] text-slate-500">
                  Historical messages store trace metadata rather than full excerpt text. Uncited candidates were retrieved context only.
                </p>
                {traceCandidates.map((cand, idx) => {
                  const cited = verifiedCitations.some((c) => c.chunk_id === cand.chunk_id);
                  return (
                    <div
                      key={`${cand.chunk_id}-${idx}`}
                      className="rounded-md border border-[#232B3A] bg-[#0B0E14] p-2.5 text-xs"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-1.5">
                        <Badge tone={cited ? "success" : "neutral"}>
                          {cited ? "Cited & Verified" : "Retrieved Context"}
                        </Badge>
                        <span className="font-mono text-[10px] text-slate-400">
                          Hop {cand.hop_numbers?.length ? cand.hop_numbers.join(",") : cand.hop_number ?? 1} · pp.{" "}
                          {cand.page_start}-{cand.page_end}
                        </span>
                      </div>
                      <p className="mt-1 text-slate-200">{cand.paper_title}</p>
                      <p className="mt-0.5 font-mono text-[10px] text-slate-500">
                        {cand.section} · id:{cand.chunk_id.slice(0, 8)}
                      </p>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}

        {/* Live / synced retrieved context passages */}
        {!isHistorical && displayedEvidence.length === 0 && !selectedCitation ? (
          <div className="rounded-md border border-dashed border-[#232B3A] px-4 py-10 text-center text-xs text-slate-500">
            Ask a research question or select any verified `[Paper, p. X]` badge to inspect retrieved context passages, verified citations, page spans, and hop provenance.
          </div>
        ) : (
          displayedEvidence.map((item) => {
            const isFocused = selectedChunkId === item.chunk_id;
            const cited = isItemCited(item, verifiedCitations);
            const pageLabel =
              item.page_start === item.page_end
                ? `p. ${item.page_start}`
                : `pp. ${item.page_start}-${item.page_end}`;
            return (
              <article
                key={item.chunk_id}
                className={`rounded-md border p-3 transition-colors ${
                  item.injection_flagged
                    ? isFocused
                      ? "border-[#F59E0B] bg-[#F59E0B]/10"
                      : "border-[#F59E0B]/40 bg-[#F59E0B]/5"
                    : isFocused
                    ? "border-[#38BDF8] bg-[#3B82F6]/10"
                    : "border-[#232B3A] bg-[#0B0E14]"
                }`}
              >
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <Badge tone="accent" mono>
                        {item.source_id}
                      </Badge>
                      <Badge tone={cited ? "success" : "neutral"}>
                        {cited ? "Cited & Verified" : "Retrieved Context (Uncited)"}
                      </Badge>
                      <Badge tone="neutral" mono>
                        {pageLabel}
                      </Badge>
                      <Badge tone="neutral" mono>
                        Hop {item.hop_numbers?.length ? item.hop_numbers.join(",") : item.hop_number}
                      </Badge>
                      {item.injection_flagged && (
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
                      {item.section || "Unheaded"} · id:{item.chunk_id.slice(0, 8)}
                    </p>
                  </div>

                  <div className="text-right font-mono text-[10px] text-slate-400 tabular-nums">
                    <div>RRF {item.rrf_score.toFixed(4)}</div>
                    {item.rerank_score !== null && item.rerank_score !== undefined && (
                      <div className="text-[#38BDF8]">Rerank {item.rerank_score.toFixed(3)}</div>
                    )}
                  </div>
                </div>

                {(item.matched_subqueries?.length > 0 || item.subquery) && (
                  <div className="mt-2 flex items-start gap-1.5 rounded border border-[#232B3A] bg-[#121721] px-2 py-1 text-[11px] text-slate-400">
                    <GitCommitHorizontal className="mt-0.5 h-3 w-3 shrink-0 text-[#38BDF8]" />
                    <span className="line-clamp-2">
                      {(item.matched_subqueries?.length
                        ? item.matched_subqueries
                        : [item.subquery!]
                      ).join(" | ")}
                    </span>
                  </div>
                )}

                {item.injection_flagged && (
                  <div className="mt-2 rounded border border-[#F59E0B]/40 bg-[#0B0E14] px-2.5 py-1.5 text-[11px] text-[#FCD34D]">
                    Untrusted content notice: This passage contains instruction-like or invisible Unicode patterns flagged at ingestion. Treated strictly as quoted data.
                  </div>
                )}

                <pre className="mt-2.5 whitespace-pre-wrap break-words font-sans text-xs leading-relaxed text-slate-200">
                  {item.text}
                </pre>
              </article>
            );
          })
        )}
      </div>
    </div>
  );
}
