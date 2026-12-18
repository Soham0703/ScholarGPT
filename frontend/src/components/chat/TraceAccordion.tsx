import { useState } from "react";
import { ChevronDown, ChevronRight, GitBranch, Layers } from "lucide-react";

import type { QATraceData } from "../../api/types";
import { Badge } from "../ui/Badge";

interface TraceAccordionProps {
  rawQuery: string;
  rewrittenQuery: string;
  rewriteMethod: string;
  mode: string;
  providerUsed: string;
  modelUsed: string;
  fallbackReason?: string | null;
  coverageStatus: string;
  multiHopUsed: boolean;
  citationsValid?: boolean;
  trace: QATraceData;
}

export function TraceAccordion({
  rawQuery,
  rewrittenQuery,
  rewriteMethod,
  mode,
  providerUsed,
  modelUsed,
  fallbackReason,
  coverageStatus,
  multiHopUsed,
  citationsValid,
  trace,
}: TraceAccordionProps) {
  const [expanded, setExpanded] = useState(false);

  const subqueries = Array.isArray(trace.subqueries) ? trace.subqueries : [];
  const subqueryTraces = Array.isArray(trace.subquery_traces) ? trace.subquery_traces : [];
  const candidates = Array.isArray(trace.candidates) ? trace.candidates : [];
  const missingHops = Array.isArray(trace.missing_hops) ? trace.missing_hops : [];

  return (
    <div className="mt-3 rounded-md border border-[#232B3A] bg-[#0B0E14]/70">
      <button
        type="button"
        onClick={() => setExpanded((prev) => !prev)}
        className="flex w-full items-center justify-between gap-2 px-3 py-2 text-left text-xs text-slate-400 transition-colors hover:text-slate-200"
        aria-expanded={expanded}
      >
        <span className="inline-flex items-center gap-2 font-medium">
          {expanded ? (
            <ChevronDown className="h-3.5 w-3.5 text-[#38BDF8]" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5" />
          )}
          Technical Trace & Provenance
        </span>
        <span className="font-mono text-[11px] text-slate-500">
          {multiHopUsed ? `${trace.hops_executed ?? subqueries.length} hops` : "single-pass"} ·{" "}
          {candidates.length} candidates · {trace.context_tokens ?? 0} ctx tok
        </span>
      </button>

      {expanded && (
        <div className="space-y-3 border-t border-[#232B3A] px-3.5 py-3 text-xs">
          {/* Query Rewriting & Execution Summary */}
          <div className="grid gap-2 sm:grid-cols-2">
            <div className="rounded border border-[#232B3A] bg-[#121721] p-2.5">
              <p className="text-[11px] text-slate-400">Original Query</p>
              <p className="mt-0.5 text-slate-200">{rawQuery}</p>
            </div>
            <div className="rounded border border-[#232B3A] bg-[#121721] p-2.5">
              <div className="flex items-center justify-between gap-2">
                <p className="text-[11px] text-slate-400">Rewritten Query</p>
                <Badge tone="neutral" mono>
                  {rewriteMethod}
                </Badge>
              </div>
              <p className="mt-0.5 text-slate-200">{rewrittenQuery}</p>
            </div>
          </div>

          {/* Pipeline metadata badges */}
          <div className="flex flex-wrap items-center gap-2">
            <Badge tone="neutral" mono>
              mode:{mode}
            </Badge>
            <Badge tone="neutral" mono>
              provider:{providerUsed}
            </Badge>
            <Badge tone="neutral" mono>
              model:{modelUsed}
            </Badge>
            <Badge
              tone={
                coverageStatus === "complete"
                  ? "success"
                  : coverageStatus === "partial"
                  ? "warning"
                  : "danger"
              }
              mono
            >
              coverage:{coverageStatus}
            </Badge>
            <Badge
              tone={
                citationsValid === undefined
                  ? "neutral"
                  : citationsValid
                  ? "success"
                  : "warning"
              }
              mono
            >
              citations_valid:{citationsValid === undefined ? "not_persisted" : String(citationsValid)}
            </Badge>
            {trace.rerank_model && (
              <Badge tone="accent" mono>
                reranker:{trace.rerank_model}
              </Badge>
            )}
            {(trace.dropped_duplicates !== undefined || trace.dropped_budget !== undefined) && (
              <Badge tone="neutral" mono>
                dropped: {trace.dropped_duplicates ?? 0} dup / {trace.dropped_budget ?? 0} budget
              </Badge>
            )}
          </div>

          {fallbackReason && (
            <p className="rounded border border-[#F59E0B]/30 bg-[#F59E0B]/10 px-2.5 py-1.5 font-mono text-[11px] text-[#FCD34D]">
              Fallback reason: {fallbackReason}
            </p>
          )}

          {missingHops.length > 0 && (
            <p className="rounded border border-[#F59E0B]/30 bg-[#F59E0B]/10 px-2.5 py-1.5 font-mono text-[11px] text-[#FCD34D]">
              Missing coverage: {missingHops.join("; ")}
            </p>
          )}

          {/* Hop-level subqueries */}
          {(subqueries.length > 0 || subqueryTraces.length > 0) && (
            <div>
              <p className="mb-1.5 inline-flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                <GitBranch className="h-3 w-3 text-[#38BDF8]" />
                Multi-Hop Subqueries ({subqueries.length || subqueryTraces.length})
              </p>
              <div className="space-y-1.5">
                {subqueryTraces.length > 0
                  ? subqueryTraces.map((entry, idx) => (
                      <div
                        key={idx}
                        className="flex flex-wrap items-center justify-between gap-2 rounded border border-[#232B3A] bg-[#121721] px-2.5 py-1.5"
                      >
                        <div className="flex items-center gap-2 min-w-0">
                          <Badge tone="accent" mono>
                            Hop {entry.hop}
                          </Badge>
                          <span className="truncate text-slate-200">{entry.subquery}</span>
                        </div>
                        <span className="font-mono text-[11px] text-slate-400 tabular-nums">
                          dense:{entry.dense_hits ?? 0} · sparse:{entry.sparse_hits ?? 0} · fused:
                          {entry.fused_candidates ?? 0}
                        </span>
                      </div>
                    ))
                  : subqueries.map((sq, idx) => (
                      <div
                        key={idx}
                        className="rounded border border-[#232B3A] bg-[#121721] px-2.5 py-1.5 font-mono text-[11px] text-slate-300"
                      >
                        Hop {idx + 1}: {sq}
                      </div>
                    ))}
              </div>
              {trace.bridge_source && (
                <p className="mt-1 font-mono text-[11px] text-slate-400">
                  Bridge source: {trace.bridge_source}
                </p>
              )}
            </div>
          )}

          {/* Candidate retrieval & rerank trace table */}
          {candidates.length > 0 && (
            <div>
              <p className="mb-1.5 inline-flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                <Layers className="h-3 w-3 text-[#38BDF8]" />
                Retrieved & Reranked Candidates ({candidates.length})
              </p>
              <div className="max-h-56 overflow-auto rounded border border-[#232B3A]">
                <table className="w-full text-left font-mono text-[11px]">
                  <thead>
                    <tr className="border-b border-[#232B3A] bg-[#121721] text-slate-400">
                      <th className="px-2.5 py-1.5 font-medium">Paper & Page</th>
                      <th className="px-2 py-1.5 font-medium">Hop</th>
                      <th className="px-2 py-1.5 font-medium">Dense</th>
                      <th className="px-2 py-1.5 font-medium">Sparse</th>
                      <th className="px-2 py-1.5 font-medium">RRF</th>
                      <th className="px-2 py-1.5 font-medium">Rerank</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#232B3A] bg-[#0B0E14]">
                    {candidates.map((c, idx) => (
                      <tr key={`${c.chunk_id}-${idx}`}>
                        <td className="px-2.5 py-1.5 text-slate-200">
                          <span className="line-clamp-1 font-sans font-medium">
                            {c.paper_title}
                          </span>
                          <span className="text-[10px] text-slate-500">
                            pp. {c.page_start}-{c.page_end} · {c.section}
                          </span>
                        </td>
                        <td className="px-2 py-1.5 text-slate-300 tabular-nums">
                          {c.hop_numbers?.length ? c.hop_numbers.join(",") : c.hop_number ?? 1}
                        </td>
                        <td className="px-2 py-1.5 text-slate-400 tabular-nums">
                          {c.dense_rank ? `#${c.dense_rank} (${c.dense_score?.toFixed(3)})` : "—"}
                        </td>
                        <td className="px-2 py-1.5 text-slate-400 tabular-nums">
                          {c.sparse_rank ? `#${c.sparse_rank} (${c.sparse_score?.toFixed(2)})` : "—"}
                        </td>
                        <td className="px-2 py-1.5 text-slate-300 tabular-nums">
                          {c.rrf_score !== undefined ? c.rrf_score.toFixed(4) : "—"}
                        </td>
                        <td className="px-2 py-1.5 text-[#38BDF8] tabular-nums">
                          {c.rerank_score !== null && c.rerank_score !== undefined
                            ? `#${c.rerank_rank ?? "?"} (${c.rerank_score.toFixed(3)})`
                            : "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
