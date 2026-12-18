import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertTriangle,
  BookOpen,
  FileSearch,
  History,
  MessageSquarePlus,
  Send,
  Settings2,
  ShieldAlert,
  Square,
  X,
} from "lucide-react";

import { ApiClientError } from "../api/client";
import { api } from "../api/endpoints";
import { streamQA } from "../api/sse";
import type {
  ChunkResponse,
  ContextEvidenceSchema,
  ConversationSummarySchema,
  InvalidCitationSchema,
  QARequest,
  QATraceData,
  VerifiedCitationSchema,
} from "../api/types";
import { CitationMarkdown } from "../components/chat/CitationMarkdown";
import { EvidencePanel } from "../components/chat/EvidencePanel";
import { TraceAccordion } from "../components/chat/TraceAccordion";
import { Badge } from "../components/ui/Badge";
import { Button } from "../components/ui/Button";
import { Card } from "../components/ui/Card";
import { ToastBanner } from "../components/ui/ToastBanner";
import { useWorkspace } from "../context/WorkspaceContext";

interface ChatTurn {
  localId: string;
  role: "user" | "assistant";
  rawQuery: string;
  rewrittenQuery?: string;
  rewriteMethod?: string;
  content: string;
  mode: string;
  providerUsed: string;
  modelUsed?: string;
  fallbackReason?: string | null;
  abstentionReason?: string | null;
  multiHopUsed?: boolean;
  coverageStatus?: string;
  citationsValid?: boolean;
  verifiedCitations: VerifiedCitationSchema[];
  invalidCitations: InvalidCitationSchema[];
  evidence: ContextEvidenceSchema[];
  trace: QATraceData;
  streaming?: boolean;
  interrupted?: boolean;
  settingsUsed?: {
    paperScopeCount: number | null;
    multiHop: boolean;
    maxHops: number;
    evidenceOnly: boolean;
    useReranker: boolean;
    transport: "stream" | "sync";
  };
  isHistorical?: boolean;
  createdAt: string;
}

export function ResearchChatPage() {
  const {
    selectedWorkspaceId,
    selectedWorkspace,
    papers,
    indexStatus,
  } = useWorkspace();

  // Conversation persistence state
  const [conversations, setConversations] = useState<ConversationSummarySchema[]>([]);
  const [conversationsLoading, setConversationsLoading] = useState(false);
  const [conversationsError, setConversationsError] = useState<string | null>(null);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [loadingMessages, setLoadingMessages] = useState(false);
  const [turns, setTurns] = useState<ChatTurn[]>([]);

  // Composer & research controls
  const [query, setQuery] = useState("");
  const [selectedPaperIds, setSelectedPaperIds] = useState<string[]>([]);
  const [showScopePicker, setShowScopePicker] = useState(false);
  const [enableMultiHop, setEnableMultiHop] = useState(true);
  const [maxHops, setMaxHops] = useState<number>(2);
  const [forceEvidenceOnly, setForceEvidenceOnly] = useState(false);
  const [useReranker, setUseReranker] = useState(true);
  const [useStreaming, setUseStreaming] = useState(true);

  // Submission / streaming state
  const [submitting, setSubmitting] = useState(false);
  const [chatError, setChatError] = useState<{
    message: string;
    canRetrySync: boolean;
    failedQuery?: string;
  } | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  // Evidence inspector state
  const [inspectedTurnId, setInspectedTurnId] = useState<string | null>(null);
  const [selectedCitation, setSelectedCitation] = useState<VerifiedCitationSchema | null>(null);
  const [fetchedChunk, setFetchedChunk] = useState<ChunkResponse | null>(null);
  const [fetchingChunk, setFetchingChunk] = useState(false);
  const [fetchChunkError, setFetchChunkError] = useState<string | null>(null);

  // Responsive mobile drawers
  const [mobileHistoryOpen, setMobileHistoryOpen] = useState(false);
  const [mobileEvidenceOpen, setMobileEvidenceOpen] = useState(false);

  const completedPapers = useMemo(
    () => papers.filter((p) => p.status === "completed"),
    [papers]
  );

  const loadConversations = useCallback(async (wsId: string, signal?: AbortSignal) => {
    setConversationsLoading(true);
    setConversationsError(null);
    try {
      const list = await api.listConversations(wsId, signal);
      if (!signal?.aborted) setConversations(list);
    } catch (err) {
      if (signal?.aborted) return;
      setConversationsError(
        err instanceof ApiClientError ? err.message : "Failed to load conversation history."
      );
    } finally {
      if (!signal?.aborted) setConversationsLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!mobileHistoryOpen && !mobileEvidenceOpen && !showScopePicker) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setMobileHistoryOpen(false);
        setMobileEvidenceOpen(false);
        setShowScopePicker(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [mobileHistoryOpen, mobileEvidenceOpen, showScopePicker]);

  // Reset chat state safely whenever active workspace changes
  useEffect(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setSubmitting(false);
    setActiveConversationId(null);
    setTurns([]);
    setSelectedPaperIds([]);
    setShowScopePicker(false);
    setChatError(null);
    setInspectedTurnId(null);
    setSelectedCitation(null);
    setFetchedChunk(null);
    setFetchChunkError(null);

    if (!selectedWorkspaceId) {
      setConversations([]);
      return;
    }
    const controller = new AbortController();
    void loadConversations(selectedWorkspaceId, controller.signal);
    return () => controller.abort();
  }, [selectedWorkspaceId, loadConversations]);

  async function handleSelectConversation(convId: string) {
    if (!selectedWorkspaceId || submitting) return;
    setMobileHistoryOpen(false);
    setLoadingMessages(true);
    setChatError(null);
    setSelectedCitation(null);
    setFetchedChunk(null);
    setFetchChunkError(null);

    try {
      const detail = await api.getConversation(selectedWorkspaceId, convId);
      setActiveConversationId(detail.id);
      const mapped: ChatTurn[] = detail.messages.map((m) => ({
        localId: m.id,
        role: m.role === "user" ? "user" : "assistant",
        rawQuery: m.raw_query || m.content,
        rewrittenQuery: m.rewritten_query ?? undefined,
        rewriteMethod: m.rewritten_query && m.rewritten_query !== m.raw_query ? "persisted" : "none",
        content: m.content,
        mode: m.mode,
        providerUsed: m.provider_used,
        multiHopUsed: Boolean(m.trace?.multi_hop_used),
        coverageStatus: (m.trace?.coverage_status as string | undefined) || "complete",
        citationsValid: undefined,
        verifiedCitations: Array.isArray(m.citations) ? m.citations : [],
        invalidCitations: [],
        evidence: [],
        trace: m.trace || {},
        isHistorical: true,
        createdAt: m.created_at,
      }));
      setTurns(mapped);
      const lastAssistant = [...mapped].reverse().find((t) => t.role === "assistant");
      setInspectedTurnId(lastAssistant?.localId ?? null);
    } catch (err) {
      setChatError({
        message: err instanceof ApiClientError ? err.message : "Failed to load conversation.",
        canRetrySync: false,
      });
    } finally {
      setLoadingMessages(false);
    }
  }

  function handleNewConversation() {
    if (submitting) return;
    setActiveConversationId(null);
    setTurns([]);
    setChatError(null);
    setInspectedTurnId(null);
    setSelectedCitation(null);
    setFetchedChunk(null);
    setMobileHistoryOpen(false);
  }

  async function handleSelectCitation(turnId: string, citation: VerifiedCitationSchema) {
    setInspectedTurnId(turnId);
    setSelectedCitation(citation);
    setMobileEvidenceOpen(true);

    const turn = turns.find((t) => t.localId === turnId);
    const inTurn = turn?.evidence.some((e) => e.chunk_id === citation.chunk_id);
    if (inTurn || !selectedWorkspaceId) {
      setFetchedChunk(null);
      setFetchChunkError(null);
      return;
    }

    // Historical conversation message without inline chunk text: fetch chunk verbatim from paper store
    setFetchingChunk(true);
    setFetchedChunk(null);
    setFetchChunkError(null);
    try {
      const chunks = await api.listDocumentChunks(selectedWorkspaceId, citation.paper_id);
      const exact = chunks.find((c) => c.id === citation.chunk_id) ?? null;
      if (!exact) {
        setFetchChunkError("Referenced chunk could not be located in the document chunk store.");
      } else {
        setFetchedChunk(exact);
      }
    } catch (err) {
      setFetchChunkError(
        err instanceof ApiClientError ? err.message : "Failed to fetch cited passage."
      );
    } finally {
      setFetchingChunk(false);
    }
  }

  async function executeQuery(textToSend: string, transportOverride?: "sync" | "stream") {
    if (!selectedWorkspaceId || submitting) return;
    const trimmed = textToSend.trim();
    if (!trimmed) return;

    const transport = transportOverride ?? (useStreaming ? "stream" : "sync");
    setChatError(null);
    setSubmitting(true);
    setSelectedCitation(null);
    setFetchedChunk(null);
    setFetchChunkError(null);

    const userTurnId = `user-${Date.now()}`;
    const assistantTurnId = `assistant-${Date.now()}`;
    const nowIso = new Date().toISOString();

    const payload: QARequest = {
      query: trimmed,
      conversation_id: activeConversationId,
      paper_ids: selectedPaperIds.length > 0 ? selectedPaperIds : null,
      use_reranker: useReranker,
      force_evidence_only: forceEvidenceOnly,
      enable_multi_hop: enableMultiHop,
      max_hops: maxHops,
    };

    const settingsUsed = {
      paperScopeCount: selectedPaperIds.length > 0 ? selectedPaperIds.length : null,
      multiHop: enableMultiHop,
      maxHops,
      evidenceOnly: forceEvidenceOnly,
      useReranker,
      transport,
    };

    setTurns((prev) => [
      ...prev,
      {
        localId: userTurnId,
        role: "user",
        rawQuery: trimmed,
        content: trimmed,
        mode: "user",
        providerUsed: "user",
        verifiedCitations: [],
        invalidCitations: [],
        evidence: [],
        trace: {},
        createdAt: nowIso,
      },
      {
        localId: assistantTurnId,
        role: "assistant",
        rawQuery: trimmed,
        content: "",
        mode: transport === "stream" ? "streaming" : "loading",
        providerUsed: "pending",
        verifiedCitations: [],
        invalidCitations: [],
        evidence: [],
        trace: {},
        streaming: true,
        settingsUsed,
        createdAt: nowIso,
      },
    ]);
    setInspectedTurnId(assistantTurnId);
    if (textToSend === query) {
      setQuery("");
    }

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      if (transport === "sync") {
        const res = await api.askQuestion(selectedWorkspaceId, payload, controller.signal);
        setActiveConversationId(res.conversation_id);
        setTurns((prev) =>
          prev.map((t) =>
            t.localId === assistantTurnId
              ? {
                  ...t,
                  rewrittenQuery: res.rewritten_query,
                  rewriteMethod: res.rewrite_method,
                  content: res.answer,
                  mode: res.mode,
                  providerUsed: res.provider_used,
                  modelUsed: res.model_used,
                  fallbackReason: res.fallback_reason,
                  abstentionReason: res.abstention_reason,
                  multiHopUsed: res.multi_hop_used,
                  coverageStatus: res.coverage_status,
                  citationsValid: res.citations_valid,
                  verifiedCitations: res.verified_citations,
                  invalidCitations: res.invalid_citations,
                  evidence: res.evidence,
                  trace: res.trace,
                  streaming: false,
                }
              : t
          )
        );
        void loadConversations(selectedWorkspaceId);
      } else {
        await streamQA(
          selectedWorkspaceId,
          payload,
          {
            onTrace: (ev) => {
              setActiveConversationId(ev.conversation_id);
              setTurns((prev) =>
                prev.map((t) =>
                  t.localId === assistantTurnId
                    ? {
                        ...t,
                        rewrittenQuery: ev.rewritten_query,
                        rewriteMethod: ev.rewrite_method,
                        multiHopUsed: ev.multi_hop_used,
                        coverageStatus: ev.coverage_status,
                        trace: ev.trace,
                      }
                    : t
                )
              );
            },
            onToken: (ev) => {
              setTurns((prev) =>
                prev.map((t) =>
                  t.localId === assistantTurnId
                    ? { ...t, content: t.content + ev.text }
                    : t
                )
              );
            },
            onDone: (ev) => {
              setActiveConversationId(ev.conversation_id);
              setTurns((prev) =>
                prev.map((t) =>
                  t.localId === assistantTurnId
                    ? {
                        ...t,
                        content: ev.answer,
                        mode: ev.mode,
                        providerUsed: ev.provider_used,
                        modelUsed: ev.model_used,
                        fallbackReason: ev.fallback_reason,
                        abstentionReason: ev.abstention_reason,
                        multiHopUsed: ev.multi_hop_used,
                        coverageStatus: ev.coverage_status,
                        citationsValid:
                          ev.citations_valid ?? (ev.invalid_citations?.length ?? 0) === 0,
                        verifiedCitations: ev.verified_citations,
                        invalidCitations: ev.invalid_citations,
                        evidence: ev.evidence ?? [],
                        streaming: false,
                      }
                    : t
                )
              );
              void loadConversations(selectedWorkspaceId);
            },
          },
          controller.signal
        );
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        setTurns((prev) =>
          prev.map((t) =>
            t.localId === assistantTurnId
              ? {
                  ...t,
                  streaming: false,
                  interrupted: true,
                  mode: t.content ? "cancelled" : "aborted",
                  content: t.content || "Request cancelled before response completed.",
                }
              : t
          )
        );
      } else {
        const message =
          err instanceof ApiClientError ? err.message : "Failed to complete research QA.";
        const canRetrySync = transport === "stream";
        setTurns((prev) =>
          prev.map((t) =>
            t.localId === assistantTurnId
              ? {
                  ...t,
                  streaming: false,
                  interrupted: true,
                  mode: "error",
                  content: t.content || `Error: ${message}`,
                }
              : t
          )
        );
        setChatError({
          message,
          canRetrySync,
          failedQuery: trimmed,
        });
      }
    } finally {
      abortRef.current = null;
      setSubmitting(false);
    }
  }

  function handleStopStream() {
    abortRef.current?.abort();
  }

  function togglePaperScope(paperId: string) {
    setSelectedPaperIds((prev) =>
      prev.includes(paperId) ? prev.filter((id) => id !== paperId) : [...prev, paperId]
    );
  }

  const activeTurn = turns.find((t) => t.localId === inspectedTurnId) ?? null;
  const activeEvidence = activeTurn?.evidence ?? [];

  if (!selectedWorkspaceId || !selectedWorkspace) {
    return (
      <Card className="p-10 text-center">
        <BookOpen className="mx-auto mb-3 h-7 w-7 text-slate-500" />
        <h1 className="text-base font-semibold text-slate-100">No Workspace Selected</h1>
        <p className="mt-1 text-xs text-slate-400">
          Select or create a workspace and index at least one research paper to start Research Chat.
        </p>
        <div className="mt-4">
          <Link to="/library">
            <Button variant="primary" size="sm">
              Go to Library
            </Button>
          </Link>
        </div>
      </Card>
    );
  }

  const historySidebar = (
    <div className="flex h-full flex-col bg-[#121721]">
      <div className="flex items-center justify-between gap-2 border-b border-[#232B3A] px-3.5 py-3">
        <span className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-300">
          <History className="h-3.5 w-3.5 text-[#38BDF8]" />
          Conversations
        </span>
        <Button
          variant="secondary"
          size="sm"
          disabled={submitting}
          icon={<MessageSquarePlus className="h-3.5 w-3.5" />}
          onClick={handleNewConversation}
        >
          New
        </Button>
      </div>

      <div className="flex-1 space-y-1 overflow-y-auto p-2.5">
        {conversationsError && <ToastBanner tone="error" message={conversationsError} />}
        {conversationsLoading ? (
          <p className="py-6 text-center text-xs text-slate-500">Loading history...</p>
        ) : conversations.length === 0 ? (
          <p className="px-2 py-6 text-center text-xs text-slate-500">
            No conversations saved yet in this workspace.
          </p>
        ) : (
          conversations.map((conv) => {
            const isActive = conv.id === activeConversationId;
            return (
              <button
                key={conv.id}
                type="button"
                disabled={submitting}
                onClick={() => void handleSelectConversation(conv.id)}
                className={`w-full rounded-md border px-2.5 py-2 text-left transition-colors ${
                  isActive
                    ? "border-[#3B82F6]/50 bg-[#181F2C] text-slate-100"
                    : "border-transparent text-slate-300 hover:bg-[#181F2C]/60"
                }`}
              >
                <p className="truncate text-xs font-medium">{conv.title}</p>
                <p className="mt-0.5 font-mono text-[10px] text-slate-500">
                  {new Date(conv.updated_at).toLocaleString()}
                </p>
              </button>
            );
          })
        )}
      </div>
    </div>
  );

  return (
    <div className="-mx-4 -my-6 flex h-[calc(100vh-3.5rem)] overflow-hidden sm:-mx-6">
      {/* Left Conversation History Panel (desktop) */}
      <aside className="hidden w-60 shrink-0 border-r border-[#232B3A] lg:block">
        {historySidebar}
      </aside>

      {/* Mobile Conversation Drawer */}
      {mobileHistoryOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden" role="dialog" aria-modal="true">
          <div
            className="fixed inset-0 bg-black/70"
            onClick={() => setMobileHistoryOpen(false)}
          />
          <div className="relative z-50 w-72 max-w-[85vw] border-r border-[#232B3A]">
            {historySidebar}
          </div>
        </div>
      )}

      {/* Center Research Chat Workspace */}
      <section className="flex min-w-0 flex-1 flex-col bg-[#0B0E14]">
        {/* Top Research Controls Bar */}
        <div className="border-b border-[#232B3A] bg-[#121721]/80 px-4 py-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <Button
                variant="ghost"
                size="sm"
                className="lg:hidden"
                icon={<History className="h-3.5 w-3.5" />}
                onClick={() => setMobileHistoryOpen(true)}
              >
                History ({conversations.length})
              </Button>

              {/* Paper Scope selector */}
              <div className="relative">
                <Button
                  variant={selectedPaperIds.length > 0 ? "primary" : "secondary"}
                  size="sm"
                  icon={<BookOpen className="h-3.5 w-3.5" />}
                  onClick={() => setShowScopePicker((prev) => !prev)}
                >
                  {selectedPaperIds.length > 0
                    ? `Scoped (${selectedPaperIds.length} papers)`
                    : `All Papers (${completedPapers.length})`}
                </Button>

                {showScopePicker && (
                  <div className="absolute left-0 top-10 z-30 w-72 rounded-md border border-[#232B3A] bg-[#121721] p-3 shadow-2xl">
                    <div className="mb-2 flex items-center justify-between">
                      <span className="text-xs font-semibold text-slate-200">
                        Restrict Retrieval Scope
                      </span>
                      <button
                        type="button"
                        onClick={() => setShowScopePicker(false)}
                        className="text-slate-400 hover:text-slate-100"
                      >
                        <X className="h-3.5 w-3.5" />
                      </button>
                    </div>
                    <button
                      type="button"
                      onClick={() => setSelectedPaperIds([])}
                      className="mb-2 text-[11px] font-medium text-[#38BDF8] hover:underline"
                    >
                      Use all workspace papers
                    </button>
                    <div className="max-h-48 space-y-1.5 overflow-y-auto">
                      {completedPapers.map((p) => (
                        <label
                          key={p.id}
                          className="flex cursor-pointer items-start gap-2 rounded px-1.5 py-1 text-xs text-slate-300 hover:bg-[#181F2C]"
                        >
                          <input
                            type="checkbox"
                            checked={selectedPaperIds.includes(p.id)}
                            onChange={() => togglePaperScope(p.id)}
                            className="mt-0.5 rounded border-[#232B3A] bg-[#0B0E14]"
                          />
                          <span className="line-clamp-2">{p.title || p.original_filename}</span>
                        </label>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              {/* Multi-hop toggle + hops */}
              <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-[#232B3A] bg-[#0B0E14] px-2.5 py-1 text-xs text-slate-300">
                <input
                  type="checkbox"
                  checked={enableMultiHop}
                  onChange={(e) => setEnableMultiHop(e.target.checked)}
                />
                <span>Multi-Hop</span>
              </label>

              {enableMultiHop && (
                <select
                  aria-label="Maximum retrieval hops"
                  value={maxHops}
                  onChange={(e) => setMaxHops(Math.min(2, Math.max(1, Number(e.target.value))))}
                  className="h-7 rounded-md border border-[#232B3A] bg-[#0B0E14] px-2 font-mono text-xs text-slate-200 focus:border-[#3B82F6] focus:outline-none"
                >
                  <option value={1}>1 hop</option>
                  <option value={2}>2 hops (max)</option>
                </select>
              )}

              {/* Evidence-Only toggle */}
              <label
                className={`inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs ${
                  forceEvidenceOnly
                    ? "border-[#10B981]/50 bg-[#10B981]/10 text-[#6EE7B7]"
                    : "border-[#232B3A] bg-[#0B0E14] text-slate-300"
                }`}
              >
                <input
                  type="checkbox"
                  checked={forceEvidenceOnly}
                  onChange={(e) => setForceEvidenceOnly(e.target.checked)}
                />
                <span>Evidence-Only</span>
              </label>

              {/* Reranker & Transport */}
              <label className="hidden cursor-pointer items-center gap-1.5 rounded-md border border-[#232B3A] bg-[#0B0E14] px-2.5 py-1 text-xs text-slate-300 sm:inline-flex">
                <input
                  type="checkbox"
                  checked={useReranker}
                  onChange={(e) => setUseReranker(e.target.checked)}
                />
                <span>Reranker</span>
              </label>

              <label
                title="Stream SSE events vs single JSON response"
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-[#232B3A] bg-[#0B0E14] px-2.5 py-1 text-xs text-slate-300"
              >
                <input
                  type="checkbox"
                  checked={useStreaming}
                  onChange={(e) => setUseStreaming(e.target.checked)}
                />
                <Settings2 className="h-3 w-3 text-[#38BDF8]" />
                <span>Stream</span>
              </label>
            </div>

            <Button
              variant="secondary"
              size="sm"
              className="xl:hidden"
              icon={<FileSearch className="h-3.5 w-3.5" />}
              onClick={() => setMobileEvidenceOpen(true)}
            >
              Evidence ({activeEvidence.length})
            </Button>
          </div>
        </div>

        {/* Workspace unindexed notice */}
        {completedPapers.length === 0 ? (
          <div className="p-6">
            <ToastBanner
              tone="warning"
              title="No completed papers in this workspace"
              message="Upload at least one scientific PDF and run workspace indexing in Library before asking research questions."
              action={
                <Link to="/library">
                  <Button variant="primary" size="sm">
                    Open Library
                  </Button>
                </Link>
              }
            />
          </div>
        ) : (
          !indexStatus?.vector_index_ready && (
            <div className="px-4 pt-3">
              <ToastBanner
                tone="warning"
                title="Vector index is pending"
                message="Dense FAISS embeddings have not been built yet (sparse BM25 may still run if chunks exist). Index the workspace in Library for full hybrid retrieval."
                action={
                  <Link to="/library">
                    <Button variant="secondary" size="sm">
                      Go to Library
                    </Button>
                  </Link>
                }
              />
            </div>
          )
        )}

        {/* Messages timeline */}
        <div className="flex-1 space-y-5 overflow-y-auto px-4 py-5 sm:px-6">
          {loadingMessages ? (
            <p className="py-12 text-center text-xs text-slate-400">
              Loading conversation messages...
            </p>
          ) : turns.length === 0 ? (
            <div className="mx-auto max-w-xl py-14 text-center">
              <h2 className="text-base font-semibold text-slate-100">
                Evidence-Grounded Research QA
              </h2>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-400">
                Ask technical questions across{" "}
                <span className="text-slate-200">{selectedWorkspace.name}</span>. Answers cite
                verified paper page ranges inline, surface incomplete multi-hop evidence openly,
                and abstain when retrieved passages cannot support a claim.
              </p>
            </div>
          ) : (
            turns.map((turn) => {
              if (turn.role === "user") {
                return (
                  <div key={turn.localId} className="ml-auto max-w-2xl">
                    <div className="rounded-lg border border-[#232B3A] bg-[#181F2C] px-4 py-2.5 text-sm text-slate-100">
                      <p className="mb-1 font-mono text-[10px] uppercase tracking-wider text-slate-400">
                        Research Query
                      </p>
                      <p className="whitespace-pre-wrap">{turn.content}</p>
                    </div>
                  </div>
                );
              }

              const isAbstained = turn.mode === "abstained" || Boolean(turn.abstentionReason);
              const isPartial = turn.coverageStatus === "partial";
              const isInspected = turn.localId === inspectedTurnId;

              return (
                <div
                  key={turn.localId}
                  onClick={() => setInspectedTurnId(turn.localId)}
                  className={`rounded-lg border bg-[#121721] p-4 transition-colors ${
                    isInspected ? "border-[#3B82F6]/45" : "border-[#232B3A]"
                  }`}
                >
                  {/* Assistant turn metadata header */}
                  <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-[#232B3A] pb-2.5">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <Badge
                        tone={
                          turn.streaming
                            ? "accent"
                            : turn.mode === "grounded_llm"
                            ? "success"
                            : turn.mode === "evidence_only"
                            ? "accent"
                            : isAbstained
                            ? "warning"
                            : turn.mode === "error"
                            ? "danger"
                            : "neutral"
                        }
                        mono
                      >
                        {turn.streaming ? "Streaming..." : turn.mode}
                      </Badge>
                      {turn.providerUsed !== "pending" && (
                        <Badge tone="neutral" mono>
                          {turn.providerUsed}
                          {turn.modelUsed ? `:${turn.modelUsed}` : ""}
                        </Badge>
                      )}
                      {turn.coverageStatus && !turn.streaming && (
                        <Badge
                          tone={
                            turn.coverageStatus === "complete"
                              ? "success"
                              : turn.coverageStatus === "partial"
                              ? "warning"
                              : "danger"
                          }
                          mono
                        >
                          coverage:{turn.coverageStatus}
                        </Badge>
                      )}
                      {turn.multiHopUsed && (
                        <Badge tone="accent" mono>
                          Multi-Hop
                        </Badge>
                      )}
                      {turn.citationsValid === false && !turn.streaming && (
                        <Badge tone="danger" mono>
                          <ShieldAlert className="h-3 w-3" />
                          Citation Flag
                        </Badge>
                      )}
                    </div>

                    {(turn.evidence.length > 0 ||
                      turn.verifiedCitations.length > 0 ||
                      (turn.trace.candidates?.length ?? 0) > 0) && (
                      <Button
                        variant="ghost"
                        size="sm"
                        icon={<FileSearch className="h-3.5 w-3.5" />}
                        onClick={(e) => {
                          e.stopPropagation();
                          setInspectedTurnId(turn.localId);
                          setSelectedCitation(null);
                          setMobileEvidenceOpen(true);
                        }}
                      >
                        {turn.isHistorical && turn.evidence.length === 0
                          ? `Inspect Saved Citations (${turn.verifiedCitations.length})`
                          : `Inspect Context (${turn.evidence.length} · ${turn.verifiedCitations.length} cited)`}
                      </Button>
                    )}
                  </div>

                  {/* Settings used strip */}
                  {turn.settingsUsed && (
                    <p className="mb-2.5 font-mono text-[10px] text-slate-500">
                      Settings: {turn.settingsUsed.transport} · scope=
                      {turn.settingsUsed.paperScopeCount
                        ? `${turn.settingsUsed.paperScopeCount} paper(s)`
                        : "all"}
                      {" · "}
                      {turn.settingsUsed.multiHop
                        ? `multi-hop(max ${turn.settingsUsed.maxHops})`
                        : "single-hop"}
                      {" · "}
                      {turn.settingsUsed.useReranker ? "reranker" : "no-reranker"}
                      {turn.settingsUsed.evidenceOnly ? " · evidence-only" : ""}
                    </p>
                  )}

                  {/* Fallback / Abstention / Partial Coverage notices */}
                  {turn.fallbackReason && (
                    <ToastBanner
                      tone="info"
                      message={`Mode fallback: ${turn.fallbackReason}`}
                      className="mb-3"
                    />
                  )}

                  {isAbstained && (
                    <ToastBanner
                      tone="warning"
                      title="Abstention — Insufficient Verified Evidence"
                      message={
                        turn.abstentionReason ||
                        "Indexed passages did not contain sufficient verified evidence to answer reliably."
                      }
                      className="mb-3"
                    />
                  )}

                  {isPartial && !isAbstained && (
                    <ToastBanner
                      tone="warning"
                      title="Incomplete Multi-Hop Evidence"
                      message={
                        Array.isArray(turn.trace.missing_hops) && turn.trace.missing_hops.length > 0
                          ? `Only partial evidence could be verified: ${turn.trace.missing_hops.join("; ")}`
                          : "Only part of the multi-hop question could be established from retrieved passages."
                      }
                      className="mb-3"
                    />
                  )}

                  {turn.interrupted && (
                    <div className="mb-2 inline-flex items-center gap-1.5 rounded border border-[#F59E0B]/40 bg-[#F59E0B]/10 px-2 py-1 font-mono text-[11px] text-[#FCD34D]">
                      <AlertTriangle className="h-3 w-3" />
                      Stream interrupted before completion
                    </div>
                  )}

                  {/* Markdown + Clickable Citations */}
                  {turn.content ? (
                    <CitationMarkdown
                      content={turn.content}
                      verifiedCitations={turn.verifiedCitations}
                      invalidCitations={turn.invalidCitations}
                      selectedChunkId={selectedCitation?.chunk_id}
                      onSelectCitation={(cit) => void handleSelectCitation(turn.localId, cit)}
                    />
                  ) : (
                    <p className="font-mono text-xs text-slate-400">
                      Retrieving passages and verifying evidence...
                    </p>
                  )}

                  {/* Technical Trace Accordion (collapsed by default) */}
                  {!turn.streaming && turn.mode !== "error" && (
                    <TraceAccordion
                      rawQuery={turn.rawQuery}
                      rewrittenQuery={turn.rewrittenQuery || turn.rawQuery}
                      rewriteMethod={turn.rewriteMethod || "none"}
                      mode={turn.mode}
                      providerUsed={turn.providerUsed}
                      modelUsed={turn.modelUsed || "—"}
                      fallbackReason={turn.fallbackReason}
                      coverageStatus={turn.coverageStatus || "complete"}
                      multiHopUsed={Boolean(turn.multiHopUsed)}
                      citationsValid={turn.citationsValid}
                      trace={turn.trace}
                    />
                  )}
                </div>
              );
            })
          )}
        </div>

        {/* Stream Error Banner + Sync Fallback Retry */}
        {chatError && (
          <div className="px-4 pb-2">
            <ToastBanner
              tone="error"
              title="Query request error"
              message={chatError.message}
              onDismiss={() => setChatError(null)}
              action={
                chatError.canRetrySync && chatError.failedQuery ? (
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => void executeQuery(chatError.failedQuery!, "sync")}
                  >
                    Retry with Sync QA
                  </Button>
                ) : undefined
              }
            />
          </div>
        )}

        {/* Composer */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void executeQuery(query);
          }}
          className="border-t border-[#232B3A] bg-[#121721] px-4 py-3"
        >
          <div className="flex items-end gap-2">
            <textarea
              rows={2}
              value={query}
              disabled={submitting || completedPapers.length === 0}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void executeQuery(query);
                }
              }}
              placeholder={
                completedPapers.length === 0
                  ? "Ingest and index papers in Library first..."
                  : "Ask a cross-paper research question... (Enter to send, Shift+Enter for newline)"
              }
              className="min-h-[44px] max-h-36 flex-1 resize-none rounded-md border border-[#232B3A] bg-[#0B0E14] px-3 py-2 text-sm text-slate-100 placeholder:text-slate-500 focus:border-[#3B82F6] focus:outline-none disabled:opacity-50"
            />
            {submitting ? (
              <Button
                type="button"
                variant="danger"
                onClick={handleStopStream}
                icon={<Square className="h-3.5 w-3.5" />}
              >
                Stop
              </Button>
            ) : (
              <Button
                type="submit"
                variant="primary"
                disabled={!query.trim() || completedPapers.length === 0}
                icon={<Send className="h-3.5 w-3.5" />}
              >
                Ask
              </Button>
            )}
          </div>
        </form>
      </section>

      {/* Right Contextual Evidence Inspector (desktop xl+) */}
      <aside className="hidden w-96 shrink-0 border-l border-[#232B3A] xl:block">
        <EvidencePanel
          evidence={activeEvidence}
          verifiedCitations={activeTurn?.verifiedCitations ?? []}
          invalidCitations={activeTurn?.invalidCitations ?? []}
          citationsValid={activeTurn?.citationsValid}
          traceCandidates={activeTurn?.trace?.candidates ?? []}
          isHistorical={Boolean(activeTurn?.isHistorical)}
          selectedCitation={selectedCitation}
          fetchedChunk={fetchedChunk}
          fetchingChunk={fetchingChunk}
          fetchChunkError={fetchChunkError}
          onSelectCitation={(cit) => {
            if (activeTurn) void handleSelectCitation(activeTurn.localId, cit);
          }}
          onClearSelection={() => {
            setSelectedCitation(null);
            setFetchedChunk(null);
          }}
        />
      </aside>

      {/* Mobile / Tablet Evidence Drawer */}
      {mobileEvidenceOpen && (
        <div className="fixed inset-0 z-40 flex justify-end xl:hidden" role="dialog" aria-modal="true">
          <div
            className="fixed inset-0 bg-black/70"
            onClick={() => setMobileEvidenceOpen(false)}
          />
          <div className="relative z-50 w-96 max-w-[90vw] border-l border-[#232B3A]">
            <EvidencePanel
              evidence={activeEvidence}
              verifiedCitations={activeTurn?.verifiedCitations ?? []}
              invalidCitations={activeTurn?.invalidCitations ?? []}
              citationsValid={activeTurn?.citationsValid}
              traceCandidates={activeTurn?.trace?.candidates ?? []}
              isHistorical={Boolean(activeTurn?.isHistorical)}
              selectedCitation={selectedCitation}
              fetchedChunk={fetchedChunk}
              fetchingChunk={fetchingChunk}
              fetchChunkError={fetchChunkError}
              onSelectCitation={(cit) => {
                if (activeTurn) void handleSelectCitation(activeTurn.localId, cit);
              }}
              onClearSelection={() => {
                setSelectedCitation(null);
                setFetchedChunk(null);
              }}
              onCloseMobile={() => setMobileEvidenceOpen(false)}
            />
          </div>
        </div>
      )}
    </div>
  );
}
