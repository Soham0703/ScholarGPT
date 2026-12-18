import { apiClient } from "./client";
import type {
  ChunkResponse,
  ComparisonRequest,
  ComparisonResponse,
  ComparisonSummarySchema,
  ContradictionCandidateSchema,
  ContradictionDiscoveryRequest,
  ContradictionDiscoveryResponse,
  ContradictionReportSummarySchema,
  ConversationDetailSchema,
  ConversationSummarySchema,
  DeleteDocumentResponse,
  EvalArtifactMetadata,
  EvalArtifactResponse,
  HealthResponse,
  KGBuildRequest,
  KGEdgeEvidenceResponse,
  KGEdgeSchema,
  KGNeighborhoodResponse,
  KGNodeSchema,
  KGPaperConnectionsResponse,
  KGStatsResponse,
  PaperDetailResponse,
  PaperResponse,
  QARequest,
  QAResponse,
  WorkspaceCreateRequest,
  WorkspaceEvalRunSchema,
  WorkspaceIndexStatusResponse,
  WorkspaceResponse,
} from "./types";

export const api = {
  // System health
  getHealth(signal?: AbortSignal): Promise<HealthResponse> {
    return apiClient.get<HealthResponse>("/api/health", signal);
  },

  // Workspaces
  listWorkspaces(signal?: AbortSignal): Promise<WorkspaceResponse[]> {
    return apiClient.get<WorkspaceResponse[]>("/api/workspaces", signal);
  },

  createWorkspace(payload: WorkspaceCreateRequest): Promise<WorkspaceResponse> {
    return apiClient.post<WorkspaceResponse>("/api/workspaces", payload);
  },

  getWorkspace(workspaceId: string, signal?: AbortSignal): Promise<WorkspaceResponse> {
    return apiClient.get<WorkspaceResponse>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}`,
      signal
    );
  },

  // Documents & Chunks
  listDocuments(workspaceId: string, signal?: AbortSignal): Promise<PaperResponse[]> {
    return apiClient.get<PaperResponse[]>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/documents`,
      signal
    );
  },

  uploadDocument(workspaceId: string, file: File): Promise<PaperResponse> {
    const formData = new FormData();
    formData.append("file", file);
    return apiClient.upload<PaperResponse>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/documents`,
      formData
    );
  },

  getDocumentDetail(
    workspaceId: string,
    paperId: string,
    signal?: AbortSignal
  ): Promise<PaperDetailResponse> {
    return apiClient.get<PaperDetailResponse>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/documents/${encodeURIComponent(paperId)}`,
      signal
    );
  },

  listDocumentChunks(
    workspaceId: string,
    paperId: string,
    signal?: AbortSignal
  ): Promise<ChunkResponse[]> {
    return apiClient.get<ChunkResponse[]>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/documents/${encodeURIComponent(paperId)}/chunks`,
      signal
    );
  },

  deleteDocument(workspaceId: string, paperId: string): Promise<DeleteDocumentResponse> {
    return apiClient.delete<DeleteDocumentResponse>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/documents/${encodeURIComponent(paperId)}`
    );
  },

  // Workspace Indexing
  getIndexStatus(
    workspaceId: string,
    signal?: AbortSignal
  ): Promise<WorkspaceIndexStatusResponse> {
    return apiClient.get<WorkspaceIndexStatusResponse>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/index/status`,
      signal
    );
  },

  indexWorkspace(
    workspaceId: string,
    opts?: { forceReindex?: boolean }
  ): Promise<WorkspaceIndexStatusResponse> {
    return apiClient.post<WorkspaceIndexStatusResponse>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/index`,
      { force_reindex: Boolean(opts?.forceReindex) }
    );
  },

  // Grounded QA & Conversations
  askQuestion(
    workspaceId: string,
    payload: QARequest,
    signal?: AbortSignal
  ): Promise<QAResponse> {
    return apiClient.post<QAResponse>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/qa`,
      payload,
      signal
    );
  },

  listConversations(
    workspaceId: string,
    signal?: AbortSignal
  ): Promise<ConversationSummarySchema[]> {
    return apiClient.get<ConversationSummarySchema[]>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/conversations`,
      signal
    );
  },

  getConversation(
    workspaceId: string,
    conversationId: string,
    signal?: AbortSignal
  ): Promise<ConversationDetailSchema> {
    return apiClient.get<ConversationDetailSchema>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/conversations/${encodeURIComponent(conversationId)}`,
      signal
    );
  },

  // Research Paper Comparison
  comparePapers(
    workspaceId: string,
    payload: ComparisonRequest,
    signal?: AbortSignal
  ): Promise<ComparisonResponse> {
    return apiClient.post<ComparisonResponse>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/compare`,
      payload,
      signal
    );
  },

  listComparisons(
    workspaceId: string,
    signal?: AbortSignal
  ): Promise<ComparisonSummarySchema[]> {
    return apiClient.get<ComparisonSummarySchema[]>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/comparisons`,
      signal
    );
  },

  getComparison(
    workspaceId: string,
    comparisonId: string,
    signal?: AbortSignal
  ): Promise<ComparisonResponse> {
    return apiClient.get<ComparisonResponse>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/comparisons/${encodeURIComponent(comparisonId)}`,
      signal
    );
  },

  // Contradiction Discovery & Reports
  discoverContradictions(
    workspaceId: string,
    payload: ContradictionDiscoveryRequest = {},
    signal?: AbortSignal
  ): Promise<ContradictionDiscoveryResponse> {
    return apiClient.post<ContradictionDiscoveryResponse>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/contradictions/discover`,
      payload,
      signal
    );
  },

  listContradictionReports(
    workspaceId: string,
    limit = 50,
    signal?: AbortSignal
  ): Promise<ContradictionReportSummarySchema[]> {
    return apiClient.get<ContradictionReportSummarySchema[]>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/contradictions/reports?limit=${encodeURIComponent(String(limit))}`,
      signal
    );
  },

  getContradictionReport(
    workspaceId: string,
    reportId: string,
    signal?: AbortSignal
  ): Promise<ContradictionDiscoveryResponse> {
    return apiClient.get<ContradictionDiscoveryResponse>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/contradictions/reports/${encodeURIComponent(reportId)}`,
      signal
    );
  },

  listContradictionCandidates(
    workspaceId: string,
    params?: {
      classification?: string;
      confidence_level?: string;
      min_confidence?: number;
      paper_id?: string;
      limit?: number;
    },
    signal?: AbortSignal
  ): Promise<ContradictionCandidateSchema[]> {
    const sp = new URLSearchParams();
    if (params?.classification) sp.set("classification", params.classification);
    if (params?.confidence_level) sp.set("confidence_level", params.confidence_level);
    if (params?.min_confidence !== undefined) sp.set("min_confidence", String(params.min_confidence));
    if (params?.paper_id) sp.set("paper_id", params.paper_id);
    if (params?.limit !== undefined) sp.set("limit", String(params.limit));
    const qs = sp.toString();
    return apiClient.get<ContradictionCandidateSchema[]>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/contradictions/candidates${qs ? `?${qs}` : ""}`,
      signal
    );
  },

  getContradictionCandidate(
    workspaceId: string,
    candidateId: string,
    signal?: AbortSignal
  ): Promise<ContradictionCandidateSchema> {
    return apiClient.get<ContradictionCandidateSchema>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/contradictions/candidates/${encodeURIComponent(candidateId)}`,
      signal
    );
  },

  // Research Knowledge Graph
  buildKnowledgeGraph(
    workspaceId: string,
    payload: KGBuildRequest = {},
    signal?: AbortSignal
  ): Promise<KGStatsResponse> {
    return apiClient.post<KGStatsResponse>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/graph/build`,
      payload,
      signal
    );
  },

  getGraphStats(workspaceId: string, signal?: AbortSignal): Promise<KGStatsResponse> {
    return apiClient.get<KGStatsResponse>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/graph/stats`,
      signal
    );
  },

  listGraphNodes(
    workspaceId: string,
    params?: { entityType?: string; limit?: number },
    signal?: AbortSignal
  ): Promise<KGNodeSchema[]> {
    const sp = new URLSearchParams();
    if (params?.entityType) sp.set("entity_type", params.entityType);
    if (params?.limit !== undefined) sp.set("limit", String(params.limit));
    const qs = sp.toString();
    return apiClient.get<KGNodeSchema[]>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/graph/nodes${qs ? `?${qs}` : ""}`,
      signal
    );
  },

  listGraphEdges(
    workspaceId: string,
    params?: { relationType?: string; nodeId?: string; limit?: number },
    signal?: AbortSignal
  ): Promise<KGEdgeSchema[]> {
    const sp = new URLSearchParams();
    if (params?.relationType) sp.set("relation_type", params.relationType);
    if (params?.nodeId) sp.set("node_id", params.nodeId);
    if (params?.limit !== undefined) sp.set("limit", String(params.limit));
    const qs = sp.toString();
    return apiClient.get<KGEdgeSchema[]>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/graph/edges${qs ? `?${qs}` : ""}`,
      signal
    );
  },

  getGraphEdgeEvidence(
    workspaceId: string,
    edgeId: string,
    signal?: AbortSignal
  ): Promise<KGEdgeEvidenceResponse> {
    return apiClient.get<KGEdgeEvidenceResponse>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/graph/edges/${encodeURIComponent(edgeId)}/evidence`,
      signal
    );
  },

  getPaperNeighborhood(
    workspaceId: string,
    paperId: string,
    hops = 1,
    signal?: AbortSignal
  ): Promise<KGNeighborhoodResponse> {
    return apiClient.get<KGNeighborhoodResponse>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/graph/papers/${encodeURIComponent(paperId)}/neighborhood?hops=${encodeURIComponent(String(hops))}`,
      signal
    );
  },

  getPaperConnections(
    workspaceId: string,
    paperAId: string,
    paperBId: string,
    maxDepth = 3,
    signal?: AbortSignal
  ): Promise<KGPaperConnectionsResponse> {
    const sp = new URLSearchParams({
      paper_a_id: paperAId,
      paper_b_id: paperBId,
      max_depth: String(maxDepth),
    });
    return apiClient.get<KGPaperConnectionsResponse>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/graph/connections?${sp.toString()}`,
      signal
    );
  },

  // Evaluation Lab
  listWorkspaceEvalRuns(
    workspaceId: string,
    signal?: AbortSignal
  ): Promise<WorkspaceEvalRunSchema[]> {
    return apiClient.get<WorkspaceEvalRunSchema[]>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/eval/runs`,
      signal
    );
  },

  listEvalArtifacts(signal?: AbortSignal): Promise<EvalArtifactMetadata[]> {
    return apiClient.get<EvalArtifactMetadata[]>("/api/eval/artifacts", signal);
  },

  getEvalArtifact(artifactId: string, signal?: AbortSignal): Promise<EvalArtifactResponse> {
    return apiClient.get<EvalArtifactResponse>(
      `/api/eval/artifacts/${encodeURIComponent(artifactId)}`,
      signal
    );
  },
};
