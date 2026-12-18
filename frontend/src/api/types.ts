/** Exact TypeScript interfaces aligned with ScholarGPT FastAPI Pydantic schemas. */

export interface HealthResponse {
  status: string;
  app_name: string;
  version: string;
  database_ok: boolean;
  max_upload_mb: number;
  max_pages_per_pdf: number;
}

export interface WorkspaceCreateRequest {
  name: string;
  description?: string | null;
}

export interface WorkspaceResponse {
  id: string;
  name: string;
  description: string | null;
  paper_count: number;
  created_at: string;
  updated_at: string;
}

export interface IngestionEventResponse {
  id: string;
  stage: string;
  status: string;
  detail: string | null;
  created_at: string;
}

export interface PaperResponse {
  id: string;
  workspace_id: string;
  original_filename: string;
  stored_filename: string;
  sha256: string;
  title: string | null;
  authors: string[];
  page_count: number;
  file_size_bytes: number;
  status: string;
  error_message: string | null;
  injection_flagged: boolean;
  injection_summary: Record<string, unknown>;
  chunk_count: number;
  created_at: string;
  updated_at: string;
}

export interface PaperDetailResponse extends PaperResponse {
  events: IngestionEventResponse[];
}

export interface ChunkResponse {
  id: string;
  paper_id: string;
  workspace_id: string;
  chunk_index: number;
  section: string;
  page_start: number;
  page_end: number;
  char_count: number;
  token_estimate: number;
  text: string;
  injection_flagged: boolean;
  injection_findings: Array<Record<string, unknown>>;
  created_at: string;
}

export interface DeleteDocumentResponse {
  deleted: boolean;
  paper_id: string;
  workspace_id: string;
  kg_cleanup?: {
    removed_nodes: number;
    removed_edges: number;
  };
  removed_contradiction_reports?: number;
}

export interface IndexPaperStatusResponse {
  paper_id: string;
  paper_title: string | null;
  original_filename: string;
  status: string;
  indexed_chunk_count: number;
  embedding_model: string;
  vector_dim: number;
  error_message: string | null;
  indexed_at: string | null;
}

export interface WorkspaceIndexStatusResponse {
  workspace_id: string;
  vector_index_ready: boolean;
  total_vectors: number;
  vector_dim: number;
  embedding_model: string;
  last_added_vectors: number;
  papers: IndexPaperStatusResponse[];
}

export interface BackendDomainErrorBody {
  error?: {
    code?: string;
    message?: string;
    existing_paper_id?: string;
  };
  detail?: string | Array<{ msg?: string; loc?: Array<string | number> }>;
}

// ---------------------------------------------------------------------------
// Phase 2B — Grounded QA, Multi-Hop Trace, Streaming SSE & Conversations
// ---------------------------------------------------------------------------

export interface QARequest {
  query: string;
  conversation_id?: string | null;
  paper_ids?: string[] | null;
  top_k?: number | null;
  use_reranker?: boolean;
  force_evidence_only?: boolean;
  enable_multi_hop?: boolean | null;
  max_hops?: number | null;
}

export interface VerifiedCitationSchema {
  raw_citation: string;
  paper_id: string;
  paper_title: string;
  page_start: number;
  page_end: number;
  chunk_id: string;
  section: string;
}

export interface InvalidCitationSchema {
  raw_citation: string;
  reason: string;
}

export interface ContextEvidenceSchema {
  source_id: string;
  chunk_id: string;
  paper_id: string;
  paper_title: string;
  section: string;
  page_start: number;
  page_end: number;
  text: string;
  injection_flagged: boolean;
  rrf_score: number;
  rerank_score: number | null;
  hop_number: number;
  hop_numbers: number[];
  subquery: string | null;
  matched_subqueries: string[];
}

export interface TraceCandidateSummary {
  chunk_id: string;
  paper_id: string;
  paper_title: string;
  section: string;
  page_start: number;
  page_end: number;
  dense_rank?: number | null;
  dense_score?: number | null;
  sparse_rank?: number | null;
  sparse_score?: number | null;
  rrf_score?: number;
  fused_rank?: number | null;
  rerank_score?: number | null;
  rerank_rank?: number | null;
  hop_number?: number;
  hop_numbers?: number[];
  subquery?: string | null;
  matched_subqueries?: string[];
}

export interface SubqueryTraceEntry {
  hop: number;
  subquery: string;
  dense_hits?: number;
  sparse_hits?: number;
  fused_candidates?: number;
  reranked?: boolean;
  selected_chunk_ids?: string[];
}

export interface QATraceData {
  multi_hop_used?: boolean;
  hops_executed?: number;
  subqueries?: string[];
  subquery_traces?: SubqueryTraceEntry[];
  bridge_source?: string | null;
  coverage_status?: string;
  missing_hops?: string[];
  abstention_reason?: string | null;
  rerank_model?: string | null;
  context_tokens?: number;
  dropped_duplicates?: number;
  dropped_budget?: number;
  candidates?: TraceCandidateSummary[];
  [key: string]: unknown;
}

export interface QAResponse {
  conversation_id: string;
  raw_query: string;
  rewritten_query: string;
  rewrite_method: string;
  answer: string;
  mode: string;
  provider_used: string;
  model_used: string;
  fallback_reason: string | null;
  abstention_reason: string | null;
  multi_hop_used: boolean;
  coverage_status: string;
  citations_valid: boolean;
  verified_citations: VerifiedCitationSchema[];
  invalid_citations: InvalidCitationSchema[];
  evidence: ContextEvidenceSchema[];
  trace: QATraceData;
}

export interface QASseTraceEvent {
  conversation_id: string;
  rewritten_query: string;
  rewrite_method: string;
  multi_hop_used: boolean;
  coverage_status: string;
  trace: QATraceData;
}

export interface QASseTokenEvent {
  text: string;
}

export interface QASseDoneEvent {
  conversation_id: string;
  mode: string;
  provider_used: string;
  model_used: string;
  fallback_reason: string | null;
  abstention_reason: string | null;
  multi_hop_used: boolean;
  coverage_status: string;
  citations_valid?: boolean;
  answer: string;
  verified_citations: VerifiedCitationSchema[];
  invalid_citations: InvalidCitationSchema[];
  evidence?: ContextEvidenceSchema[];
}

export interface ConversationSummarySchema {
  id: string;
  workspace_id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface ConversationMessageSchema {
  id: string;
  conversation_id: string;
  role: "user" | "assistant" | string;
  raw_query: string | null;
  rewritten_query: string | null;
  content: string;
  provider_used: string;
  mode: string;
  citations: VerifiedCitationSchema[];
  trace: QATraceData;
  created_at: string;
}

export interface ConversationDetailSchema extends ConversationSummarySchema {
  messages: ConversationMessageSchema[];
}

// ---------------------------------------------------------------------------
// Phase 2C — Research Paper Comparison & Contradiction Discovery
// ---------------------------------------------------------------------------

export interface ComparisonRequest {
  paper_ids: string[];
  dimensions?: string[] | null;
  per_paper_top_k?: number;
  use_reranker?: boolean;
  force_evidence_only?: boolean;
}

export interface ComparedPaperMetadataSchema {
  paper_id: string;
  paper_title: string;
  paper_filename: string;
  page_count: number;
}

export interface PaperDimensionEvidenceSchema {
  paper_id: string;
  paper_title: string;
  paper_filename: string;
  status: "supported" | "not_reported" | string;
  summary: string;
  missing_reason: string | null;
  verified_citations: VerifiedCitationSchema[];
  invalid_citations: InvalidCitationSchema[];
  evidence: ContextEvidenceSchema[];
}

export interface ComparisonDimensionSchema {
  dimension_key: string;
  dimension_label: string;
  status: "supported" | "partial" | "not_reported" | string;
  paper_findings: PaperDimensionEvidenceSchema[];
  comparative_analysis: string;
  comparative_verified_citations: VerifiedCitationSchema[];
  comparative_invalid_citations: InvalidCitationSchema[];
}

export interface ComparisonSummarySchema {
  comparison_id: string;
  workspace_id: string;
  paper_ids: string[];
  dimensions: string[];
  mode: string;
  provider_used: string;
  model_used: string;
  created_at: string;
}

export interface ComparisonCoverageSummary {
  total_dimensions?: number;
  supported_dimensions?: number;
  partial_dimensions?: number;
  not_reported_dimensions?: number;
  total_verified_citations?: number;
  total_invalid_citations?: number;
  [key: string]: unknown;
}

export interface ComparisonResponse {
  comparison_id: string;
  workspace_id: string;
  created_at: string;
  papers: ComparedPaperMetadataSchema[];
  dimensions: ComparisonDimensionSchema[];
  mode: string;
  provider_used: string;
  model_used: string;
  fallback_reason: string | null;
  citations_valid: boolean;
  cross_paper_attribution_valid: boolean;
  coverage_summary: ComparisonCoverageSummary;
  trace: Record<string, unknown>;
}

export type ContradictionClassification =
  | "direct_contradiction"
  | "contextual_disagreement"
  | "methodological_disagreement"
  | "apparent_contradiction"
  | "insufficient_evidence";

export interface ContradictionDiscoveryRequest {
  paper_ids?: string[] | null;
  max_candidates?: number;
  classification_filter?: ContradictionClassification[] | null;
  use_reranker?: boolean;
  force_evidence_only?: boolean;
}

export interface ContradictionEvidenceItemSchema {
  paper_id: string;
  paper_title: string;
  paper_filename: string;
  page_start: number;
  page_end: number;
  section: string | null;
  chunk_id: string;
  excerpt: string;
  citation: string;
}

export interface ContradictionPaperClaimSchema {
  paper_id: string;
  paper_title: string;
  paper_filename: string;
  claim: string;
  polarity: string;
  datasets: string[];
  methods: string[];
  metrics: string[];
  assumptions: string[];
  citations_valid: boolean;
  claims_supported: boolean;
  verified_citations: VerifiedCitationSchema[];
  invalid_citations: InvalidCitationSchema[];
  evidence: ContradictionEvidenceItemSchema[];
}

export interface ContradictionCandidateSchema {
  candidate_id: string;
  report_id?: string | null;
  created_at?: string | null;
  topic: string;
  classification: ContradictionClassification | string;
  confidence: number;
  confidence_level: "high" | "medium" | "low" | string;
  confidence_methodology: string;
  explanation: string;
  missing_information: string[];
  differences: Record<string, string[]>;
  shared_anchors: Record<string, string[]>;
  guardrail_notes: string[];
  paper_attribution_valid: boolean;
  paper_a: ContradictionPaperClaimSchema;
  paper_b: ContradictionPaperClaimSchema;
}

export interface ContradictionReportSummarySchema {
  id: string;
  workspace_id: string;
  paper_ids: string[];
  candidate_count: number;
  mode: string;
  provider_used: string;
  model_used: string;
  created_at: string;
}

export interface ContradictionDiscoveryResponse {
  report_id: string;
  workspace_id: string;
  created_at: string | null;
  analyzed_papers: ComparedPaperMetadataSchema[];
  candidate_count: number;
  classification_counts: Record<string, number>;
  candidates: ContradictionCandidateSchema[];
  mode: string;
  provider_used: string;
  model_used: string;
  fallback_reason: string | null;
  citations_valid: boolean;
  paper_attribution_valid: boolean;
  latency_ms: number;
}

// ---------------------------------------------------------------------------
// Phase 2D — Research Knowledge Graph
// ---------------------------------------------------------------------------

export interface KGProvenanceSchema {
  paper_id: string;
  paper_title: string;
  paper_filename: string;
  chunk_id: string;
  page_start: number;
  page_end: number;
  section: string | null;
  excerpt: string;
  citation: string;
}

export interface KGNodeSchema {
  id: string;
  workspace_id: string;
  entity_type: string;
  canonical_key: string;
  label: string;
  aliases: string[];
  description: string | null;
  paper_id: string | null;
  provenance: KGProvenanceSchema[];
  metadata: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

export interface KGEdgeSchema {
  id: string;
  workspace_id: string;
  source_node_id: string;
  target_node_id: string;
  relation_type: string;
  confidence: number;
  extraction_method: string;
  rationale: string;
  provenance: KGProvenanceSchema[];
  supporting_paper_ids: string[];
  created_at: string;
  updated_at: string;
}

export interface KGBuildRequest {
  paper_ids?: string[] | null;
  rebuild?: boolean;
  include_contradictions?: boolean;
}

export interface KGStatsResponse {
  workspace_id: string;
  node_count: number;
  edge_count: number;
  nodes_by_type: Record<string, number>;
  edges_by_type: Record<string, number>;
  node_provenance_completeness: number;
  edge_provenance_completeness: number;
}

export interface KGNeighborhoodResponse {
  workspace_id: string;
  center_node: KGNodeSchema;
  hops: number;
  nodes: KGNodeSchema[];
  edges: KGEdgeSchema[];
}

export interface KGPathStepSchema {
  from_node: KGNodeSchema;
  to_node: KGNodeSchema;
  edge: KGEdgeSchema | Record<string, unknown>;
}

export interface KGPathSchema {
  length: number;
  steps: KGPathStepSchema[];
}

export interface KGPaperConnectionsResponse {
  workspace_id: string;
  paper_a: KGNodeSchema;
  paper_b: KGNodeSchema;
  shared_entities: KGNodeSchema[];
  paths: KGPathSchema[];
}

export interface KGEdgeEvidenceResponse {
  edge: KGEdgeSchema;
  source_node: KGNodeSchema | null;
  target_node: KGNodeSchema | null;
}

// ---------------------------------------------------------------------------
// Phase 2D — RAG Evaluation Lab (Workspace SQLite Runs & Read-Only Artifacts)
// ---------------------------------------------------------------------------

export interface WorkspaceEvalRunSchema {
  id: string;
  workspace_id: string;
  dataset_name: string;
  dataset_version: string;
  split: string;
  summary: Record<string, unknown>;
  created_at: string;
}

export interface EvalArtifactMetadata {
  artifact_id: string;
  phase: string;
  eval_type: string;
  title: string;
  relative_path: string;
  available: boolean;
  file_size_bytes: number;
  dataset_name: string | null;
  dataset_version: string | null;
  split: string;
  run_id: string | null;
  timestamp_utc: string | null;
  caveats: string[];
}

export interface EvalArtifactResponse {
  metadata: EvalArtifactMetadata;
  data: Record<string, unknown>;
}
