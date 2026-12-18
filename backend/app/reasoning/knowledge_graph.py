"""Persistent, workspace-scoped, evidence-grounded Research Knowledge Graph."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import networkx as nx

from app.exceptions import InvalidDocumentError, NotFoundError
from app.ingestion.sanitizer import validate_identifier
from app.reasoning.comparison_service import _is_noisy_fragment, _split_sentences, _strip_table_blocks
from app.reasoning.multi_hop import is_reference_chunk, meaningful_terms
from app.storage.repositories import (
    ChunkRepository,
    ContradictionRepository,
    KnowledgeGraphRepository,
    PaperRepository,
    WorkspaceRepository,
)


logger = logging.getLogger(__name__)


ENTITY_TYPES: tuple[str, ...] = (
    "Paper",
    "ResearchConcept",
    "Method",
    "Model",
    "Dataset",
    "EvaluationMetric",
    "ResearchFinding",
    "Limitation",
)

RELATION_TYPES: tuple[str, ...] = (
    "PAPER_USES_METHOD",
    "PAPER_EVALUATES_ON",
    "PAPER_REPORTS_METRIC",
    "PAPER_PROPOSES_MODEL",
    "PAPER_SUPPORTS_FINDING",
    "PAPER_DISAGREES_WITH_FINDING",
    "METHOD_SIMILAR_TO_METHOD",
    "FINDING_CONTRADICTS_FINDING",
    "PAPER_CITES_PAPER",
    "PAPER_EXPLORES_CONCEPT",
    "PAPER_REPORTS_LIMITATION",
)


@dataclass(frozen=True)
class CanonicalEntitySpec:
    """Normalized scientific entity definition with curated aliases."""

    entity_type: str
    canonical_key: str
    label: str
    aliases: tuple[str, ...]
    case_sensitive_aliases: tuple[str, ...] = ()
    description: str = ""


_CURATED_ENTITIES: tuple[CanonicalEntitySpec, ...] = (
    # Datasets (distinct versions remain strictly separate)
    CanonicalEntitySpec("Dataset", "dataset:natural_questions", "Natural Questions", ("Natural Questions", "Natural Questions (NQ)"), ("NQ",)),
    CanonicalEntitySpec("Dataset", "dataset:triviaqa", "TriviaQA", ("TriviaQA", "Trivia-QA")),
    CanonicalEntitySpec("Dataset", "dataset:webquestions", "WebQuestions", ("WebQuestions", "WebQ")),
    CanonicalEntitySpec("Dataset", "dataset:curatedtrec", "CuratedTREC", ("CuratedTREC",), ("TREC",)),
    CanonicalEntitySpec("Dataset", "dataset:squad_v1_1", "SQuAD v1.1", ("SQuAD v1.1", "SQuAD 1.1", "SQuAD")),
    CanonicalEntitySpec("Dataset", "dataset:squad_v2_0", "SQuAD 2.0", ("SQuAD 2.0", "SQuAD v2.0")),
    CanonicalEntitySpec("Dataset", "dataset:ms_marco", "MS MARCO", ("MS MARCO", "MSMARCO", "MS-MARCO")),
    CanonicalEntitySpec("Dataset", "dataset:e2e", "E2E", ("E2E NLG",), ("E2E",)),
    CanonicalEntitySpec("Dataset", "dataset:webnlg", "WebNLG", ("WebNLG",)),
    CanonicalEntitySpec("Dataset", "dataset:dart", "DART", (), ("DART",)),
    CanonicalEntitySpec("Dataset", "dataset:xsum", "XSum", ("XSum",)),
    CanonicalEntitySpec("Dataset", "dataset:cnn_dailymail", "CNN/DailyMail", ("CNN/DailyMail", "CNN/DM")),
    CanonicalEntitySpec("Dataset", "dataset:wikitext_103", "WikiText-103", ("WikiText-103", "WikiText103")),
    CanonicalEntitySpec("Dataset", "dataset:wikieval", "WikiEval", ("WikiEval",)),
    CanonicalEntitySpec("Dataset", "dataset:realtoxicityprompts", "RealToxicityPrompts", ("RealToxicityPrompts",)),
    CanonicalEntitySpec("Dataset", "dataset:hotpotqa", "HotpotQA", ("HotpotQA",)),
    # Methods (distinct paradigms remain separate)
    CanonicalEntitySpec("Method", "method:dense_passage_retrieval", "Dense Passage Retrieval", ("Dense Passage Retrieval", "bi-encoder", "dual-encoder"), ("DPR",)),
    CanonicalEntitySpec("Method", "method:bm25", "BM25", ("Okapi BM25",), ("BM25",)),
    CanonicalEntitySpec("Method", "method:fusion_in_decoder", "Fusion-in-Decoder", ("Fusion-in-Decoder",), ("FiD",)),
    CanonicalEntitySpec("Method", "method:in_context_ralm", "In-Context RALM", ("In-Context RALM", "In-Context Retrieval-Augmented Language Modeling", "IC-RALM")),
    CanonicalEntitySpec("Method", "method:prefix_tuning", "Prefix-Tuning", ("Prefix-Tuning", "prefix-tuning", "prefix tuning")),
    CanonicalEntitySpec("Method", "method:fine_tuning", "Fine-Tuning", ("fine-tuning", "full fine-tuning", "fine tuning")),
    CanonicalEntitySpec("Method", "method:adapter_tuning", "Adapter Tuning", ("adapter tuning", "adapter-tuning", "adapter layers")),
    CanonicalEntitySpec("Method", "method:in_batch_negatives", "In-Batch Negatives", ("in-batch negatives", "in-batch negative")),
    CanonicalEntitySpec("Method", "method:hard_negative_mining", "Hard Negative Sampling", ("hard negatives", "BM25 negatives", "BM25 negative")),
    CanonicalEntitySpec("Method", "method:mips", "Maximum Inner Product Search", ("Maximum Inner Product Search",), ("MIPS", "FAISS")),
    CanonicalEntitySpec("Method", "method:rag", "Retrieval-Augmented Generation", ("Retrieval-Augmented Generation",), ("RAG",)),
    CanonicalEntitySpec("Method", "method:ragas", "RAGAS", ("RAGAS", "RAGAs")),
    CanonicalEntitySpec("Method", "method:reference_free_eval", "Reference-Free Evaluation", ("reference-free evaluation", "without ground truth", "without relying on ground truth")),
    # Models / Architectures (keep model scales/families distinct)
    CanonicalEntitySpec("Model", "model:bert_base", "BERT-base", ("BERT-base", "BERT base")),
    CanonicalEntitySpec("Model", "model:roberta", "RoBERTa", ("RoBERTa",)),
    CanonicalEntitySpec("Model", "model:t5_base", "T5-base", ("T5-base",)),
    CanonicalEntitySpec("Model", "model:t5_large", "T5-large", ("T5-large",)),
    CanonicalEntitySpec("Model", "model:t5_11b", "T5-11B", ("T5-11B",)),
    CanonicalEntitySpec("Model", "model:bart_large", "BART-large", ("BART-large", "BART")),
    CanonicalEntitySpec("Model", "model:gpt2", "GPT-2", ("GPT-2", "GPT2")),
    CanonicalEntitySpec("Model", "model:gpt3", "GPT-3", ("GPT-3",)),
    CanonicalEntitySpec("Model", "model:gpt3_5", "GPT-3.5", ("GPT-3.5", "ChatGPT")),
    CanonicalEntitySpec("Model", "model:llama", "LLaMA", ("LLaMA",)),
    CanonicalEntitySpec("Model", "model:opt", "OPT", (), ("OPT",)),
    CanonicalEntitySpec("Model", "model:jurassic_1", "Jurassic-1", ("Jurassic-1",)),
    # Evaluation Metrics (distinct metrics remain separate)
    CanonicalEntitySpec("EvaluationMetric", "metric:exact_match", "Exact Match (EM)", ("exact match",), ("EM",)),
    CanonicalEntitySpec("EvaluationMetric", "metric:top_k_accuracy", "Top-k Retrieval Accuracy", ("top-k accuracy", "top-k retrieval accuracy", "top-20", "top-100")),
    CanonicalEntitySpec("EvaluationMetric", "metric:f1_score", "F1 Score", ("F1 score", "F1-score"), ("F1",)),
    CanonicalEntitySpec("EvaluationMetric", "metric:perplexity", "Perplexity", ("perplexity",), ("PPL",)),
    CanonicalEntitySpec("EvaluationMetric", "metric:bleu", "BLEU", (), ("BLEU",)),
    CanonicalEntitySpec("EvaluationMetric", "metric:meteor", "METEOR", (), ("METEOR",)),
    CanonicalEntitySpec("EvaluationMetric", "metric:rouge_l", "ROUGE-L", ("ROUGE-L",)),
    CanonicalEntitySpec("EvaluationMetric", "metric:faithfulness", "Faithfulness", ("faithfulness",)),
    CanonicalEntitySpec("EvaluationMetric", "metric:answer_relevance", "Answer Relevance", ("answer relevance",)),
    CanonicalEntitySpec("EvaluationMetric", "metric:context_relevance", "Context Relevance", ("context relevance",)),
    # Research Concepts
    CanonicalEntitySpec("ResearchConcept", "concept:open_domain_qa", "Open-Domain Question Answering", ("open-domain question answering", "open-domain QA"), ("ODQA",)),
    CanonicalEntitySpec("ResearchConcept", "concept:peft", "Parameter-Efficient Fine-Tuning", ("parameter-efficient", "lightweight fine-tuning", "0.1% of the parameters")),
    CanonicalEntitySpec("ResearchConcept", "concept:ralm", "Retrieval-Augmented Language Modeling", ("retrieval-augmented language model", "retrieval-augmented language modeling"), ("RALM",)),
    CanonicalEntitySpec("ResearchConcept", "concept:hallucination_grounding", "Factuality and Hallucination", ("hallucination", "hallucinations", "factual consistency")),
    CanonicalEntitySpec("ResearchConcept", "concept:table_to_text", "Table-to-Text Generation", ("table-to-text",)),
    CanonicalEntitySpec("ResearchConcept", "concept:summarization", "Abstractive Summarization", ("summarization", "summarisation")),
    CanonicalEntitySpec("ResearchConcept", "concept:contrastive_negatives", "Contrastive Negative Selection", ("in-batch negatives", "negative passages", "contrastive loss")),
)


_ALIAS_LOOKUP: dict[tuple[str, str], CanonicalEntitySpec] = {}
for _spec in _CURATED_ENTITIES:
    _ALIAS_LOOKUP[(_spec.entity_type, _spec.label.lower())] = _spec
    for _alias in _spec.aliases + _spec.case_sensitive_aliases:
        _ALIAS_LOOKUP[(_spec.entity_type, _alias.lower())] = _spec


_PROPOSAL_PATTERNS = (
    "we propose",
    "we introduce",
    "we present",
    "our method",
    "our model",
    "our framework",
    "we evaluate our",
)

_FINDING_PATTERNS = (
    "outperforms",
    "improves",
    "achieves",
    "demonstrates",
    "we find",
    "results show",
    "significantly better",
    "exceeds",
    "surpasses",
    "reduces",
    "matches",
)

_LIMITATION_PATTERNS = (
    "limitation",
    "limitations",
    "however",
    "underperforms",
    "struggles",
    "fails to",
    "cannot",
    "assumes",
    "restricted to",
    "bottleneck",
    "trade-off",
    "at the cost of",
    "sensitive to",
)

_METHOD_SIMILARITY_MARKERS = (
    "similar to",
    "alternative to",
    "extends",
    "builds on",
    "variant of",
    "analogous to",
    "related to",
    "comparable to",
)

_METHOD_CONTRAST_EXCLUSIONS = (
    "unlike",
    "completely differ",
    "differs completely",
    "unrelated",
    "differs from",
    "outperforms",
    "underperforms",
)

_THIRD_PARTY_CITE_START_RE = re.compile(
    r"^(?:[A-Z][A-Za-z-]+(?:\s+et\s+al\.?|\s+and\s+[A-Z][A-Za-z-]+)?\s*\(\s*(?:19|20)\d{2}\s*\))",
)
_SELF_ATTRIBUTION_RE = re.compile(r"\b(?:we|our|this paper|this work|our framework|our method)\b", re.IGNORECASE)

_METHOD_PROPOSAL_KEYWORDS: dict[str, tuple[str, ...]] = {
    "model:t5_base": ("fusion-in-decoder", "fid", "generative"),
    "model:t5_large": ("fusion-in-decoder", "fid", "generative"),
    "model:bert_base": ("dense passage retrieval", "dpr", "bi-encoder"),
    "model:gpt2": ("prefix-tuning", "table-to-text"),
    "model:bart_large": ("prefix-tuning", "summarization"),
    "model:gpt3_5": ("ragas",),
}


def normalize_entity_name(name: str, entity_type: str) -> tuple[str, str]:
    """Normalize an entity mention to `(canonical_key, canonical_label)` safely.

    Exact curated scientific aliases map to shared canonical keys while preserving
    distinctions between related but non-identical terms (for example
    `Prefix-Tuning` vs `Fine-Tuning` or `SQuAD v1.1` vs `SQuAD 2.0`).
    """
    cleaned = re.sub(r"\s+", " ", name).strip()
    if not cleaned:
        raise ValueError("Entity name must not be empty.")

    spec = _ALIAS_LOOKUP.get((entity_type, cleaned.lower()))
    if spec is not None:
        return spec.canonical_key, spec.label

    slug = re.sub(r"[^a-z0-9]+", "_", cleaned.lower()).strip("_")
    prefix = entity_type.lower()
    return f"{prefix}:{slug}", cleaned


def _compile_pattern(term: str, *, case_sensitive: bool) -> re.Pattern[str]:
    flags = 0 if case_sensitive else re.IGNORECASE
    escaped = re.escape(term)
    return re.compile(rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])", flags)


_ENTITY_MATCHERS: list[tuple[CanonicalEntitySpec, list[tuple[str, re.Pattern[str]]]]] = [
    (
        spec,
        [(alias, _compile_pattern(alias, case_sensitive=False)) for alias in spec.aliases]
        + [(alias, _compile_pattern(alias, case_sensitive=True)) for alias in spec.case_sensitive_aliases],
    )
    for spec in _CURATED_ENTITIES
]


def _snippet(text: str, start: int = 0, length: int = 240) -> str:
    no_ctrl = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    cleaned = re.sub(r"\s+", " ", no_ctrl[max(0, start) : start + length]).strip()
    return cleaned


def _provenance_entry(paper: dict[str, Any], chunk: dict[str, Any], excerpt: str) -> dict[str, Any]:
    filename = paper.get("original_filename", chunk.get("original_filename", "unknown.pdf"))
    title = (paper.get("title") or "").strip() or filename.rsplit(".", 1)[0]
    p_start = int(chunk.get("page_start", 1))
    p_end = int(chunk.get("page_end", p_start))
    page_label = f"p. {p_start}" if p_start == p_end else f"pp. {p_start}-{p_end}"
    return {
        "paper_id": paper["id"],
        "paper_title": title,
        "paper_filename": filename,
        "chunk_id": chunk["id"],
        "page_start": p_start,
        "page_end": p_end,
        "section": chunk.get("section"),
        "excerpt": excerpt[:320],
        "citation": f"[{title}, {page_label}]",
    }


def _extract_year_from_paper(paper: dict[str, Any], chunks: list[dict[str, Any]]) -> str | None:
    filename = paper.get("original_filename", "")
    m = re.search(r"(20\d{2})", filename)
    if m:
        return m.group(1)
    for chunk in chunks[:3]:
        m = re.search(r"\b(201\d|202\d)\b", chunk.get("text", ""))
        if m:
            return m.group(1)
    return None


def _extract_first_author_surname(paper: dict[str, Any], chunks: list[dict[str, Any]]) -> str | None:
    authors = paper.get("authors") or []
    if authors:
        first_entry = re.split(r"[;\n]|\s+and\s+", str(authors[0]))[0]
        first = re.sub(r"[∗*†‡§\d]+", "", first_entry).strip()
        parts = [p for p in re.split(r"[\s,]+", first) if p]
        if parts:
            surname = parts[-1] if "," not in first else parts[0]
            if len(surname) >= 3 and surname[0].isupper():
                return surname
    if chunks:
        head = re.sub(r"[∗*†‡§\d]+", " ", chunks[0].get("text", "")[:900])
        stop_words = {
            "abstract", "introduction", "arxiv", "preprint", "association",
            "computational", "linguistics", "proceedings", "conference",
            "european", "chapter", "question", "answering", "retrieval",
            "passage", "dense", "open", "domain", "generative", "models",
            "university", "facebook", "research",
        }
        for first_tok, second_tok in re.findall(r"\b([A-Z][a-z]{2,18})\s+([A-Z][a-z]{2,18})\b", head):
            if first_tok.lower() in stop_words or second_tok.lower() in stop_words:
                continue
            return second_tok
    return None


class KnowledgeGraphService:
    """Builds, persists, updates, and queries workspace-scoped NetworkX/SQLite knowledge graphs."""

    def __init__(
        self,
        *,
        workspace_repo: WorkspaceRepository,
        paper_repo: PaperRepository,
        chunk_repo: ChunkRepository,
        kg_repo: KnowledgeGraphRepository,
        contradiction_repo: ContradictionRepository | None = None,
    ) -> None:
        self.workspace_repo = workspace_repo
        self.paper_repo = paper_repo
        self.chunk_repo = chunk_repo
        self.kg_repo = kg_repo
        self.contradiction_repo = contradiction_repo

    def _require_workspace(self, workspace_id: str) -> dict[str, Any]:
        validate_identifier(workspace_id, "workspace_id")
        ws = self.workspace_repo.get(workspace_id)
        if not ws:
            raise NotFoundError(f"Workspace '{workspace_id}' not found.")
        return ws

    def build_or_update_graph(
        self,
        workspace_id: str,
        *,
        paper_ids: list[str] | None = None,
        rebuild: bool = False,
        include_contradictions: bool = True,
    ) -> dict[str, Any]:
        """Extract or incrementally update workspace knowledge graph nodes and edges."""
        self._require_workspace(workspace_id)
        all_papers = [
            p for p in self.paper_repo.list_by_workspace(workspace_id)
            if p.get("status") == "completed"
        ]
        if paper_ids:
            for pid in paper_ids:
                validate_identifier(pid, "paper_id")
            paper_map = {p["id"]: p for p in all_papers}
            target_papers = []
            for pid in paper_ids:
                if pid not in paper_map:
                    raise NotFoundError(f"Completed paper '{pid}' not found in workspace '{workspace_id}'.")
                target_papers.append(paper_map[pid])
        else:
            target_papers = all_papers

        if rebuild:
            self.kg_repo.delete_workspace_graph(workspace_id)

        paper_node_ids: dict[str, str] = {}
        chunks_by_paper: dict[str, list[dict[str, Any]]] = {}

        for paper in target_papers:
            pid = paper["id"]
            chunks = self.chunk_repo.list_by_paper(pid)
            chunks_by_paper[pid] = chunks
            if not chunks:
                continue

            paper_label = paper.get("title") or paper.get("original_filename") or pid
            first_prov = _provenance_entry(paper, chunks[0], _snippet(chunks[0]["text"]))
            p_node = self.kg_repo.upsert_node(
                node_id=str(uuid4()),
                workspace_id=workspace_id,
                entity_type="Paper",
                canonical_key=f"paper:{pid}",
                label=paper_label,
                aliases=[paper.get("original_filename", ""), paper_label],
                description=f"Ingested research paper ({paper.get('page_count', 0)} pages)",
                paper_id=pid,
                provenance=[first_prov],
                metadata={
                    "paper_id": pid,
                    "original_filename": paper.get("original_filename"),
                    "authors": paper.get("authors", []),
                    "page_count": paper.get("page_count", 0),
                },
            )
            paper_node_ids[pid] = p_node["id"]
            self._extract_paper_entities_and_edges(
                workspace_id=workspace_id,
                paper=paper,
                paper_node_id=p_node["id"],
                chunks=chunks,
            )

        # Ensure all workspace papers are considered for verified cross-paper citations
        all_chunks_map: dict[str, list[dict[str, Any]]] = dict(chunks_by_paper)
        for p in all_papers:
            if p["id"] not in all_chunks_map:
                all_chunks_map[p["id"]] = self.chunk_repo.list_by_paper(p["id"])
            if p["id"] not in paper_node_ids:
                existing_p_nodes = [
                    n for n in self.kg_repo.list_nodes(workspace_id, entity_type="Paper")
                    if n.get("canonical_key") == f"paper:{p['id']}"
                ]
                if existing_p_nodes:
                    paper_node_ids[p["id"]] = existing_p_nodes[0]["id"]

        self._extract_verified_paper_citations(
            workspace_id=workspace_id,
            target_papers=target_papers,
            all_papers=all_papers,
            paper_node_ids=paper_node_ids,
            chunks_by_paper=all_chunks_map,
        )

        if include_contradictions and self.contradiction_repo is not None:
            self._link_verified_contradictions(workspace_id, paper_node_ids)

        return self.get_statistics(workspace_id)

    def cleanup_paper(self, workspace_id: str, paper_id: str) -> dict[str, int]:
        """Remove a deleted paper and prune its provenance from workspace KG."""
        self._require_workspace(workspace_id)
        validate_identifier(paper_id, "paper_id")
        return self.kg_repo.cleanup_paper(workspace_id, paper_id)

    def _extract_paper_entities_and_edges(
        self,
        *,
        workspace_id: str,
        paper: dict[str, Any],
        paper_node_id: str,
        chunks: list[dict[str, Any]],
    ) -> None:
        pid = paper["id"]
        detected_by_chunk: dict[str, dict[str, str]] = {}  # chunk_id -> {node_id: canonical_key}
        node_by_key: dict[str, dict[str, Any]] = {}
        entity_acc: dict[str, dict[str, Any]] = {}
        finding_count = 0
        limitation_count = 0
        pending_findings: list[tuple[str, str, dict[str, Any]]] = []
        pending_limitations: list[tuple[str, str, dict[str, Any]]] = []

        for chunk in chunks:
            text = chunk.get("text", "")
            section = chunk.get("section")
            if is_reference_chunk(section, text):
                continue

            cleaned_text = _strip_table_blocks(text)
            lower_text = cleaned_text.lower()
            chunk_entity_keys: list[str] = []

            for spec, matchers in _ENTITY_MATCHERS:
                matched_alias: str | None = None
                match_pos = 0
                for _, pattern in matchers:
                    m = pattern.search(cleaned_text)
                    if m:
                        matched_alias = m.group(0)
                        match_pos = m.start()
                        break
                if matched_alias is None:
                    continue

                excerpt = _snippet(cleaned_text, max(0, match_pos - 60), 260)
                prov = _provenance_entry(paper, chunk, excerpt)
                rel_type = self._relation_for_entity(
                    spec.entity_type,
                    spec.canonical_key,
                    lower_text,
                    paper,
                )
                acc = entity_acc.get(spec.canonical_key)
                if acc is None:
                    entity_acc[spec.canonical_key] = {
                        "spec": spec,
                        "aliases": {matched_alias, spec.label},
                        "provenance": [prov],
                        "relation_type": rel_type,
                        "sample_alias": matched_alias,
                    }
                else:
                    acc["aliases"].add(matched_alias)
                    if len(acc["provenance"]) < 5:
                        acc["provenance"].append(prov)
                chunk_entity_keys.append(spec.canonical_key)

            if len(chunk_entity_keys) >= 2:
                detected_by_chunk[chunk["id"]] = {k: k for k in chunk_entity_keys}

            if section == "Preamble" and len(chunks) > 2:
                continue

            # Extract concise evidence-grounded ResearchFinding and Limitation nodes
            sentences = _split_sentences(cleaned_text)
            for sent in sentences:
                if _is_noisy_fragment(sent) or len(sent) < 45 or len(sent) > 360:
                    continue
                s_lower = sent.lower()
                if "association for computational linguistics" in s_lower or "@" in s_lower:
                    continue
                if finding_count < 4 and any(pat in s_lower for pat in _FINDING_PATTERNS):
                    # Reject third-party cited findings lacking self-attribution (e.g., "P-tuning (Liu et al., 2021) shows...")
                    if _THIRD_PARTY_CITE_START_RE.search(sent) or (
                        re.search(r"\([A-Z][A-Za-z-]+\s+et\s+al\.?,\s*(?:19|20)\d{2}\)", sent)
                        and not _SELF_ATTRIBUTION_RE.search(sent)
                    ):
                        continue
                    if any(ch.isdigit() for ch in sent) or any(
                        term in s_lower for term in ("accuracy", "em", "bleu", "f1", "perplexity", "retrieval", "parameters", "faithfulness", "ralm")
                    ):
                        finding_count += 1
                        f_key = f"finding:{pid}:{finding_count}"
                        pending_findings.append((f_key, sent, _provenance_entry(paper, chunk, sent)))
                elif limitation_count < 3 and any(pat in s_lower for pat in _LIMITATION_PATTERNS):
                    if not _SELF_ATTRIBUTION_RE.search(sent) and "limitation" not in s_lower and "struggles" not in s_lower:
                        continue
                    if any(tok in s_lower for tok in ("limitation", "assumes", "struggles", "fails", "restricted", "bottleneck", "underperforms", "sensitive")):
                        limitation_count += 1
                        l_key = f"limitation:{pid}:{limitation_count}"
                        pending_limitations.append((l_key, sent, _provenance_entry(paper, chunk, sent)))

        # Persist aggregated unique entities and edges ONCE per entity per paper
        for ckey, acc in entity_acc.items():
            spec = acc["spec"]
            node = self.kg_repo.upsert_node(
                node_id=str(uuid4()),
                workspace_id=workspace_id,
                entity_type=spec.entity_type,
                canonical_key=spec.canonical_key,
                label=spec.label,
                aliases=sorted(acc["aliases"]),
                description=spec.description or f"{spec.entity_type}: {spec.label}",
                paper_id=None,
                provenance=acc["provenance"],
                metadata={"entity_family": spec.entity_type},
            )
            node_by_key[ckey] = node
            relation_type = acc["relation_type"]
            self.kg_repo.upsert_edge(
                edge_id=str(uuid4()),
                workspace_id=workspace_id,
                source_node_id=paper_node_id,
                target_node_id=node["id"],
                relation_type=relation_type,
                confidence=0.88 if relation_type != "PAPER_PROPOSES_MODEL" else 0.85,
                extraction_method="deterministic",
                rationale=f"{paper.get('original_filename')} mentions '{acc['sample_alias']}' ({spec.label}).",
                provenance=acc["provenance"],
                supporting_paper_ids=[pid],
            )

        # Map chunk_id -> {persisted_node_id: canonical_key} for METHOD_SIMILAR_TO_METHOD detection
        resolved_by_chunk: dict[str, dict[str, str]] = {}
        for cid, key_map in detected_by_chunk.items():
            resolved_by_chunk[cid] = {
                node_by_key[ckey]["id"]: ckey
                for ckey in key_map
                if ckey in node_by_key
            }
        detected_by_chunk = resolved_by_chunk

        for f_key, sent, prov in pending_findings:
            f_node = self.kg_repo.upsert_node(
                node_id=str(uuid4()),
                workspace_id=workspace_id,
                entity_type="ResearchFinding",
                canonical_key=f_key,
                label=sent[:95] + ("..." if len(sent) > 95 else ""),
                aliases=[],
                description=sent,
                paper_id=pid,
                provenance=[prov],
                metadata={"full_claim": sent},
            )
            self.kg_repo.upsert_edge(
                edge_id=str(uuid4()),
                workspace_id=workspace_id,
                source_node_id=paper_node_id,
                target_node_id=f_node["id"],
                relation_type="PAPER_SUPPORTS_FINDING",
                confidence=0.84,
                extraction_method="deterministic",
                rationale=f"Empirical finding extracted from {prov['citation']}.",
                provenance=[prov],
                supporting_paper_ids=[pid],
            )

        for l_key, sent, prov in pending_limitations:
            l_node = self.kg_repo.upsert_node(
                node_id=str(uuid4()),
                workspace_id=workspace_id,
                entity_type="Limitation",
                canonical_key=l_key,
                label=sent[:95] + ("..." if len(sent) > 95 else ""),
                aliases=[],
                description=sent,
                paper_id=pid,
                provenance=[prov],
                metadata={"full_statement": sent},
            )
            self.kg_repo.upsert_edge(
                edge_id=str(uuid4()),
                workspace_id=workspace_id,
                source_node_id=paper_node_id,
                target_node_id=l_node["id"],
                relation_type="PAPER_REPORTS_LIMITATION",
                confidence=0.82,
                extraction_method="deterministic",
                rationale=f"Reported limitation or assumption in {prov['citation']}.",
                provenance=[prov],
                supporting_paper_ids=[pid],
            )

        # Connect METHOD_SIMILAR_TO_METHOD only with explicit methodological similarity/extension wording
        for chunk in chunks:
            ent_map = detected_by_chunk.get(chunk["id"])
            if not ent_map:
                continue
            method_ids = [
                nid for nid, ckey in ent_map.items()
                if ckey.startswith("method:")
            ]
            if len(method_ids) < 2:
                continue
            text = _strip_table_blocks(chunk.get("text", ""))
            for sent in _split_sentences(text):
                s_lower = sent.lower()
                if any(excl in s_lower for excl in _METHOD_CONTRAST_EXCLUSIONS):
                    continue
                if not any(marker in s_lower for marker in _METHOD_SIMILARITY_MARKERS):
                    continue
                matched_in_sent = []
                for nid in method_ids:
                    ckey = ent_map[nid]
                    node = node_by_key.get(ckey)
                    if not node:
                        continue
                    aliases = node.get("aliases") or [node["label"]]
                    if any(_compile_pattern(a, case_sensitive=False).search(sent) for a in aliases if len(a) >= 2):
                        matched_in_sent.append((nid, node["label"]))
                if len(matched_in_sent) >= 2:
                    prov = _provenance_entry(paper, chunk, sent)
                    for i in range(len(matched_in_sent)):
                        for j in range(i + 1, len(matched_in_sent)):
                            src_id, src_lbl = matched_in_sent[i]
                            dst_id, dst_lbl = matched_in_sent[j]
                            if src_id == dst_id:
                                continue
                            # Deterministic ordering to avoid bidirectional duplicate
                            a_id, b_id = (src_id, dst_id) if src_id < dst_id else (dst_id, src_id)
                            self.kg_repo.upsert_edge(
                                edge_id=str(uuid4()),
                                workspace_id=workspace_id,
                                source_node_id=a_id,
                                target_node_id=b_id,
                                relation_type="METHOD_SIMILAR_TO_METHOD",
                                confidence=0.78,
                                extraction_method="deterministic",
                                rationale=f"Explicit similarity/extension evidence linking {src_lbl} and {dst_lbl}.",
                                provenance=[prov],
                                supporting_paper_ids=[pid],
                            )

    @staticmethod
    def _relation_for_entity(
        entity_type: str,
        canonical_key: str,
        lower_chunk_text: str,
        paper: dict[str, Any],
    ) -> str:
        if entity_type == "Method":
            return "PAPER_USES_METHOD"
        if entity_type == "Dataset":
            return "PAPER_EVALUATES_ON"
        if entity_type == "EvaluationMetric":
            return "PAPER_REPORTS_METRIC"
        if entity_type == "ResearchConcept":
            return "PAPER_EXPLORES_CONCEPT"
        if entity_type == "Model":
            title_lower = (paper.get("title") or "").lower()
            hints = _METHOD_PROPOSAL_KEYWORDS.get(canonical_key, ())
            if any(pat in lower_chunk_text for pat in _PROPOSAL_PATTERNS) and any(
                h in title_lower or h in lower_chunk_text for h in hints
            ):
                return "PAPER_PROPOSES_MODEL"
            return "PAPER_USES_METHOD"
        return "PAPER_EXPLORES_CONCEPT"

    def _extract_verified_paper_citations(
        self,
        *,
        workspace_id: str,
        target_papers: list[dict[str, Any]],
        all_papers: list[dict[str, Any]],
        paper_node_ids: dict[str, str],
        chunks_by_paper: dict[str, list[dict[str, Any]]],
    ) -> None:
        """Add PAPER_CITES_PAPER edges ONLY when unambiguous citation evidence is verified in text."""
        paper_sigs: list[tuple[dict[str, Any], str | None, str | None, str | None]] = []
        for p in all_papers:
            p_chunks = chunks_by_paper.get(p["id"], [])
            title = (p.get("title") or "").strip()
            norm_title = re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()
            valid_title = title if (len(norm_title) >= 22 and len(norm_title.split()) >= 4) else None
            surname = _extract_first_author_surname(p, p_chunks)
            year = _extract_year_from_paper(p, p_chunks)
            paper_sigs.append((p, valid_title, surname, year))

        for src_paper in target_papers:
            src_id = src_paper["id"]
            src_node_id = paper_node_ids.get(src_id)
            if not src_node_id:
                continue
            src_chunks = chunks_by_paper.get(src_id, [])
            for tgt_paper, tgt_title, tgt_surname, tgt_year in paper_sigs:
                tgt_id = tgt_paper["id"]
                if tgt_id == src_id:
                    continue
                tgt_node_id = paper_node_ids.get(tgt_id)
                if not tgt_node_id:
                    continue

                verified_prov: list[dict[str, Any]] = []
                norm_tgt_title = re.sub(r"[^a-z0-9]+", " ", tgt_title.lower()).strip() if tgt_title else None
                for chunk in src_chunks:
                    txt = chunk.get("text", "")
                    dehyphen = re.sub(r"-\s+", "", txt)
                    compact = re.sub(r"\s+", " ", dehyphen)
                    norm_compact = re.sub(r"[^a-z0-9]+", " ", compact.lower()).strip()
                    matched_excerpt: str | None = None
                    if norm_tgt_title and norm_tgt_title in norm_compact:
                        idx = norm_compact.index(norm_tgt_title)
                        matched_excerpt = _snippet(compact, max(0, idx - 40), 260)
                    elif tgt_surname and tgt_year and len(tgt_surname) >= 4:
                        # Strict academic inline citation pattern (case-sensitive surname + explicit citation punctuation + year)
                        pat = re.compile(
                            rf"\b{re.escape(tgt_surname)}(?:\s+et\s+al\.?|\s+and\s+[A-Z][A-Za-z-]+)?\s*(?:,|\()\s*{re.escape(tgt_year)}\b",
                        )
                        m = pat.search(compact)
                        if m:
                            matched_excerpt = _snippet(compact, max(0, m.start() - 40), 240)
                    if matched_excerpt:
                        verified_prov.append(_provenance_entry(src_paper, chunk, matched_excerpt))
                        if len(verified_prov) >= 2:
                            break

                if verified_prov:
                    self.kg_repo.upsert_edge(
                        edge_id=str(uuid4()),
                        workspace_id=workspace_id,
                        source_node_id=src_node_id,
                        target_node_id=tgt_node_id,
                        relation_type="PAPER_CITES_PAPER",
                        confidence=0.95,
                        extraction_method="deterministic",
                        rationale=(
                            f"Verified citation reference to '{tgt_paper.get('title') or tgt_paper.get('original_filename')}' "
                            f"in {verified_prov[0]['citation']}."
                        ),
                        provenance=verified_prov,
                        supporting_paper_ids=[src_id],
                    )

    def _link_verified_contradictions(self, workspace_id: str, paper_node_ids: dict[str, str]) -> None:
        """Link FINDING_CONTRADICTS_FINDING / PAPER_DISAGREES_WITH_FINDING from persisted contradictions."""
        if self.contradiction_repo is None:
            return
        candidates = self.contradiction_repo.list_candidates(workspace_id, limit=200)
        for cand in candidates:
            cls = cand.get("classification")
            if cls not in {"direct_contradiction", "contextual_disagreement", "methodological_disagreement"}:
                continue
            pa = cand.get("paper_a") or {}
            pb = cand.get("paper_b") or {}
            pid_a = pa.get("paper_id")
            pid_b = pb.get("paper_id")
            if not pid_a or not pid_b or pid_a not in paper_node_ids or pid_b not in paper_node_ids:
                continue
            ev_a = (pa.get("evidence") or [{}])[0]
            ev_b = (pb.get("evidence") or [{}])[0]
            if not ev_a or not ev_b:
                continue
            prov_a = {
                "paper_id": pid_a,
                "paper_title": pa.get("paper_title", ""),
                "paper_filename": pa.get("paper_filename", ""),
                "chunk_id": ev_a.get("chunk_id", ""),
                "page_start": ev_a.get("page_start", 1),
                "page_end": ev_a.get("page_end", 1),
                "section": ev_a.get("section"),
                "excerpt": pa.get("claim", "")[:300],
                "citation": ev_a.get("citation", ""),
            }
            prov_b = {
                "paper_id": pid_b,
                "paper_title": pb.get("paper_title", ""),
                "paper_filename": pb.get("paper_filename", ""),
                "chunk_id": ev_b.get("chunk_id", ""),
                "page_start": ev_b.get("page_start", 1),
                "page_end": ev_b.get("page_end", 1),
                "section": ev_b.get("section"),
                "excerpt": pb.get("claim", "")[:300],
                "citation": ev_b.get("citation", ""),
            }
            f_a = self.kg_repo.upsert_node(
                node_id=str(uuid4()),
                workspace_id=workspace_id,
                entity_type="ResearchFinding",
                canonical_key=f"finding:{pid_a}:conflict:{cand['candidate_id']}",
                label=pa.get("claim", "")[:95],
                description=pa.get("claim", ""),
                paper_id=pid_a,
                provenance=[prov_a],
                metadata={"candidate_id": cand["candidate_id"], "topic": cand.get("topic")},
            )
            f_b = self.kg_repo.upsert_node(
                node_id=str(uuid4()),
                workspace_id=workspace_id,
                entity_type="ResearchFinding",
                canonical_key=f"finding:{pid_b}:conflict:{cand['candidate_id']}",
                label=pb.get("claim", "")[:95],
                description=pb.get("claim", ""),
                paper_id=pid_b,
                provenance=[prov_b],
                metadata={"candidate_id": cand["candidate_id"], "topic": cand.get("topic")},
            )
            self.kg_repo.upsert_edge(
                edge_id=str(uuid4()),
                workspace_id=workspace_id,
                source_node_id=paper_node_ids[pid_a],
                target_node_id=f_a["id"],
                relation_type="PAPER_SUPPORTS_FINDING",
                confidence=float(cand.get("confidence", 0.75)),
                extraction_method="deterministic",
                rationale=f"Paper A claim in contradiction candidate {cand['candidate_id']}.",
                provenance=[prov_a],
                supporting_paper_ids=[pid_a],
            )
            self.kg_repo.upsert_edge(
                edge_id=str(uuid4()),
                workspace_id=workspace_id,
                source_node_id=paper_node_ids[pid_b],
                target_node_id=f_b["id"],
                relation_type="PAPER_SUPPORTS_FINDING",
                confidence=float(cand.get("confidence", 0.75)),
                extraction_method="deterministic",
                rationale=f"Paper B claim in contradiction candidate {cand['candidate_id']}.",
                provenance=[prov_b],
                supporting_paper_ids=[pid_b],
            )
            self.kg_repo.upsert_edge(
                edge_id=str(uuid4()),
                workspace_id=workspace_id,
                source_node_id=paper_node_ids[pid_b],
                target_node_id=f_a["id"],
                relation_type="PAPER_DISAGREES_WITH_FINDING",
                confidence=float(cand.get("confidence", 0.75)),
                extraction_method="deterministic",
                rationale=cand.get("explanation", "")[:320],
                provenance=[prov_a, prov_b],
                supporting_paper_ids=[pid_a, pid_b],
            )
            if cls == "direct_contradiction":
                self.kg_repo.upsert_edge(
                    edge_id=str(uuid4()),
                    workspace_id=workspace_id,
                    source_node_id=f_a["id"],
                    target_node_id=f_b["id"],
                    relation_type="FINDING_CONTRADICTS_FINDING",
                    confidence=float(cand.get("confidence", 0.85)),
                    extraction_method="deterministic",
                    rationale=cand.get("explanation", "")[:320],
                    provenance=[prov_a, prov_b],
                    supporting_paper_ids=[pid_a, pid_b],
                )

    def build_networkx_graph(self, workspace_id: str) -> nx.MultiDiGraph:
        """Reconstruct a workspace's in-memory NetworkX MultiDiGraph from SQLite."""
        self._require_workspace(workspace_id)
        graph = nx.MultiDiGraph(workspace_id=workspace_id)
        nodes = self.kg_repo.list_nodes(workspace_id, limit=5000)
        edges = self.kg_repo.list_edges(workspace_id, limit=10000)
        for node in nodes:
            graph.add_node(node["id"], **node)
        for edge in edges:
            if edge["source_node_id"] in graph and edge["target_node_id"] in graph:
                graph.add_edge(
                    edge["source_node_id"],
                    edge["target_node_id"],
                    key=edge["id"],
                    **edge,
                )
        return graph

    def get_statistics(self, workspace_id: str) -> dict[str, Any]:
        """Return workspace knowledge graph counts, distributions, and provenance completeness."""
        graph = self.build_networkx_graph(workspace_id)
        nodes_by_type: dict[str, int] = {}
        edges_by_type: dict[str, int] = {}
        nodes_with_prov = 0
        edges_with_prov = 0

        for _, data in graph.nodes(data=True):
            etype = data.get("entity_type", "Unknown")
            nodes_by_type[etype] = nodes_by_type.get(etype, 0) + 1
            if data.get("provenance"):
                nodes_with_prov += 1

        for _, _, _, data in graph.edges(keys=True, data=True):
            rtype = data.get("relation_type", "Unknown")
            edges_by_type[rtype] = edges_by_type.get(rtype, 0) + 1
            if data.get("provenance") and data.get("supporting_paper_ids"):
                edges_with_prov += 1

        node_count = graph.number_of_nodes()
        edge_count = graph.number_of_edges()
        return {
            "workspace_id": workspace_id,
            "node_count": node_count,
            "edge_count": edge_count,
            "nodes_by_type": nodes_by_type,
            "edges_by_type": edges_by_type,
            "node_provenance_completeness": round(nodes_with_prov / node_count, 4) if node_count else 1.0,
            "edge_provenance_completeness": round(edges_with_prov / edge_count, 4) if edge_count else 1.0,
        }

    def list_nodes(self, workspace_id: str, *, entity_type: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        """Retrieve workspace graph nodes with optional entity type filter."""
        self._require_workspace(workspace_id)
        if entity_type and entity_type not in ENTITY_TYPES:
            raise InvalidDocumentError(f"Unsupported entity_type '{entity_type}'. Valid types: {list(ENTITY_TYPES)}")
        return self.kg_repo.list_nodes(workspace_id, entity_type=entity_type, limit=limit)

    def list_edges(
        self,
        workspace_id: str,
        *,
        relation_type: str | None = None,
        node_id: str | None = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        """Retrieve workspace graph edges with optional relation or node filter."""
        self._require_workspace(workspace_id)
        return self.kg_repo.list_edges(workspace_id, relation_type=relation_type, node_id=node_id, limit=limit)

    def get_edge_evidence(self, workspace_id: str, edge_id: str) -> dict[str, Any]:
        """Retrieve a specific edge plus its source/target node metadata and full provenance."""
        self._require_workspace(workspace_id)
        validate_identifier(edge_id, "edge_id")
        edge = self.kg_repo.get_edge(workspace_id, edge_id)
        if not edge:
            raise NotFoundError(f"Graph edge '{edge_id}' not found in workspace '{workspace_id}'.")
        source_node = self.kg_repo.get_node(workspace_id, edge["source_node_id"])
        target_node = self.kg_repo.get_node(workspace_id, edge["target_node_id"])
        return {
            "edge": edge,
            "source_node": source_node,
            "target_node": target_node,
        }

    def explore_paper_neighborhood(
        self,
        workspace_id: str,
        paper_id: str,
        *,
        hops: int = 1,
    ) -> dict[str, Any]:
        """Explore the local NetworkX ego subgraph around an ingested paper."""
        self._require_workspace(workspace_id)
        validate_identifier(paper_id, "paper_id")
        paper_nodes = [
            n for n in self.kg_repo.list_nodes(workspace_id, entity_type="Paper")
            if n.get("paper_id") == paper_id
        ]
        if not paper_nodes:
            raise NotFoundError(f"Paper node for '{paper_id}' not found in workspace '{workspace_id}' graph.")
        center = paper_nodes[0]
        graph = self.build_networkx_graph(workspace_id)
        undirected = graph.to_undirected(as_view=True)
        radius = max(1, min(hops, 3))
        ego = nx.ego_graph(undirected, center["id"], radius=radius)
        sub_nodes = [dict(graph.nodes[nid]) for nid in ego.nodes()]
        sub_edges: list[dict[str, Any]] = []
        sub_ids = set(ego.nodes())
        for u, v, _, data in graph.edges(keys=True, data=True):
            if u in sub_ids and v in sub_ids:
                sub_edges.append(dict(data))
        return {
            "workspace_id": workspace_id,
            "center_node": center,
            "hops": radius,
            "nodes": sub_nodes,
            "edges": sub_edges,
        }

    def find_paper_connections(
        self,
        workspace_id: str,
        paper_a_id: str,
        paper_b_id: str,
        *,
        max_depth: int = 3,
    ) -> dict[str, Any]:
        """Find shared entities, direct citations, and shortest paths connecting two papers."""
        self._require_workspace(workspace_id)
        validate_identifier(paper_a_id, "paper_a_id")
        validate_identifier(paper_b_id, "paper_b_id")
        if paper_a_id == paper_b_id:
            raise InvalidDocumentError("Select two distinct papers to explore connections.")

        paper_nodes = {
            n["paper_id"]: n
            for n in self.kg_repo.list_nodes(workspace_id, entity_type="Paper")
            if n.get("paper_id")
        }
        if paper_a_id not in paper_nodes or paper_b_id not in paper_nodes:
            raise NotFoundError("Both papers must exist in the workspace knowledge graph.")

        node_a = paper_nodes[paper_a_id]
        node_b = paper_nodes[paper_b_id]
        graph = self.build_networkx_graph(workspace_id)
        undirected = graph.to_undirected(as_view=True)

        # Shared 1-hop entities
        neighbors_a = set(undirected.neighbors(node_a["id"])) - {node_b["id"]}
        neighbors_b = set(undirected.neighbors(node_b["id"])) - {node_a["id"]}
        shared_ids = sorted(neighbors_a & neighbors_b)
        shared_entities = [dict(graph.nodes[nid]) for nid in shared_ids]

        # Bounded simple paths between paper_a and paper_b
        paths_out: list[dict[str, Any]] = []
        depth_cap = max(1, min(max_depth, 4))
        for raw_path in nx.all_simple_paths(undirected, source=node_a["id"], target=node_b["id"], cutoff=depth_cap):
            steps: list[dict[str, Any]] = []
            for idx in range(len(raw_path) - 1):
                u, v = raw_path[idx], raw_path[idx + 1]
                matched_edges = []
                for src, dst in ((u, v), (v, u)):
                    if graph.has_edge(src, dst):
                        for _, edata in graph.get_edge_data(src, dst).items():
                            matched_edges.append(edata)
                chosen = matched_edges[0] if matched_edges else {}
                steps.append({
                    "from_node": dict(graph.nodes[u]),
                    "to_node": dict(graph.nodes[v]),
                    "edge": chosen,
                })
            paths_out.append({
                "length": len(raw_path) - 1,
                "steps": steps,
            })
            if len(paths_out) >= 12:
                break

        return {
            "workspace_id": workspace_id,
            "paper_a": node_a,
            "paper_b": node_b,
            "shared_entities": shared_entities,
            "paths": paths_out,
        }
