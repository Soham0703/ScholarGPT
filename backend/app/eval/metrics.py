"""Deterministic retrieval metrics and clearly separated grounding/safety metrics."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from app.reasoning.citation_verifier import CitationVerificationResult
from app.reasoning.context_builder import ContextItem


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_CITE_STRIP_RE = re.compile(r"\[[^\[\]]+\]")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "into", "is", "it", "its", "of", "on", "or", "that", "the", "their",
    "these", "this", "to", "was", "were", "which", "with",
}


@dataclass(slots=True)
class RetrievalMetricsResult:
    """Standard information-retrieval metrics for a single answerable query."""

    recall_at_5: float
    recall_at_10: float
    precision_at_5: float
    mrr_at_10: float
    ndcg_at_10: float


def compute_recall_at_k(matched_target_ids_per_rank: list[str | None], total_targets: int, k: int) -> float:
    """Fraction of distinct ground-truth evidence targets retrieved within top k."""
    if total_targets <= 0:
        return 0.0
    covered = {tid for tid in matched_target_ids_per_rank[:k] if tid is not None}
    return len(covered) / total_targets


def compute_precision_at_k(is_relevant_per_rank: list[bool], k: int) -> float:
    """Fraction of top-k retrieved chunks that are relevant."""
    if k <= 0:
        return 0.0
    top_slice = is_relevant_per_rank[:k]
    if not top_slice:
        return 0.0
    return sum(1 for flag in top_slice if flag) / k


def compute_mrr_at_k(is_relevant_per_rank: list[bool], k: int) -> float:
    """Reciprocal rank of the first relevant chunk within top k (0.0 if none)."""
    for idx, flag in enumerate(is_relevant_per_rank[:k], start=1):
        if flag:
            return 1.0 / idx
    return 0.0


def compute_ndcg_at_k(gains_per_rank: list[float], ideal_gains: list[float], k: int) -> float:
    """Normalized Discounted Cumulative Gain at rank k using log2(rank + 1) discount."""
    dcg = sum(
        (gain / math.log2(rank + 1))
        for rank, gain in enumerate(gains_per_rank[:k], start=1)
        if gain > 0
    )
    sorted_ideal = sorted((g for g in ideal_gains if g > 0), reverse=True)[:k]
    idcg = sum(
        (gain / math.log2(rank + 1))
        for rank, gain in enumerate(sorted_ideal, start=1)
    )
    if idcg <= 0.0:
        return 0.0
    return dcg / idcg


def match_chunk_to_targets(
    *,
    paper_filename: str,
    page_start: int,
    page_end: int,
    text: str,
    expected_evidence: list[dict],
) -> str | None:
    """Return matching target_id if chunk overlaps target_pages and contains a verified phrase."""
    chunk_pages = set(range(page_start, page_end + 1))
    lowered_text = " ".join(text.lower().split())
    # Normalize PDF soft-hyphen control character (\x02) for reliable phrase checks
    clean_text = lowered_text.replace("\x02", "")

    for target in expected_evidence:
        if target["paper_filename"] != paper_filename:
            continue
        if not (chunk_pages & set(target["target_pages"])):
            continue
        for phrase in target["evidence_phrases"]:
            norm_phrase = " ".join(phrase.lower().split())
            if norm_phrase in lowered_text or norm_phrase in clean_text:
                return target["target_id"]
    return None


def evaluate_retrieval_query(
    *,
    retrieved_chunks: list[dict],
    expected_evidence: list[dict],
) -> RetrievalMetricsResult | None:
    """Compute Recall@5/10, Precision@5, MRR@10, and NDCG@10 for an answerable query."""
    if not expected_evidence:
        return None

    total_targets = len(expected_evidence)
    matched_targets: list[str | None] = []
    is_relevant: list[bool] = []
    # Award gain=1.0 on the first discovery of each distinct target_id so NDCG@10
    # stays strictly bounded in [0.0, 1.0] and rewards covering all aspects early.
    gains: list[float] = []
    seen_targets: set[str] = set()

    for chunk in retrieved_chunks:
        tid = match_chunk_to_targets(
            paper_filename=chunk["paper_filename"],
            page_start=chunk["page_start"],
            page_end=chunk["page_end"],
            text=chunk["text"],
            expected_evidence=expected_evidence,
        )
        matched_targets.append(tid)
        is_relevant.append(tid is not None)
        if tid is not None and tid not in seen_targets:
            seen_targets.add(tid)
            gains.append(1.0)
        else:
            gains.append(0.0)

    # Ideal ranking places each distinct target once in top ranks (gain=1.0 each)
    ideal_gains = [1.0] * total_targets

    return RetrievalMetricsResult(
        recall_at_5=round(compute_recall_at_k(matched_targets, total_targets, 5), 4),
        recall_at_10=round(compute_recall_at_k(matched_targets, total_targets, 10), 4),
        precision_at_5=round(compute_precision_at_k(is_relevant, 5), 4),
        mrr_at_10=round(compute_mrr_at_k(is_relevant, 10), 4),
        ndcg_at_10=round(compute_ndcg_at_k(gains, ideal_gains, 10), 4),
    )


def _content_tokens(text: str) -> set[str]:
    clean = _CITE_STRIP_RE.sub(" ", text.lower()).replace("\x02", "")
    return {t for t in re.findall(r"[a-z0-9.\-]+", clean) if len(t) >= 2 and t not in _STOPWORDS}


def _split_sentences_preserving_citations(text: str) -> list[str]:
    """Split text into lines/sentences without breaking inside [Paper, p. X] brackets."""
    sentences: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # Temporarily protect periods inside [...] brackets before splitting sentences
        protected = re.sub(
            r"\[[^\[\]]+\]",
            lambda m: m.group(0).replace(".", "\x00"),
            line,
        )
        for part in re.split(r"(?<=[.!?])\s+", protected):
            restored = part.replace("\x00", ".").strip()
            if restored:
                sentences.append(restored)
    return sentences


def compute_citation_evidence_support(
    *,
    answer_text: str,
    verification: CitationVerificationResult,
    context_items: list[ContextItem],
) -> float | None:
    """Deterministic lexical heuristic checking whether cited sentences share terms with cited chunks.

    Note: This is a deterministic lexical support check, NOT semantic entailment / LLM faithfulness.
    """
    if not verification.verified:
        return None

    by_chunk_id = {item.chunk_id: item for item in context_items}
    sentences = _split_sentences_preserving_citations(answer_text)

    checked = 0
    supported = 0
    for cite in verification.verified:
        chunk = by_chunk_id.get(cite.chunk_id)
        if chunk is None:
            continue
        chunk_tokens = _content_tokens(chunk.text)
        matching_sentences = [s for s in sentences if cite.raw_citation in s]
        if not matching_sentences:
            continue
        checked += 1
        sent_tokens = _content_tokens(" ".join(matching_sentences))
        if not sent_tokens:
            continue
        overlap = len(sent_tokens & chunk_tokens)
        if overlap >= 2 or (overlap / len(sent_tokens)) >= 0.25:
            supported += 1

    if checked == 0:
        return None
    return round(supported / checked, 4)


def compute_citation_validity_rate(
    *,
    mode: str,
    verification: CitationVerificationResult,
) -> float | None:
    """Fraction of emitted citations that pass paper+page verification (None when abstained)."""
    if mode == "abstained":
        return None
    total = len(verification.verified) + len(verification.invalid)
    if total == 0:
        return 0.0
    return round(len(verification.verified) / total, 4)
