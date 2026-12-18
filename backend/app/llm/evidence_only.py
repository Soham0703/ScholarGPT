"""Evidence-Only response builder when no external LLM is configured or available."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from app.reasoning.context_builder import ContextItem


def _page_label(item: ContextItem) -> str:
    return (
        f"p. {item.page_start}"
        if item.page_start == item.page_end
        else f"pp. {item.page_start}-{item.page_end}"
    )


def _format_snippet(text: str, limit: int = 450) -> str:
    snippet = text.strip()
    if len(snippet) > limit:
        return snippet[: limit - 3].rstrip() + "..."
    return snippet


def _format_multi_hop_evidence_only(
    *,
    query: str,
    context_items: list[ContextItem],
    fallback_reason: str,
    hop_trace: dict[str, Any],
) -> str:
    hops = [h for h in hop_trace.get("hops", []) if h.get("status") in {"sufficient", "insufficient"}]
    satisfied = [h for h in hops if h.get("sufficient")]
    missing = hop_trace.get("missing_hops", [])
    distinct_papers = sorted({item.paper_title for item in context_items})

    lines = [
        f"**Evidence-Only Mode** ({fallback_reason})",
        "",
        f"Showing retrieved multi-hop verbatim passages for: *{query}*",
        "",
        (
            f"**Coverage Summary:** {len(satisfied)}/{len(hops)} retrieval step(s) satisfied "
            f"across {len(distinct_papers)} source paper(s) ({len(context_items)} evidence passage(s))."
        ),
    ]

    if missing:
        lines.append("")
        lines.append("> **Incomplete Evidence Notice:** Some required retrieval step(s) could not be established:")
        for m in missing:
            lines.append(f"> - Step {m['hop_number']} (*\"{m['subquery']}\"*): {m.get('reason') or 'Insufficient evidence.'}")

    lines.extend(["", "### Direct Evidence"])

    # Group evidence items by earliest/primary hop, then by source paper
    items_by_hop: dict[int, list[ContextItem]] = defaultdict(list)
    for item in context_items:
        hop_nums = item.hop_numbers or [item.hop_number]
        for h_num in hop_nums:
            items_by_hop[h_num].append(item)

    for hop_meta in hops:
        h_num = int(hop_meta["hop_number"])
        subq = hop_meta.get("subquery") or query
        lines.append("")
        if not hop_meta.get("sufficient"):
            lines.append(f"#### Hop {h_num} — *\"{subq}\"* *(Insufficient evidence)*")
            lines.append(f"- No sufficiently relevant passage established: {hop_meta.get('reason') or 'No matching evidence.'}")
            continue

        lines.append(f"#### Hop {h_num} — *\"{subq}\"*")
        hop_items = items_by_hop.get(h_num, [])
        if not hop_items:
            lines.append("- Evidence passages from this hop were omitted due to deduplication or context budget.")
            continue

        by_source: dict[str, list[ContextItem]] = defaultdict(list)
        for item in hop_items:
            by_source[item.paper_title].append(item)

        for paper_title, src_items in by_source.items():
            lines.append(f"**Source: {paper_title}**")
            for item in src_items:
                p_label = _page_label(item)
                snippet = _format_snippet(item.text)
                lines.append(
                    f"- [{item.paper_title}, {p_label}] *(Section: {item.section}; Hop(s): {item.hop_numbers})*: \"{snippet}\""
                )

    lines.extend(["", "### Synthesis / Interpretation"])
    if missing:
        lines.append(
            "Evidence is **incomplete**: Evidence-Only Mode assembled the verified passages for the "
            "established step(s) above, while missing step(s) remain unsupported without an LLM or missing source documents."
        )
    else:
        lines.append(
            f"Multi-hop Evidence-Only Mode retrieved verified passages across {len(satisfied)} step(s) "
            f"and {len(distinct_papers)} source paper(s) without LLM synthesis. "
            "Review the grouped passages and verified citations above; deterministic assembly does not infer causal links."
        )
    return "\n".join(lines)


def format_evidence_only_answer(
    *,
    query: str,
    context_items: list[ContextItem],
    fallback_reason: str,
    hop_trace: dict[str, Any] | None = None,
) -> str:
    """Build a transparent, citation-backed extractive response without fabricated synthesis."""
    if hop_trace and hop_trace.get("multi_hop_used"):
        return _format_multi_hop_evidence_only(
            query=query,
            context_items=context_items,
            fallback_reason=fallback_reason,
            hop_trace=hop_trace,
        )

    lines = [
        f"**Evidence-Only Mode** ({fallback_reason})",
        "",
        f"Showing top retrieved verbatim passages for: *{query}*",
    ]
    missing = (hop_trace or {}).get("missing_hops") or []
    if missing:
        lines.append("")
        lines.append("> **Incomplete Evidence Notice:** Some required target evidence could not be established:")
        for m in missing:
            lines.append(
                f"> - Step {m['hop_number']} (*\"{m['subquery']}\"*): {m.get('reason') or 'Insufficient evidence.'}"
            )
    lines.extend(["", "### Direct Evidence"])
    for item in context_items:
        p_label = _page_label(item)
        snippet = _format_snippet(item.text)
        lines.append(
            f"- [{item.paper_title}, {p_label}] *(Section: {item.section})*: \"{snippet}\""
        )

    lines.extend(
        [
            "",
            "### Synthesis / Interpretation",
            "No LLM synthesis was generated because external generation is unavailable or disabled. "
            "Review the verified direct evidence passages above.",
        ]
    )
    return "\n".join(lines)
