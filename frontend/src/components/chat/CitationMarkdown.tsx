import React from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { AlertTriangle, BookOpenCheck } from "lucide-react";

import type { InvalidCitationSchema, VerifiedCitationSchema } from "../../api/types";

interface CitationMarkdownProps {
  content: string;
  verifiedCitations: VerifiedCitationSchema[];
  invalidCitations?: InvalidCitationSchema[];
  selectedChunkId?: string | null;
  onSelectCitation: (citation: VerifiedCitationSchema) => void;
}

const BRACKET_TOKEN_RE = /(\[[^\[\]\n]{3,200}\])/g;

function normalizeRef(text: string): string {
  return text.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
}

function matchVerifiedCitation(
  token: string,
  verified: VerifiedCitationSchema[]
): VerifiedCitationSchema | undefined {
  const exact = verified.find((c) => c.raw_citation === token);
  if (exact) return exact;

  const inner = token.slice(1, -1).trim();
  const normInner = normalizeRef(inner);
  return verified.find((c) => normalizeRef(c.raw_citation) === normInner);
}

function matchInvalidCitation(
  token: string,
  invalid: InvalidCitationSchema[]
): InvalidCitationSchema | undefined {
  return invalid.find((c) => c.raw_citation === token);
}

function renderWithCitations(
  children: React.ReactNode,
  verified: VerifiedCitationSchema[],
  invalid: InvalidCitationSchema[],
  selectedChunkId: string | null | undefined,
  onSelectCitation: (citation: VerifiedCitationSchema) => void
): React.ReactNode {
  return React.Children.map(children, (child) => {
    if (typeof child === "string") {
      const parts = child.split(BRACKET_TOKEN_RE);
      if (parts.length === 1) return child;

      return parts.map((part, idx) => {
        if (!part.startsWith("[") || !part.endsWith("]")) {
          return part;
        }
        if (part === "[Unverified citation removed]") {
          return (
            <span
              key={idx}
              className="mx-0.5 inline-flex items-center gap-1 rounded border border-[#F59E0B]/40 bg-[#F59E0B]/12 px-1.5 py-0.5 font-mono text-[11px] text-[#FCD34D]"
              title="Citation removed because it failed page or paper verification"
            >
              <AlertTriangle className="h-2.5 w-2.5" />
              Unverified citation removed
            </span>
          );
        }

        const verifiedMatch = matchVerifiedCitation(part, verified);
        if (verifiedMatch) {
          const isSelected = selectedChunkId === verifiedMatch.chunk_id;
          return (
            <button
              key={idx}
              type="button"
              onClick={() => onSelectCitation(verifiedMatch)}
              title={`Inspect ${verifiedMatch.paper_title} (${verifiedMatch.section}, pp. ${verifiedMatch.page_start}-${verifiedMatch.page_end})`}
              className={`mx-0.5 inline-flex items-center gap-1 rounded border px-1.5 py-0.5 font-mono text-[11px] transition-colors ${
                isSelected
                  ? "border-[#38BDF8] bg-[#3B82F6]/25 text-white"
                  : "border-[#3B82F6]/35 bg-[#3B82F6]/12 text-[#93C5FD] hover:border-[#38BDF8] hover:bg-[#3B82F6]/20"
              }`}
            >
              <BookOpenCheck className="h-2.5 w-2.5 shrink-0" />
              <span>{part.slice(1, -1)}</span>
            </button>
          );
        }

        const invalidMatch = matchInvalidCitation(part, invalid);
        if (invalidMatch) {
          return (
            <span
              key={idx}
              title={invalidMatch.reason}
              className="mx-0.5 inline-flex items-center gap-1 rounded border border-[#EF4444]/40 bg-[#EF4444]/12 px-1.5 py-0.5 font-mono text-[11px] text-[#FCA5A5]"
            >
              <AlertTriangle className="h-2.5 w-2.5 shrink-0" />
              {part}
            </span>
          );
        }

        return part;
      });
    }

    if (React.isValidElement<{ children?: React.ReactNode }>(child) && child.props.children) {
      return React.cloneElement(child, {
        ...child.props,
        children: renderWithCitations(
          child.props.children,
          verified,
          invalid,
          selectedChunkId,
          onSelectCitation
        ),
      });
    }

    return child;
  });
}

export function CitationMarkdown({
  content,
  verifiedCitations,
  invalidCitations = [],
  selectedChunkId,
  onSelectCitation,
}: CitationMarkdownProps) {
  const wrap = (children: React.ReactNode) =>
    renderWithCitations(
      children,
      verifiedCitations,
      invalidCitations,
      selectedChunkId,
      onSelectCitation
    );

  return (
    <div className="space-y-2.5 text-sm leading-relaxed text-slate-200">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          h1: ({ children }) => (
            <h3 className="pt-1 text-base font-semibold text-slate-100">{wrap(children)}</h3>
          ),
          h2: ({ children }) => (
            <h4 className="pt-1 text-sm font-semibold text-slate-100">{wrap(children)}</h4>
          ),
          h3: ({ children }) => (
            <h5 className="pt-1 text-xs font-semibold uppercase tracking-wider text-[#38BDF8]">
              {wrap(children)}
            </h5>
          ),
          h4: ({ children }) => (
            <h6 className="pt-1 text-xs font-semibold text-slate-200">{wrap(children)}</h6>
          ),
          p: ({ children }) => <p className="leading-relaxed text-slate-200">{wrap(children)}</p>,
          ul: ({ children }) => (
            <ul className="list-disc space-y-1.5 pl-5 text-slate-200">{children}</ul>
          ),
          ol: ({ children }) => (
            <ol className="list-decimal space-y-1.5 pl-5 text-slate-200">{children}</ol>
          ),
          li: ({ children }) => <li className="leading-relaxed">{wrap(children)}</li>,
          blockquote: ({ children }) => (
            <blockquote className="border-l-2 border-[#3B82F6]/50 pl-3 text-xs italic text-slate-300">
              {wrap(children)}
            </blockquote>
          ),
          table: ({ children }) => (
            <div className="overflow-x-auto rounded border border-[#232B3A]">
              <table className="w-full text-left text-xs">{children}</table>
            </div>
          ),
          th: ({ children }) => (
            <th className="border-b border-[#232B3A] bg-[#0B0E14] px-3 py-2 font-semibold text-slate-200">
              {wrap(children)}
            </th>
          ),
          td: ({ children }) => (
            <td className="border-b border-[#232B3A] px-3 py-2 text-slate-300">
              {wrap(children)}
            </td>
          ),
          code: ({ children, className }) => {
            const isBlock = Boolean(className?.includes("language-"));
            return isBlock ? (
              <code className="block overflow-x-auto rounded border border-[#232B3A] bg-[#0B0E14] p-3 font-mono text-xs text-slate-200">
                {children}
              </code>
            ) : (
              <code className="rounded bg-[#0B0E14] px-1.5 py-0.5 font-mono text-xs text-[#38BDF8]">
                {children}
              </code>
            );
          },
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
}
