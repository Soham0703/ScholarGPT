import React from "react";

export type BadgeTone = "neutral" | "accent" | "success" | "warning" | "danger";

const TONE_CLASSES: Record<BadgeTone, string> = {
  neutral: "bg-[#181F2C] text-slate-300 border-[#232B3A]",
  accent: "bg-[#3B82F6]/12 text-[#93C5FD] border-[#3B82F6]/30",
  success: "bg-[#10B981]/12 text-[#6EE7B7] border-[#10B981]/30",
  warning: "bg-[#F59E0B]/12 text-[#FCD34D] border-[#F59E0B]/30",
  danger: "bg-[#EF4444]/12 text-[#FCA5A5] border-[#EF4444]/30",
};

interface BadgeProps {
  tone?: BadgeTone;
  mono?: boolean;
  children: React.ReactNode;
  className?: string;
}

export function Badge({
  tone = "neutral",
  mono = false,
  children,
  className = "",
}: BadgeProps) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-xs font-medium border ${
        mono ? "font-mono tabular-nums" : ""
      } ${TONE_CLASSES[tone]} ${className}`}
    >
      {children}
    </span>
  );
}
