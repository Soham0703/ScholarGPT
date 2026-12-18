import React from "react";
import { AlertCircle, AlertTriangle, CheckCircle2, Info, X } from "lucide-react";

export type BannerTone = "info" | "success" | "warning" | "error";

const STYLE_MAP: Record<BannerTone, { wrap: string; Icon: React.ElementType }> = {
  info: {
    wrap: "bg-[#3B82F6]/10 border-[#3B82F6]/30 text-slate-200",
    Icon: Info,
  },
  success: {
    wrap: "bg-[#10B981]/10 border-[#10B981]/30 text-[#D1FAE5]",
    Icon: CheckCircle2,
  },
  warning: {
    wrap: "bg-[#F59E0B]/10 border-[#F59E0B]/30 text-[#FEF3C7]",
    Icon: AlertTriangle,
  },
  error: {
    wrap: "bg-[#EF4444]/10 border-[#EF4444]/35 text-[#FEE2E2]",
    Icon: AlertCircle,
  },
};

interface ToastBannerProps {
  tone: BannerTone;
  title?: string;
  message: string;
  action?: React.ReactNode;
  onDismiss?: () => void;
  className?: string;
}

export function ToastBanner({
  tone,
  title,
  message,
  action,
  onDismiss,
  className = "",
}: ToastBannerProps) {
  const { wrap, Icon } = STYLE_MAP[tone];
  return (
    <div
      className={`flex items-start gap-3 rounded-md border px-3.5 py-2.5 text-xs ${wrap} ${className}`}
      role={tone === "error" ? "alert" : "status"}
    >
      <Icon className="mt-0.5 h-4 w-4 shrink-0" />
      <div className="min-w-0 flex-1 space-y-0.5">
        {title && <p className="font-semibold">{title}</p>}
        <p className="leading-relaxed opacity-95">{message}</p>
        {action && <div className="pt-1">{action}</div>}
      </div>
      {onDismiss && (
        <button
          type="button"
          onClick={onDismiss}
          aria-label="Dismiss message"
          className="rounded p-0.5 opacity-70 hover:opacity-100"
        >
          <X className="h-3.5 w-3.5" />
        </button>
      )}
    </div>
  );
}
