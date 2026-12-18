import { Link } from "react-router-dom";
import { ArrowLeft, BookOpen, Construction } from "lucide-react";

import { Badge } from "../components/ui/Badge";
import { Button } from "../components/ui/Button";
import { Card } from "../components/ui/Card";

interface ComingSoonPageProps {
  title: string;
  phaseLabel: string;
  description: string;
  backendEndpointSummary: string;
}

export function ComingSoonPage({
  title,
  phaseLabel,
  description,
  backendEndpointSummary,
}: ComingSoonPageProps) {
  return (
    <div className="mx-auto max-w-2xl space-y-6 py-6">
      <Card className="p-8">
        <div className="flex items-start gap-4">
          <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-md border border-[#232B3A] bg-[#181F2C] text-[#38BDF8]">
            <Construction className="h-5 w-5" />
          </div>
          <div className="min-w-0 space-y-2">
            <div className="flex flex-wrap items-center gap-2">
              <h1 className="text-lg font-semibold text-slate-100">{title}</h1>
              <Badge tone="accent" mono>
                Scheduled · {phaseLabel}
              </Badge>
            </div>
            <p className="text-sm leading-relaxed text-slate-300">{description}</p>
            <div className="rounded-md border border-[#232B3A] bg-[#0B0E14] px-3.5 py-2.5">
              <p className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
                Backend Integration Target
              </p>
              <p className="mt-1 font-mono text-xs text-slate-300">
                {backendEndpointSummary}
              </p>
            </div>
            <p className="text-xs text-slate-500">
              In Phase 2A, this route is intentionally an honest placeholder rather than simulated output.
            </p>
            <div className="flex flex-wrap items-center gap-2 pt-2">
              <Link to="/">
                <Button variant="secondary" size="sm" icon={<ArrowLeft className="h-3.5 w-3.5" />}>
                  Back to Dashboard
                </Button>
              </Link>
              <Link to="/library">
                <Button variant="primary" size="sm" icon={<BookOpen className="h-3.5 w-3.5" />}>
                  Manage Papers in Library
                </Button>
              </Link>
            </div>
          </div>
        </div>
      </Card>
    </div>
  );
}
