import React, { useEffect, useState } from "react";
import { NavLink, Outlet } from "react-router-dom";
import {
  AlertTriangle,
  BarChart3,
  BookOpen,
  Database,
  FolderPlus,
  GitCompare,
  LayoutDashboard,
  Menu,
  MessageSquare,
  Network,
  RefreshCw,
  X,
} from "lucide-react";

import { useWorkspace } from "../../context/WorkspaceContext";
import { Badge } from "../ui/Badge";
import { Button } from "../ui/Button";
import { CreateWorkspaceModal } from "./CreateWorkspaceModal";

interface NavItem {
  to: string;
  label: string;
  icon: React.ElementType;
  implemented: boolean;
}

const NAV_ITEMS: NavItem[] = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard, implemented: true },
  { to: "/library", label: "Library", icon: BookOpen, implemented: true },
  { to: "/chat", label: "Research Chat", icon: MessageSquare, implemented: true },
  { to: "/compare", label: "Compare", icon: GitCompare, implemented: true },
  { to: "/contradictions", label: "Contradictions", icon: AlertTriangle, implemented: true },
  { to: "/graph", label: "Knowledge Graph", icon: Network, implemented: true },
  { to: "/eval", label: "Evaluation Lab", icon: BarChart3, implemented: true },
];

export function AppShell() {
  const {
    health,
    healthLoading,
    healthError,
    workspaces,
    workspacesLoading,
    selectedWorkspaceId,
    selectWorkspace,
    indexStatus,
    indexStatusLoading,
    indexingInProgress,
    setCreateWorkspaceModalOpen,
    refreshHealth,
    refreshWorkspaceData,
  } = useWorkspace();

  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  useEffect(() => {
    if (!mobileMenuOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMobileMenuOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [mobileMenuOpen]);

  const healthOk = health?.status === "ok" && health.database_ok;
  const vectorReady = Boolean(indexStatus?.vector_index_ready);
  const vectorCount = indexStatus?.total_vectors ?? 0;

  const sidebarContent = (
    <div className="flex h-full flex-col bg-[#121721] text-slate-200">
      {/* Brand header */}
      <div className="flex h-14 items-center justify-between border-b border-[#232B3A] px-4">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md border border-[#3B82F6]/40 bg-[#3B82F6]/15 text-[#38BDF8] font-mono text-xs font-semibold">
            SG
          </div>
          <div className="min-w-0">
            <p className="truncate text-sm font-semibold tracking-tight text-slate-100">
              ScholarGPT
            </p>
            <p className="truncate text-[11px] text-slate-400">
              Research Intelligence
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={() => setMobileMenuOpen(false)}
          aria-label="Close navigation"
          className="rounded p-1 text-slate-400 hover:bg-[#181F2C] hover:text-slate-100 lg:hidden"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Workspace switcher inside sidebar */}
      <div className="border-b border-[#232B3A] p-3">
        <div className="mb-1.5 flex items-center justify-between">
          <span className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
            Workspace
          </span>
          <button
            type="button"
            onClick={() => setCreateWorkspaceModalOpen(true)}
            className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-medium text-[#38BDF8] hover:bg-[#181F2C]"
          >
            <FolderPlus className="h-3 w-3" />
            New
          </button>
        </div>

        <div>
          <select
            aria-label="Active workspace"
            disabled={workspacesLoading || workspaces.length === 0}
            value={selectedWorkspaceId ?? ""}
            onChange={(e) => selectWorkspace(e.target.value)}
            className="w-full rounded-md border border-[#232B3A] bg-[#0B0E14] px-2.5 py-1.5 text-xs font-medium text-slate-100 focus:border-[#3B82F6] focus:outline-none disabled:opacity-50"
          >
            {workspaces.length === 0 ? (
              <option value="">
                {workspacesLoading ? "Loading workspaces..." : "No workspaces yet"}
              </option>
            ) : (
              workspaces.map((ws) => (
                <option key={ws.id} value={ws.id}>
                  {ws.name} ({ws.paper_count})
                </option>
              ))
            )}
          </select>
        </div>
      </div>

      {/* Navigation */}
      <nav className="flex-1 space-y-1 overflow-y-auto px-2.5 py-3" aria-label="Main navigation">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          return (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.to === "/"}
              onClick={() => setMobileMenuOpen(false)}
              className={({ isActive }) =>
                `flex items-center justify-between rounded-md px-2.5 py-2 text-xs font-medium transition-colors ${
                  isActive
                    ? "bg-[#181F2C] text-slate-100 border border-[#232B3A]"
                    : "text-slate-400 hover:bg-[#181F2C]/60 hover:text-slate-200 border border-transparent"
                }`
              }
            >
              <span className="flex items-center gap-2.5 min-w-0">
                <Icon className="h-4 w-4 shrink-0" />
                <span className="truncate">{item.label}</span>
              </span>
              {!item.implemented && (
                <span className="rounded border border-[#232B3A] bg-[#0B0E14] px-1.5 py-0.5 font-mono text-[10px] text-slate-500">
                  Soon
                </span>
              )}
            </NavLink>
          );
        })}
      </nav>

      {/* Footer system constraint reminder */}
      <div className="border-t border-[#232B3A] px-3.5 py-3 text-[11px] text-slate-500">
        <p className="font-medium text-slate-400">Evidence-Grounded RAG</p>
        <p className="mt-0.5 font-mono text-[10px]">
          FAISS + BM25 + FlashRank · Local SQLite
        </p>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen bg-[#0B0E14] text-slate-100">
      {/* Desktop persistent sidebar */}
      <aside className="hidden w-60 shrink-0 border-r border-[#232B3A] lg:block">
        <div className="sticky top-0 h-screen">{sidebarContent}</div>
      </aside>

      {/* Mobile slide-over drawer */}
      {mobileMenuOpen && (
        <div
          className="fixed inset-0 z-40 flex lg:hidden"
          role="dialog"
          aria-modal="true"
          aria-label="Mobile navigation"
        >
          <div
            className="fixed inset-0 bg-black/70"
            onClick={() => setMobileMenuOpen(false)}
          />
          <div className="relative z-50 w-64 max-w-[80vw] border-r border-[#232B3A]">
            {sidebarContent}
          </div>
        </div>
      )}

      {/* Main workspace region */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top Context Bar */}
        <header className="sticky top-0 z-20 flex min-h-14 flex-wrap items-center justify-between gap-3 border-b border-[#232B3A] bg-[#0B0E14]/95 px-4 py-2 backdrop-blur sm:px-6">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              aria-label="Open navigation menu"
              className="rounded-md border border-[#232B3A] bg-[#121721] p-1.5 text-slate-300 hover:bg-[#181F2C] lg:hidden"
            >
              <Menu className="h-4 w-4" />
            </button>

            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <span className="text-xs text-slate-400 hidden sm:inline">Active Workspace:</span>
                <span className="truncate text-sm font-semibold text-slate-100">
                  {workspaces.find((w) => w.id === selectedWorkspaceId)?.name ??
                    (workspacesLoading ? "Loading..." : "None Selected")}
                </span>
              </div>
              {selectedWorkspaceId && (
                <p className="truncate font-mono text-[11px] text-slate-500">
                  id:{selectedWorkspaceId}
                </p>
              )}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Index status pill */}
            {selectedWorkspaceId && (
              <Badge
                tone={
                  indexingInProgress
                    ? "accent"
                    : vectorReady
                    ? "success"
                    : "warning"
                }
                mono
              >
                <Database className="h-3 w-3" />
                {indexingInProgress
                  ? "Indexing..."
                  : indexStatusLoading
                  ? "Checking index..."
                  : vectorReady
                  ? `Index Ready · ${vectorCount} vec`
                  : "Index Pending"}
              </Badge>
            )}

            {/* Backend health pill */}
            <Badge
              tone={
                healthLoading
                  ? "neutral"
                  : healthError || !healthOk
                  ? "danger"
                  : "success"
              }
              mono
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  healthLoading
                    ? "bg-slate-400"
                    : healthError || !healthOk
                    ? "bg-[#EF4444]"
                    : "bg-[#10B981]"
                }`}
              />
              {healthLoading
                ? "Checking API"
                : healthError || !healthOk
                ? "Backend Offline"
                : `API ${health.version}`}
            </Badge>

            <Button
              variant="ghost"
              size="sm"
              aria-label="Refresh workspace status"
              icon={<RefreshCw className="h-3.5 w-3.5" />}
              onClick={() => {
                void refreshHealth();
                void refreshWorkspaceData();
              }}
            >
              <span className="hidden sm:inline">Refresh</span>
            </Button>
          </div>
        </header>

        {/* Page body */}
        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6">
          <Outlet />
        </main>
      </div>

      <CreateWorkspaceModal />
    </div>
  );
}
