import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from "react";

import { ApiClientError } from "../api/client";
import { api } from "../api/endpoints";
import type {
  HealthResponse,
  PaperResponse,
  WorkspaceIndexStatusResponse,
  WorkspaceResponse,
} from "../api/types";

const STORAGE_KEY = "scholargpt.selectedWorkspaceId";

interface WorkspaceContextValue {
  health: HealthResponse | null;
  healthLoading: boolean;
  healthError: string | null;

  workspaces: WorkspaceResponse[];
  workspacesLoading: boolean;
  workspacesError: string | null;

  selectedWorkspaceId: string | null;
  selectedWorkspace: WorkspaceResponse | null;
  selectWorkspace: (workspaceId: string) => void;

  papers: PaperResponse[];
  papersLoading: boolean;
  papersError: string | null;

  indexStatus: WorkspaceIndexStatusResponse | null;
  indexStatusLoading: boolean;
  indexingInProgress: boolean;

  createWorkspaceModalOpen: boolean;
  setCreateWorkspaceModalOpen: (open: boolean) => void;

  refreshHealth: () => Promise<void>;
  refreshWorkspaces: () => Promise<void>;
  refreshWorkspaceData: (workspaceId?: string | null) => Promise<void>;
  createWorkspace: (name: string, description?: string) => Promise<WorkspaceResponse>;
  triggerIndexing: (forceReindex?: boolean) => Promise<WorkspaceIndexStatusResponse | null>;
}

const WorkspaceContext = createContext<WorkspaceContextValue | undefined>(undefined);

function getStoredWorkspaceId(): string | null {
  try {
    return window.localStorage.getItem(STORAGE_KEY);
  } catch {
    return null;
  }
}

function setStoredWorkspaceId(id: string | null): void {
  try {
    if (id) {
      window.localStorage.setItem(STORAGE_KEY, id);
    } else {
      window.localStorage.removeItem(STORAGE_KEY);
    }
  } catch {
    // Ignore storage quota/privacy mode failures
  }
}

export function WorkspaceProvider({ children }: { children: React.ReactNode }) {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [workspaces, setWorkspaces] = useState<WorkspaceResponse[]>([]);
  const [workspacesLoading, setWorkspacesLoading] = useState(true);
  const [workspacesError, setWorkspacesError] = useState<string | null>(null);

  const [selectedWorkspaceId, setSelectedWorkspaceId] = useState<string | null>(() =>
    getStoredWorkspaceId()
  );

  const [papers, setPapers] = useState<PaperResponse[]>([]);
  const [papersLoading, setPapersLoading] = useState(false);
  const [papersError, setPapersError] = useState<string | null>(null);

  const [indexStatus, setIndexStatus] = useState<WorkspaceIndexStatusResponse | null>(null);
  const [indexStatusLoading, setIndexStatusLoading] = useState(false);
  const [indexingInProgress, setIndexingInProgress] = useState(false);

  const [createWorkspaceModalOpen, setCreateWorkspaceModalOpen] = useState(false);

  const refreshHealth = useCallback(async () => {
    setHealthLoading(true);
    setHealthError(null);
    try {
      const res = await api.getHealth();
      setHealth(res);
    } catch (err) {
      const message =
        err instanceof ApiClientError ? err.message : "Failed to load backend health.";
      setHealthError(message);
      setHealth(null);
    } finally {
      setHealthLoading(false);
    }
  }, []);

  const refreshWorkspaces = useCallback(async () => {
    setWorkspacesLoading(true);
    setWorkspacesError(null);
    try {
      const list = await api.listWorkspaces();
      setWorkspaces(list);

      setSelectedWorkspaceId((prev) => {
        if (prev && list.some((ws) => ws.id === prev)) {
          setStoredWorkspaceId(prev);
          return prev;
        }
        const nextId = list.length > 0 ? list[0].id : null;
        setStoredWorkspaceId(nextId);
        return nextId;
      });
    } catch (err) {
      const message =
        err instanceof ApiClientError ? err.message : "Failed to fetch workspaces.";
      setWorkspacesError(message);
    } finally {
      setWorkspacesLoading(false);
    }
  }, []);

  const refreshWorkspaceData = useCallback(
    async (explicitId?: string | null) => {
      const targetId = explicitId !== undefined ? explicitId : selectedWorkspaceId;
      if (!targetId) {
        setPapers([]);
        setIndexStatus(null);
        setPapersError(null);
        return;
      }

      setPapersLoading(true);
      setIndexStatusLoading(true);
      setPapersError(null);
      try {
        const [docsRes, idxRes] = await Promise.all([
          api.listDocuments(targetId),
          api.getIndexStatus(targetId),
        ]);
        setPapers(docsRes);
        setIndexStatus(idxRes);
      } catch (err) {
        if (err instanceof ApiClientError && err.status === 404) {
          // Persisted workspace no longer exists: safely clear and reload workspace list
          setStoredWorkspaceId(null);
          await refreshWorkspaces();
          return;
        }
        const message =
          err instanceof ApiClientError
            ? err.message
            : "Failed to load workspace papers and index state.";
        setPapersError(message);
      } finally {
        setPapersLoading(false);
        setIndexStatusLoading(false);
      }
    },
    [selectedWorkspaceId, refreshWorkspaces]
  );

  const selectWorkspace = useCallback((workspaceId: string) => {
    setSelectedWorkspaceId(workspaceId);
    setStoredWorkspaceId(workspaceId);
  }, []);

  const createWorkspace = useCallback(
    async (name: string, description?: string): Promise<WorkspaceResponse> => {
      const created = await api.createWorkspace({
        name: name.trim(),
        description: description?.trim() ? description.trim() : null,
      });
      setWorkspaces((prev) => [created, ...prev]);
      setSelectedWorkspaceId(created.id);
      setStoredWorkspaceId(created.id);
      return created;
    },
    []
  );

  const triggerIndexing = useCallback(
    async (forceReindex = false): Promise<WorkspaceIndexStatusResponse | null> => {
      if (!selectedWorkspaceId || indexingInProgress) return null;
      setIndexingInProgress(true);
      try {
        const statusRes = await api.indexWorkspace(selectedWorkspaceId, {
          forceReindex,
        });
        setIndexStatus(statusRes);
        return statusRes;
      } finally {
        setIndexingInProgress(false);
      }
    },
    [selectedWorkspaceId, indexingInProgress]
  );

  useEffect(() => {
    void refreshHealth();
    void refreshWorkspaces();
  }, [refreshHealth, refreshWorkspaces]);

  useEffect(() => {
    void refreshWorkspaceData(selectedWorkspaceId);
  }, [selectedWorkspaceId, refreshWorkspaceData]);

  const selectedWorkspace = useMemo(
    () => workspaces.find((ws) => ws.id === selectedWorkspaceId) ?? null,
    [workspaces, selectedWorkspaceId]
  );

  const value: WorkspaceContextValue = {
    health,
    healthLoading,
    healthError,
    workspaces,
    workspacesLoading,
    workspacesError,
    selectedWorkspaceId,
    selectedWorkspace,
    selectWorkspace,
    papers,
    papersLoading,
    papersError,
    indexStatus,
    indexStatusLoading,
    indexingInProgress,
    createWorkspaceModalOpen,
    setCreateWorkspaceModalOpen,
    refreshHealth,
    refreshWorkspaces,
    refreshWorkspaceData,
    createWorkspace,
    triggerIndexing,
  };

  return <WorkspaceContext.Provider value={value}>{children}</WorkspaceContext.Provider>;
}

export function useWorkspace(): WorkspaceContextValue {
  const ctx = useContext(WorkspaceContext);
  if (!ctx) {
    throw new Error("useWorkspace must be used inside WorkspaceProvider.");
  }
  return ctx;
}
