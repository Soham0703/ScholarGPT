import React, { useEffect, useState } from "react";
import { FolderPlus } from "lucide-react";

import { ApiClientError } from "../../api/client";
import { useWorkspace } from "../../context/WorkspaceContext";
import { Button } from "../ui/Button";
import { Modal } from "../ui/Modal";
import { ToastBanner } from "../ui/ToastBanner";

export function CreateWorkspaceModal() {
  const { createWorkspaceModalOpen, setCreateWorkspaceModalOpen, createWorkspace } =
    useWorkspace();
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (createWorkspaceModalOpen) {
      setError(null);
    }
  }, [createWorkspaceModalOpen]);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = name.trim();
    if (!trimmed || submitting) {
      if (!trimmed) setError("Workspace name is required.");
      return;
    }

    setSubmitting(true);
    setError(null);
    try {
      await createWorkspace(trimmed, description);
      setName("");
      setDescription("");
      setCreateWorkspaceModalOpen(false);
    } catch (err) {
      setError(
        err instanceof ApiClientError ? err.message : "Failed to create workspace."
      );
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <Modal
      open={createWorkspaceModalOpen}
      onClose={() => {
        if (!submitting) setCreateWorkspaceModalOpen(false);
      }}
      title="Create Research Workspace"
      subtitle="Workspaces isolate uploaded PDFs, FAISS indexes, chats, comparisons, and knowledge graphs."
    >
      <form onSubmit={handleSubmit} className="space-y-4">
        {error && <ToastBanner tone="error" message={error} />}

        <div>
          <label
            htmlFor="workspace-name"
            className="mb-1.5 block text-xs font-medium text-slate-300"
          >
            Workspace Name <span className="text-[#EF4444]">*</span>
          </label>
          <input
            id="workspace-name"
            type="text"
            required
            maxLength={120}
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="e.g., Retrieval-Augmented Generation Survey"
            className="w-full rounded-md border border-[#232B3A] bg-[#0B0E14] px-3 py-2 text-sm text-slate-100 placeholder:text-slate-500 focus:border-[#3B82F6] focus:outline-none"
          />
        </div>

        <div>
          <label
            htmlFor="workspace-description"
            className="mb-1.5 block text-xs font-medium text-slate-300"
          >
            Description <span className="text-slate-500">(optional)</span>
          </label>
          <textarea
            id="workspace-description"
            rows={3}
            maxLength={500}
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            placeholder="Research objective, corpus scope, or benchmark focus..."
            className="w-full resize-none rounded-md border border-[#232B3A] bg-[#0B0E14] px-3 py-2 text-sm text-slate-100 placeholder:text-slate-500 focus:border-[#3B82F6] focus:outline-none"
          />
        </div>

        <div className="flex items-center justify-end gap-2 pt-2">
          <Button
            variant="ghost"
            disabled={submitting}
            onClick={() => setCreateWorkspaceModalOpen(false)}
          >
            Cancel
          </Button>
          <Button
            type="submit"
            variant="primary"
            loading={submitting}
            icon={<FolderPlus className="h-4 w-4" />}
          >
            Create Workspace
          </Button>
        </div>
      </form>
    </Modal>
  );
}
