import { Trash2 } from "lucide-react";

import type { PaperResponse } from "../../api/types";
import { Button } from "../ui/Button";
import { Modal } from "../ui/Modal";
import { ToastBanner } from "../ui/ToastBanner";

interface DeletePaperModalProps {
  paper: PaperResponse | null;
  deleting: boolean;
  error: string | null;
  onCancel: () => void;
  onConfirm: () => void;
}

export function DeletePaperModal({
  paper,
  deleting,
  error,
  onCancel,
  onConfirm,
}: DeletePaperModalProps) {
  return (
    <Modal
      open={Boolean(paper)}
      onClose={() => {
        if (!deleting) onCancel();
      }}
      title="Delete Paper from Workspace"
      subtitle={paper ? paper.title || paper.original_filename : undefined}
    >
      {paper && (
        <div className="space-y-4">
          {error && <ToastBanner tone="error" message={error} />}

          <p className="text-sm text-slate-300">
            Are you sure you want to permanently remove{" "}
            <span className="font-semibold text-slate-100">
              {paper.title || paper.original_filename}
            </span>{" "}
            ({paper.chunk_count} chunks)?
          </p>

          <ToastBanner
            tone="warning"
            title="Index & Cleanup Notice"
            message="Deleting this document immediately removes its SQLite paper/chunk records, invalidates the BM25 corpus cache, cleans workspace knowledge graph provenance, and removes contradiction reports citing this paper. Deleted chunks cannot be retrieved, though stale vectors remain inside the FAISS file until you run Force Reindex."
          />

          <div className="flex items-center justify-end gap-2 pt-1">
            <Button variant="ghost" disabled={deleting} onClick={onCancel}>
              Cancel
            </Button>
            <Button
              variant="danger"
              loading={deleting}
              icon={<Trash2 className="h-3.5 w-3.5" />}
              onClick={onConfirm}
            >
              Delete Paper
            </Button>
          </div>
        </div>
      )}
    </Modal>
  );
}
