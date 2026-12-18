import React, { useRef, useState } from "react";
import { FileUp, Loader2, Upload } from "lucide-react";

import { ApiClientError } from "../../api/client";
import { api } from "../../api/endpoints";
import type { PaperResponse } from "../../api/types";
import { Button } from "../ui/Button";
import { ToastBanner } from "../ui/ToastBanner";

interface UploadDropzoneProps {
  workspaceId: string;
  maxUploadMb: number;
  maxPagesPerPdf: number;
  onUploaded: (paper: PaperResponse) => Promise<void> | void;
  onInspectExisting: (paperId: string) => void;
}

export function UploadDropzone({
  workspaceId,
  maxUploadMb,
  maxPagesPerPdf,
  onUploaded,
  onInspectExisting,
}: UploadDropzoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [activeFilename, setActiveFilename] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<{
    tone: "success" | "warning" | "error";
    title: string;
    message: string;
    existingPaperId?: string;
  } | null>(null);

  async function processFile(file: File) {
    if (uploading) return;
    setFeedback(null);

    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setFeedback({
        tone: "error",
        title: "Invalid file type",
        message: `"${file.name}" is not a .pdf file. Only valid PDF documents are accepted.`,
      });
      return;
    }

    const maxBytes = maxUploadMb * 1024 * 1024;
    if (file.size > maxBytes) {
      setFeedback({
        tone: "error",
        title: "File exceeds upload limit",
        message: `"${file.name}" is ${(file.size / (1024 * 1024)).toFixed(2)} MB, exceeding the configured ${maxUploadMb} MB backend limit.`,
      });
      return;
    }

    setUploading(true);
    setActiveFilename(file.name);
    try {
      const created = await api.uploadDocument(workspaceId, file);
      await onUploaded(created);
      setFeedback({
        tone: created.injection_flagged ? "warning" : "success",
        title: created.injection_flagged
          ? "Paper ingested with security flag"
          : "Paper ingested successfully",
        message: created.injection_flagged
          ? `"${created.title || created.original_filename}" (${created.page_count} pages, ${created.chunk_count} chunks) was saved cleanly and flagged for instruction-like text. Run workspace indexing before querying.`
          : `"${created.title || created.original_filename}" (${created.page_count} pages, ${created.chunk_count} chunks) extracted cleanly. Run workspace indexing to embed chunks into FAISS.`,
      });
    } catch (err) {
      if (err instanceof ApiClientError && err.status === 409) {
        setFeedback({
          tone: "warning",
          title: "Duplicate PDF detected (HTTP 409)",
          message: err.message,
          existingPaperId: err.existingPaperId,
        });
      } else {
        setFeedback({
          tone: "error",
          title: "PDF ingestion failed",
          message:
            err instanceof ApiClientError
              ? err.message
              : "Unexpected upload error while parsing PDF.",
        });
      }
    } finally {
      setUploading(false);
      setActiveFilename(null);
      if (inputRef.current) {
        inputRef.current.value = "";
      }
    }
  }

  function handleDrop(e: React.DragEvent) {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      void processFile(file);
    }
  }

  return (
    <div className="space-y-3">
      <div
        onDragEnter={(e) => {
          e.preventDefault();
          setDragActive(true);
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setDragActive(true);
        }}
        onDragLeave={(e) => {
          e.preventDefault();
          setDragActive(false);
        }}
        onDrop={handleDrop}
        className={`flex flex-col items-center justify-center rounded-lg border border-dashed px-6 py-7 text-center transition-colors ${
          dragActive
            ? "border-[#3B82F6] bg-[#3B82F6]/10"
            : "border-[#232B3A] bg-[#0B0E14]/60 hover:border-slate-600"
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".pdf,application/pdf"
          disabled={uploading}
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) void processFile(file);
          }}
        />

        {uploading ? (
          <Loader2 className="h-7 w-7 animate-spin text-[#38BDF8]" />
        ) : (
          <div className="flex h-10 w-10 items-center justify-center rounded-md border border-[#232B3A] bg-[#121721] text-[#38BDF8]">
            <FileUp className="h-5 w-5" />
          </div>
        )}

        <p className="mt-3 text-sm font-medium text-slate-200">
          {uploading
            ? `Parsing and chunking "${activeFilename}"...`
            : "Drop a scientific PDF here, or browse to upload"}
        </p>
        <p className="mt-1 font-mono text-xs text-slate-400">
          Validates PDF signature & SHA-256 deduplication · Max {maxUploadMb} MB · Max{" "}
          {maxPagesPerPdf} pages
        </p>

        <div className="mt-4">
          <Button
            variant="primary"
            size="sm"
            disabled={uploading}
            loading={uploading}
            icon={<Upload className="h-3.5 w-3.5" />}
            onClick={() => inputRef.current?.click()}
          >
            Select PDF File
          </Button>
        </div>
      </div>

      {feedback && (
        <ToastBanner
          tone={feedback.tone}
          title={feedback.title}
          message={feedback.message}
          onDismiss={() => setFeedback(null)}
          action={
            feedback.existingPaperId ? (
              <Button
                variant="secondary"
                size="sm"
                onClick={() => onInspectExisting(feedback.existingPaperId!)}
              >
                Inspect Existing Paper
              </Button>
            ) : undefined
          }
        />
      )}
    </div>
  );
}
