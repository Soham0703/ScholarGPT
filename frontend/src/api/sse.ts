import { ApiClientError } from "./client";
import type {
  BackendDomainErrorBody,
  QARequest,
  QASseDoneEvent,
  QASseTokenEvent,
  QASseTraceEvent,
} from "./types";

export interface StreamQAHandlers {
  onTrace?: (payload: QASseTraceEvent) => void;
  onToken?: (payload: QASseTokenEvent) => void;
  onDone?: (payload: QASseDoneEvent) => void;
}

function parseErrorPayload(raw: string, status: number): ApiClientError {
  try {
    const body = JSON.parse(raw) as BackendDomainErrorBody;
    if (body?.error) {
      return new ApiClientError(body.error.message || `HTTP ${status}`, {
        status,
        code: body.error.code || `http_${status}`,
      });
    }
    if (typeof body?.detail === "string") {
      return new ApiClientError(body.detail, { status, code: `http_${status}` });
    }
  } catch {
    // Non-JSON body
  }
  return new ApiClientError(raw.slice(0, 240) || `HTTP ${status}`, {
    status,
    code: `http_${status}`,
  });
}

function dispatchSseBlock(block: string, handlers: StreamQAHandlers): boolean {
  const lines = block.split(/\r?\n/);
  let eventName = "";
  const dataLines: string[] = [];

  for (const line of lines) {
    if (!line || line.startsWith(":")) continue;
    if (line.startsWith("event:")) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trimStart());
    }
  }

  if (!eventName || dataLines.length === 0) return false;
  const rawJson = dataLines.join("\n");
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawJson);
  } catch {
    return false;
  }

  if (eventName === "trace") {
    handlers.onTrace?.(parsed as QASseTraceEvent);
  } else if (eventName === "token") {
    handlers.onToken?.(parsed as QASseTokenEvent);
  } else if (eventName === "done") {
    handlers.onDone?.(parsed as QASseDoneEvent);
    return true;
  }
  return false;
}

export async function streamQA(
  workspaceId: string,
  payload: QARequest,
  handlers: StreamQAHandlers,
  signal?: AbortSignal
): Promise<void> {
  const url = `/api/workspaces/${encodeURIComponent(workspaceId)}/qa/stream`;
  let response: Response;
  try {
    response = await fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
      },
      body: JSON.stringify(payload),
      signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw err;
    }
    const msg = err instanceof Error ? err.message : "Network connection failed.";
    throw new ApiClientError(
      `Unable to open streaming QA connection (${msg}).`,
      { status: 0, code: "network_error" }
    );
  }

  if (!response.ok) {
    const rawText = await response.text().catch(() => "");
    throw parseErrorPayload(rawText, response.status);
  }

  if (!response.body) {
    throw new ApiClientError("Streaming response body unavailable.", {
      status: response.status,
      code: "stream_unavailable",
    });
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let receivedDone = false;

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop() ?? "";

      for (const part of parts) {
        if (part.trim()) {
          if (dispatchSseBlock(part, handlers)) {
            receivedDone = true;
          }
        }
      }
    }

    buffer += decoder.decode();
    if (buffer.trim()) {
      for (const part of buffer.split(/\r?\n\r?\n/)) {
        if (part.trim() && dispatchSseBlock(part, handlers)) {
          receivedDone = true;
        }
      }
    }
  } finally {
    reader.releaseLock();
  }

  if (!receivedDone) {
    throw new ApiClientError(
      "Response stream ended before completion metadata arrived. You can retry with Sync QA.",
      { status: 0, code: "stream_interrupted" }
    );
  }
}
