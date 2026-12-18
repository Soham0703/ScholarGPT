import type { BackendDomainErrorBody } from "./types";

export class ApiClientError extends Error {
  readonly status: number;
  readonly code: string;
  readonly existingPaperId?: string;

  constructor(
    message: string,
    opts: { status: number; code?: string; existingPaperId?: string }
  ) {
    super(message);
    this.name = "ApiClientError";
    this.status = opts.status;
    this.code = opts.code ?? "api_error";
    this.existingPaperId = opts.existingPaperId;
  }
}

function parseErrorBody(payload: BackendDomainErrorBody | null, status: number): ApiClientError {
  if (payload?.error) {
    return new ApiClientError(
      payload.error.message || `Request failed with HTTP ${status}.`,
      {
        status,
        code: payload.error.code || `http_${status}`,
        existingPaperId: payload.error.existing_paper_id,
      }
    );
  }

  if (typeof payload?.detail === "string") {
    return new ApiClientError(payload.detail, { status, code: `http_${status}` });
  }

  if (Array.isArray(payload?.detail) && payload.detail.length > 0) {
    const first = payload.detail[0];
    const loc = Array.isArray(first.loc) ? first.loc.join(".") : "input";
    return new ApiClientError(`${loc}: ${first.msg || "Validation error"}`, {
      status,
      code: "validation_error",
    });
  }

  return new ApiClientError(`Server returned HTTP ${status}.`, {
    status,
    code: `http_${status}`,
  });
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const isFormData = typeof FormData !== "undefined" && init.body instanceof FormData;
  const headers = new Headers(init.headers);
  if (!isFormData && init.body !== undefined && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  let response: Response;
  try {
    response = await fetch(path, { ...init, headers });
  } catch (err) {
    const msg = err instanceof Error ? err.message : "Network connection failed.";
    throw new ApiClientError(
      `Unable to reach ScholarGPT backend (${msg}). Ensure FastAPI is running on port 8000.`,
      { status: 0, code: "network_error" }
    );
  }

  let parsed: unknown = null;
  const contentType = response.headers.get("content-type") ?? "";
  if (contentType.includes("application/json")) {
    try {
      parsed = await response.json();
    } catch {
      parsed = null;
    }
  } else {
    const text = await response.text();
    if (text && !response.ok) {
      throw new ApiClientError(text.slice(0, 240), {
        status: response.status,
        code: `http_${response.status}`,
      });
    }
  }

  if (!response.ok) {
    throw parseErrorBody(parsed as BackendDomainErrorBody | null, response.status);
  }

  return parsed as T;
}

export const apiClient = {
  get<T>(path: string, signal?: AbortSignal): Promise<T> {
    return request<T>(path, { method: "GET", signal });
  },

  post<T>(path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
    return request<T>(path, {
      method: "POST",
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal,
    });
  },

  delete<T>(path: string, signal?: AbortSignal): Promise<T> {
    return request<T>(path, { method: "DELETE", signal });
  },

  upload<T>(path: string, formData: FormData, signal?: AbortSignal): Promise<T> {
    return request<T>(path, {
      method: "POST",
      body: formData,
      signal,
    });
  },
};
