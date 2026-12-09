import { getAccessToken, goToLogin } from "./auth";

export const INGEST = "/api/ingest";
export const QUERY = "/api/query";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function authHeaders(extra?: HeadersInit): Promise<Headers> {
  const headers = new Headers(extra);
  const token = await getAccessToken();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  return headers;
}

async function handleError(res: Response): Promise<never> {
  if (res.status === 401) goToLogin(); // the session ended (expired, revoked or user disabled)
  let detail = res.statusText;
  try {
    const body = await res.json();
    detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? body);
  } catch {
    /* non-JSON error body */
  }
  throw new ApiError(res.status, detail);
}

export async function api<T>(
  path: string,
  init: RequestInit & { json?: unknown } = {},
): Promise<T> {
  const { json, ...rest } = init;
  const headers = await authHeaders(rest.headers);
  if (json !== undefined) headers.set("Content-Type", "application/json");
  const res = await fetch(path, {
    ...rest,
    headers,
    body: json !== undefined ? JSON.stringify(json) : rest.body,
  });
  if (!res.ok) return handleError(res);
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

/**
 * Server-Sent Events over fetch (EventSource cannot send an Authorization header).
 * Calls onEvent(event, data) for each event until the stream ends or `signal` aborts.
 */
export async function streamSSE(
  path: string,
  init: RequestInit & { json?: unknown },
  onEvent: (event: string, data: unknown) => void,
  signal?: AbortSignal,
): Promise<void> {
  const { json, ...rest } = init;
  const headers = await authHeaders(rest.headers);
  headers.set("Accept", "text/event-stream");
  if (json !== undefined) headers.set("Content-Type", "application/json");
  const res = await fetch(path, {
    ...rest,
    headers,
    signal,
    body: json !== undefined ? JSON.stringify(json) : rest.body,
  });
  if (!res.ok || !res.body) return handleError(res);

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split(/\r?\n\r?\n/);
    buffer = frames.pop() ?? "";
    for (const frame of frames) {
      let event = "message";
      const data: string[] = [];
      for (const line of frame.split(/\r?\n/)) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
      }
      if (!data.length) continue; // comments / pings
      const raw = data.join("\n");
      let parsed: unknown = raw;
      try {
        parsed = JSON.parse(raw);
      } catch {
        /* plain text data */
      }
      onEvent(event, parsed);
    }
  }
}

/** Direct-to-storage upload with progress (presigned PUT). */
export function uploadToStorage(
  url: string,
  file: File,
  headers: Record<string, string>,
  onProgress: (pct: number) => void,
): Promise<void> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("PUT", url);
    Object.entries(headers).forEach(([k, v]) => xhr.setRequestHeader(k, v));
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(Math.round((e.loaded / e.total) * 100));
    xhr.onload = () => (xhr.status < 300 ? resolve() : reject(new Error(`upload failed (${xhr.status})`)));
    xhr.onerror = () => reject(new Error("upload failed (network)"));
    xhr.send(file);
  });
}
