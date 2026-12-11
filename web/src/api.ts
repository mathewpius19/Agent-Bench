import type { ReviewAttempt, SessionTurn, TaskResponse, TraceEvent } from "./types";

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

// No credentials live in the browser. The server decides who may use admin
// routes: this machine when TRUST_LOOPBACK is on, or an identity proxy when deployed.
const JSON_HEADERS: HeadersInit = { "Content-Type": "application/json" };

/** 401/503 from an admin route: the server does not trust this caller. */
export function isUnauthorized(error: unknown): boolean {
  return error instanceof ApiError && (error.status === 401 || error.status === 503);
}

async function fail(response: Response): Promise<never> {
  let detail = response.statusText;
  try {
    const body = await response.json();
    detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
  } catch {
    /* not JSON */
  }
  throw new ApiError(response.status, detail || `HTTP ${response.status}`);
}

export async function getJSON<T>(path: string): Promise<T> {
  const response = await fetch(path, { headers: JSON_HEADERS });
  if (!response.ok) await fail(response);
  return response.json() as Promise<T>;
}

export interface TaskRequest {
  question: string;
  corpus: string;
  agent: "baseline" | "graph";
  fixture: string;
  allow_tools: boolean;
  judge: boolean;
  session_id?: string;
}

export interface StreamHandlers {
  onEvent: (event: TraceEvent) => void;
  onReview: (attempt: ReviewAttempt) => void;
  onSession?: (session: SessionTurn) => void;
  /** A reset phrase on its own: the conversation was cleared and nothing ran. */
  onCleared?: (detail: string) => void;
  onResult: (task: TaskResponse) => void;
  onError: (message: string) => void;
}

/** POST /v1/tasks/stream and dispatch its server-sent events as they arrive. */
export async function streamTask(body: TaskRequest, handlers: StreamHandlers, signal: AbortSignal) {
  const response = await fetch("/v1/tasks/stream", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok || !response.body) await fail(response);
  const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    let boundary: number;
    while ((boundary = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      let kind = "message";
      let data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event: ")) kind = line.slice(7);
        else if (line.startsWith("data: ")) data += line.slice(6);
      }
      if (!data) continue;
      const parsed = JSON.parse(data);
      if (kind === "trace") handlers.onEvent(parsed);
      else if (kind === "review") handlers.onReview(parsed);
      else if (kind === "session") handlers.onSession?.(parsed);
      else if (kind === "cleared") handlers.onCleared?.(parsed.detail);
      else if (kind === "result") handlers.onResult(parsed);
      else if (kind === "error") handlers.onError(parsed.detail ?? "stream error");
    }
  }
}
