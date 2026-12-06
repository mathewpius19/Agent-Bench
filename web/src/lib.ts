import type { TraceEvent } from "./types";

// --- formatting ---------------------------------------------------------------

/** Exact decimal string -> "$1,200,917.18" / "−$310.00". Never goes through float. */
export function money(value: string | null | undefined): string {
  if (value === null || value === undefined || value === "") return "—";
  const negative = value.startsWith("-");
  const [whole, fraction] = value.replace("-", "").split(".");
  const grouped = whole.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  return `${negative ? "−" : ""}$${grouped}${fraction !== undefined ? "." + fraction : ""}`;
}

export function ms(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  if (value < 1) return "<1 ms";
  if (value < 1000) return `${Math.round(value)} ms`;
  return `${(value / 1000).toFixed(value < 10000 ? 2 : 1)} s`;
}

export function usd(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  if (value === 0) return "$0";
  return value < 0.01 ? `$${value.toFixed(5)}` : `$${value.toFixed(4)}`;
}

export function count(value: number | null | undefined): string {
  return value === null || value === undefined ? "—" : value.toLocaleString();
}

export function ago(iso: string): string {
  const seconds = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
  if (seconds < 60) return `${Math.round(seconds)}s ago`;
  if (seconds < 3600) return `${Math.round(seconds / 60)}m ago`;
  if (seconds < 86400) return `${Math.round(seconds / 3600)}h ago`;
  return new Date(iso).toLocaleDateString();
}

export function humanize(text: string): string {
  return text.replace(/_/g, " ");
}

// --- spans ----------------------------------------------------------------------

export type SpanKind =
  | "task"
  | "graph_node"
  | "retrieval"
  | "model_call"
  | "tool_call"
  | "route"
  | "verification"
  | "judge"
  | "other";

export interface Span {
  id: string;
  kind: SpanKind;
  depth: number;
  point: boolean; // a single event, not a started/finished pair
  running: boolean;
  status: "ok" | "error" | null;
  startMs: number; // offset from the first event
  durationMs: number | null;
  attributes: Record<string, unknown>;
  events: TraceEvent[];
}

function kindOf(event: string): SpanKind {
  if (event.startsWith("task_")) return "task";
  if (event.startsWith("graph_node_")) return "graph_node";
  if (event.startsWith("retrieval_")) return "retrieval";
  if (event.startsWith("model_call_")) return "model_call";
  if (event.startsWith("tool_call_")) return "tool_call";
  if (event === "route_selected") return "route";
  if (event === "verification_result") return "verification";
  if (event.startsWith("judge_")) return "judge";
  return "other";
}

/** Pair *_started/*_finished events by span_id; everything else is a point event. */
export function buildSpans(events: TraceEvent[]): Span[] {
  if (events.length === 0) return [];
  const origin = new Date(events[0].timestamp).getTime();
  const spans = new Map<string, Span>();
  const depth = new Map<string, number>();
  const order: Span[] = [];

  for (const event of events) {
    const offset = new Date(event.timestamp).getTime() - origin;
    const parentDepth = event.parent_span_id ? (depth.get(event.parent_span_id) ?? 0) + 1 : 0;
    if (event.event.endsWith("_finished")) {
      const span = spans.get(event.span_id);
      if (span) {
        span.running = false;
        span.status = event.status;
        span.durationMs = event.duration_ms;
        span.attributes = { ...span.attributes, ...event.attributes };
        span.events.push(event);
        continue;
      }
    }
    const span: Span = {
      id: event.span_id,
      kind: kindOf(event.event),
      depth: parentDepth,
      point: !event.event.endsWith("_started"),
      running: event.event.endsWith("_started"),
      status: event.status,
      startMs: offset,
      durationMs: event.duration_ms,
      attributes: { ...event.attributes, _event: event.event },
      events: [event],
    };
    depth.set(event.span_id, parentDepth);
    spans.set(event.span_id, span);
    order.push(span);
  }
  return order;
}

function argText(args: unknown): string {
  if (!args || typeof args !== "object") return "";
  return Object.entries(args as Record<string, unknown>)
    .map(([k, v]) => `${k}=${typeof v === "string" ? v : JSON.stringify(v)}`)
    .join(", ");
}

/** A short title and detail line for a span. */
export function describe(span: Span): { title: string; detail: string } {
  const a = span.attributes;
  switch (span.kind) {
    case "graph_node":
      return { title: String(a.node ?? "node"), detail: a.step != null ? `step ${a.step}` : "" };
    case "retrieval": {
      const chunks = Array.isArray(a.chunk_ids) ? a.chunk_ids.length : null;
      return {
        title: "retrieve passages",
        detail: chunks !== null ? `${chunks} passages` : `top ${a.top_k ?? "?"}`,
      };
    }
    case "judge": {
      const n = a.attempt != null ? ` · attempt ${a.attempt}` : "";
      if (span.running) return { title: `judge${n}`, detail: `reviewing against ${a.guide ?? "the team guide"}…` };
      const parts = [String(a.outcome ?? "")];
      if (a.claims_total != null) parts.push(`${a.claims_supported}/${a.claims_total} claims backed`);
      if (a.expectations_total != null) parts.push(`${a.expectations_unmet ?? 0} of ${a.expectations_total} guide points unmet`);
      return { title: `judge${n}`, detail: parts.filter(Boolean).join(" · ") };
    }
    case "model_call": {
      const tokens =
        a.input_tokens != null ? ` · ${count(a.input_tokens as number)} → ${count(a.output_tokens as number)} tok` : "";
      const node = typeof a.node === "string" && a.node.startsWith("judge:") ? a.node : null;
      return {
        title: node ? `judge model · ${node.slice(6)}` : "model call",
        detail: `${a.prompt_version ?? ""}${tokens}${a.cost_usd != null ? " · " + usd(a.cost_usd as number) : ""}${a.provider ? " · via " + a.provider : ""}`,
      };
    }
    case "tool_call":
      return {
        title: `${a.tool}(${argText(a.arguments)})`,
        detail: a.tool_status ? String(a.tool_status) : "",
      };
    case "route":
      return { title: `route → ${a.route}`, detail: a.step != null ? `step ${a.step}` : "" };
    case "verification": {
      const reasons = Array.isArray(a.reasons) ? a.reasons.join("; ") : "";
      return { title: a.passed ? "verified" : "verification failed", detail: reasons };
    }
    case "task": {
      const name = String(a._event ?? "");
      if (name === "task_started") return { title: "task started", detail: `${a.corpus ?? ""}` };
      return { title: humanize(name), detail: a.outcome ? String(a.outcome) : "" };
    }
    default:
      return { title: humanize(String(a._event ?? "event")), detail: "" };
  }
}
