export type TaskStatus = "completed" | "needs_review" | "failed" | "timed_out";
export type Agent = "baseline" | "graph";

export interface TraceEvent {
  event: string;
  trace_id: string;
  task_id: string;
  span_id: string;
  parent_span_id: string | null;
  timestamp: string;
  duration_ms: number | null;
  status: "ok" | "error" | null;
  attributes: Record<string, unknown>;
}

export interface ToolCallRecord {
  tool: string;
  status: string;
  arguments: Record<string, unknown>;
  output: Record<string, unknown> | null;
  error: string | null;
  duration_ms: number;
}

export interface TaskResponse {
  task_id: string;
  trace_id: string;
  status: TaskStatus;
  answer: string | null;
  insufficient_evidence: boolean | null;
  citations: { document_id: string; chunk_id: string; source: string }[];
  tools_used: string[];
  tool_calls: ToolCallRecord[];
  verification: { passed: boolean; reasons: string[] };
  usage: {
    model: string | null;
    input_tokens: number | null;
    output_tokens: number | null;
    estimated_cost_usd: number | null;
    latency_ms: number;
  };
  prompt_version: string;
  corpus: string;
  error: string | null;
  agent: Agent;
  steps: number | null;
  repairs: number | null;
}

export interface TraceSummary {
  trace_id: string;
  task_id: string;
  started_at: string;
  corpus: string | null;
  agent: Agent;
  outcome: string | null;
  duration_ms: number | null;
  model_calls: number;
  tool_calls: number;
  input_tokens: number | null;
  output_tokens: number | null;
  cost_usd: number | null;
  events: number;
}

export interface Corpus {
  name: string;
  documents: number;
  indexed: boolean;
}

export interface Account {
  account: string;
  name: string;
  type: string;
  periods: string[];
  statement_periods: string[];
}

export interface ReconItem {
  type: string;
  ref: string;
  date: string;
  description: string;
  amount: string;
  age_days: number;
  gl_entry_id: string | null;
}

export interface Reconciliation {
  account: string;
  account_name: string;
  period: string;
  as_of: string;
  status: string;
  statement_available: boolean;
  gl_balance: string;
  bank_balance: string | null;
  difference: string | null;
  deposits_in_transit_total: string | null;
  outstanding_checks_total: string | null;
  bank_only_total: string | null;
  adjusted_bank_balance: string | null;
  adjusted_book_balance: string | null;
  unexplained_difference: string | null;
  matched_count: number;
  reconciling_items: ReconItem[];
  exceptions: { type: string; detail: string; ref: string | null; amount: string | null }[];
}

export interface Flux {
  account: string;
  account_name: string;
  period: string;
  prior_period: string;
  current_amount: string;
  prior_amount: string;
  change_amount: string;
  change_pct: string | null;
  threshold: string;
  requires_explanation: boolean;
  drivers: { description: string; change_amount: string; prior_amount: string; current_amount: string }[];
}

export interface GLEntries {
  account: string;
  period: string;
  total_entries: number;
  returned: number;
  entries: { entry_id: string; journal_id: string; posted_on: string; description: string; amount: string; ref: string }[];
}
