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
  /** Set when the output was carried from an earlier question in the conversation. */
  from_turn?: number | null;
}

export interface TaskResponse {
  task_id: string;
  trace_id: string;
  status: TaskStatus;
  answer: string | null;
  insufficient_evidence: boolean | null;
  /** The verifier rejected this draft: shown for review, never as correct. */
  withheld_answer?: string | null;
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
  review?: Review | null;
  question?: string | null;
  session?: SessionTurn | null;
}

/** A question's place in a conversation (app/api/schemas.py SessionTurn). */
export interface SessionTurn {
  session_id: string;
  turn: number;
  max_turns: number;
  /** The follow-up rewritten with the conversation's context; null: run as typed. */
  standalone_question: string | null;
  rewrite_cost_usd: number | null;
  /** The message started with a reset phrase: earlier questions were forgotten. */
  cleared: boolean;
}

export interface Claim {
  claim: string;
  verdict: "supported" | "unsupported" | "contradicted" | "about_assistant";
  evidence: string;
}

export interface Expectation {
  expectation: string;
  result: "met" | "not_met";
  note: string;
}

/** The judge's raw output for one answer (app/evaluation/judges.py Judgment). */
export interface Judgment {
  model: string;
  prompt_version: string;
  guide: string;
  min_groundedness: number;
  claims: Claim[] | null;
  groundedness: number | null;
  answers_question: boolean | null;
  expectations: Expectation[] | null;
  reasoning: string;
  remarks: string;
  skipped: string | null;
  errors: string[];
  input_tokens: number | null;
  output_tokens: number | null;
  cost_usd: number | null;
}

export interface JudgeCheck {
  rule: string;
  passed: boolean;
  reason: string;
}

export interface ReviewAttempt {
  attempt: number;
  task_id: string;
  trace_id: string;
  question: string;
  status: TaskStatus;
  answer: string | null;
  /** This attempt's sources. Missing on results saved before attempts recorded them. */
  citations?: { document_id: string; chunk_id: string; source: string }[];
  passed: boolean | null;
  checks: JudgeCheck[];
  feedback: string;
  judgment: Judgment | null;
  agent_cost_usd: number | null;
}

export interface Review {
  judge_model: string;
  prompt_version: string;
  guide: string;
  guide_path: string;
  passed: boolean | null;
  held_for_review: boolean;
  attempts: ReviewAttempt[];
  judge_cost_usd: number | null;
  total_cost_usd: number | null;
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
  judge?: string | null;
  // From the saved result, when there is one (not for eval or older traces):
  question?: string;
  /** The final attempt's trace: a judge retry shares it with its first attempt. */
  task_trace_id?: string;
  final_status?: TaskStatus;
  attempt?: number | null;
  attempts?: number;
  session_id?: string | null;
  turn?: number | null;
  cleared?: boolean;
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
