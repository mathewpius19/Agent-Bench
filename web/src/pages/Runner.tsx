import {
  ArrowRight,
  Bot,
  BrainCircuit,
  CheckCircle2,
  CircleDot,
  ExternalLink,
  FileSearch,
  MessagesSquare,
  Play,
  Plus,
  RotateCcw,
  Scale,
  ShieldCheck,
  Sparkles,
  Square,
  Wrench,
  XCircle,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Link, useLocation, useSearchParams } from "react-router";
import { getJSON, isUnauthorized, streamTask } from "../api";
import { Badge, Card, Empty, ErrorNote, JsonBlock, NotAuthorized, Spinner, Stat, StatusBadge, cx } from "../components/ui";
import { buildSpans, count, describe, ms, usd, type Span, type SpanKind } from "../lib";
import { JudgeReasons, ReviewCard } from "../components/review";
import type { Agent, Corpus, ReviewAttempt, SessionTurn, TaskResponse, TraceEvent } from "../types";

interface Example {
  question: string;
  fixture?: string;
}

const EXAMPLES: Record<string, Example[]> = {
  "accounting-close": [
    { question: "Is account 1010 reconciled for November 2026?" },
    { question: "What exceptions are on the December 2026 bank reconciliation for account 1010?" },
    { question: "Explain the November 2026 change in Software Subscriptions (account 6200)." },
    { question: "Can an unexplained cash difference under $500 be written off?" },
    { question: "Summarize the accounts payable inbox memo." },
  ],
  "engineering-docs": [
    { question: "Orders errors are high right now. Check payments health and give the likely cause.", fixture: "payments-degraded" },
    { question: "How many total attempts does the payments service allow?" },
    { question: "What happens if a Kafka consumer crashes after processing a record but before committing the offset?" },
    { question: "Summarize the vendor integration notes." },
  ],
};

const FIXTURES = ["baseline", "payments-degraded", "inventory-errors"];

const KIND_ICON: Record<SpanKind, ReactNode> = {
  task: <CircleDot className="size-4" />,
  graph_node: <BrainCircuit className="size-4" />,
  retrieval: <FileSearch className="size-4" />,
  model_call: <Sparkles className="size-4" />,
  tool_call: <Wrench className="size-4" />,
  route: <ArrowRight className="size-4" />,
  verification: <ShieldCheck className="size-4" />,
  judge: <Scale className="size-4" />,
  other: <CircleDot className="size-4" />,
};

// --- pipeline strip ---------------------------------------------------------------

type StageState = "idle" | "running" | "done" | "error";

function stages(spans: Span[], agent: Agent, judged: boolean): { name: string; state: StageState; visits: number }[] {
  const judge = () => {
    const hits = spans.filter((s) => s.kind === "judge");
    const last = hits[hits.length - 1];
    const state: StageState = !last ? "idle" : last.running ? "running" : last.attributes.passed === false ? "error" : "done";
    return { name: "judge", state, visits: hits.length };
  };
  const pick = (match: (s: Span) => boolean) => {
    const hits = spans.filter(match);
    const state: StageState = hits.some((s) => s.running)
      ? "running"
      : hits.some((s) => s.status === "error" || (s.kind === "verification" && s.attributes.passed === false))
        ? "error"
        : hits.length
          ? "done"
          : "idle";
    return { state, visits: hits.length };
  };
  if (agent === "graph") {
    const nodes = ["retrieve", "tools", "synthesize", "verify", "finish"].map((node) => {
      const base = pick((s) => s.kind === "graph_node" && s.attributes.node === node);
      if (node === "verify") {
        const verdicts = spans.filter((s) => s.kind === "verification");
        const last = verdicts[verdicts.length - 1];
        if (base.state === "done" && last?.attributes.passed === false) base.state = "error";
      }
      return { name: node, ...base };
    });
    return judged ? [...nodes, judge()] : nodes;
  }
  const steps = [
    { name: "retrieve", ...pick((s) => s.kind === "retrieval") },
    { name: "generate", ...pick((s) => s.kind === "model_call" && !String(s.attributes.node ?? "").startsWith("judge:")) },
    { name: "validate", ...pick((s) => s.kind === "verification") },
  ];
  return judged ? [...steps, judge()] : steps;
}

function Pipeline({ spans, agent, done, judged }: { spans: Span[]; agent: Agent; done: boolean; judged: boolean }) {
  const items = stages(spans, agent, judged);
  return (
    <div className="flex flex-wrap items-center gap-1.5">
      {items.map((stage, i) => (
        <div key={stage.name} className="flex items-center gap-1.5">
          <div
            className={cx(
              "flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium ring-1 ring-inset transition-all",
              stage.state === "idle" && "text-slate-400 ring-slate-200 dark:text-slate-500 dark:ring-slate-800",
              stage.state === "running" && "bg-indigo-50 text-indigo-700 ring-indigo-300 dark:bg-indigo-500/10 dark:text-indigo-300 dark:ring-indigo-500/40",
              stage.state === "done" && "bg-emerald-50 text-emerald-700 ring-emerald-200 dark:bg-emerald-500/10 dark:text-emerald-300 dark:ring-emerald-500/30",
              stage.state === "error" && "bg-rose-50 text-rose-700 ring-rose-200 dark:bg-rose-500/10 dark:text-rose-300 dark:ring-rose-500/30",
            )}
          >
            {stage.state === "running" ? (
              <Spinner className="size-3" />
            ) : stage.state === "done" ? (
              <CheckCircle2 className="size-3.5" />
            ) : stage.state === "error" ? (
              <XCircle className="size-3.5" />
            ) : (
              <CircleDot className="size-3.5" />
            )}
            {stage.name}
            {stage.visits > 1 && <span className="rounded bg-black/5 px-1 font-mono text-[11px] dark:bg-white/10">×{stage.visits}</span>}
          </div>
          {i < items.length - 1 && <ArrowRight className={cx("size-3.5", done ? "text-slate-300 dark:text-slate-700" : "text-slate-300 dark:text-slate-600")} />}
        </div>
      ))}
    </div>
  );
}

// --- activity feed ----------------------------------------------------------------

function ActivityRow({ span, review }: { span: Span; review?: ReviewAttempt }) {
  const [open, setOpen] = useState(false);
  const { title, detail } = describe(span);
  const failed = span.status === "error" || ((span.kind === "verification" || span.kind === "judge") && span.attributes.passed === false);
  const toolBad = span.kind === "tool_call" && !span.running && span.attributes.tool_status !== "ok";
  const { _event, ...attributes } = span.attributes;
  void _event;
  return (
    <li className="animate-rise">
      <button
        type="button"
        onClick={() => setOpen(!open)}
        className="flex w-full items-start gap-2.5 rounded-lg px-2 py-1.5 text-left hover:bg-slate-50 dark:hover:bg-slate-800/50"
        style={{ paddingLeft: 8 + span.depth * 18 }}
      >
        <span
          className={cx(
            "mt-0.5 shrink-0",
            span.running ? "text-indigo-500" : failed || toolBad ? "text-rose-500" : span.kind === "judge" ? "text-fuchsia-500" : span.kind === "tool_call" ? "text-amber-500" : span.kind === "model_call" ? "text-violet-500" : "text-slate-400",
          )}
        >
          {span.running ? <Spinner className="mt-0.5 size-3.5" /> : KIND_ICON[span.kind]}
        </span>
        <span className="min-w-0 flex-1">
          <span className={cx("block truncate text-sm", span.kind === "tool_call" ? "font-mono text-[13px]" : "font-medium")}>{title}</span>
          {detail && <span className={cx("block truncate text-xs", failed || toolBad ? "text-rose-600 dark:text-rose-400" : "text-slate-500 dark:text-slate-400")}>{detail}</span>}
        </span>
        <span className="shrink-0 font-mono text-xs tabular-nums text-slate-400">{span.point ? "" : span.running ? "…" : ms(span.durationMs)}</span>
      </button>
      {review && !span.running && (
        <div className="mb-1.5 mt-0.5 pr-2" style={{ marginLeft: 34 + span.depth * 18 }}>
          <JudgeReasons attempt={review} />
        </div>
      )}
      {open && (
        <div className="mb-2 mt-1" style={{ marginLeft: 34 + span.depth * 18 }}>
          <JsonBlock value={attributes} label="attributes" open />
        </div>
      )}
    </li>
  );
}

/** The feed, with a header before each retry: every agent attempt has its own trace. */
function ActivityFeed({ spans, reviews }: { spans: Span[]; reviews: ReviewAttempt[] }) {
  const traces: string[] = [];
  for (const span of spans) {
    const id = span.events[0]?.trace_id;
    if (id && !traces.includes(id)) traces.push(id);
  }
  let current: string | null = null;
  const rows: ReactNode[] = [];
  for (const span of spans) {
    const id = span.events[0]?.trace_id ?? null;
    if (traces.length > 1 && id !== current) {
      const n = traces.indexOf(id ?? "") + 1;
      rows.push(
        <li key={`attempt-${id}`} className="flex items-center gap-2 px-2 pb-1 pt-3 text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
          {n > 1 && <RotateCcw className="size-3.5 text-fuchsia-500" />}
          Attempt {n}
          {n > 1 && <span className="font-normal normal-case tracking-normal">· retry with the judge's remarks</span>}
        </li>,
      );
    }
    current = id;
    // The judge's reasons sit under its verdict, as soon as the server sends them.
    const review = span.kind === "judge" ? reviews.find((r) => r.trace_id === id) : undefined;
    rows.push(<ActivityRow key={span.id} span={span} review={review} />);
  }
  return <>{rows}</>;
}

// --- result -----------------------------------------------------------------------

function AnswerCard({ result, running }: { result: TaskResponse | null; running: boolean }) {
  if (!result) {
    return (
      <Card title="Answer">
        {running ? (
          <div className="space-y-2">
            <div className="h-3 w-11/12 animate-pulse rounded bg-slate-100 dark:bg-slate-800" />
            <div className="h-3 w-9/12 animate-pulse rounded bg-slate-100 dark:bg-slate-800" />
            <div className="h-3 w-10/12 animate-pulse rounded bg-slate-100 dark:bg-slate-800" />
          </div>
        ) : (
          <Empty icon={<Bot className="size-8" />} title="No run yet">
            Ask a question. The graph's steps, tool calls and verdict stream in as they happen.
          </Empty>
        )}
      </Card>
    );
  }
  const withheld = result.status !== "completed";
  const held = result.review?.held_for_review === true;
  return (
    <Card
      title="Answer"
      actions={
        <div className="flex items-center gap-2">
          <StatusBadge status={result.status} />
          <Link to={`/traces/${result.trace_id}`} className="inline-flex items-center gap-1 text-xs font-medium text-indigo-600 hover:underline dark:text-indigo-400">
            trace <ExternalLink className="size-3" />
          </Link>
        </div>
      }
    >
      <div className="space-y-4 animate-rise">
        {withheld ? (
          <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-800 dark:border-amber-500/30 dark:bg-amber-500/10 dark:text-amber-200">
            <div className="font-medium">
              {held ? "Held for review by the judge" : `Answer withheld: ${result.status.replace(/_/g, " ")}`}
            </div>
            {held && (
              <div className="mt-1">
                The judge rejected the answer, and again after one retry with its remarks, so it is not
                returned as a correct answer. The review below shows why.
              </div>
            )}
            {result.error && <div className="mt-1">{result.error}</div>}
            {result.verification.reasons.length > 0 && (
              <ul className="mt-1 list-disc pl-5">
                {result.verification.reasons.map((r) => <li key={r}>{r}</li>)}
              </ul>
            )}
          </div>
        ) : null}
        {withheld && (result.answer ?? result.withheld_answer) && (
          <div className="border-l-2 border-amber-300 pl-3 dark:border-amber-500/50">
            <div className="mb-1 text-[11px] font-medium uppercase tracking-wide text-slate-500">
              What the model answered (not returned to the user as correct)
            </div>
            <p className="whitespace-pre-wrap text-[15px] leading-relaxed text-slate-600 dark:text-slate-300">{result.answer ?? result.withheld_answer}</p>
          </div>
        )}
        {withheld ? null : (
          <>
            {result.insufficient_evidence && <Badge tone="amber">not answered from the documents</Badge>}
            <p className="whitespace-pre-wrap text-[15px] leading-relaxed">{result.answer}</p>
          </>
        )}
        {result.citations.length > 0 && (
          <div className="flex flex-wrap gap-1.5">
            {result.citations.map((c) => (
              <span
                key={c.chunk_id}
                title={c.chunk_id}
                className={cx(
                  "inline-flex items-center gap-1 rounded-md px-2 py-0.5 font-mono text-xs ring-1 ring-inset",
                  c.source.startsWith("tool:")
                    ? "bg-amber-50 text-amber-800 ring-amber-600/20 dark:bg-amber-500/10 dark:text-amber-300 dark:ring-amber-400/30"
                    : "bg-sky-50 text-sky-800 ring-sky-600/20 dark:bg-sky-500/10 dark:text-sky-300 dark:ring-sky-400/30",
                )}
              >
                {c.source.startsWith("tool:") ? <Wrench className="size-3" /> : <FileSearch className="size-3" />}
                {c.source.replace(/^tool:/, "")}
              </span>
            ))}
          </div>
        )}
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
          <Stat label="Latency" value={ms(result.usage.latency_ms)} />
          <Stat label="Tokens in" value={count(result.usage.input_tokens)} />
          <Stat label="Tokens out" value={count(result.usage.output_tokens)} />
          <Stat label={result.review && result.review.attempts.length > 1 ? "Agent cost (final try)" : "Cost"} value={usd(result.usage.estimated_cost_usd)} />
          <Stat label="Steps" value={result.steps ?? "—"} />
          <Stat label="Repairs" value={result.repairs ?? "—"} tone={result.repairs ? "amber" : undefined} />
        </div>
        {result.review && (
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
            <Stat label="Judge cost" value={usd(result.review.judge_cost_usd)} />
            <Stat label="Total cost (all attempts)" value={usd(result.review.total_cost_usd)} />
            <Stat label="Attempts" value={result.review.attempts.length} tone={result.review.attempts.length > 1 ? "amber" : undefined} />
          </div>
        )}
      </div>
    </Card>
  );
}

function ToolCalls({ result }: { result: TaskResponse }) {
  if (result.tool_calls.length === 0) return null;
  return (
    <Card title={`Tool calls (${result.tool_calls.length})`}>
      <ul className="space-y-3">
        {result.tool_calls.map((call, i) => (
          <li key={i} className="rounded-lg border border-slate-200 p-3 dark:border-slate-800">
            <div className="flex flex-wrap items-center gap-2">
              <Wrench className="size-4 text-amber-500" />
              <span className="font-mono text-sm font-medium">{call.tool}</span>
              <StatusBadge status={call.status === "ok" ? "ok" : "error"} />
              {call.from_turn != null && <Badge tone="indigo">from question {call.from_turn}</Badge>}
              {call.status !== "ok" && <Badge tone="red">{call.status}</Badge>}
              <span className="ml-auto font-mono text-xs text-slate-400">{ms(call.duration_ms)}</span>
            </div>
            <div className="mt-2 flex flex-wrap gap-1.5">
              {Object.entries(call.arguments).map(([k, v]) => (
                <span key={k} className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-xs dark:bg-slate-800">
                  {k}=<span className="text-indigo-600 dark:text-indigo-400">{JSON.stringify(v)}</span>
                </span>
              ))}
            </div>
            {call.error && <div className="mt-2 text-sm text-rose-600 dark:text-rose-400">{call.error}</div>}
            {call.output && (
              <div className="mt-2">
                <JsonBlock value={call.output} label="output" />
              </div>
            )}
          </li>
        ))}
      </ul>
    </Card>
  );
}

// --- conversation -------------------------------------------------------------------

interface Turn {
  question: string;
  standalone: string | null;
  status: string;
  traceId: string;
}

const newSessionId = () => crypto.randomUUID();

function Conversation({ turns, maxTurns, onNew, disabled }: { turns: Turn[]; maxTurns: number; onNew: () => void; disabled: boolean }) {
  return (
    <Card
      title={<span className="inline-flex items-center gap-2"><MessagesSquare className="size-4 text-indigo-500" /> Conversation</span>}
      actions={
        <button type="button" onClick={onNew} disabled={disabled} className="inline-flex items-center gap-1 text-xs font-medium text-indigo-600 hover:underline disabled:opacity-50 dark:text-indigo-400">
          <Plus className="size-3" /> New conversation
        </button>
      }
    >
      <p className="text-xs text-slate-500 dark:text-slate-400">
        {turns.length} of {maxTurns} questions. Each answer builds on the earlier ones: a follow-up is rewritten into a full question, earlier
        answers are passed as context (held ones labelled as unverified), and earlier ledger results can be cited again. Start a message with
        "start over" or "forget that" to clear it.
      </p>
      {turns.length > 0 && (
        <ol className="mt-3 space-y-2">
          {turns.map((t, i) => (
            <li key={t.traceId} className="rounded-lg border border-slate-200 p-2.5 text-sm dark:border-slate-800">
              <div className="flex items-start gap-2">
                <span className="font-mono text-xs text-slate-400">{i + 1}</span>
                <span className="min-w-0 flex-1">{t.question}</span>
                <StatusBadge status={t.status} />
              </div>
              {t.standalone && <div className="mt-1 pl-5 text-xs text-slate-500 dark:text-slate-400">Understood as: {t.standalone}</div>}
              <Link to={`/traces/${t.traceId}`} className="mt-1 inline-block pl-5 text-xs text-indigo-600 hover:underline dark:text-indigo-400">trace</Link>
            </li>
          ))}
        </ol>
      )}
    </Card>
  );
}

// --- page -------------------------------------------------------------------------

export function Runner() {
  const [params] = useSearchParams();
  const { pathname } = useLocation();
  const [corpora, setCorpora] = useState<Corpus[]>([]);
  const [corpus, setCorpus] = useState(params.get("corpus") ?? "accounting-close");
  const [agent, setAgent] = useState<Agent>("graph");
  const [fixture, setFixture] = useState("baseline");
  const [allowTools, setAllowTools] = useState(true);
  const [judge, setJudge] = useState(true);
  const [ranJudge, setRanJudge] = useState(true);
  const [question, setQuestion] = useState(params.get("q") ?? "");
  const [events, setEvents] = useState<TraceEvent[]>([]);
  const [result, setResult] = useState<TaskResponse | null>(null);
  const [reviews, setReviews] = useState<ReviewAttempt[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [unauthorized, setUnauthorized] = useState(false);
  const [ranAgent, setRanAgent] = useState<Agent>("graph");
  const [sessionId, setSessionId] = useState(newSessionId);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [maxTurns, setMaxTurns] = useState(5);
  const [liveSession, setLiveSession] = useState<SessionTurn | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => {
    getJSON<Corpus[]>("/v1/corpora").then(setCorpora).catch(() => setCorpora([]));
  }, []);
  // Read ?q= and ?corpus= only on this page: the Runner stays mounted behind the
  // other tabs, and their query strings must not change its corpus (that would
  // end the conversation).
  useEffect(() => {
    if (pathname !== "/") return;
    const q = params.get("q");
    if (q) setQuestion(q);
    const c = params.get("corpus");
    if (c) setCorpus(c);
  }, [params, pathname]);

  const spans = useMemo(() => buildSpans(events), [events]);
  const full = turns.length >= maxTurns;

  function newConversation() {
    setSessionId(newSessionId());
    setTurns([]);
    setEvents([]);
    setResult(null);
    setReviews([]);
    setError(null);
    setLiveSession(null);
    setNotice(null);
  }
  // A conversation belongs to one corpus.
  useEffect(newConversation, [corpus]);

  async function run() {
    if (!question.trim() || running) return;
    abort.current = new AbortController();
    setEvents([]);
    setResult(null);
    setReviews([]);
    setError(null);
    setRunning(true);
    setUnauthorized(false);
    setRanAgent(agent);
    setRanJudge(judge);
    setLiveSession(null);
    setNotice(null);
    const asked = question.trim();
    try {
      await streamTask(
        { question: asked, corpus, agent, fixture, allow_tools: allowTools, judge, session_id: sessionId },
        {
          onEvent: (event) => setEvents((prev) => [...prev, event]),
          onReview: (attempt) => setReviews((prev) => [...prev, attempt]),
          onSession: (session) => {
            setLiveSession(session);
            setMaxTurns(session.max_turns);
            if (session.cleared) setTurns([]);
          },
          onCleared: (detail) => {
            setTurns([]);
            setNotice(detail);
            setQuestion("");
          },
          onResult: (task) => {
            setResult(task);
            const turn = { question: asked, standalone: task.session?.standalone_question ?? null, status: task.status, traceId: task.trace_id };
            // After a reset the server's conversation starts again at this question.
            setTurns((prev) => (task.session?.cleared ? [turn] : [...prev, turn]));
            setQuestion("");
          },
          onError: (message) => setError(`The task failed: ${message}`),
        },
        abort.current.signal,
      );
    } catch (exc) {
      if ((exc as Error).name === "AbortError") setError("Stopped.");
      else if (isUnauthorized(exc)) setUnauthorized(true);
      else setError((exc as Error).message);
    } finally {
      setRunning(false);
    }
  }

  const examples = EXAMPLES[corpus] ?? [];

  return (
    <div className="grid gap-6 lg:grid-cols-12">
      <div className="space-y-4 lg:col-span-4">
        <Card title="Task">
          <form
            className="space-y-4"
            onSubmit={(e) => {
              e.preventDefault();
              void run();
            }}
          >
            <div className="grid grid-cols-2 gap-3">
              <label className="block">
                <span className="text-xs font-medium text-slate-500 dark:text-slate-400">Corpus</span>
                <select
                  value={corpus}
                  onChange={(e) => setCorpus(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-transparent px-2.5 py-1.5 text-sm dark:border-slate-700 dark:bg-slate-900"
                >
                  {(corpora.length ? corpora.map((c) => c.name) : [corpus]).map((name) => (
                    <option key={name} value={name}>{name}</option>
                  ))}
                </select>
              </label>
              <div>
                <span className="text-xs font-medium text-slate-500 dark:text-slate-400">Agent</span>
                <div className="mt-1 grid grid-cols-2 rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800">
                  {(["graph", "baseline"] as Agent[]).map((a) => (
                    <button
                      key={a}
                      type="button"
                      onClick={() => setAgent(a)}
                      className={cx(
                        "rounded-md px-2 py-1 text-sm font-medium",
                        agent === a ? "bg-white shadow-sm dark:bg-slate-700" : "text-slate-500 dark:text-slate-400",
                      )}
                    >
                      {a}
                    </button>
                  ))}
                </div>
                <span className="mt-1 block text-xs text-slate-500 dark:text-slate-400">
                  {agent === "graph" ? "Supervisor, tools, verify and repair" : "Plain RAG: retrieve, then one answer"}
                </span>
              </div>
            </div>
            {corpus === "engineering-docs" && (
              <label className="block">
                <span className="text-xs font-medium text-slate-500 dark:text-slate-400">Mock world (engineering tools)</span>
                <select
                  value={fixture}
                  onChange={(e) => setFixture(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-transparent px-2.5 py-1.5 text-sm dark:border-slate-700 dark:bg-slate-900"
                >
                  {FIXTURES.map((f) => <option key={f}>{f}</option>)}
                </select>
              </label>
            )}
            <label className="block">
              <span className="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
                Question
                <Link to="/guide" className="font-normal text-indigo-600 hover:underline dark:text-indigo-400">How to ask for an accurate answer</Link>
              </span>
              <textarea
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) void run();
                }}
                rows={4}
                maxLength={2000}
                placeholder={turns.length ? "Ask a follow-up, or a new question." : "One question, with specifics: the account and period, or the service name."}
                className="mt-1 w-full resize-y rounded-lg border border-slate-300 bg-transparent px-3 py-2 text-sm outline-none focus:border-indigo-500 dark:border-slate-700"
              />
            </label>
            <label className={cx("flex items-start gap-2 text-sm", agent === "baseline" && "opacity-50")}>
              <input type="checkbox" checked={allowTools} disabled={agent === "baseline"} onChange={(e) => setAllowTools(e.target.checked)} className="mt-0.5 accent-indigo-600" />
              <span>
                Allow tool calls
                <span className="block text-xs text-slate-500 dark:text-slate-400">
                  {agent === "baseline"
                    ? "Plain RAG has no tools: it answers from documents only."
                    : "The supervisor decides when to query the ledger or service tools."}
                </span>
              </span>
            </label>
            <label className="flex items-start gap-2 text-sm">
              <input type="checkbox" checked={judge} onChange={(e) => setJudge(e.target.checked)} className="mt-0.5 accent-fuchsia-600" />
              <span>
                Judge the answer
                <span className="block text-xs text-slate-500 dark:text-slate-400">
                  An independent model checks it against the evidence and the team guide; one retry, then held for review.
                </span>
              </span>
            </label>
            {full && (
              <div className="rounded-lg bg-amber-50 p-2.5 text-sm text-amber-800 dark:bg-amber-500/10 dark:text-amber-200">
                This conversation has reached its {maxTurns} questions. Type "start over" (optionally followed by a question) or start a new
                conversation to keep asking.
              </div>
            )}
            {notice && !running && (
              <div className="rounded-lg bg-indigo-50 p-2.5 text-sm text-indigo-800 dark:bg-indigo-500/10 dark:text-indigo-200">{notice}</div>
            )}
            <div className="flex gap-2">
              {running ? (
                <button type="button" onClick={() => abort.current?.abort()} className="inline-flex flex-1 items-center justify-center gap-2 rounded-lg bg-slate-800 px-4 py-2 text-sm font-medium text-white hover:bg-slate-700 dark:bg-slate-700">
                  <Square className="size-3.5" /> Stop
                </button>
              ) : (
                <button disabled={!question.trim()} className="inline-flex flex-1 items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50">
                  <Play className="size-3.5" /> Run <kbd className="hidden rounded bg-white/20 px-1 font-mono text-[10px] sm:inline">⌘↵</kbd>
                </button>
              )}
            </div>
          </form>
        </Card>
        <Conversation turns={turns} maxTurns={maxTurns} onNew={newConversation} disabled={running} />
        {examples.length > 0 && (
          <Card title="Try one">
            <ul className="space-y-1.5">
              {examples.map((ex) => (
                <li key={ex.question}>
                  <button
                    type="button"
                    onClick={() => {
                      setQuestion(ex.question);
                      setFixture(ex.fixture ?? "baseline");
                    }}
                    className="w-full rounded-lg px-2.5 py-2 text-left text-sm text-slate-600 hover:bg-slate-50 hover:text-slate-900 dark:text-slate-300 dark:hover:bg-slate-800 dark:hover:text-white"
                  >
                    {ex.question}
                    {ex.fixture && <span className="ml-1.5 font-mono text-[11px] text-amber-600 dark:text-amber-400">[{ex.fixture}]</span>}
                  </button>
                </li>
              ))}
            </ul>
          </Card>
        )}
      </div>

      <div className="space-y-4 lg:col-span-8">
        {unauthorized ? (
          <Card><NotAuthorized /></Card>
        ) : (
          <>
            {(events.length > 0 || running) && (
              <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
                <Pipeline spans={spans} agent={ranAgent} done={!running} judged={ranJudge} />
              </div>
            )}
            {error && <ErrorNote>{error}</ErrorNote>}
            {(result?.session ?? liveSession)?.standalone_question && (
              <div className="rounded-xl border border-indigo-200 bg-indigo-50 p-3 text-sm text-indigo-900 dark:border-indigo-500/30 dark:bg-indigo-500/10 dark:text-indigo-200">
                <span className="font-medium">Understood as:</span> {(result?.session ?? liveSession)?.standalone_question}
                <span className="mt-0.5 block text-xs text-indigo-700/80 dark:text-indigo-300/80">
                  Your follow-up, rewritten with this conversation's earlier questions. If this is not what you meant, ask again in full.
                </span>
              </div>
            )}
            <AnswerCard result={result} running={running} />
            {result?.review && <ReviewCard review={result.review} />}
            {(spans.length > 0 || running) && (
              <Card title="Live activity" actions={<span className="font-mono text-xs text-slate-400">{events.length} events</span>}>
                <ul className="-mx-2 space-y-0.5">
                  <ActivityFeed spans={spans} reviews={result?.review?.attempts ?? reviews} />
                  {running && spans.length === 0 && (
                    <li className="flex items-center gap-2 px-2 py-1.5 text-sm text-slate-500"><Spinner /> starting…</li>
                  )}
                </ul>
              </Card>
            )}
            {result && <ToolCalls result={result} />}
          </>
        )}
      </div>
    </div>
  );
}
