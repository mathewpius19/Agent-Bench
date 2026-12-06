import { Activity, MessageSquareText, RefreshCw } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router";
import { ApiError, getJSON, isUnauthorized } from "../api";
import { Badge, Card, Empty, ErrorNote, JsonBlock, NotAuthorized, Spinner, Stat, StatusBadge, cx } from "../components/ui";
import { JudgeReasons, ReviewCard } from "../components/review";
import { ago, buildSpans, count, describe, ms, usd, type Span, type SpanKind } from "../lib";
import type { TaskResponse, TraceEvent, TraceSummary } from "../types";

const BAR: Record<SpanKind, string> = {
  task: "bg-slate-400 dark:bg-slate-500",
  graph_node: "bg-indigo-400/70 dark:bg-indigo-500/60",
  retrieval: "bg-sky-500",
  model_call: "bg-violet-500",
  tool_call: "bg-amber-500",
  route: "bg-slate-400",
  verification: "bg-emerald-500",
  judge: "bg-fuchsia-500",
  other: "bg-slate-400",
};

function TraceList({ rows, selected }: { rows: TraceSummary[]; selected?: string }) {
  if (rows.length === 0) {
    return <Empty icon={<Activity className="size-8" />} title="No traces yet">Every task run saves a trace. Run one from the Run tab.</Empty>;
  }
  return (
    <ul className="-mx-2 divide-y divide-slate-100 dark:divide-slate-800">
      {rows.map((row) => (
        <li key={row.trace_id}>
          <Link
            to={`/traces/${row.trace_id}`}
            className={cx(
              "block rounded-lg px-3 py-2.5 hover:bg-slate-50 dark:hover:bg-slate-800/50",
              row.trace_id === selected && "bg-indigo-50/70 ring-1 ring-inset ring-indigo-200 dark:bg-indigo-500/10 dark:ring-indigo-500/30",
            )}
          >
            <div className="flex items-center gap-2">
              <StatusBadge status={row.outcome} />
              <Badge tone={row.agent === "graph" ? "indigo" : "slate"}>{row.agent}</Badge>
              {row.judge && <Badge tone={row.judge === "accepted" ? "green" : row.judge === "rejected" ? "red" : "slate"}>judge {row.judge}</Badge>}
              <span className="truncate text-xs text-slate-500 dark:text-slate-400">{row.corpus}</span>
              <span className="ml-auto shrink-0 text-xs text-slate-400">{ago(row.started_at)}</span>
            </div>
            <div className="mt-1.5 flex items-center gap-3 font-mono text-xs text-slate-500 dark:text-slate-400">
              <span>{ms(row.duration_ms)}</span>
              <span>{row.model_calls} model</span>
              <span>{row.tool_calls} tool</span>
              <span>{usd(row.cost_usd)}</span>
              <span className="ml-auto truncate text-slate-400">{row.trace_id.slice(6, 14)}</span>
            </div>
          </Link>
        </li>
      ))}
    </ul>
  );
}

function Waterfall({ spans, selected, onSelect }: { spans: Span[]; selected: string | null; onSelect: (id: string) => void }) {
  const total = Math.max(1, ...spans.map((s) => s.startMs + (s.durationMs ?? 0)));
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  return (
    <div className="overflow-x-auto">
      <div className="min-w-[560px]">
        <div className="flex border-b border-slate-100 pb-1 text-[11px] text-slate-400 dark:border-slate-800">
          <div className="w-64 shrink-0">span</div>
          <div className="relative h-4 flex-1">
            {ticks.map((t) => (
              <span key={t} className="absolute -translate-x-1/2 font-mono" style={{ left: `${t * 100}%` }}>
                {ms(total * t)}
              </span>
            ))}
          </div>
        </div>
        <ul className="mt-1">
          {spans.map((span) => {
            const { title, detail } = describe(span);
            const failed = span.status === "error" || ((span.kind === "verification" || span.kind === "judge") && span.attributes.passed === false) ||
              (span.kind === "tool_call" && span.attributes.tool_status !== "ok");
            const left = (span.startMs / total) * 100;
            const width = Math.max(((span.durationMs ?? 0) / total) * 100, 0.6);
            return (
              <li key={span.id}>
                <button
                  type="button"
                  onClick={() => onSelect(span.id)}
                  className={cx("flex w-full items-center rounded py-1 text-left hover:bg-slate-50 dark:hover:bg-slate-800/50", selected === span.id && "bg-slate-100 dark:bg-slate-800")}
                >
                  <div className="w-64 shrink-0 truncate pr-2 text-xs" style={{ paddingLeft: 4 + span.depth * 12 }} title={`${title} ${detail}`}>
                    <span className={cx(span.kind === "tool_call" ? "font-mono" : "font-medium", failed && "text-rose-600 dark:text-rose-400")}>{title}</span>
                    {detail && <span className="ml-1.5 text-slate-400">{detail}</span>}
                  </div>
                  <div className="relative h-5 flex-1">
                    {ticks.slice(1, -1).map((t) => (
                      <span key={t} className="absolute inset-y-0 w-px bg-slate-100 dark:bg-slate-800" style={{ left: `${t * 100}%` }} />
                    ))}
                    {span.point ? (
                      <span
                        className={cx("absolute top-1/2 size-2.5 -translate-x-1/2 -translate-y-1/2 rotate-45 rounded-[2px]", failed ? "bg-rose-500" : BAR[span.kind])}
                        style={{ left: `${left}%` }}
                      />
                    ) : (
                      <span
                        className={cx("absolute top-1/2 h-3 -translate-y-1/2 rounded-sm", failed ? "bg-rose-500" : BAR[span.kind])}
                        style={{ left: `${left}%`, width: `${width}%` }}
                      />
                    )}
                  </div>
                  <div className="w-16 shrink-0 text-right font-mono text-[11px] tabular-nums text-slate-400">{span.point ? "" : ms(span.durationMs)}</div>
                </button>
              </li>
            );
          })}
        </ul>
      </div>
    </div>
  );
}

function TraceDetail({ traceId }: { traceId: string }) {
  const [events, setEvents] = useState<TraceEvent[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  // The answer and the judge's reasons are content, saved apart from the trace.
  // Traces from before results were saved have none (404).
  const [result, setResult] = useState<TaskResponse | null>(null);
  useEffect(() => {
    setEvents(null);
    setError(null);
    setSelected(null);
    setResult(null);
    getJSON<{ events: TraceEvent[] }>(`/v1/traces/${traceId}`)
      .then((r) => setEvents(r.events))
      .catch((e: Error) => setError(e instanceof ApiError && e.status === 404 ? "Trace not found." : e.message));
    getJSON<TaskResponse>(`/v1/traces/${traceId}/result`).then(setResult).catch(() => setResult(null));
  }, [traceId]);
  const spans = useMemo(() => buildSpans(events ?? []), [events]);
  if (error) return <ErrorNote>{error}</ErrorNote>;
  if (!events) return <div className="flex items-center gap-2 p-6 text-sm text-slate-500"><Spinner /> Loading trace…</div>;

  const models = spans.filter((s) => s.kind === "model_call");
  const sum = (key: string) => models.reduce((acc, s) => acc + (Number(s.attributes[key]) || 0), 0);
  // The task's own end event: a judge span can follow it in the same trace.
  const last = [...events].reverse().find((e) => ["task_completed", "task_failed", "task_timeout"].includes(e.event)) ?? events[events.length - 1];
  const judged = spans.filter((s) => s.kind === "judge" && !s.running);
  const verdict = judged.length ? String(judged[judged.length - 1].attributes.outcome ?? "") : null;
  const chosen = spans.find((s) => s.id === selected);
  const thisAttempt = result?.review?.attempts.find((a) => a.trace_id === traceId);
  // A rejected first attempt shows its own answer; the final one shows the returned answer.
  const answer = thisAttempt ? thisAttempt.answer : result?.answer;
  const isFinal = !result?.review || result.trace_id === traceId;
  const { _event, ...chosenAttributes } = chosen?.attributes ?? {};
  void _event;

  return (
    <div className="space-y-4">
      <Card
        title={<span className="font-mono text-xs">{traceId}</span>}
        actions={
          <div className="flex items-center gap-2">
            {verdict && <StatusBadge status={verdict} />}
            <StatusBadge status={String(last.attributes.outcome ?? last.status ?? "")} />
          </div>
        }
      >
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
          <Stat label="Duration" value={ms(last.duration_ms)} />
          <Stat label="Model calls" value={models.length} />
          <Stat label="Tool calls" value={spans.filter((s) => s.kind === "tool_call").length} />
          <Stat label="Tokens" value={`${count(sum("input_tokens"))} / ${count(sum("output_tokens"))}`} />
          <Stat label="Cost" value={usd(sum("cost_usd"))} />
        </div>
      </Card>
      {result && (
        <Card
          title={<span className="inline-flex items-center gap-2"><MessageSquareText className="size-4 text-slate-400" /> {isFinal ? "Final answer" : `Answer from attempt ${thisAttempt?.attempt ?? "?"} (rejected, retried)`}</span>}
          actions={isFinal ? <StatusBadge status={result.status} /> : result.review && <Link to={`/traces/${result.trace_id}`} className="text-xs font-medium text-indigo-600 hover:underline dark:text-indigo-400">final attempt →</Link>}
        >
          <div className="space-y-3">
            {isFinal && result.review?.held_for_review && (
              <div className="rounded-lg border border-amber-200 bg-amber-50 p-2.5 text-sm text-amber-800 dark:border-amber-500/30 dark:bg-amber-500/10 dark:text-amber-200">
                Held for review: the judge rejected this answer after the retry, so the user was not given it as correct.
              </div>
            )}
            <div className="text-xs text-slate-500"><span className="font-medium">Question:</span> {thisAttempt?.question ?? result.question ?? "(not recorded)"}</div>
            {(!isFinal || result.status !== "completed") && (
              <div className="text-[11px] font-medium uppercase tracking-wide text-slate-500">What the model answered (not returned to the user as correct)</div>
            )}
            <p className="whitespace-pre-wrap text-sm leading-relaxed">{answer ?? "(no answer)"}</p>
            {thisAttempt && <JudgeReasons attempt={thisAttempt} />}
          </div>
        </Card>
      )}
      <Card title="Waterfall" actions={<span className="text-xs text-slate-400">click a span for details</span>}>
        <Waterfall spans={spans} selected={selected} onSelect={setSelected} />
        <div className="mt-3 flex flex-wrap gap-3 text-[11px] text-slate-500">
          {(["graph_node", "retrieval", "model_call", "tool_call", "verification", "judge"] as SpanKind[]).map((k) => (
            <span key={k} className="inline-flex items-center gap-1.5"><span className={cx("size-2.5 rounded-sm", BAR[k])} />{k.replace("_", " ")}</span>
          ))}
        </div>
      </Card>
      {chosen && (
        <Card title={describe(chosen).title}>
          <div className="mb-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
            <Stat label="Starts at" value={`+${ms(chosen.startMs)}`} />
            <Stat label="Duration" value={chosen.point ? "point" : ms(chosen.durationMs)} />
            <Stat label="Status" value={chosen.status ?? "—"} tone={chosen.status === "error" ? "red" : undefined} />
            <Stat label="Events" value={chosen.events.map((e) => e.event.replace(/_(started|finished)$/, "")).join(", ")} />
          </div>
          {chosen.kind === "judge" && thisAttempt && (
            <div className="mb-3"><JudgeReasons attempt={thisAttempt} /></div>
          )}
          <JsonBlock value={chosenAttributes} label="attributes" open />
        </Card>
      )}
      {result?.review && <ReviewCard key={traceId} review={result.review} focus={traceId} />}
    </div>
  );
}

export function Traces() {
  const { traceId } = useParams();
  const navigate = useNavigate();
  const [rows, setRows] = useState<TraceSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [unauthorized, setUnauthorized] = useState(false);

  const load = useCallback(() => {
    setError(null);
    getJSON<TraceSummary[]>("/v1/traces?limit=100")
      .then((r) => {
        setRows(r);
        if (!traceId && r.length > 0 && window.matchMedia("(min-width: 1024px)").matches) navigate(`/traces/${r[0].trace_id}`, { replace: true });
      })
      .catch((e: Error) => (isUnauthorized(e) ? setUnauthorized(true) : setError(e.message)));
  }, [traceId, navigate]);

  useEffect(load, []); // eslint-disable-line react-hooks/exhaustive-deps

  if (unauthorized) return <Card><NotAuthorized /></Card>;
  return (
    <div className="grid gap-6 lg:grid-cols-12">
      <div className="lg:sticky lg:top-20 lg:col-span-4 lg:self-start">
        <Card
          title="Recent traces"
          actions={
            <button type="button" onClick={load} className="rounded-md p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700 dark:hover:bg-slate-800" title="Refresh">
              <RefreshCw className="size-4" />
            </button>
          }
        >
          {/* The list scrolls on its own, so a long history never pushes the detail away. */}
          <div className="-mr-2 max-h-[60vh] overflow-y-auto pr-2 lg:max-h-[calc(100vh-12rem)]">
            {error ? <ErrorNote>{error}</ErrorNote> : rows ? <TraceList rows={rows} selected={traceId} /> : <div className="flex items-center gap-2 text-sm text-slate-500"><Spinner /> Loading…</div>}
          </div>
        </Card>
      </div>
      <div className="lg:col-span-8">
        {traceId ? <TraceDetail traceId={traceId} /> : <Card><Empty icon={<Activity className="size-8" />} title="Select a trace" /></Card>}
      </div>
    </div>
  );
}
