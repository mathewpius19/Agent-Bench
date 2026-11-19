import { AlertTriangle, BookOpenCheck, Bot, CheckCircle2, FileX2, Landmark, TrendingDown, TrendingUp, XCircle } from "lucide-react";
import { useEffect, useMemo, useState, type ReactNode } from "react";
import { Link } from "react-router";
import { getJSON } from "../api";
import { Badge, Card, Empty, ErrorNote, Spinner, Stat, StatusBadge, cx } from "../components/ui";
import { humanize, money } from "../lib";
import type { Account, Flux, GLEntries, Reconciliation } from "../types";

type View = "reconcile" | "flux" | "entries";

const STATUS_BANNER: Record<string, { tone: string; icon: ReactNode; text: string }> = {
  reconciled: {
    tone: "border-emerald-200 bg-emerald-50 text-emerald-800 dark:border-emerald-500/30 dark:bg-emerald-500/10 dark:text-emerald-200",
    icon: <CheckCircle2 className="size-5" />,
    text: "Reconciled. Every difference is explained by reconciling items.",
  },
  reconciled_with_exceptions: {
    tone: "border-amber-200 bg-amber-50 text-amber-900 dark:border-amber-500/30 dark:bg-amber-500/10 dark:text-amber-200",
    icon: <AlertTriangle className="size-5" />,
    text: "Reconciled, with exceptions that need follow-up.",
  },
  unreconciled: {
    tone: "border-rose-200 bg-rose-50 text-rose-800 dark:border-rose-500/30 dark:bg-rose-500/10 dark:text-rose-200",
    icon: <XCircle className="size-5" />,
    text: "Unreconciled. An unexplained difference remains.",
  },
  statement_missing: {
    tone: "border-slate-200 bg-slate-50 text-slate-700 dark:border-slate-700 dark:bg-slate-800/60 dark:text-slate-300",
    icon: <FileX2 className="size-5" />,
    text: "No bank statement for this period. The account cannot be reconciled.",
  },
};

function isZero(value: string | null): boolean {
  return value === null || /^-?0(\.0+)?$/.test(value);
}

function BridgeRow({ label, value, sign, strong, tone }: { label: string; value: string | null; sign?: "+" | "−"; strong?: boolean; tone?: "red" }) {
  return (
    <div className={cx("flex items-center justify-between gap-4 px-3 py-1.5 text-sm", strong && "border-t border-slate-200 font-semibold dark:border-slate-700")}>
      <span className={cx(!strong && "text-slate-600 dark:text-slate-300")}>
        {sign && <span className="mr-2 inline-block w-3 font-mono text-slate-400">{sign}</span>}
        {label}
      </span>
      <span className={cx("font-mono tabular-nums", tone === "red" && "text-rose-600 dark:text-rose-400")}>{money(value)}</span>
    </div>
  );
}

function ReconcileView({ data }: { data: Reconciliation }) {
  const banner = STATUS_BANNER[data.status] ?? STATUS_BANNER.statement_missing;
  return (
    <div className="space-y-4 animate-rise">
      <div className={cx("flex items-start gap-3 rounded-xl border p-4", banner.tone)}>
        {banner.icon}
        <div>
          <div className="flex items-center gap-2 font-semibold">{data.account} {data.account_name} · {data.period} <StatusBadge status={data.status} /></div>
          <div className="mt-0.5 text-sm opacity-90">{banner.text}</div>
        </div>
      </div>
      <div className="grid grid-cols-2 gap-2 md:grid-cols-4">
        <Stat label="GL balance" value={money(data.gl_balance)} />
        <Stat label="Bank statement" value={money(data.bank_balance)} />
        <Stat label="Matched lines" value={data.matched_count} />
        <Stat label="Unexplained" value={money(data.unexplained_difference)} tone={isZero(data.unexplained_difference) ? "green" : "red"} />
      </div>
      {data.statement_available && (
        <div className="grid gap-4 md:grid-cols-2">
          <Card title="Bank side">
            <div className="-mx-3 -my-1.5">
              <BridgeRow label="Statement balance" value={data.bank_balance} />
              <BridgeRow label="Deposits in transit" value={data.deposits_in_transit_total} sign="+" />
              <BridgeRow label="Outstanding checks" value={data.outstanding_checks_total} sign="−" />
              <BridgeRow label="Adjusted bank balance" value={data.adjusted_bank_balance} strong />
            </div>
          </Card>
          <Card title="Book side">
            <div className="-mx-3 -my-1.5">
              <BridgeRow label="GL balance" value={data.gl_balance} />
              <BridgeRow label="Bank-only items" value={data.bank_only_total} sign="+" />
              <BridgeRow label="Adjusted book balance" value={data.adjusted_book_balance} strong />
              <BridgeRow label="Unexplained difference" value={data.unexplained_difference} tone={isZero(data.unexplained_difference) ? undefined : "red"} />
            </div>
          </Card>
        </div>
      )}
      {data.exceptions.length > 0 && (
        <Card title={`Exceptions (${data.exceptions.length})`}>
          <ul className="space-y-2">
            {data.exceptions.map((e, i) => (
              <li key={i} className="flex items-start gap-3 rounded-lg bg-slate-50 p-3 dark:bg-slate-800/60">
                <AlertTriangle className="mt-0.5 size-4 shrink-0 text-amber-500" />
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <Badge tone="amber">{humanize(e.type)}</Badge>
                    {e.ref && <span className="font-mono text-xs">{e.ref}</span>}
                    {e.amount && <span className="ml-auto font-mono text-sm tabular-nums">{money(e.amount)}</span>}
                  </div>
                  <div className="mt-1 text-sm text-slate-600 dark:text-slate-300">{e.detail}</div>
                </div>
              </li>
            ))}
          </ul>
        </Card>
      )}
      {data.reconciling_items.length > 0 && (
        <Card title={`Reconciling items (${data.reconciling_items.length})`}>
          <Table
            head={["Type", "Ref", "Date", "Description", "Age", "Amount"]}
            rows={data.reconciling_items.map((item) => [
              <Badge tone={item.type === "deposit_in_transit" ? "sky" : "slate"}>{humanize(item.type)}</Badge>,
              <span className="font-mono text-xs">{item.ref}</span>,
              item.date,
              item.description,
              <span className={cx("font-mono", item.age_days > 60 && "font-semibold text-rose-600 dark:text-rose-400")}>{item.age_days}d</span>,
              <span className="font-mono">{money(item.amount)}</span>,
            ])}
            align={["l", "l", "l", "l", "r", "r"]}
          />
        </Card>
      )}
    </div>
  );
}

function FluxView({ data }: { data: Flux }) {
  const up = !data.change_amount.startsWith("-");
  const max = Math.max(...data.drivers.map((d) => Math.abs(Number(d.change_amount))), 1);
  return (
    <div className="space-y-4 animate-rise">
      <div
        className={cx(
          "flex items-start gap-3 rounded-xl border p-4",
          data.requires_explanation
            ? "border-amber-200 bg-amber-50 text-amber-900 dark:border-amber-500/30 dark:bg-amber-500/10 dark:text-amber-200"
            : "border-emerald-200 bg-emerald-50 text-emerald-800 dark:border-emerald-500/30 dark:bg-emerald-500/10 dark:text-emerald-200",
        )}
      >
        {data.requires_explanation ? <AlertTriangle className="size-5" /> : <CheckCircle2 className="size-5" />}
        <div>
          <div className="font-semibold">
            {data.account} {data.account_name}: {data.prior_period} → {data.period}
          </div>
          <div className="mt-0.5 text-sm opacity-90">
            {data.requires_explanation ? "Explanation required." : "No explanation required."} Policy: {data.threshold}.
          </div>
        </div>
      </div>
      <div className="grid grid-cols-2 gap-2 md:grid-cols-4">
        <Stat label={`Prior (${data.prior_period})`} value={money(data.prior_amount)} />
        <Stat label={`Current (${data.period})`} value={money(data.current_amount)} />
        <Stat label="Change" value={<span className="inline-flex items-center gap-1">{up ? <TrendingUp className="size-3.5" /> : <TrendingDown className="size-3.5" />}{money(data.change_amount)}</span>} tone={data.requires_explanation ? "amber" : undefined} />
        <Stat label="Change %" value={data.change_pct !== null ? `${data.change_pct}%` : "—"} tone={data.requires_explanation ? "amber" : undefined} />
      </div>
      <Card title="Drivers">
        <ul className="space-y-3">
          {data.drivers.map((d) => {
            const value = Number(d.change_amount);
            return (
              <li key={d.description}>
                <div className="flex items-center justify-between gap-3 text-sm">
                  <span>{d.description}</span>
                  <span className={cx("font-mono tabular-nums", value < 0 ? "text-rose-600 dark:text-rose-400" : "text-emerald-600 dark:text-emerald-400")}>{money(d.change_amount)}</span>
                </div>
                <div className="mt-1 h-1.5 rounded-full bg-slate-100 dark:bg-slate-800">
                  <div className={cx("h-full rounded-full", value < 0 ? "bg-rose-400" : "bg-emerald-400")} style={{ width: `${(Math.abs(value) / max) * 100}%` }} />
                </div>
                <div className="mt-0.5 font-mono text-[11px] text-slate-400">{money(d.prior_amount)} → {money(d.current_amount)}</div>
              </li>
            );
          })}
        </ul>
      </Card>
    </div>
  );
}

function EntriesView({ data }: { data: GLEntries }) {
  return (
    <Card title={`GL entries · showing ${data.returned} of ${data.total_entries}`} className="animate-rise">
      <Table
        head={["Entry", "Posted", "Description", "Ref", "Amount"]}
        rows={data.entries.map((e) => [
          <span className="font-mono text-xs">{e.entry_id}</span>,
          e.posted_on,
          e.description,
          <span className="font-mono text-xs">{e.ref}</span>,
          <span className={cx("font-mono", e.amount.startsWith("-") && "text-rose-600 dark:text-rose-400")}>{money(e.amount)}</span>,
        ])}
        align={["l", "l", "l", "l", "r"]}
      />
    </Card>
  );
}

function Table({ head, rows, align }: { head: string[]; rows: ReactNode[][]; align: ("l" | "r")[] }) {
  return (
    <div className="-mx-4 overflow-x-auto">
      <table className="w-full min-w-[560px] text-sm">
        <thead>
          <tr className="border-b border-slate-100 text-xs text-slate-500 dark:border-slate-800 dark:text-slate-400">
            {head.map((h, i) => <th key={h} className={cx("px-4 py-2 font-medium", align[i] === "r" ? "text-right" : "text-left")}>{h}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, r) => (
            <tr key={r} className="border-b border-slate-50 last:border-0 dark:border-slate-800/60">
              {row.map((cell, i) => <td key={i} className={cx("px-4 py-2 tabular-nums", align[i] === "r" ? "text-right" : "text-left")}>{cell}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function question(account: Account, view: View, period: string): string {
  const month = new Date(`${period}-01T00:00:00`).toLocaleString("en-US", { month: "long", year: "numeric" });
  if (view === "flux") return `Explain the ${month} change in ${account.name} (account ${account.account}).`;
  return `Is account ${account.account} reconciled for ${month}? List any exceptions.`;
}

export function Ledger() {
  const [accounts, setAccounts] = useState<Account[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState("1010");
  const [period, setPeriod] = useState("2026-11");
  const [view, setView] = useState<View>("reconcile");
  // Each response is tagged with what it was fetched for, so a reconciliation is
  // never handed to the flux view (or a slow reply to the wrong account).
  const [result, setResult] = useState<{ key: string; data: unknown } | null>(null);
  const [loading, setLoading] = useState(false);
  const [viewError, setViewError] = useState<string | null>(null);

  useEffect(() => {
    getJSON<Account[]>("/v1/ledger/accounts").then(setAccounts).catch((e: Error) => setError(e.message));
  }, []);

  const account = accounts?.find((a) => a.account === selected);
  const isCash = account?.type === "asset";
  const views: View[] = isCash ? ["reconcile", "entries"] : ["flux", "entries"];
  const activeView: View = views.includes(view) ? view : views[0];
  const periods = account?.periods ?? [];
  const viewKey = `${activeView}:${account?.account}:${period}`;
  const data = result?.key === viewKey ? result.data : null;

  useEffect(() => {
    if (!account) return;
    if (!periods.includes(period) && periods.length) setPeriod(periods[periods.length - 1]);
  }, [account]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!account || !periods.includes(period)) return;
    let stale = false;
    const key = viewKey;
    setLoading(true);
    setViewError(null);
    getJSON(`/v1/ledger/${activeView}?account=${account.account}&period=${period}`)
      .then((body) => !stale && setResult({ key, data: body }))
      .catch((e: Error) => !stale && setViewError(e.message))
      .finally(() => !stale && setLoading(false));
    return () => {
      stale = true; // a newer selection replaced this request
    };
  }, [account, period, activeView]); // eslint-disable-line react-hooks/exhaustive-deps

  const grouped = useMemo(() => {
    const out: Record<string, Account[]> = {};
    for (const a of accounts ?? []) (out[a.type] ??= []).push(a);
    return out;
  }, [accounts]);

  if (error) return <ErrorNote>{error}. Run <code>make seed-ledger</code> and restart the server.</ErrorNote>;
  if (!accounts) return <div className="flex items-center gap-2 text-sm text-slate-500"><Spinner /> Loading ledger…</div>;

  return (
    <div className="grid gap-6 lg:grid-cols-12">
      <div className="space-y-4 lg:col-span-3">
        <Card title={<span className="inline-flex items-center gap-1.5"><Landmark className="size-4" /> Accounts</span>}>
          <div className="space-y-4">
            {Object.entries(grouped).map(([type, list]) => (
              <div key={type}>
                <div className="mb-1 text-[11px] font-medium uppercase tracking-wide text-slate-400">{type}</div>
                <ul className="-mx-2 space-y-0.5">
                  {list.map((a) => (
                    <li key={a.account}>
                      <button
                        type="button"
                        onClick={() => setSelected(a.account)}
                        className={cx(
                          "flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-left text-sm",
                          a.account === selected ? "bg-indigo-50 text-indigo-900 dark:bg-indigo-500/10 dark:text-indigo-200" : "hover:bg-slate-50 dark:hover:bg-slate-800/50",
                        )}
                      >
                        <span className="font-mono text-xs text-slate-500">{a.account}</span>
                        <span className="truncate">{a.name}</span>
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        </Card>
        <p className="px-1 text-xs leading-relaxed text-slate-500 dark:text-slate-400">
          Figures come from the same read-only tools the agent and the MCP server call. The model never does this arithmetic.
        </p>
      </div>

      <div className="space-y-4 lg:col-span-9">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800">
            {periods.map((p) => (
              <button
                key={p}
                type="button"
                onClick={() => setPeriod(p)}
                className={cx("rounded-md px-3 py-1 font-mono text-sm", p === period ? "bg-white shadow-sm dark:bg-slate-700" : "text-slate-500 dark:text-slate-400")}
              >
                {p}
                {isCash && !account?.statement_periods.includes(p) && <span className="ml-1 text-amber-500" title="no bank statement">•</span>}
              </button>
            ))}
          </div>
          <div className="flex rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800">
            {views.map((v) => (
              <button
                key={v}
                type="button"
                onClick={() => setView(v)}
                className={cx("rounded-md px-3 py-1 text-sm font-medium", v === activeView ? "bg-white shadow-sm dark:bg-slate-700" : "text-slate-500 dark:text-slate-400")}
              >
                {v === "reconcile" ? "Reconciliation" : v === "flux" ? "Flux" : "Entries"}
              </button>
            ))}
          </div>
          {account && activeView !== "entries" && (
            <Link
              to={`/?corpus=accounting-close&q=${encodeURIComponent(question(account, activeView, period))}`}
              className="ml-auto inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-indigo-500"
            >
              <Bot className="size-4" /> Ask the agent
            </Link>
          )}
        </div>
        {viewError ? (
          <ErrorNote>{viewError}</ErrorNote>
        ) : loading && !data ? (
          <div className="flex items-center gap-2 text-sm text-slate-500"><Spinner /> Querying ledger…</div>
        ) : data ? (
          <div>
            {activeView === "reconcile" && <ReconcileView data={data as Reconciliation} />}
            {activeView === "flux" && <FluxView data={data as Flux} />}
            {activeView === "entries" && <EntriesView data={data as GLEntries} />}
          </div>
        ) : (
          <Card><Empty icon={<BookOpenCheck className="size-8" />} title="Pick an account and period" /></Card>
        )}
      </div>
    </div>
  );
}
