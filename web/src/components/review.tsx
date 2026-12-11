/** The judge's verdict and reasons: shared by the Run and Traces pages. */
import { CheckCircle2, ExternalLink, RotateCcw, Scale, XCircle } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router";
import { count, usd } from "../lib";
import type { Claim, ReviewAttempt, Review } from "../types";
import { Badge, Card, ErrorNote, StatusBadge, cx } from "./ui";

export const CHECK_LABEL: Record<string, string> = {
  judge_grounded: "claims backed by evidence",
  judge_relevant: "answers the question",
  judge_guide: "meets the team guide",
  judge_reference: "matches the reference",
};

const VERDICT_TONE = { supported: "green", unsupported: "amber", contradicted: "red", about_assistant: "slate" } as const;

function ClaimRow({ claim }: { claim: Claim }) {
  return (
    <li className="flex gap-2.5">
      <span className="mt-0.5 shrink-0"><Badge tone={VERDICT_TONE[claim.verdict]}>{claim.verdict.replace("_", " ")}</Badge></span>
      <span className="min-w-0 text-sm">
        {claim.claim}
        {claim.evidence && <span className="mt-0.5 block truncate font-mono text-xs text-slate-500 dark:text-slate-400" title={claim.evidence}>{claim.evidence}</span>}
      </span>
    </li>
  );
}

export function AttemptReview({ attempt, last, open: initiallyOpen, here = false }: { attempt: ReviewAttempt; last: boolean; open: boolean; here?: boolean }) {
  const [open, setOpen] = useState(initiallyOpen);
  const j = attempt.judgment;
  const verdict = attempt.passed === true ? "accepted" : attempt.passed === false ? "rejected" : j?.skipped ? "skipped" : "not judged";
  return (
    <li className={cx("rounded-lg border", here ? "border-fuchsia-300 dark:border-fuchsia-500/40" : "border-slate-200 dark:border-slate-800")}>
      <button type="button" onClick={() => setOpen(!open)} className="flex w-full items-center gap-2 px-3 py-2.5 text-left">
        {attempt.attempt > 1 ? <RotateCcw className="size-4 text-fuchsia-500" /> : <Scale className="size-4 text-fuchsia-500" />}
        <span className="text-sm font-medium">
          Attempt {attempt.attempt}
          {attempt.attempt > 1 && <span className="font-normal text-slate-500"> · retry with remarks</span>}
        </span>
        <StatusBadge status={verdict} />
        {j?.groundedness != null && <span className="font-mono text-xs text-slate-500">{Math.round(j.groundedness * 100)}% grounded</span>}
        {here && <Badge tone="slate">this trace</Badge>}
        <span className="ml-auto flex items-center gap-3">
          <Link to={`/traces/${attempt.trace_id}`} onClick={(e) => e.stopPropagation()} className="inline-flex items-center gap-1 text-xs font-medium text-indigo-600 hover:underline dark:text-indigo-400">
            trace <ExternalLink className="size-3" />
          </Link>
          <span className="text-xs text-slate-400">{open ? "hide" : "show"}</span>
        </span>
      </button>
      {open && (
        <div className="space-y-4 border-t border-slate-100 px-3 py-3 dark:border-slate-800">
          <div>
            <div className="mb-1 text-[11px] font-medium uppercase tracking-wide text-slate-500">{last ? "Answer" : "Answer the judge rejected"}</div>
            <p className={cx("whitespace-pre-wrap text-sm leading-relaxed", attempt.passed === false && "text-slate-500 dark:text-slate-400")}>{attempt.answer ?? "(no answer)"}</p>
          </div>
          {attempt.checks.length > 0 && (
            <div className="flex flex-wrap gap-1.5">
              {attempt.checks.map((c) => (
                <span key={c.rule} title={c.reason}>
                  <Badge tone={c.passed ? "green" : "red"}>
                    {c.passed ? <CheckCircle2 className="size-3" /> : <XCircle className="size-3" />}
                    {CHECK_LABEL[c.rule] ?? c.rule}
                  </Badge>
                </span>
              ))}
            </div>
          )}
          {j?.claims && j.claims.length > 0 && (
            <div>
              <div className="mb-1.5 text-[11px] font-medium uppercase tracking-wide text-slate-500">
                Claims vs evidence ({j.claims.filter((c) => c.verdict === "supported").length}/{j.claims.filter((c) => c.verdict !== "about_assistant").length} backed)
              </div>
              <ul className="space-y-2">{j.claims.map((c, i) => <ClaimRow key={i} claim={c} />)}</ul>
            </div>
          )}
          {j?.expectations && j.expectations.length > 0 && (
            <div>
              <div className="mb-1.5 text-[11px] font-medium uppercase tracking-wide text-slate-500">Team guide expectations that apply</div>
              <ul className="space-y-1.5">
                {j.expectations.map((e, i) => (
                  <li key={i} className="flex gap-2 text-sm">
                    {e.result === "met" ? <CheckCircle2 className="mt-0.5 size-4 shrink-0 text-emerald-500" /> : <XCircle className="mt-0.5 size-4 shrink-0 text-rose-500" />}
                    <span>
                      {e.expectation}
                      {e.note && <span className="block text-xs text-slate-500 dark:text-slate-400">{e.note}</span>}
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          )}
          {j?.reasoning && (
            <div>
              <div className="mb-1 text-[11px] font-medium uppercase tracking-wide text-slate-500">Judge's reasoning</div>
              <p className="whitespace-pre-wrap text-sm text-slate-600 dark:text-slate-300">{j.reasoning}</p>
            </div>
          )}
          {attempt.feedback && (
            <div className="rounded-lg border border-fuchsia-200 bg-fuchsia-50 p-3 text-sm text-fuchsia-900 dark:border-fuchsia-500/30 dark:bg-fuchsia-500/10 dark:text-fuchsia-200">
              <div className="mb-1 flex items-center gap-1.5 font-medium"><RotateCcw className="size-3.5" /> Sent to the agent for the retry</div>
              <div className="whitespace-pre-wrap">{attempt.feedback}</div>
            </div>
          )}
          {j?.errors && j.errors.length > 0 && <ErrorNote>Judge error: {j.errors.join("; ")}</ErrorNote>}
          {j && (
            <div className="flex flex-wrap gap-x-4 gap-y-1 font-mono text-xs text-slate-500">
              <span>{count(j.input_tokens)} → {count(j.output_tokens)} tok</span>
              <span>judge {usd(j.cost_usd)}</span>
              <span>agent {usd(attempt.agent_cost_usd)}</span>
            </div>
          )}
        </div>
      )}
    </li>
  );
}

export function ReviewCard({ review, focus }: { review: Review; focus?: string }) {
  const verdict = review.held_for_review ? "held for review" : review.passed ? "accepted" : review.passed === false ? "rejected" : "not judged";
  const [team, version] = review.guide.split("@");
  return (
    <Card
      title={<span className="inline-flex items-center gap-2"><Scale className="size-4 text-fuchsia-500" /> Judge review</span>}
      actions={<Badge tone={review.held_for_review ? "amber" : review.passed ? "green" : "red"}>{verdict}</Badge>}
    >
      <div className="space-y-3 animate-rise">
        <p className="text-sm text-slate-600 dark:text-slate-300">
          Graded by <span className="font-mono text-xs">{review.judge_model}</span> against the <span className="font-medium">{team}</span> team guide
          <span className="font-mono text-xs text-slate-500"> ({review.guide_path} · version {version})</span>. It checks every claim against the passages and
          tool results the agent actually had, and the answer against the guide's expectations.
        </p>
        <ul className="space-y-2">
          {review.attempts.map((a, i) => (
            <AttemptReview key={a.trace_id} attempt={a} last={i === review.attempts.length - 1} open={focus ? a.trace_id === focus : i === review.attempts.length - 1} here={a.trace_id === focus} />
          ))}
        </ul>
      </div>
    </Card>
  );
}


/** Why the judge decided, in a few lines: for the live activity feed. */
export function JudgeReasons({ attempt }: { attempt: ReviewAttempt }) {
  const j = attempt.judgment;
  const failed = attempt.checks.filter((c) => !c.passed);
  const unmet = (j?.expectations ?? []).filter((e) => e.result === "not_met");
  const unbacked = (j?.claims ?? []).filter((c) => c.verdict === "unsupported" || c.verdict === "contradicted");
  if (attempt.passed !== false) {
    return (
      <div className="text-xs text-emerald-700 dark:text-emerald-400">
        Accepted: {attempt.checks.map((c) => CHECK_LABEL[c.rule] ?? c.rule).join(", ")}.
      </div>
    );
  }
  return (
    <div className="space-y-1.5 rounded-lg border border-rose-200 bg-rose-50/60 p-2.5 text-xs dark:border-rose-500/30 dark:bg-rose-500/10">
      <div className="font-medium text-rose-700 dark:text-rose-300">
        Rejected: {failed.map((c) => CHECK_LABEL[c.rule] ?? c.rule).join(", ") || "judge error"}
      </div>
      {unmet.map((e, i) => (
        <div key={`e${i}`} className="flex gap-1.5 text-slate-700 dark:text-slate-200">
          <XCircle className="mt-0.5 size-3.5 shrink-0 text-rose-500" />
          <span>{e.expectation}{e.note && <span className="block text-slate-500 dark:text-slate-400">{e.note}</span>}</span>
        </div>
      ))}
      {unbacked.map((c, i) => (
        <div key={`c${i}`} className="flex gap-1.5 text-slate-700 dark:text-slate-200">
          <Badge tone={VERDICT_TONE[c.verdict]}>{c.verdict}</Badge>
          <span>{c.claim}</span>
        </div>
      ))}
      {attempt.feedback && (
        <div className="text-fuchsia-800 dark:text-fuchsia-300">
          <span className="font-medium">Sent back for the retry:</span> {attempt.feedback}
        </div>
      )}
    </div>
  );
}
