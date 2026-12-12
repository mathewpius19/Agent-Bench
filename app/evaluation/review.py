"""The judge gate: answer, judge, retry once with the judge's remarks, else hold.

AI-written at the learner's request. One code path for live tasks
(POST /v1/tasks with judge=true) and eval runs, so what the UI shows is
exactly what the evals measure.

  attempt 1: agent answers -> judge reviews
             accepted               -> return the answer
             rejected               -> attempt 2 with the judge's remarks
  attempt 2: agent answers -> judge reviews
             accepted               -> return the answer
             rejected               -> status needs_review: never returned as correct

Each judge review is a `judge_started` / `judge_finished` span appended to that
attempt's trace, with the judge's model calls inside it, so the trace shows the
judge's time, tokens and cost next to the agent's. The span carries numbers and
rule names only; claims and remarks go in the API response, the saved task
result (app/api/results.py) and eval results.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from app.agents.common import RETRY_MARKER
from app.api.schemas import TaskResponse, TaskStatus
from app.evaluation.judges import Judge, Judgment
from app.evaluation.rules import EvalSubject
from app.telemetry.events import TraceEvent
from app.telemetry.persistence import TraceStore
from app.telemetry.tracing import EventListener, Tracer

T = TypeVar("T")


@dataclass(frozen=True)
class AgentRun:
    """What one agent run produced: its response and its trace events."""

    task: TaskResponse
    events: list[TraceEvent]


@dataclass(frozen=True)
class Attempt:
    number: int
    question: str  # what the agent was asked: the original, or with the judge's remarks
    run: AgentRun
    subject: EvalSubject
    judgment: Judgment | None

    @property
    def rejected(self) -> bool:
        return self.judgment is not None and self.judgment.passed is False


def with_feedback(question: str, answer: str | None, feedback: str) -> str:
    """The retry prompt: the original question, the rejected answer and the judge's remarks.

    The rejected answer is included so the retry fixes it instead of starting over:
    without it, the model followed the remarks and dropped figures the remarks
    didn't mention (acc-012 lost the bank balance). Its numbers count as supplied
    in the question, which is safe: a judged answer has already passed the verifier.
    The remarks come before RETRY_MARKER and the rejected answer after it: a retry's
    document search uses the question and remarks only (app/agents/retrieval.py).
    """
    previous = f"{RETRY_MARKER}{answer}" if answer else ""
    return (
        f"{question}\n\nA reviewer rejected a previous answer to this question.\n\n"
        f"The reviewer's remarks:\n{feedback}{previous}\n\n"
        "Answer the question again. Keep every correct statement and figure from the "
        "previous answer and fix the reviewer's points. Use only the documents and tools "
        "available to you."
    )


def final_status(attempts: list[Attempt]) -> TaskStatus:
    """The judge is the last gate: a rejected completed answer becomes needs_review."""
    last = attempts[-1]
    status: TaskStatus = last.run.task.status
    return "needs_review" if last.rejected and status == "completed" else status


def span_summary(judgment: Judgment) -> dict[str, Any]:
    """Judge verdict for the trace: numbers and rule names, no content."""
    claims = judgment.claims or []
    expectations = judgment.expectations or []
    outcome = (
        "skipped"
        if judgment.skipped
        else {True: "accepted", False: "rejected", None: "not_judged"}[judgment.passed]
    )
    return {
        "outcome": outcome,
        "passed": judgment.passed,
        "groundedness": judgment.groundedness,
        "claims_total": sum(c["verdict"] != "about_assistant" for c in claims),
        "claims_supported": sum(c["verdict"] == "supported" for c in claims),
        "expectations_total": len(expectations),
        "expectations_unmet": sum(e["result"] == "not_met" for e in expectations),
        "failed_checks": [c["rule"] for c in judgment.checks() if not c["passed"]],
        "error_type": "JudgeError" if judgment.errors else None,
    }


async def answer_with_review(
    question: str,
    run_agent: Callable[[str], Awaitable[AgentRun]],
    make_subject: Callable[[AgentRun], EvalSubject],
    judge: Judge | None,
    team: str,
    *,
    reference: str | None = None,
    retry: bool = True,
    traces: TraceStore | None = None,
    listener: EventListener | None = None,
    gate: asyncio.Semaphore | None = None,
    on_judged: Callable[[Attempt], None] | None = None,
) -> list[Attempt]:
    """Run the agent, judge it, retry once if rejected. Returns every attempt.

    `make_subject` always sees the original question, never the remarks.
    `gate` bounds concurrency (eval runs); each agent run and judge review takes it.
    `on_judged` gets each attempt as soon as its review is in (live UI streaming).
    """

    async def gated(work: Awaitable[T]) -> T:
        if gate is None:
            return await work
        async with gate:
            return await work

    async def attempt(number: int, asked: str) -> Attempt:
        run = await gated(run_agent(asked))
        subject = make_subject(run)
        if judge is None:
            return Attempt(number, asked, run, subject, None)
        task = run.task
        tracer = Tracer(task.task_id, task.trace_id, listener=listener)
        with tracer.span(
            "judge_started",
            "judge_finished",
            attempt=number,
            guide=judge.guide_ref(team),
            model=judge.llm.model,
        ) as verdict:
            judgment = await gated(judge.judge(subject, team, reference, tracer))
            verdict.update({k: v for k, v in span_summary(judgment).items() if v is not None})
        events = [*run.events, *tracer.events]
        if traces is not None and run.events:
            # The judge's span joins the attempt's trace (the file is replaced whole).
            await asyncio.to_thread(traces.save, events)
        judged = Attempt(number, asked, AgentRun(task, events), subject, judgment)
        if on_judged is not None:
            on_judged(judged)
        return judged

    attempts = [await attempt(1, question)]
    first = attempts[0]
    if retry and first.rejected and first.judgment is not None:
        attempts.append(
            await attempt(
                2, with_feedback(question, first.run.task.answer, first.judgment.feedback())
            )
        )
    return attempts
