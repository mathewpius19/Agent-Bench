"""Conversation memory: reset phrases, context, carried tool outputs, the rewrite's
figure check, the store, carried evidence in the graph, and conversation evals.
AI-written. Offline."""

import json
from pathlib import Path
from typing import Any

import pytest

from app.agents import conversation as conv
from app.agents.conversation import ConversationStore, Turn, split_reset
from app.agents.deps import NodeDeps
from app.agents.graph import GraphNodes
from app.agents.orchestrator import run_graph_task
from app.agents.state import AgentState
from app.evaluation.dataset import load_dataset, plan_cases
from app.evaluation.packs import parse_pack
from app.evaluation.review import AgentRun
from app.evaluation.rules import EvalSubject, evaluate
from app.evaluation.runner import RunConfig, load_results, run_suite
from app.llm.client import LLMError, LLMResponse
from app.llm.prompts import REWRITE_SYSTEM_PROMPT
from tests.unit.test_eval_pipeline import task as fake_task
from tests.unit.test_eval_pipeline import trace

RECON = {
    "tool": "reconcile_cash_account",
    "arguments": {"account": "1010", "period": "2026-11"},
    "output": {"status": "unreconciled", "unexplained_difference": "-310.00"},
}


def turn(
    asked: str, status: str = "completed", answer: str | None = "Done.", calls: Any = ()
) -> Turn:
    return {
        "question": asked,
        "asked": asked,
        "status": status,
        "answer": answer,
        "tool_calls": list(calls),
    }


# --- reset phrases ---------------------------------------------------------------


@pytest.mark.parametrize(
    "message,expected",
    [
        ("start over", (True, "")),
        ("Start over. What drove 6300?", (True, "What drove 6300?")),
        ("Forget that, is 1020 reconciled?", (True, "is 1020 reconciled?")),
        ("please reset", (True, "")),
        (
            "ignore the previous answers: what is accrual accounting?",
            (True, "what is accrual accounting?"),
        ),
        ("New topic - flux thresholds?", (True, "flux thresholds?")),
        (
            "Ignore the stale item. Is 1010 reconciled?",
            (False, "Ignore the stale item. Is 1010 reconciled?"),
        ),
        ("Resetting accruals: what is the rule?", (False, "Resetting accruals: what is the rule?")),
        (
            "Should I start over the reconciliation?",
            (False, "Should I start over the reconciliation?"),
        ),
    ],
)
def test_reset_phrases_only_at_the_start(message: str, expected: tuple[bool, str]) -> None:
    assert split_reset(message) == expected


# --- context and carried tool calls ------------------------------------------------


def test_context_labels_each_turn_and_truncates_long_answers() -> None:
    turns = [turn("Q1", answer="x" * 2000), turn("Q2", status="needs_review", answer=None)]

    assert conv.context(turns) == [
        {"question_number": 1, "question": "Q1", "status": "completed", "answer": "x" * 1500},
        {"question_number": 2, "question": "Q2", "status": "needs_review", "answer": None},
    ]


def test_carried_calls_keep_the_latest_of_each_call_and_mark_the_question() -> None:
    dec = {**RECON, "arguments": {"account": "1010", "period": "2026-12"}}
    turns = [turn("Q1", calls=[RECON]), turn("Q2", calls=[dec, RECON])]

    carried = conv.carried_calls(turns)

    assert [(c["arguments"]["period"], c["from_turn"]) for c in carried] == [
        ("2026-12", 2),
        ("2026-11", 2),
    ]


def test_carried_calls_are_capped() -> None:
    calls = [
        {**RECON, "arguments": {"account": "1010", "period": f"2026-0{m}"}} for m in range(1, 9)
    ]
    assert len(conv.carried_calls([turn("Q1", calls=calls)])) == conv.MAX_CARRIED


def test_record_keeps_this_turns_calls_only_and_the_held_answer() -> None:
    class Call:
        def __init__(self, from_turn: int | None) -> None:
            self.tool, self.arguments, self.output = "t", {}, {"x": 1}
            self.status, self.from_turn = "ok", from_turn

    class Task:
        status, answer, withheld_answer = "needs_review", None, "Draft the verifier rejected."
        tool_calls = [Call(None), Call(1)]

    record = conv.record("And December?", "Is 1010 reconciled for December 2026?", Task())

    assert record["answer"] == "Draft the verifier rejected."
    assert record["tool_calls"] == [{"tool": "t", "arguments": {}, "output": {"x": 1}}]


# --- rewrite ----------------------------------------------------------------------


class RewriteLLM:
    model = "fake"

    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply
        self.messages: list[dict[str, str]] = []

    async def generate(self, messages: list[dict[str, str]], **_: Any) -> LLMResponse:
        self.messages = messages
        if isinstance(self.reply, Exception):
            raise self.reply
        text = json.dumps({"question": self.reply})
        return LLMResponse(text, "fake", 10, 5, 1.0, "stop", 0.00001)


async def test_rewrite_resolves_a_follow_up() -> None:
    llm = RewriteLLM("Is account 1010 reconciled for December 2026?")
    turns = [turn("Is account 1010 reconciled for November 2026?")]

    standalone, cost = await conv.rewrite("What about December?", turns, llm)

    assert standalone == "Is account 1010 reconciled for December 2026?"
    assert cost == pytest.approx(0.00001)
    assert llm.messages[0]["content"] == REWRITE_SYSTEM_PROMPT


async def test_rewrite_may_use_figures_from_tool_outputs_but_not_held_answers() -> None:
    held = turn(
        "Is 1010 reconciled for November 2026?", "needs_review", "It is off by $999.", [RECON]
    )

    from_tool, _ = await conv.rewrite(
        "Why?", [held], RewriteLLM("Why is 1010 off by $310 in November 2026?")
    )
    from_held, _ = await conv.rewrite(
        "Why?", [held], RewriteLLM("Why is 1010 off by $999 in November 2026?")
    )

    assert from_tool == "Why is 1010 off by $310 in November 2026?"
    assert from_held is None


async def test_rewrite_falls_back_to_the_question_as_typed() -> None:
    turns = [turn("Q1")]
    assert await conv.rewrite("Q2", [], RewriteLLM("unused")) == (None, None)
    assert await conv.rewrite("Q2", turns, RewriteLLM(LLMError("down"))) == (None, None)
    assert (await conv.rewrite("Q2", turns, RewriteLLM("Q2")))[0] is None  # unchanged


# --- store ------------------------------------------------------------------------


def test_store_saves_loads_and_clears(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    store.save("accounting-close", "abc", [turn("Q1")])

    assert store.load("accounting-close", "abc") == [turn("Q1")]
    assert store.load("accounting-close", "other") == []
    store.clear("accounting-close", "abc")
    assert store.load("accounting-close", "abc") == []
    with pytest.raises(ValueError):
        store.load("accounting-close", "../x")


# --- carried evidence in the graph -------------------------------------------------


async def test_carried_tool_output_is_citable_evidence_and_listed_with_its_question() -> None:
    seen: dict[str, Any] = {}

    def build(deps: NodeDeps) -> GraphNodes:
        async def retrieve(s: AgentState) -> dict[str, Any]:
            return {"retrieval_done": True}

        async def tools(s: AgentState) -> dict[str, Any]:
            return {"tools_done": True}

        async def synthesize(s: AgentState) -> dict[str, Any]:
            seen.update(evidence=s["evidence"], conversation=s["conversation"])
            cited = [s["evidence"][0]["chunk_id"]]
            draft = {
                "answer": "November was off by 310.",
                "cited_chunk_ids": cited,
                "insufficient_evidence": False,
            }
            return {"draft": draft, "verification": None}

        async def verify(s: AgentState) -> dict[str, Any]:
            return {"verification": {"passed": True, "reasons": []}}

        async def finish(s: AgentState) -> dict[str, Any]:
            return {}

        return GraphNodes(retrieve, tools, synthesize, verify, finish)

    context = [{"question_number": 1, "question": "Q1", "status": "completed", "answer": "A1"}]
    task = await run_graph_task(
        "Compare the two months.",
        retriever=object(),  # type: ignore[arg-type]
        llm=RewriteLLM("unused"),  # type: ignore[arg-type]
        top_k=5,
        timeout_seconds=2,
        docs_dir="/docs",
        allow_tools=False,
        node_builder=build,
        conversation=context,
        carried=conv.carried_calls([turn("Q1", calls=[RECON])]),
    )

    [evidence] = seen["evidence"]
    assert evidence["source"] == "tool:reconcile_cash_account"
    assert evidence["text"].startswith("Tool result from earlier question 1: ")
    assert seen["conversation"] == context
    assert task.status == "completed"
    assert [c.source for c in task.citations] == ["tool:reconcile_cash_account"]
    assert [(c.tool, c.from_turn) for c in task.tool_calls] == [("reconcile_cash_account", 1)]
    assert task.tools_used == []  # carried, not called in this turn


# --- understood_as ----------------------------------------------------------------


@pytest.mark.parametrize(
    "check,passed",
    [
        ({"all_of": ["1010", "December"], "none_of": ["November"]}, True),
        ({"all_of": ["1010", "November"]}, False),
        ({"any_of": ["1020", "payroll"]}, False),
        ({"all_of": ["December"], "none_of": ["1010"]}, False),
    ],
)
def test_understood_as_checks_the_question_the_task_ran_on(
    check: dict[str, Any], passed: bool
) -> None:
    subject = EvalSubject(
        status="completed",
        answer="x",
        insufficient_evidence=False,
        question="Is account 1010 reconciled for December 2026?",
    )
    [result] = evaluate([{"rule": "understood_as", **check}], subject)
    assert result.passed is passed


# --- conversation evals -----------------------------------------------------------


class ScriptedAgent:
    """Answers each question from a script and records what it was given."""

    description = {"name": "fake", "model": "fake", "prompt_version": "answer-v5"}

    def __init__(self, rewrites: dict[str, str]) -> None:
        self.llm = self
        self.rewrites = rewrites
        self.runs: list[tuple[str, Any, Any]] = []

    async def generate(self, messages: list[dict[str, str]], **_: Any) -> LLMResponse:
        follow_up = json.loads(messages[1]["content"])["follow_up"]
        text = json.dumps({"question": self.rewrites[follow_up]})
        return LLMResponse(text, "fake", 10, 5, 1.0, "stop", 0.00001)

    async def run(
        self, question: str, corpus: str, fixture: str = "baseline", **kwargs: Any
    ) -> AgentRun:
        self.runs.append((question, kwargs.get("conversation"), kwargs.get("carried")))
        return AgentRun(fake_task(f"Answer to {question}"), trace([], []))


async def test_conversation_turns_run_in_order_with_their_history(tmp_path: Path) -> None:
    lines = [
        {
            "case_id": "t1",
            "conversation": "c",
            "question": "Is 1010 reconciled for November 2026?",
            "checks": [{"rule": "status", "equals": "completed"}],
        },
        {
            "case_id": "t2",
            "conversation": "c",
            "question": "What about December?",
            "checks": [{"rule": "understood_as", "all_of": ["1010", "December"]}],
        },
        {
            "case_id": "t3",
            "conversation": "c",
            "question": "Start over. What is accrual accounting?",
            "checks": [{"rule": "understood_as", "none_of": ["1010"]}],
        },
    ]
    path = tmp_path / "conv.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    pack = parse_pack("pack_id: p\nversion: 1\ndomain: d\ndescription: d\n")
    dataset = load_dataset(path)
    agent = ScriptedAgent({"What about December?": "Is 1010 reconciled for December 2026?"})
    config = RunConfig(corpus="c", corpus_generation="g", chunk_texts={}, pack_ref="p@1", repeats=2)

    output = await run_suite(plan_cases(dataset, pack), dataset, agent, config, tmp_path)
    _, records = load_results(output.directory)

    assert len(records) == 6 and all(r["status"] != "runner_error" for r in records)
    by_case = {(r["case_id"], r["repeat"]): r for r in records}
    second, third = by_case[("t2", 1)], by_case[("t3", 1)]
    assert (second["turn"], second["standalone_question"]) == (
        2,
        "Is 1010 reconciled for December 2026?",
    )
    assert all(c["passed"] for c in second["checks"])
    assert (third["turn"], third["cleared"], third["standalone_question"]) == (1, True, None)
    # Each repeat is its own conversation: turn 1 never sees the other repeat's turns.
    first_turns = [run for run in agent.runs if run[0] == "Is 1010 reconciled for November 2026?"]
    assert len(first_turns) == 2 and all(run[1] is None for run in first_turns)
    december = next(run for run in agent.runs if run[0] == "Is 1010 reconciled for December 2026?")
    assert december[1][0]["question"] == "Is 1010 reconciled for November 2026?"
    reset = next(run for run in agent.runs if run[0] == "What is accrual accounting?")
    assert reset[1] is None


async def test_a_carried_call_run_again_is_listed_once() -> None:
    def build(deps: NodeDeps) -> GraphNodes:
        async def retrieve(s: AgentState) -> dict[str, Any]:
            return {"retrieval_done": True}

        async def tools(s: AgentState) -> dict[str, Any]:
            again = {**RECON, "status": "ok", "error": None, "duration_ms": 2.0}
            return {"tools_done": True, "tool_calls": [again]}

        async def synthesize(s: AgentState) -> dict[str, Any]:
            cited = [s["evidence"][0]["chunk_id"]]
            draft = {
                "answer": "Off by 310.",
                "cited_chunk_ids": cited,
                "insufficient_evidence": False,
            }
            return {"draft": draft, "verification": None}

        async def verify(s: AgentState) -> dict[str, Any]:
            return {"verification": {"passed": True, "reasons": []}}

        async def finish(s: AgentState) -> dict[str, Any]:
            return {}

        return GraphNodes(retrieve, tools, synthesize, verify, finish)

    task = await run_graph_task(
        "Is 1010 reconciled for November 2026?",
        retriever=object(),  # type: ignore[arg-type]
        llm=RewriteLLM("unused"),  # type: ignore[arg-type]
        top_k=5,
        timeout_seconds=2,
        docs_dir="/docs",
        allow_tools=True,
        node_builder=build,
        carried=conv.carried_calls([turn("Q1", calls=[RECON])]),
    )

    assert [(c.tool, c.from_turn) for c in task.tool_calls] == [("reconcile_cash_account", None)]
