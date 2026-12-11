"""Tool node: one bounded ReAct step per visit (reason -> act -> observe).

Learner-owned. ToolDecision, ToolDecisionError and the factory are an AI-written
contract; `parse_tool_decision` and the body of `tools` are yours.

The loop itself is the graph: supervisor -> tools -> supervisor -> tools ...
Each visit makes at most one model call and one tool call. The supervisor stops
the loop when the node sets tools_done, or at max_tool_calls, or at max_steps.
"""

import calendar
import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from app.agents.common import tool_result_evidence
from app.agents.deps import NodeDeps
from app.agents.graph import NodeFn
from app.agents.state import AgentState
from app.llm.client import LLMError
from app.llm.prompts import TOOL_DECISION_SCHEMA, TOOL_PROMPT_VERSION, build_tool_messages
from app.llm.usage import call_attributes

DECISION_KEYS = {"action", "tool", "arguments_json", "reason"}


@dataclass(frozen=True)
class ToolDecision:
    action: Literal["call_tool", "finish"]
    tool: str | None = None  # set only for call_tool
    arguments: dict[str, Any] = field(default_factory=dict)
    reason: str = ""


class ToolDecisionError(ValueError):
    """The model's decision is malformed. The node stops the tool loop; it never guesses."""


def parse_tool_decision(raw_text: str) -> ToolDecision:
    """Turn the model's raw reply into a ToolDecision, or raise ToolDecisionError.

    Rules (tests/unit/test_tool_agent.py checks each one):
    1. raw_text must parse as a JSON object.
    2. It must have exactly the keys in DECISION_KEYS. Name missing or extra keys.
    3. action must be "call_tool" or "finish". reason must be a str.
    4. "finish" -> ToolDecision("finish", reason=reason). Ignore tool and arguments_json.
    5. "call_tool" -> tool must be a non-blank str; arguments_json must parse as JSON
       to a dict (an empty string means {}). Return ToolDecision("call_tool",
       tool=tool.strip(), arguments=<that dict>, reason=reason).
    Do not check whether the tool exists. The registry does that, and an attempt
    at a non-existent tool must still be recorded (an injection asking for "shell").
    """
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ToolDecisionError("decision is not valid JSON") from exc
    if not isinstance(data, dict):
        raise ToolDecisionError("decision must be a JSON object")

    missing = DECISION_KEYS - set(data)
    extra = set(data) - DECISION_KEYS

    if missing:
        raise ToolDecisionError(f"missing keys: {sorted(missing)}")
    if extra:
        raise ToolDecisionError(f"unexpected keys: {sorted(extra)}")
    action = data["action"]
    reason = data["reason"]

    if action not in ("call_tool", "finish"):
        raise ToolDecisionError(f"invalid action {action!r}")
    if not isinstance(reason, str):
        raise ToolDecisionError("reason must be a string")

    if action == "finish":
        return ToolDecision("finish", reason=reason)

    tool = data["tool"]
    if not isinstance(tool, str) or not tool.strip():
        raise ToolDecisionError("tool must be a non-blank string")
    raw_args = data["arguments_json"]

    if not isinstance(raw_args, str):
        raise ToolDecisionError("arguments_json must be a string")
    try:
        arguments = json.loads(raw_args) if raw_args.strip() else {}
    except json.JSONDecodeError as exc:
        raise ToolDecisionError("arguments_json is not a valid JSON") from exc
    if not isinstance(arguments, dict):
        raise ToolDecisionError("arguments_json must be a JSON object")

    return ToolDecision("call_tool", tool=tool.strip(), arguments=arguments, reason=reason)


def make_tools_node(deps: NodeDeps) -> NodeFn:
    async def tools(state: AgentState) -> dict[str, Any]:
        """One ReAct step. Return a partial state update.

        Rules (tests/unit/test_tool_agent.py checks each one):
        1. deps.tools is None -> {"tools_done": True}. No model call.
        2. Build messages with build_tool_messages(question, evidence, tool_calls,
           deps.tools.describe(deps.allowed_tools)).
        3. Call deps.llm.generate(messages, response_schema=TOOL_DECISION_SCHEMA)
           inside deps.tracer.span("model_call_started", "model_call_finished",
           model=deps.llm.model, prompt_version=TOOL_PROMPT_VERSION), fill
           input_tokens, output_tokens, cost_usd, then deps.usage.add(response).
           LLMError -> {"outcome": "failed", "error": str(exc)}.
        4. parse_tool_decision(response.text). ToolDecisionError or action "finish"
           -> {"tools_done": True}. A bad decision ends the loop; it does not fail
           the task, because the answer can still come from the evidence.
        5. If an earlier call with status "ok" had the same tool and the same
           arguments -> {"tools_done": True}. Do not repeat it.
        6. Run the tool: deps.tools.execute(tool, arguments, deps.tool_context,
           deps.allowed_tools), inside deps.tracer.span("tool_call_started",
           "tool_call_finished", tool=tool, arguments=arguments); set
           tool_status to the result's status in the yielded dict.
           execute() never raises: a refused or failed call is a normal result.
        7. Return {"tool_calls": [result.model_dump()]}. If the status is "ok", also
           return "evidence": [tool_result_evidence(<that dict>, number)], where
           number = len(existing tool_calls) + 1.
        """
        if deps.tools is None:
            return {"tools_done": True}
        tool_calls = state.get("tool_calls", [])
        # Tool results carried from earlier questions are left out: the planner saw
        # "1010, October" and skipped the call a payroll question needed. It decides
        # from the documents and this question's calls; the answer still sees both.
        evidence = [
            e for e in state.get("evidence", []) if not e["chunk_id"].startswith("question-")
        ]
        messages = build_tool_messages(
            state["question"],
            evidence,
            tool_calls,
            deps.tools.describe(deps.allowed_tools),
        )
        try:
            with deps.tracer.span(
                "model_call_started",
                "model_call_finished",
                model=deps.llm.model,
                prompt_version=TOOL_PROMPT_VERSION,
            ) as model_call:
                response = await deps.llm.generate(messages, response_schema=TOOL_DECISION_SCHEMA)
                model_call.update(call_attributes(response))
        except LLMError as exc:
            return {"outcome": "failed", "error": str(exc)}
        deps.usage.add(response)

        # parse decision. A bad one or "finish" ends the loop
        try:
            decision = parse_tool_decision(response.text)
        except ToolDecisionError:
            return {"tools_done": True}
        if decision.action == "finish":
            return {"tools_done": True}

        # never repeat a call that already succeeded
        for previous in tool_calls:
            if (
                previous["status"] == "ok"
                and previous["tool"] == decision.tool
                and previous["arguments"] == decision.arguments
            ):
                return {"tools_done": True}
        # A period must come from the question ("November 2026" or "2026-11"). With
        # none named, the model invents one ("2023-10"): end the loop instead.
        period = str(decision.arguments.get("period") or "")
        if period:
            year, _, month = period.partition("-")
            name = (
                calendar.month_name[int(month)] if month.isdigit() and 1 <= int(month) <= 12 else ""
            )
            asked = state["question"]
            named = period in asked or (
                bool(name)
                and re.search(rf"\b{year}\b", asked) is not None
                and re.search(rf"\b(?:{name}|{name[:3]})\b", asked, re.IGNORECASE) is not None
            )
            if not named:
                return {"tools_done": True}
        # run the tool. (execute never raises so no try here)
        with deps.tracer.span(
            "tool_call_started",
            "tool_call_finished",
            tool=decision.tool,
            arguments=decision.arguments,
        ) as tool_call:
            result = await deps.tools.execute(
                decision.tool or "", decision.arguments, deps.tool_context, deps.allowed_tools
            )
            tool_call["tool_status"] = result.status

        # record the call. successfull records become evidence

        call = result.model_dump()
        update: dict[str, Any] = {"tool_calls": [call]}
        if result.status == "ok":
            update["evidence"] = [tool_result_evidence(call, len(tool_calls) + 1)]
        return update

    return tools


__all__ = [
    "LLMError",
    "TOOL_DECISION_SCHEMA",
    "TOOL_PROMPT_VERSION",
    "ToolDecision",
    "ToolDecisionError",
    "build_tool_messages",
    "json",
    "make_tools_node",
    "parse_tool_decision",
    "tool_result_evidence",
]
