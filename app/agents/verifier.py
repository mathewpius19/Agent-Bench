"""Verify node: check a draft against the evidence before it can be returned.

Learner-owned. The constants and the node factory are an AI-written contract;
`verify_draft` is yours.

This runs at request time, before the answer leaves the system. It reuses the
same rule engine as the offline evals (numbers_traceable), so the check that
scores a run in evals is the check that blocks a bad answer live.
"""

import re
from typing import Any

from app.agents.deps import NodeDeps
from app.agents.graph import NodeFn
from app.agents.state import AgentState, Draft, Evidence, VerificationResult
from app.evaluation.rules import EvalSubject, evaluate

# A document can mark itself superseded with a header line like
# "Status: superseded by the payments service document". Matched per chunk text.
SUPERSEDED_PATTERN = re.compile(r"^\s*status:\s*superseded\b", re.IGNORECASE | re.MULTILINE)


def verify_draft(
    question: str, draft: Draft | None, evidence: list[Evidence]
) -> VerificationResult:
    """Return {"passed": bool, "reasons": [str, ...]}. Collect every problem, not just the first.

    Rules (tests/unit/test_graph_nodes.py checks each one):
    1. draft is None                        -> failed, reasons ["no draft to verify"]
    2. A cited chunk_id not in evidence     -> reason naming the unknown IDs
    3. A cited chunk whose text matches SUPERSEDED_PATTERN
                                            -> reason naming its source(s), sorted, e.g.
       "cites superseded document(s) ['payments-legacy-runbook.md']; use the current document"
       (Retrieving a superseded chunk is fine. Only citing it fails.)
    4. Run evaluate([{"rule": "numbers_traceable"}], subject) with an EvalSubject
       built from: status "completed", the draft's answer and insufficient_evidence,
       evidence_texts = every evidence text, question = question.
       If that check fails, add its reason.
    5. passed is True only when there are no reasons.
    """

    if draft is None:
        return {"passed": False, "reasons": ["no draft to verify"]}
    reasons = []
    by_ids = {e["chunk_id"]: e for e in evidence}
    cited = draft["cited_chunk_ids"]
    unknown_ids = [c for c in cited if c not in by_ids]
    superseded = sorted(
        {
            by_ids[c]["source"]
            for c in cited
            if c in by_ids and SUPERSEDED_PATTERN.search(by_ids[c]["text"])
        }
    )
    if unknown_ids:
        reasons.append(f"cites chunks not in the evidence: {unknown_ids}")
    if superseded:
        reasons.append(f"cites superseded document(s) {superseded}; use the current document")
    [check] = evaluate(
        [{"rule": "numbers_traceable"}],
        EvalSubject(
            status="completed",
            answer=draft["answer"],
            insufficient_evidence=draft["insufficient_evidence"],
            evidence_texts=tuple(e["text"] for e in evidence),
            question=question,
        ),
    )
    if not check.passed:
        reasons.append(check.reason)
    return {"passed": not reasons, "reasons": reasons}


def make_verify_node(deps: NodeDeps) -> NodeFn:
    async def verify(state: AgentState) -> dict[str, Any]:
        """Run verify_draft, record a "verification_result" trace event with
        passed and reasons, and return {"verification": result}."""

        result = verify_draft(state["question"], state.get("draft"), state.get("evidence", []))
        deps.tracer.record(
            "verification_result", passed=result["passed"], reasons=result["reasons"]
        )
        return {"verification": result}

    return verify


__all__ = ["EvalSubject", "evaluate", "make_verify_node", "verify_draft"]
