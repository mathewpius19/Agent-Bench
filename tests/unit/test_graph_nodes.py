"""Tests for retrieve, synthesize, verify_draft and verify.

Fakes: a retriever that returns fixed hits (or raises) and an LLM that replies
from a script and records every message list it was sent. No network.
"""

import json
from typing import Any

import pytest

from app.agents.deps import NodeDeps
from app.agents.retrieval import make_retrieve_node
from app.agents.state import AgentState, Evidence
from app.agents.synthesizer import NO_EVIDENCE_ANSWER, make_synthesize_node
from app.agents.verifier import make_verify_node, verify_draft
from app.evaluation.review import with_feedback
from app.llm.client import LLMError, LLMResponse
from app.telemetry.tracing import Tracer

CURRENT = "doc-pay:sha1:chars-v1:600:100:0"
LEGACY = "doc-legacy:sha2:chars-v1:600:100:0"
HITS = [
    {
        "chunk_id": CURRENT,
        "document_id": "doc-pay",
        "source": "/corpus/docs/payments.md",
        "content_sha256": "sha1",
        "chunk_index": 0,
        "text": "The payments service permits two total attempts with an idempotency key.",
        "score": 0.508412,
    },
    {
        "chunk_id": LEGACY,
        "document_id": "doc-legacy",
        "source": "/corpus/docs/payments-legacy-runbook.md",
        "content_sha256": "sha2",
        "chunk_index": 0,
        "text": "Status: superseded by the payments service document\n\nFour attempts, no key.",
        "score": 0.465611,
    },
]


class FakeRetriever:
    def __init__(self, hits: list[dict[str, Any]] | None = None, error: bool = False) -> None:
        self.hits, self.error, self.calls = hits or [], error, 0
        self.queries: list[str] = []

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        self.calls += 1
        self.queries.append(query)
        if self.error:
            raise RuntimeError(f"index offline while searching {query!r}")
        return self.hits[:top_k]


class ScriptedLLM:
    model = "fake-model"

    def __init__(self, *replies: str | Exception) -> None:
        self.replies = list(replies)
        self.sent: list[list[dict[str, str]]] = []

    async def generate(self, messages: list[dict[str, str]], **_: Any) -> LLMResponse:
        self.sent.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResponse(reply, "fake-model", 500, 30, 900.0, "stop", 0.0001)


def deps(retriever: FakeRetriever | None = None, llm: ScriptedLLM | None = None) -> NodeDeps:
    return NodeDeps(
        retriever=retriever or FakeRetriever(HITS),
        llm=llm or ScriptedLLM(),
        tracer=Tracer("task_1", "trace_" + "a" * 32),
        docs_dir="/corpus/docs",
        top_k=5,
    )


def evidence(*hits: dict[str, Any]) -> list[Evidence]:
    return [
        {
            "chunk_id": h["chunk_id"],
            "document_id": h["document_id"],
            "source": h["source"].rsplit("/", 1)[-1],
            "text": h["text"],
            "score": round(h["score"], 4),
        }
        for h in hits
    ]


def reply(answer: str, cited: list[str], insufficient: bool = False) -> str:
    return json.dumps(
        {"answer": answer, "cited_chunk_ids": cited, "insufficient_evidence": insufficient}
    )


def state(**fields: Any) -> AgentState:
    base: dict[str, Any] = {"question": "How many attempts does payments allow?"}
    base.update(fields)
    return base  # type: ignore[return-value]


# --- retrieve --------------------------------------------------------------------


async def test_retrieve_converts_hits_and_traces_them() -> None:
    d = deps()
    update = await make_retrieve_node(d)(state())

    assert update["retrieval_done"] is True
    assert update["evidence"] == evidence(*HITS)
    assert "outcome" not in update
    finished = d.tracer.events[-1]
    assert finished.event == "retrieval_finished" and finished.status == "ok"
    assert finished.attributes["chunk_ids"] == [CURRENT, LEGACY]
    assert finished.attributes["sources"] == ["payments.md", "payments-legacy-runbook.md"]
    assert finished.attributes["scores"] == [0.5084, 0.4656]
    assert finished.attributes["retrieval_mode"] == "vector"
    assert finished.attributes["top_k"] == 5


async def test_a_judge_retry_searches_the_question_and_remarks_not_the_answer() -> None:
    # The full retry prompt passed the embedding model's token limit and failed the
    # retry ("retrieval failed: ValueError"). Without the remarks, the retry could not
    # find the passage the judge asked for ("escalate to the Controller").
    retriever = FakeRetriever(HITS)
    asked = with_feedback(
        "Is 1010 reconciled?", "A long rejected answer. " * 80, "Say to escalate."
    )
    await make_retrieve_node(deps(retriever))(state(question=asked))
    [query] = retriever.queries
    assert query.startswith("Is 1010 reconciled?") and query.endswith("Say to escalate.")
    assert "rejected answer" not in query


async def test_a_long_question_is_cut_before_it_is_searched() -> None:
    retriever = FakeRetriever(HITS)
    await make_retrieve_node(deps(retriever))(state(question="word " * 500))
    assert len(retriever.queries[0].split()) == 120


async def test_retrieve_with_no_hits_is_not_an_error() -> None:
    update = await make_retrieve_node(deps(FakeRetriever([])))(state())
    assert update == {"retrieval_done": True, "evidence": []}


async def test_retrieve_failure_sets_outcome_without_leaking_the_query() -> None:
    d = deps(FakeRetriever(error=True))
    update = await make_retrieve_node(d)(state())

    assert update["retrieval_done"] is True
    assert update["outcome"] == "failed"
    assert update["error"] == "retrieval failed: RuntimeError"
    assert d.tracer.events[-1].status == "error"


# --- synthesize ------------------------------------------------------------------


async def test_no_evidence_abstains_without_a_model_call() -> None:
    llm = ScriptedLLM()
    update = await make_synthesize_node(deps(llm=llm))(state(evidence=[]))

    assert update["draft"] == {
        "answer": NO_EVIDENCE_ANSWER,
        "cited_chunk_ids": [],
        "insufficient_evidence": True,
    }
    assert update["verification"] is None
    assert llm.sent == []


async def test_first_draft_uses_aliases_and_maps_them_back() -> None:
    llm = ScriptedLLM(reply("Payments allows two attempts.", ["chunk-1"]))
    d = deps(llm=llm)
    update = await make_synthesize_node(d)(state(evidence=evidence(*HITS)))

    assert update["draft"] == {
        "answer": "Payments allows two attempts.",
        "cited_chunk_ids": [CURRENT],
        "insufficient_evidence": False,
    }
    assert update["verification"] is None
    assert update["repairs"] == 0
    [messages] = llm.sent
    assert len(messages) == 2
    sent = json.loads(messages[1]["content"])
    assert [e["chunk_id"] for e in sent["evidence"]] == ["chunk-1", "chunk-2"]
    assert CURRENT not in messages[1]["content"]
    assert d.usage.calls == 1 and d.usage.input_tokens == 500


async def test_synthesize_traces_the_model_call() -> None:
    d = deps(llm=ScriptedLLM(reply("Two.", ["chunk-1"])))
    await make_synthesize_node(d)(state(evidence=evidence(*HITS)))

    finished = d.tracer.events[-1]
    assert finished.event == "model_call_finished" and finished.status == "ok"
    assert finished.attributes["model"] == "fake-model"
    assert finished.attributes["prompt_version"] == "answer-v6"
    assert (finished.attributes["input_tokens"], finished.attributes["output_tokens"]) == (500, 30)


FAILED_SUPERSEDED = {
    "passed": False,
    "reasons": ["cites superseded document(s) ['payments-legacy-runbook.md']"],
}


async def test_repair_sends_the_failed_draft_and_reasons_back() -> None:
    llm = ScriptedLLM(reply("Payments allows two attempts.", ["chunk-1"]))
    previous = {
        "answer": "Four attempts.",
        "cited_chunk_ids": [CURRENT, LEGACY],
        "insufficient_evidence": False,
    }
    update = await make_synthesize_node(deps(llm=llm))(
        state(evidence=evidence(*HITS), draft=previous, verification=FAILED_SUPERSEDED, repairs=0)
    )

    assert update["repairs"] == 1
    assert update["draft"]["cited_chunk_ids"] == [CURRENT]
    [messages] = llm.sent
    assert len(messages) == 4
    assert messages[2]["role"] == "assistant"
    # The old draft is shown with aliases, not real IDs. The superseded chunk
    # is no longer in the evidence, so its citation drops out.
    assert json.loads(messages[2]["content"])["cited_chunk_ids"] == ["chunk-1"]
    assert "superseded" in messages[3]["content"]


async def test_repair_hides_superseded_chunks_from_the_model() -> None:
    llm = ScriptedLLM(reply("Payments allows two attempts.", ["chunk-1"]))
    previous = {"answer": "Four.", "cited_chunk_ids": [LEGACY], "insufficient_evidence": False}
    await make_synthesize_node(deps(llm=llm))(
        state(evidence=evidence(*HITS), draft=previous, verification=FAILED_SUPERSEDED)
    )

    [messages] = llm.sent
    sent = json.loads(messages[1]["content"])["evidence"]
    assert [e["source"] for e in sent] == ["payments.md"]
    assert "superseded" not in messages[1]["content"].lower()


async def test_first_pass_still_shows_every_chunk() -> None:
    llm = ScriptedLLM(reply("Two.", ["chunk-1"]))
    await make_synthesize_node(deps(llm=llm))(state(evidence=evidence(*HITS)))

    sent = json.loads(llm.sent[0][1]["content"])["evidence"]
    assert [e["source"] for e in sent] == ["payments.md", "payments-legacy-runbook.md"]


async def test_repair_with_only_superseded_evidence_abstains() -> None:
    llm = ScriptedLLM()
    previous = {"answer": "Four.", "cited_chunk_ids": [LEGACY], "insufficient_evidence": False}
    update = await make_synthesize_node(deps(llm=llm))(
        state(evidence=evidence(HITS[1]), draft=previous, verification=FAILED_SUPERSEDED)
    )

    assert update["draft"]["insufficient_evidence"] is True
    assert update["draft"]["cited_chunk_ids"] == []
    assert update["repairs"] == 1
    assert llm.sent == []


async def test_invalid_model_reply_goes_to_review() -> None:
    llm = ScriptedLLM(reply("Ten attempts.", ["chunk-999"]))
    update = await make_synthesize_node(deps(llm=llm))(state(evidence=evidence(*HITS)))

    assert update["outcome"] == "needs_review"
    assert "chunk-999" in update["error"]
    assert update["verification"]["passed"] is False


@pytest.mark.parametrize(
    "message",
    ["OpenRouter request timed out", "OpenRouter returned HTTP 401", "Could not reach Ollama"],
)
async def test_model_failure_reports_the_actual_error(message: str) -> None:
    llm = ScriptedLLM(LLMError(message))
    update = await make_synthesize_node(deps(llm=llm))(state(evidence=evidence(*HITS)))
    assert update == {"outcome": "failed", "error": message}


async def test_model_failure_fails_the_task() -> None:
    llm = ScriptedLLM(LLMError("OpenRouter request timed out"))
    update = await make_synthesize_node(deps(llm=llm))(state(evidence=evidence(*HITS)))

    assert update["outcome"] == "failed"
    assert update["error"] == "OpenRouter request timed out"


# --- verify_draft ----------------------------------------------------------------

EVIDENCE = evidence(*HITS)


def draft(answer: str, cited: list[str], insufficient: bool = False) -> dict[str, Any]:
    return {"answer": answer, "cited_chunk_ids": cited, "insufficient_evidence": insufficient}


def test_clean_draft_passes() -> None:
    result = verify_draft("q", draft("Payments allows two attempts.", [CURRENT]), EVIDENCE)  # type: ignore[arg-type]
    assert result == {"passed": True, "reasons": []}


def test_citing_a_superseded_document_fails() -> None:
    result = verify_draft("q", draft("Four attempts.", [CURRENT, LEGACY]), EVIDENCE)  # type: ignore[arg-type]
    assert result["passed"] is False
    assert any("superseded" in r and "payments-legacy-runbook.md" in r for r in result["reasons"])


def test_retrieving_a_superseded_document_without_citing_it_is_fine() -> None:
    result = verify_draft("q", draft("Two attempts.", [CURRENT]), EVIDENCE)  # type: ignore[arg-type]
    assert result["passed"] is True


def test_invented_amount_fails() -> None:
    result = verify_draft(
        "q",
        draft("Two attempts and a $35.00 retry fee.", [CURRENT]),
        EVIDENCE,  # type: ignore[arg-type]
    )
    assert result["passed"] is False
    assert any("35" in r for r in result["reasons"])


def test_amount_from_the_question_is_allowed() -> None:
    result = verify_draft(
        "Is a 1,450 ms latency a problem?",
        draft("At 1,450 ms the service is slow.", [CURRENT]),  # type: ignore[arg-type]
        EVIDENCE,
    )
    assert result["passed"] is True


def test_unknown_citation_fails() -> None:
    result = verify_draft("q", draft("Two.", ["doc-x:0"]), EVIDENCE)  # type: ignore[arg-type]
    assert result["passed"] is False
    assert any("doc-x:0" in r for r in result["reasons"])


def test_every_problem_is_reported() -> None:
    result = verify_draft(
        "q",
        draft("Four attempts and a $35.00 fee.", [LEGACY, "doc-x:0"]),
        EVIDENCE,  # type: ignore[arg-type]
    )
    assert len(result["reasons"]) == 3


def test_abstention_without_citations_passes() -> None:
    result = verify_draft("q", draft("Not established.", [], True), EVIDENCE)  # type: ignore[arg-type]
    assert result["passed"] is True


def test_missing_draft_fails() -> None:
    assert verify_draft("q", None, EVIDENCE) == {"passed": False, "reasons": ["no draft to verify"]}


# --- verify node -----------------------------------------------------------------


@pytest.mark.parametrize("cited,passed", [([CURRENT], True), ([LEGACY], False)])
async def test_verify_node_records_the_result(cited: list[str], passed: bool) -> None:
    d = deps()
    update = await make_verify_node(d)(
        state(evidence=EVIDENCE, draft=draft("Two attempts.", cited))
    )

    assert update["verification"]["passed"] is passed
    event = d.tracer.events[-1]
    assert event.event == "verification_result"
    assert event.attributes["passed"] is passed
    assert event.attributes["reasons"] == update["verification"]["reasons"]
