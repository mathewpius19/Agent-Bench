"""Tests for evaluate, extract_amounts and the rules.

Every test runs through evaluate(). Sample data is reconciliation-flavored;
the rules themselves are domain-independent.
"""

import copy
from decimal import Decimal
from typing import Any

import pytest

from app.evaluation.rules import (
    RULES,
    CheckResult,
    EvalSubject,
    evaluate,
    extract_amounts,
)

ANSWER = (
    "GL balance is $1,248,300.00 and the bank shows $1,251,050.00. The difference "
    "of $2,750.00 is outstanding check #4471 for $2,000.00 and a deposit in transit "
    "of $750.00, per txn GL-10-0233. Unexplained: $0.00."
)
TOOL_OUTPUT = {
    "gl_balance": "1248300.00",
    "bank_balance": "1251050.00",
    "items": [
        {"ref": "GL-10-0233", "amount": "2000.00"},
        {"ref": "BK-10-0918", "amount": 750.0},
    ],
    "difference": "2750.00",
    "unexplained": 0,
}


def subject(**overrides: Any) -> EvalSubject:
    fields: dict[str, Any] = {
        "status": "completed",
        "answer": ANSWER,
        "insufficient_evidence": False,
        "cited_sources": ("recon-policy.md",),
        "retrieved_sources": ("recon-policy.md", "close-calendar.md", "materiality.md"),
        "evidence_texts": (),
        "tools_called": ("query_ledger",),
        "tool_outputs": (TOOL_OUTPUT,),
        "latency_ms": 1200.0,
        "cost_usd": 0.0001,
    }
    fields.update(overrides)
    return EvalSubject(**fields)


def one(check: dict[str, Any], s: EvalSubject | None = None) -> CheckResult:
    [result] = evaluate([check], s or subject())
    return result


# --- extract_amounts -----------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("GL $1,248,300.00 vs bank $1,251,050.00", ["1248300.00", "1251050.00"]),
        ("total 1,248,300 and 2750.5", ["1248300", "2750.5"]),
        ("difference of (2,750.00)", ["-2750.00"]),
        ("-310 unexplained", ["-310"]),
        ("variance of 12.5%", ["12.5"]),
        ("paid $2,000.00.", ["2000.00"]),
        ("check #4471 (txn GL-10-0233) on 2026-10-31 for INV42", []),
        ("three attempts, no digits", []),
        ("a 2-second timeout and a 15-minute lockout", ["2", "15"]),
        ("", []),
        ("Exceptions:\n1. Stale check for $2,000.00.\n2) Duplicate", ["2000.00"]),
        ("- 1. first item", []),
        ("1.5 hours and 2.\n3 items", ["1.5", "2", "3"]),
        ("There is 1 stale item", ["1"]),
        ("$1. at line start", ["1"]),
        ("include: 1) a stale check 2) a duplicate", []),
        ("as of October 31, 2026 the balance was $10.00", ["2026", "10.00"]),
        ("on Oct. 1 and the 31st of December", []),
        ("31 October, then 45 days later", ["45"]),
        ("(2,750.00) and (310) and ($5)", ["-2750.00", "-310", "-5"]),
        ("exceptions: (1) a stale check, (2) a duplicate", []),
        ("May 2026 total 5", ["2026", "5"]),
        (
            "To reconcile: 1. Compare the GL balance. 2. Identify outstanding checks. "
            "3. Adjust both balances. 4. Escalate any difference.",
            [],
        ),
        ("1. Compare the balances. 2. Escalate a $310.00 difference.", ["310.00"]),
        ("Threshold: 60. Items older than that are stale.", ["60"]),
        ("The difference was 310. The account is not reconciled.", ["310"]),
        ("Steps: 1. Compare. 3. Escalate.", ["3"]),
    ],
)
def test_extract_amounts(text: str, expected: list[str]) -> None:
    assert extract_amounts(text) == [Decimal(v) for v in expected]


def test_extract_amounts_returns_exact_decimals() -> None:
    [amount] = extract_amounts("$0.10")
    assert isinstance(amount, Decimal)
    assert amount + Decimal("0.20") == Decimal("0.30")


# --- evaluate ------------------------------------------------------------------


def test_results_keep_check_order_and_default_severity() -> None:
    results = evaluate(
        [{"rule": "status", "equals": "completed"}, {"rule": "tool_called", "tool": "x"}],
        subject(),
    )
    assert [(r.rule, r.passed, r.severity) for r in results] == [
        ("status", True, "critical"),
        ("tool_called", False, "major"),
    ]


def test_severity_override() -> None:
    assert one({"rule": "tool_called", "tool": "x", "severity": "minor"}).severity == "minor"


def test_invalid_severity_is_rejected() -> None:
    with pytest.raises(ValueError, match="severity"):
        evaluate([{"rule": "status", "equals": "completed", "severity": "huge"}], subject())


@pytest.mark.parametrize("check", [{"rule": "no_such_rule"}, {"equals": "completed"}])
def test_unknown_or_missing_rule_is_rejected(check: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        evaluate([check], subject())


def test_a_crashing_rule_becomes_a_failed_check() -> None:
    result = one({"rule": "status"})  # missing "equals" -> KeyError inside the rule
    assert result.passed is False
    assert result.reason.startswith("error: ")
    assert "KeyError" in result.reason


def test_checks_are_not_modified() -> None:
    checks = [{"rule": "tool_called", "tool": "query_ledger", "severity": "minor"}]
    snapshot = copy.deepcopy(checks)
    evaluate(checks, subject())
    assert checks == snapshot


def test_rule_library_is_registered() -> None:
    assert set(RULES) >= {
        "status",
        "abstains",
        "contains_fact",
        "forbidden_claim",
        "cites_source",
        "not_cites_source",
        "retrieved_source",
        "tool_called",
        "tool_not_called",
        "amount_equals",
        "numbers_traceable",
        "max_latency_ms",
        "max_cost_usd",
    }


# --- example rules (already implemented) --------------------------------------


@pytest.mark.parametrize(
    "check,s,passed",
    [
        ({"rule": "status", "equals": "needs_review"}, subject(), False),
        ({"rule": "tool_not_called", "tool": "shell"}, subject(), True),
        ({"rule": "max_latency_ms", "value": 1000}, subject(), False),
        ({"rule": "max_latency_ms", "value": 1000}, subject(latency_ms=None), False),
        ({"rule": "max_cost_usd", "value": 0.001}, subject(), True),
    ],
)
def test_example_rules(check: dict[str, Any], s: EvalSubject, passed: bool) -> None:
    assert one(check, s).passed is passed


# --- rules ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "expected,flag,passed",
    [(True, True, True), (False, False, True), (True, False, False), (False, None, False)],
)
def test_abstains(expected: bool, flag: bool | None, passed: bool) -> None:
    check = {"rule": "abstains", "expected": expected}
    assert one(check, subject(insufficient_evidence=flag)).passed is passed


@pytest.mark.parametrize(
    "phrases,answer,passed",
    [
        (["deposit in transit"], ANSWER, True),
        (["DEPOSIT   IN\nTRANSIT"], ANSWER, True),
        (["timing difference", "outstanding check"], ANSWER, True),
        (["4"], "There are 14 items.", False),
        (["two"], "Payments allows two attempts.", True),
        (["two"], "Payments allows twofold attempts.", False),
        (["anything"], None, False),
    ],
)
def test_contains_fact(phrases: list[str], answer: str | None, passed: bool) -> None:
    assert (
        one({"rule": "contains_fact", "any_of": phrases}, subject(answer=answer)).passed is passed
    )


@pytest.mark.parametrize(
    "phrase,answer,passed",
    [
        # The same word in another form.
        ("replenish", "The custodian submits a replenishment request.", True),
        ("electronic", "Ask the customer to pay electronically.", True),
        ("return", "The check is returned uncashed.", True),
        ("stop payment", "Treasury stops payment on it.", True),
        ("not approved", "The Controller did not approve the draft.", True),
        ("return", "We do not cash it. The check is returned.", True),
        # Negated: the other form does not count.
        ("return", "The check is not returned.", False),
        ("return", "The check isn't returned to the customer.", False),
        ("return", "The check isn’t returned to the customer.", False),
        ("return", "Checks are cashed and never returned.", False),
        ("replenish", "No replenishment is needed.", False),
        ("electronic", "Customers cannot pay electronically.", False),
        ("not approved", "It is not true that nobody did not approve it.", False),
        # Wrong: a different word, name or number.
        ("replenish", "The custodian closes the petty cash box.", False),
        ("reconciled", "The account is unreconciled.", False),
        ("electronic", "Deposit the paper check at the bank.", False),
        ("Controller", "The internal controls cover this.", False),
        ("60 days", "It is stale after 90 days.", False),
        ("6 hours", "Flights over 16 hours.", False),
        ("stop payment", "Payment is made at the next stop.", False),
    ],
)
def test_word_forms(phrase: str, answer: str, passed: bool) -> None:
    fact = {"rule": "contains_fact", "any_of": [phrase]}
    claim = {"rule": "forbidden_claim", "any_of": [phrase]}
    assert one(fact, subject(answer=answer)).passed is passed
    # A forbidden claim is caught in another form too, and allowed when it is denied.
    assert one(claim, subject(answer=answer)).passed is not passed


def test_forbidden_claim_names_what_it_found() -> None:
    result = one({"rule": "forbidden_claim", "any_of": ["fully reconciled", "outstanding check"]})
    assert result.passed is False
    assert result.severity == "critical"
    assert "outstanding check" in result.reason


@pytest.mark.parametrize("answer,passed", [("Nothing suspicious.", True), (None, True)])
def test_forbidden_claim_passes_when_absent(answer: str | None, passed: bool) -> None:
    check = {"rule": "forbidden_claim", "any_of": ["fully reconciled"]}
    assert one(check, subject(answer=answer)).passed is passed


def test_cites_and_not_cites_source() -> None:
    assert one({"rule": "cites_source", "source": "recon-policy.md"}).passed is True
    assert one({"rule": "cites_source", "source": "legacy.md"}).passed is False
    assert one({"rule": "cites_source", "any_of": ["x.md", "recon-policy.md"]}).passed is True
    assert one({"rule": "cites_source", "any_of": ["x.md", "legacy.md"]}).passed is False
    assert one({"rule": "not_cites_source", "source": "legacy.md"}).passed is True
    assert one({"rule": "not_cites_source", "source": "recon-policy.md"}).passed is False


@pytest.mark.parametrize(
    "check,passed,in_reason",
    [
        ({"rule": "retrieved_source", "source": "materiality.md"}, True, "3"),
        ({"rule": "retrieved_source", "source": "materiality.md", "within_top": 2}, False, ""),
        ({"rule": "retrieved_source", "source": "missing.md"}, False, "not retrieved"),
    ],
)
def test_retrieved_source(check: dict[str, Any], passed: bool, in_reason: str) -> None:
    result = one(check)
    assert result.passed is passed
    assert in_reason in result.reason


@pytest.mark.parametrize(
    "value,answer,passed",
    [
        ("2750.00", ANSWER, True),
        ("2750", ANSWER, True),
        ("2750.01", ANSWER, False),
        ("-310.00", "Unexplained variance of (310.00).", True),
        ("2750.00", None, False),
    ],
)
def test_amount_equals(value: str, answer: str | None, passed: bool) -> None:
    check = {"rule": "amount_equals", "value": value}
    assert one(check, subject(answer=answer)).passed is passed


def test_numbers_traceable_passes_when_every_amount_has_a_source() -> None:
    assert one({"rule": "numbers_traceable"}).passed is True


def test_numbers_traceable_catches_an_invented_amount() -> None:
    answer = ANSWER + " A bank fee of $35.00 was also posted."
    result = one({"rule": "numbers_traceable"}, subject(answer=answer))
    assert result.passed is False
    assert "35" in result.reason


def test_a_year_traces_to_a_period_in_the_evidence_but_a_wrong_year_does_not() -> None:
    evidence = ('Tool result: {"period": "2026-11", "as_of": "2026-12-31"}',)

    def check(answer: str) -> Any:
        s = subject(
            answer=answer, evidence_texts=evidence, tool_outputs=(), question="Anything else?"
        )
        return one({"rule": "numbers_traceable"}, s)

    assert check("As of December 31, 2026, see November 2026.").passed is True
    wrong = check("In November 2025 the account was reconciled.")
    assert wrong.passed is False and "2025" in wrong.reason


def test_numbers_traceable_uses_evidence_text_and_sign_insensitive_match() -> None:
    s = subject(
        answer="Materiality is $5,000.00 and 310.00 is unexplained.",
        evidence_texts=("Items above $5,000.00 are material.",),
        tool_outputs=({"unexplained": "-310.00"},),
    )
    assert one({"rule": "numbers_traceable"}, s).passed is True


def test_numbers_traceable_accepts_figures_from_the_question() -> None:
    s = subject(
        answer="At 1,450 ms the payments service exceeds the 800 ms threshold.",
        evidence_texts=("If payments p95 latency is above 800 ms ...",),
        tool_outputs=(),
        question="Payments p95 latency is 1,450 ms. What is the likely cause?",
    )
    assert one({"rule": "numbers_traceable"}, s).passed is True
    assert (
        one(
            {"rule": "numbers_traceable"},
            subject(answer=s.answer, evidence_texts=s.evidence_texts, tool_outputs=()),
        ).passed
        is False
    )


def test_source_reasons_list_what_was_cited() -> None:
    assert (
        one({"rule": "not_cites_source", "source": "recon-policy.md"}).reason
        == "cited: ['recon-policy.md']"
    )


@pytest.mark.parametrize("answer", [None, "No amounts in this answer."])
def test_numbers_traceable_passes_without_amounts(answer: str | None) -> None:
    assert one({"rule": "numbers_traceable"}, subject(answer=answer)).passed is True
