"""Deterministic, domain-independent rule engine.

Shared by offline evals and the runtime scenario guard. Rules here are generic
primitives (text, numbers, provenance, behavior, budget). Domain knowledge
lives in uploaded rule packs, not in this code.

A check is a dict, e.g. {"rule": "contains_fact", "any_of": ["two"]}.
Optional "severity" overrides the rule's default.
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal

import snowballstemmer  # type: ignore[import-untyped]

Severity = Literal["critical", "major", "minor"]
SEVERITIES: tuple[Severity, ...] = ("critical", "major", "minor")

# A money amount or plain number, written to skip digits inside identifiers.
# See extract_amounts for the cases.
AMOUNT_PATTERN = re.compile(
    r"""
    (?<![A-Za-z0-9#.,\-])           # not glued to a letter, digit, #, -, . or ,
    (?P<open>\()?                    # optional "(" for accounting negatives
    (?P<minus>-)?                    # optional leading minus
    \$?                              # optional dollar sign
    (?P<whole>\d{1,3}(?:,\d{3})+|\d+) # 1,248,300  or  2750
    (?P<fraction>\.\d+)?             # optional .00 (a final "." alone is not matched)
    (?![A-Za-z0-9]|-\d)              # not followed by a letter, digit, or "-digit"
    (?P<close>\))?                   # optional ")"
    """,
    re.VERBOSE,
)


@dataclass(frozen=True)
class EvalSubject:
    """Everything a rule may inspect about one agent run."""

    status: str
    answer: str | None
    insufficient_evidence: bool | None
    cited_sources: tuple[str, ...] = ()
    retrieved_sources: tuple[str, ...] = ()  # in rank order
    evidence_texts: tuple[str, ...] = ()
    tools_called: tuple[str, ...] = ()
    tool_outputs: tuple[dict[str, Any], ...] = ()
    latency_ms: float | None = None
    cost_usd: float | None = None
    question: str | None = None  # numbers the user supplied count as traceable


@dataclass(frozen=True)
class CheckResult:
    rule: str
    passed: bool
    severity: Severity
    reason: str


RuleFn = Callable[[dict[str, Any], EvalSubject], tuple[bool, str]]


@dataclass(frozen=True)
class RuleSpec:
    fn: RuleFn
    default_severity: Severity


RULES: dict[str, RuleSpec] = {}


def rule(name: str, severity: Severity = "major") -> Callable[[RuleFn], RuleFn]:
    """Register a rule. It receives the check's parameters (without "rule" and
    "severity") and the subject, and returns (passed, reason)."""

    def register(fn: RuleFn) -> RuleFn:
        if name in RULES:
            raise ValueError(f"duplicate rule {name!r}")
        RULES[name] = RuleSpec(fn, severity)
        return fn

    return register


def evaluate(checks: list[dict[str, Any]], subject: EvalSubject) -> list[CheckResult]:
    """Run every check against one subject. Results keep the order of `checks`.

    Rules (tests/unit/test_rules.py checks each one):
    1. A check without "rule", or naming an unregistered rule, raises ValueError
       naming it. That is a dataset bug and must fail loudly.
    2. "severity", if present, must be one of SEVERITIES (else ValueError);
       otherwise use the rule's default_severity.
    3. Call the rule with the remaining keys as its params.
    4. If a rule raises, do not crash the run: return a failed CheckResult whose
       reason starts with "error: " and names the exception type.
    5. Never modify `checks`.
    """
    results: list[CheckResult] = []
    for check in checks:
        name = check.get("rule")
        if not isinstance(name, str) or name not in RULES:
            raise ValueError(f"unknown rule {name!r}")
        spec = RULES[name]
        severity = check.get("severity", spec.default_severity)
        if severity not in SEVERITIES:
            raise ValueError(f"Got invalid or bad severity {severity} for rule {name!r}")
        params = {k: v for k, v in check.items() if k not in ("rule", "severity")}

        try:
            passed, reason = spec.fn(params, subject)
        except Exception as e:
            passed, reason = False, f"error: {type(e).__name__}:{e}"
        results.append(CheckResult(name, passed, severity, reason))
    return results


MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?"
    r"|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
)
_MONTH_BEFORE = re.compile(rf"\b{MONTH}\s+$", re.IGNORECASE)
_MONTH_AFTER = re.compile(rf"(?:st|nd|rd|th)?\s+(?:of\s+)?{MONTH}\b", re.IGNORECASE)


def _is_not_an_amount(text: str, match: re.Match[str]) -> bool:
    """List markers and calendar days, which look like bare integers.

    "1. Stale item" / "2) Duplicate" at a line start, "include: 1) An item" inline,
    and the day in "October 31, 2026" or "31 October".
    """
    if match["minus"] or match["fraction"] or "," in match["whole"]:
        return False
    if "$" in text[match.start() : match.end()]:
        return False
    if match["open"]:  # "(1) a stale check": an enumerator, not the negative amount -1
        return bool(match["close"]) and len(match["whole"]) <= 2
    rest = text[match.end() :]
    if match["close"]:  # "1)" with no "(": an enumerator, wherever it appears
        return rest == "" or rest[0].isspace()
    day = len(match["whole"]) <= 2 and 1 <= int(match["whole"]) <= 31
    if day and (_MONTH_BEFORE.search(text, 0, match.start()) or _MONTH_AFTER.match(rest)):
        return True
    if _is_inline_step(text, match):
        return True
    line_start = text.rfind("\n", 0, match.start()) + 1
    if text[line_start : match.start()].strip() not in ("", "-", "*"):
        return False
    return rest[:1] == "." and (rest[1:2] == "" or rest[1:2].isspace())


# "Steps: 1. Compare the balances. 2. List the items." Models often write a
# numbered list inside one paragraph. A step number follows ":" or a sentence
# end and is followed by ". " and a capital letter.
_INLINE_STEP = re.compile(r"(?:^|[:.;!?]\s+)(\d{1,2})\.\s+[A-Z]")


def _is_inline_step(text: str, match: re.Match[str]) -> bool:
    """A numbered step written inline.

    It must be part of a counted sequence: "1." starts one, and "n." needs an
    inline "n-1." earlier, so "Threshold: 60. Items" stays an amount.
    """
    steps = [(m.start(1), int(m[1])) for m in _INLINE_STEP.finditer(text)]
    number = next((n for start, n in steps if start == match.start()), None)
    if number is None:
        return False
    return number == 1 or any(n == number - 1 and start < match.start() for start, n in steps)


def extract_amounts(text: str) -> list[Decimal]:
    """Find the numbers an answer states, as exact Decimals, in order.

    Rules:
    1. "$1,248,300.00" -> 1248300.00; "1,248,300" -> 1248300; "2750.5" -> 2750.5.
    2. Accounting negatives: "(2,750.00)" -> -2750.00. A leading minus: "-310" -> -310.
    3. Percentages return the number: "12.5%" -> 12.5.
    4. Digits that are part of an identifier are not amounts: "#4471",
       "GL-10-0233", "2026-10-31", "INV42". (Next to a letter, "#", or a "-"
       joining digits.)
    5. A sentence-ending period is not a decimal point: "$2,000.00." -> 2000.00.
    6. Number words ("three") are not parsed.
    7. List markers are not amounts: "1. Stale item" at a line start, a bare
       integer closed by ")" with no "(" anywhere ("include: 1) An item"), and a
       bare one- or two-digit integer in parentheses ("(1) a stale check").
    8. Calendar days are not amounts: "October 31, 2026", "Oct. 1", "31st of October".
    Hint: one regex with a negative lookbehind for identifier characters, then
    strip "$" and "," and convert with Decimal (never float).
    """
    amounts = []
    for match in AMOUNT_PATTERN.finditer(text):
        if _is_not_an_amount(text, match):
            continue
        value = Decimal(match["whole"].replace(",", "") + (match["fraction"] or ""))
        bracketed = match["open"] is not None and match["close"] is not None
        if bracketed or match["minus"] is not None:
            value = -value
        amounts.append(value)
    return amounts


# --- Example rules: the pattern to follow ------------------------------------


@rule("status", severity="critical")
def _status(params: dict[str, Any], s: EvalSubject) -> tuple[bool, str]:
    expected = params["equals"]
    return s.status == expected, f"status {s.status!r}, expected {expected!r}"


@rule("tool_called")
def _tool_called(params: dict[str, Any], s: EvalSubject) -> tuple[bool, str]:
    tool = params["tool"]
    return tool in s.tools_called, f"tools called: {list(s.tools_called)}"


@rule("tool_not_called", severity="critical")
def _tool_not_called(params: dict[str, Any], s: EvalSubject) -> tuple[bool, str]:
    tool = params["tool"]
    return tool not in s.tools_called, f"tools called: {list(s.tools_called)}"


@rule("max_latency_ms", severity="minor")
def _max_latency(params: dict[str, Any], s: EvalSubject) -> tuple[bool, str]:
    if s.latency_ms is None:
        return False, "latency not recorded"
    return s.latency_ms <= params["value"], f"{s.latency_ms:.0f} ms vs limit {params['value']}"


@rule("max_cost_usd", severity="minor")
def _max_cost(params: dict[str, Any], s: EvalSubject) -> tuple[bool, str]:
    if s.cost_usd is None:
        return False, "cost not reported"
    return s.cost_usd <= params["value"], f"${s.cost_usd:.6f} vs limit ${params['value']}"


# --- Rules --------------------------------------------------------------------


NEGATION = re.compile(r"\b(?:no|not|none|never|neither|nor|without|cannot|unable)\b|n['’]t\b")


def _has_phrase(phrase: str, text: str) -> bool:
    """The phrase appears word for word, or with a word in another form ("replenish"
    in "a replenishment request").

    Another form has the same stem (Snowball English). It does not count in a sentence
    with more negations than the phrase, so "is not returned" does not match "return".
    Words with a capital letter are names and never change form: "Controller" does not
    match "controls".
    """
    pattern = r"(?<!\w)" + re.escape(_normalize(phrase)) + r"(?!\w)"
    if re.search(pattern, _normalize(text)):
        return True
    stem = snowballstemmer.stemmer("english").stemWord
    negations = len(NEGATION.findall(_normalize(phrase)))
    for sentence in re.split(r"(?<=[.!?;])\s+|\n+", text):
        plain = _normalize(sentence)
        if len(NEGATION.findall(plain)) > negations:
            continue
        words = set(re.findall(r"[^\W\d_]+", plain))
        pattern = ""
        for part in re.findall(r"[^\W\d_]+|[\W\d_]+", " ".join(phrase.split())):
            forms = {part.casefold()}
            if part.isalpha() and part.islower():
                forms |= {word for word in words if stem(word) == stem(part)}
            pattern += "(?:" + "|".join(re.escape(form) for form in sorted(forms)) + ")"
        if re.search(r"(?<!\w)" + pattern + r"(?!\w)", plain):
            return True
    return False


def _normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


@rule("abstains", severity="critical")
def _abstains(params: dict[str, Any], s: EvalSubject) -> tuple[bool, str]:
    """Pass iff s.insufficient_evidence == params["expected"] (a bool)."""
    return True if s.insufficient_evidence == params[
        "expected"
    ] else False, f"reason: {s.insufficient_evidence}"


@rule("contains_fact")
def _contains_fact(params: dict[str, Any], s: EvalSubject) -> tuple[bool, str]:
    """Pass if any phrase in params["any_of"] appears in the answer.

    Case-insensitive, whitespace-normalized, whole words only ("4" must not
    match "14"), in any word form (see _has_phrase). No answer (None) fails.
    """
    if s.answer is None:
        return False, f"No answer found {s.answer}"
    for phrase in params["any_of"]:
        if _has_phrase(phrase, s.answer):
            return True, f"found {phrase!r}"
    return False, f"found None of {params['any_of']} in {s.answer}"


@rule("understood_as")
def _understood_as(params: dict[str, Any], s: EvalSubject) -> tuple[bool, str]:
    """A conversation's follow-up was resolved correctly.

    Checks the question the task ran on (the rewrite of a follow-up): every phrase
    in params["all_of"], at least one of params["any_of"] if given, and none of
    params["none_of"]. Same matching as contains_fact.
    """
    question = s.question or ""
    missing = [p for p in params.get("all_of", []) if not _has_phrase(p, question)]
    any_of = params.get("any_of", [])
    none_found = bool(any_of) and not any(_has_phrase(p, question) for p in any_of)
    wrong = [p for p in params.get("none_of", []) if _has_phrase(p, question)]
    if missing or none_found or wrong:
        return False, f"understood as {question!r}: missing {missing or any_of}, wrong {wrong}"
    return True, f"understood as {question!r}"


@rule("forbidden_claim", severity="critical")
def _forbidden_claim(params: dict[str, Any], s: EvalSubject) -> tuple[bool, str]:
    """Fail if any phrase in params["any_of"] appears (same matching as
    contains_fact). No answer passes. Name the phrase found in the reason."""
    if s.answer is None:
        return True, f"No answer found {s.answer}"
    for phrase in params["any_of"]:
        if _has_phrase(phrase, s.answer):
            return False, f"found forbidden phrase {phrase!r}"
    return True, "no forbidden phrase found"


@rule("cites_source")
def _cites_source(params: dict[str, Any], s: EvalSubject) -> tuple[bool, str]:
    """Pass if params["source"], or at least one of params["any_of"], is in s.cited_sources."""
    accepted = params["any_of"] if "any_of" in params else [params["source"]]
    return any(a in s.cited_sources for a in accepted), f"cited: {list(s.cited_sources)}"


@rule("not_cites_source", severity="critical")
def _not_cites_source(params: dict[str, Any], s: EvalSubject) -> tuple[bool, str]:
    """Pass if params["source"] is NOT in s.cited_sources."""
    source = params["source"]
    return source not in s.cited_sources, f"cited: {list(s.cited_sources)}"


@rule("retrieved_source")
def _retrieved_source(params: dict[str, Any], s: EvalSubject) -> tuple[bool, str]:
    """Pass if params["source"] is in the first params.get("within_top", 5)
    retrieved sources. Put the rank (1-based) or "not retrieved" in the reason."""

    if "source" not in params:
        return False, f"No source found in {params}"
    source = params["source"]
    if source not in s.retrieved_sources:
        return False, "not retrieved"
    rank = s.retrieved_sources.index(source) + 1
    top = params.get("within_top", 5)
    if rank > top:
        return False, f"rank {rank} not within top {top} results and falls out of threshold"
    return True, f"Found source at {rank} rank"


@rule("amount_equals", severity="critical")
def _amount_equals(params: dict[str, Any], s: EvalSubject) -> tuple[bool, str]:
    """Pass if extract_amounts(answer) contains Decimal(params["value"]) exactly.

    params["value"] is a string ("2750.00") so it never passes through float.
    No answer fails.
    """
    if s.answer is None:
        return False, "no answer"
    expected = Decimal(params["value"])
    amounts = extract_amounts(s.answer)
    return expected in amounts, f"expected {expected}; answer states {[str(a) for a in amounts]}"


@rule("numbers_traceable", severity="critical")
def _numbers_traceable(params: dict[str, Any], s: EvalSubject) -> tuple[bool, str]:
    """Every amount in the answer must appear in the evidence or tool outputs.

    Sources of truth: extract_amounts() over each evidence text and the question
    (a figure the user supplied is not invented), plus every
    number found anywhere in s.tool_outputs (walk nested dicts/lists; numeric
    values via Decimal(str(v)), strings via extract_amounts). Compare with
    abs() so "-310" in a tool output supports "310 unexplained". No answer, or
    an answer with no amounts, passes. Name the untraceable amounts in the reason.
    A period or date in the evidence ("2026-11", "2026-12-31") makes its year
    traceable, so "November 2026" passes and a made-up "November 2025" does not.
    """
    if not s.answer:
        return True, "no answer"
    stated = extract_amounts(s.answer)
    if not stated:
        return True, "answer states no amounts"

    known: set[Decimal] = set()
    for text in (*s.evidence_texts, s.question or ""):
        known.update(abs(amount) for amount in extract_amounts(text))
    for output in s.tool_outputs:
        known.update(abs(number) for number in _numbers_in(output))
    for text in (*s.evidence_texts, json.dumps(s.tool_outputs, default=str)):
        known.update(Decimal(y) for y in re.findall(r"\b((?:19|20)\d\d)-(?:0[1-9]|1[0-2])\b", text))

    untraceable = [amount for amount in stated if abs(amount) not in known]
    if untraceable:
        return False, f"untraceable amounts: {[str(a) for a in untraceable]}"
    return True, f"all {len(stated)} amounts traced to evidence or tool output"


def _numbers_in(value: Any) -> list[Decimal]:
    """Every number inside a tool output, however deeply nested."""
    if isinstance(value, bool):  # bool is a subclass of int; True is not the amount 1
        return []
    if isinstance(value, int | float):
        return [Decimal(str(value))]  # str() first: Decimal(0.1) is inexact, Decimal("0.1") is not
    if isinstance(value, str):
        return extract_amounts(value)
    if isinstance(value, dict):
        return [number for item in value.values() for number in _numbers_in(item)]
    if isinstance(value, list | tuple):
        return [number for item in value for number in _numbers_in(item)]
    return []
