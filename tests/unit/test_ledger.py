"""Tests for the demo ledger and its read-only accounting tools.

Each scenario in app/tools/ledger_seed.py is asserted to the cent, so the
accounting eval cases can rely on these exact figures.
"""

import sqlite3
from decimal import Decimal
from pathlib import Path

import pytest

from app.tools import ledger
from app.tools.ledger_seed import build_ledger
from app.tools.registry import TOOL_SETS, ToolContext, ToolRegistry
from app.tools.schemas import FluxInput, GLEntriesInput, ReconcileInput


@pytest.fixture(scope="module")
def db(tmp_path_factory: pytest.TempPathFactory) -> str:
    return str(build_ledger(tmp_path_factory.mktemp("ledger") / "ledger.sqlite"))


def rec(db: str, account: str, period: str) -> ledger.ReconcileOutput:
    return ledger.reconcile_cash(ReconcileInput(account=account, period=period), db)


def d(value: str | None) -> Decimal:
    assert value is not None
    return Decimal(value)


# --- seed ------------------------------------------------------------------------


def test_rebuilding_gives_identical_data(tmp_path: Path, db: str) -> None:
    again = build_ledger(tmp_path / "again.sqlite")

    def dump(path: str | Path) -> list[tuple[object, ...]]:
        with sqlite3.connect(path) as conn:
            return conn.execute("SELECT * FROM gl_entries ORDER BY entry_id").fetchall()

    assert dump(again) == dump(db)


@pytest.mark.parametrize(
    "account,period", [("1010", "2026-10"), ("1010", "2026-11"), ("1010", "2026-12")]
)
def test_every_reconciliation_is_internally_consistent(db: str, account: str, period: str) -> None:
    r = rec(db, account, period)
    assert d(r.adjusted_bank_balance) == (
        d(r.bank_balance) + d(r.deposits_in_transit_total) - d(r.outstanding_checks_total)
    )
    assert d(r.adjusted_book_balance) == d(r.gl_balance) + d(r.bank_only_total)
    assert d(r.unexplained_difference) == d(r.adjusted_bank_balance) - d(r.adjusted_book_balance)
    assert d(r.bank_minus_gl_before_items) == d(r.bank_balance) - d(r.gl_balance)


# --- reconciliation scenarios ------------------------------------------------------


def test_october_reconciles_with_two_items(db: str) -> None:
    r = rec(db, "1010", "2026-10")
    assert r.status == "reconciled"
    assert r.unexplained_difference == "0.00"
    assert (
        r.bank_minus_gl_before_items == "1250.00"
    )  # 2,000.00 outstanding check - 750.00 in transit
    assert [(i.type, i.ref, i.amount) for i in r.reconciling_items] == [
        ("outstanding_check", "CHK-4471", "2000.00"),
        ("deposit_in_transit", "DEP-10-0931", "750.00"),
    ]
    assert r.exceptions == []


def test_november_has_an_unexplained_difference(db: str) -> None:
    r = rec(db, "1010", "2026-11")
    assert r.status == "unreconciled"
    assert r.unexplained_difference == "-310.00"
    assert r.exceptions[0].type == "unexplained_difference"
    assert r.exceptions[0].amount == "-310.00"
    assert [i.ref for i in r.reconciling_items] == ["CHK-4471"]  # the deposit cleared


def test_an_unexplained_difference_states_the_policy_rule(db: str) -> None:
    assert (
        rec(db, "1010", "2026-11")
        .exceptions[0]
        .detail.endswith(
            "Policy: the account is unreconciled, must not be written off, and must be "
            "escalated to the Controller before sign-off."
        )
    )


def test_december_flags_only_the_stale_check(db: str) -> None:
    r = rec(db, "1010", "2026-12")
    assert r.status == "reconciled_with_exceptions"
    assert r.unexplained_difference == "0.00"
    assert [(e.type, e.ref) for e in r.exceptions] == [("stale_item", "CHK-4471")]
    assert r.exceptions[0].detail.startswith("outstanding 64 days")
    assert {i.ref for i in r.reconciling_items} == {"CHK-4471", "DEP-12-1188"}


def test_a_payment_posted_twice_is_flagged_as_a_possible_duplicate(db: str, tmp_path: Path) -> None:
    copy = tmp_path / "ledger.sqlite"
    with sqlite3.connect(db) as src, sqlite3.connect(copy) as dst:
        src.backup(dst)
    with sqlite3.connect(copy) as conn:
        conn.execute(
            "INSERT INTO gl_entries SELECT 'GL-99999', 'JE-99999', account, period, posted_on,"
            " description, amount_cents, ref FROM gl_entries WHERE ref = 'ACH-12-0412'"
        )
    r = rec(str(copy), "1010", "2026-12")
    found = {(e.type, e.ref): e for e in r.exceptions}
    assert found[("possible_duplicate", "ACH-12-0412")].amount == "4180.00"


def test_missing_statement_cannot_be_reconciled(db: str) -> None:
    r = rec(db, "1020", "2026-11")
    assert r.status == "statement_missing"
    assert r.statement_available is False
    assert r.bank_balance is None and r.unexplained_difference is None


def test_payroll_october_is_clean(db: str) -> None:
    r = rec(db, "1020", "2026-10")
    assert (r.status, r.bank_minus_gl_before_items, r.reconciling_items) == (
        "reconciled",
        "0.00",
        [],
    )


@pytest.mark.parametrize(
    "account,period,message",
    [
        ("9999", "2026-10", "unknown account"),
        ("6200", "2026-10", "not asset"),
        ("1010", "2027-03", "no GL activity"),
    ],
)
def test_reconcile_rejects_bad_requests(db: str, account: str, period: str, message: str) -> None:
    with pytest.raises(ledger.LedgerError, match=message):
        rec(db, account, period)


# --- flux ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "account,period,change,pct,explain,driver",
    [
        ("6200", "2026-11", "9000.00", "26.87", True, "Annual license renewal - DataCo"),
        ("6100", "2026-11", "1200.00", "6.28", False, "Employee travel"),
        ("6100", "2026-12", "6600.00", "32.51", True, "Sales kickoff offsite - Denver"),
        ("6300", "2026-11", "7000.00", "12.96", True, "Contractor - FinSys implementation"),
        # Over 5,000.00 but only 3.2%: both thresholds must be exceeded.
        ("4000", "2026-11", "40000.00", "3.20", False, "Product revenue"),
    ],
)
def test_flux(
    db: str, account: str, period: str, change: str, pct: str, explain: bool, driver: str
) -> None:
    f = ledger.flux(FluxInput(account=account, period=period), db)
    assert (f.change_amount, f.change_pct, f.requires_explanation) == (change, pct, explain)
    assert f.drivers[0].description == driver
    assert d(f.current_amount) - d(f.prior_amount) == d(f.change_amount)


def test_revenue_is_shown_positive(db: str) -> None:
    f = ledger.flux(FluxInput(account="4000", period="2026-11"), db)
    assert (f.prior_amount, f.current_amount) == ("1250000.00", "1290000.00")


def test_flux_rejects_balance_sheet_accounts_and_missing_history(db: str) -> None:
    with pytest.raises(ledger.LedgerError, match="not a P&L"):
        ledger.flux(FluxInput(account="1010", period="2026-11"), db)
    with pytest.raises(ledger.LedgerError, match="prior period"):
        ledger.flux(FluxInput(account="6200", period="2026-09"), db)


# --- GL detail and safety ------------------------------------------------------------


def test_gl_entries_are_capped_and_ordered(db: str) -> None:
    out = ledger.gl_entries(GLEntriesInput(account="1010", period="2026-12", limit=5), db)
    assert out.returned == 5 and out.total_entries > 5
    dates = [e.posted_on for e in out.entries]
    assert dates == sorted(dates)


@pytest.mark.parametrize("period", ["2026-10", "2026-11", "2026-12"])
def test_gl_entries_give_the_same_cash_balance_as_the_reconciliation(db: str, period: str) -> None:
    # A balance question routed to get_gl_entries still gets the right figure.
    out = ledger.gl_entries(GLEntriesInput(account="1010", period=period, limit=1), db)
    assert out.period_end_balance == rec(db, "1010", period).gl_balance
    assert out.returned == 1 and out.total_entries > 1  # activity covers every entry
    full = ledger.gl_entries(GLEntriesInput(account="1010", period=period, limit=50), db)
    assert out.period_activity == str(sum(d(e.amount) for e in full.entries))


def test_gl_entries_give_no_balance_without_an_opening_balance(db: str) -> None:
    expense = ledger.gl_entries(GLEntriesInput(account="6200", period="2026-11"), db)
    assert expense.period_end_balance is None
    assert d(expense.period_activity) == sum(d(e.amount) for e in expense.entries)
    before = ledger.gl_entries(GLEntriesInput(account="1010", period="2026-09"), db)
    assert before.period_end_balance is None and before.total_entries == 0


def test_database_is_opened_read_only(db: str) -> None:
    conn = ledger._connect(db)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        conn.execute("DELETE FROM gl_entries")
    conn.close()


def test_missing_database_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(ledger.LedgerError, match="seed-ledger"):
        rec(str(tmp_path / "nope.sqlite"), "1010", "2026-10")


def test_money_is_exact() -> None:
    assert ledger.money(-31000) == "-310.00"
    assert ledger.money(1) == "0.01"


# --- through the registry (what the agent sees) -----------------------------------------


async def test_registry_runs_the_tool_with_the_ledger_from_context(db: str) -> None:
    result = await ToolRegistry().execute(
        "reconcile_cash_account",
        {"account": "1010", "period": "2026-11"},
        ToolContext(ledger_path=db),
    )
    assert result.status == "ok"
    assert result.output is not None and result.output["unexplained_difference"] == "-310.00"


@pytest.mark.parametrize(
    "args",
    [
        {"account": "1010; DROP TABLE gl_entries", "period": "2026-10"},
        {"account": "1010", "period": "2026-13"},
        {"account": "1010", "period": "2026-10", "sql": "SELECT 1"},
    ],
)
async def test_bad_arguments_never_reach_sql(db: str, args: dict[str, str]) -> None:
    result = await ToolRegistry().execute(
        "reconcile_cash_account", args, ToolContext(ledger_path=db)
    )
    assert result.status == "invalid_arguments"


async def test_ledger_errors_are_structured(db: str) -> None:
    result = await ToolRegistry().execute(
        "reconcile_cash_account",
        {"account": "9999", "period": "2026-10"},
        ToolContext(ledger_path=db),
    )
    assert result.status == "error" and "unknown account" in (result.error or "")


def test_tool_sets_only_name_registered_tools() -> None:
    names = set(ToolRegistry().names)
    for corpus, tools in TOOL_SETS.items():
        assert tools <= names, corpus
    assert "reconcile_cash_account" not in TOOL_SETS["engineering-docs"]
