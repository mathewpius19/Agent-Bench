"""Read-only ledger tools: bank reconciliation, flux analysis, GL detail.

All arithmetic is done here, in integer
cents and Decimal, so the model only explains results it did not compute.

Safety: the database is opened read-only (SQLite mode=ro), every query is
parameterized, and the agent never writes SQL. Arguments are validated by the
registry before these functions run.

Policy constants mirror the accounting corpus (recon-policy.md, flux-policy.md).
"""

import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from app.tools.schemas import (
    FluxDriver,
    FluxInput,
    FluxOutput,
    GLEntriesInput,
    GLEntriesOutput,
    GLEntry,
    ReconcileInput,
    ReconcileOutput,
    ReconException,
    ReconItem,
)

STALE_AFTER_DAYS = 60  # recon-policy.md: outstanding items older than 60 days are stale
FLUX_PCT_THRESHOLD = Decimal("10")  # flux-policy.md: both thresholds must be exceeded
FLUX_AMOUNT_THRESHOLD_CENTS = 500_000  # 5,000.00
MAX_GL_ROWS = 50


class LedgerError(ValueError):
    """A request the ledger cannot answer (unknown account, no data for the period)."""


def money(cents: int) -> str:
    """Integer cents -> exact decimal string, e.g. -31000 -> "-310.00"."""
    return str((Decimal(cents) / 100).quantize(Decimal("0.01")))


def _connect(path: str | None) -> sqlite3.Connection:
    if not path:
        raise LedgerError("ledger database is not configured")
    file = Path(path).resolve()
    if not file.is_file():
        raise LedgerError("ledger database not found; run `make seed-ledger`")
    db = sqlite3.connect(f"{file.as_uri()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def _account(db: sqlite3.Connection, account: str, kind: str | None = None) -> sqlite3.Row:
    row = db.execute("SELECT * FROM accounts WHERE account = ?", (account,)).fetchone()
    if row is None:
        raise LedgerError(f"unknown account {account}")
    if kind is not None and row["type"] != kind:
        raise LedgerError(f"account {account} is a {row['type']} account, not {kind}")
    found: sqlite3.Row = row
    return found


def _month_end(period: str) -> date:
    year, month = int(period[:4]), int(period[5:])
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    return date.fromordinal(nxt.toordinal() - 1)


def _prior(period: str) -> str:
    year, month = int(period[:4]), int(period[5:])
    return f"{year - (month == 1)}-{(month - 2) % 12 + 1:02d}"


def reconcile_cash(args: ReconcileInput, ledger_path: str | None) -> ReconcileOutput:
    """Bank reconciliation as of the period end.

    Matching is one-to-one on (ref, amount), using every GL entry posted up to the
    period and every bank line delivered in activity files up to the period.
      adjusted bank = statement balance + deposits in transit - outstanding checks
      adjusted book = GL balance + bank-only items
      unexplained   = adjusted bank - adjusted book   (must be 0.00)
    """
    with closing(_connect(ledger_path)) as db:
        acct = _account(db, args.account, "asset")
        as_of = _month_end(args.period)
        opening = db.execute(
            "SELECT amount_cents FROM opening_balances WHERE account = ?", (args.account,)
        ).fetchone()
        if opening is None:
            raise LedgerError(f"account {args.account} has no opening balance")
        gl = db.execute(
            "SELECT * FROM gl_entries WHERE account = ? AND period <= ? "
            "ORDER BY posted_on, entry_id",
            (args.account, args.period),
        ).fetchall()
        if not any(r["period"] == args.period for r in gl):
            raise LedgerError(f"no GL activity for {args.account} in {args.period}")
        bank = db.execute(
            "SELECT * FROM bank_lines WHERE account = ? AND file_period <= ? "
            "ORDER BY posted_on, line_id",
            (args.account, args.period),
        ).fetchall()
        statement = db.execute(
            "SELECT * FROM bank_statements WHERE account = ? AND period = ?",
            (args.account, args.period),
        ).fetchone()

    gl_cents = opening["amount_cents"] + sum(r["amount_cents"] for r in gl)
    base = {
        "account": args.account,
        "account_name": acct["name"],
        "period": args.period,
        "as_of": as_of.isoformat(),
        "gl_balance": money(gl_cents),
    }
    if statement is None:
        return ReconcileOutput(
            **base,
            status="statement_missing",
            statement_available=False,
            exceptions=[
                ReconException(
                    type="statement_missing",
                    detail=f"no bank statement received for {args.period}; cannot reconcile",
                )
            ],
        )

    bank_by_key: dict[tuple[str, int], list[sqlite3.Row]] = defaultdict(list)
    for line in bank:
        bank_by_key[(line["ref"], line["amount_cents"])].append(line)
    gl_key_counts = Counter((r["ref"], r["amount_cents"]) for r in gl)

    unmatched_gl: list[sqlite3.Row] = []
    for entry in gl:
        key = (entry["ref"], entry["amount_cents"])
        if bank_by_key[key]:
            bank_by_key[key].pop(0)
        else:
            unmatched_gl.append(entry)
    unmatched_bank = [line for lines in bank_by_key.values() for line in lines]

    items: list[ReconItem] = []
    exceptions: list[ReconException] = []
    dit = outstanding = bank_only = 0
    for entry in unmatched_gl:
        age = (as_of - date.fromisoformat(entry["posted_on"])).days
        kind: Literal["deposit_in_transit", "outstanding_check"] = (
            "deposit_in_transit" if entry["amount_cents"] > 0 else "outstanding_check"
        )
        if kind == "deposit_in_transit":
            dit += entry["amount_cents"]
        else:
            outstanding += -entry["amount_cents"]
        items.append(
            ReconItem(
                type=kind,
                ref=entry["ref"],
                date=entry["posted_on"],
                description=entry["description"],
                amount=money(abs(entry["amount_cents"])),
                age_days=age,
                gl_entry_id=entry["entry_id"],
            )
        )
        if age > STALE_AFTER_DAYS:
            exceptions.append(
                ReconException(
                    type="stale_item",
                    ref=entry["ref"],
                    amount=money(abs(entry["amount_cents"])),
                    detail=f"outstanding {age} days, over the {STALE_AFTER_DAYS}-day policy limit",
                )
            )
    for line in unmatched_bank:
        bank_only += line["amount_cents"]
        items.append(
            ReconItem(
                type="bank_only",
                ref=line["ref"],
                date=line["posted_on"],
                description=line["description"],
                amount=money(line["amount_cents"]),
                age_days=(as_of - date.fromisoformat(line["posted_on"])).days,
            )
        )
    for (ref, amount), count in sorted(gl_key_counts.items()):
        if count > 1:
            exceptions.append(
                ReconException(
                    type="possible_duplicate",
                    ref=ref,
                    amount=money(abs(amount)),
                    detail=f"{count} GL entries with the same reference and amount",
                )
            )

    bank_cents = statement["ending_balance_cents"]
    adjusted_bank = bank_cents + dit - outstanding
    adjusted_book = gl_cents + bank_only
    unexplained = adjusted_bank - adjusted_book
    if unexplained != 0:
        exceptions.insert(
            0,
            ReconException(
                type="unexplained_difference",
                amount=money(unexplained),
                detail="adjusted bank balance does not equal adjusted book balance. "
                "Policy: the account is unreconciled, must not be written off, and must be "
                "escalated to the Controller before sign-off.",
            ),
        )
    status: Literal["reconciled", "reconciled_with_exceptions", "unreconciled"] = (
        "unreconciled"
        if unexplained != 0
        else "reconciled_with_exceptions"
        if exceptions
        else "reconciled"
    )
    return ReconcileOutput(
        **base,
        status=status,
        statement_available=True,
        bank_balance=money(bank_cents),
        bank_minus_gl_before_items=money(bank_cents - gl_cents),
        deposits_in_transit_total=money(dit),
        outstanding_checks_total=money(outstanding),
        bank_only_total=money(bank_only),
        adjusted_bank_balance=money(adjusted_bank),
        adjusted_book_balance=money(adjusted_book),
        unexplained_difference=money(unexplained),
        matched_count=len(gl) - len(unmatched_gl),
        reconciling_items=items,
        exceptions=exceptions,
    )


def flux(args: FluxInput, ledger_path: str | None) -> FluxOutput:
    """Period-over-period change for one P&L account, with the lines that drove it.

    Amounts are in the account's natural direction (revenue shown positive).
    Explanation is required only when BOTH thresholds are exceeded.
    """
    prior = _prior(args.period)
    with closing(_connect(ledger_path)) as db:
        acct = _account(db, args.account)
        if acct["type"] not in ("revenue", "expense"):
            raise LedgerError(f"account {args.account} is not a P&L account")
        rows = db.execute(
            "SELECT period, description, amount_cents FROM gl_entries "
            "WHERE account = ? AND period IN (?, ?)",
            (args.account, args.period, prior),
        ).fetchall()
    sign = -1 if acct["type"] == "revenue" else 1
    totals = {args.period: 0, prior: 0}
    by_line: dict[str, dict[str, int]] = defaultdict(lambda: {args.period: 0, prior: 0})
    for r in rows:
        value = sign * r["amount_cents"]
        totals[r["period"]] += value
        by_line[r["description"]][r["period"]] += value
    if not any(r["period"] == args.period for r in rows):
        raise LedgerError(f"no activity for {args.account} in {args.period}")
    if not any(r["period"] == prior for r in rows):
        raise LedgerError(f"no activity for {args.account} in prior period {prior}")

    current, previous = totals[args.period], totals[prior]
    change = current - previous
    pct = (Decimal(change) * 100 / Decimal(previous)).quantize(Decimal("0.01"))
    exceeds = abs(pct) > FLUX_PCT_THRESHOLD and abs(change) > FLUX_AMOUNT_THRESHOLD_CENTS
    drivers = sorted(
        (
            (desc, v[args.period] - v[prior], v[prior], v[args.period])
            for desc, v in by_line.items()
            if v[args.period] != v[prior]
        ),
        key=lambda d: (-abs(d[1]), d[0]),
    )[:3]
    return FluxOutput(
        account=args.account,
        account_name=acct["name"],
        period=args.period,
        prior_period=prior,
        current_amount=money(current),
        prior_amount=money(previous),
        change_amount=money(change),
        change_pct=str(pct),
        threshold=(
            f"explain when the change exceeds both {FLUX_PCT_THRESHOLD}% and "
            f"{money(FLUX_AMOUNT_THRESHOLD_CENTS)}"
        ),
        requires_explanation=exceeds,
        drivers=[
            FluxDriver(
                description=d,
                change_amount=money(c),
                prior_amount=money(p),
                current_amount=money(n),
            )
            for d, c, p, n in drivers
        ],
    )


def gl_entries(args: GLEntriesInput, ledger_path: str | None) -> GLEntriesOutput:
    """GL detail for one account and period, oldest first, capped at MAX_GL_ROWS.

    Also returns the period's net activity and, for an account with an opening balance,
    its period-end GL balance (opening + every entry up to the period, as in
    reconcile_cash). Asked for a balance, the model sometimes calls this tool instead of
    reconcile_cash_account; the balance is then here too, so the answer is right either way.
    """
    with closing(_connect(ledger_path)) as db:
        _account(db, args.account)
        total, activity = db.execute(
            "SELECT COUNT(*), COALESCE(SUM(amount_cents), 0) FROM gl_entries"
            " WHERE account = ? AND period = ?",
            (args.account, args.period),
        ).fetchone()
        opening = db.execute(
            "SELECT as_of, amount_cents FROM opening_balances WHERE account = ?",
            (args.account,),
        ).fetchone()
        balance = None
        # No balance before the opening date: the opening is not known for earlier periods.
        if opening is not None and args.period >= opening["as_of"][:7]:
            balance = (
                opening["amount_cents"]
                + db.execute(
                    "SELECT COALESCE(SUM(amount_cents), 0) FROM gl_entries"
                    " WHERE account = ? AND period <= ?",
                    (args.account, args.period),
                ).fetchone()[0]
            )
        rows = db.execute(
            "SELECT * FROM gl_entries WHERE account = ? AND period = ? "
            "ORDER BY posted_on, entry_id LIMIT ?",
            (args.account, args.period, min(args.limit, MAX_GL_ROWS)),
        ).fetchall()
    return GLEntriesOutput(
        account=args.account,
        period=args.period,
        total_entries=total,
        returned=len(rows),
        period_activity=money(activity),
        period_end_balance=money(balance) if balance is not None else None,
        entries=[
            GLEntry(
                entry_id=r["entry_id"],
                journal_id=r["journal_id"],
                posted_on=r["posted_on"],
                description=r["description"],
                amount=money(r["amount_cents"]),
                ref=r["ref"],
            )
            for r in rows
        ],
    )


__all__: list[Any] = ["LedgerError", "flux", "gl_entries", "money", "reconcile_cash"]


def list_accounts(ledger_path: str | None) -> list[dict[str, object]]:
    """Accounts with the periods that have GL activity and bank statements. For the UI."""
    with closing(_connect(ledger_path)) as db:
        accounts = db.execute(
            "SELECT account, name, type FROM accounts ORDER BY account"
        ).fetchall()
        periods = db.execute(
            "SELECT account, period FROM gl_entries GROUP BY account, period ORDER BY period"
        ).fetchall()
        statements = db.execute(
            "SELECT account, period FROM bank_statements ORDER BY period"
        ).fetchall()
    return [
        {
            "account": row["account"],
            "name": row["name"],
            "type": row["type"],
            "periods": [p["period"] for p in periods if p["account"] == row["account"]],
            "statement_periods": [
                s["period"] for s in statements if s["account"] == row["account"]
            ],
        }
        for row in accounts
    ]
