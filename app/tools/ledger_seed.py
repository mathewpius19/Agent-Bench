# ruff: noqa: E501  (scenario tables read best one row per line)
"""Build the demo ledger: a small, deterministic SQLite general ledger and bank feed.

AI-written at the learner's request. Rebuilding always produces identical data
(fixed seed, fixed scenario rows), so eval cases can assert exact amounts.

Money is stored as integer cents. Signs follow the books: a debit to cash or an
expense is positive; a credit (a check, a payment, revenue) is negative.

Designed scenarios, account 1010 Cash - Operating:
  2026-10  Reconciles. Check #4471 (2,000.00) outstanding; deposit 750.00 in transit.
  2026-11  Does NOT reconcile: a 310.00 bank charge is on the statement but missing
           from the bank activity file and the books. Unexplained difference -310.00.
  2026-12  Reconciles arithmetically, with exceptions: ACH-12-0412 (4,180.00) was
           posted twice in the GL; check #4471 is 64 days old (stale, policy > 60).
Account 1020 Cash - Payroll:
  2026-11  No bank statement received.
P&L accounts (flux): software, travel, contractors and revenue for 2026-09..2026-12.
"""

import random
import sqlite3
from dataclasses import dataclass
from datetime import date
from pathlib import Path

SEED = 20261001
CASH_PERIODS = ("2026-10", "2026-11", "2026-12")
PNL_PERIODS = ("2026-09", "2026-10", "2026-11", "2026-12")

ACCOUNTS = (
    ("1010", "Cash - Operating", "asset"),
    ("1020", "Cash - Payroll", "asset"),
    ("4000", "Revenue", "revenue"),
    ("6100", "Travel & Entertainment", "expense"),
    ("6200", "Software Subscriptions", "expense"),
    ("6300", "Contractor Fees", "expense"),
)
OPENING = {"1010": 118_000_000, "1020": 25_000_000}  # cents, as of 2026-10-01

SCHEMA = """
CREATE TABLE accounts (
    account TEXT PRIMARY KEY, name TEXT NOT NULL, type TEXT NOT NULL
);
CREATE TABLE opening_balances (
    account TEXT PRIMARY KEY REFERENCES accounts, as_of TEXT NOT NULL,
    amount_cents INTEGER NOT NULL
);
CREATE TABLE gl_entries (
    entry_id TEXT PRIMARY KEY, journal_id TEXT NOT NULL,
    account TEXT NOT NULL REFERENCES accounts, period TEXT NOT NULL,
    posted_on TEXT NOT NULL, description TEXT NOT NULL,
    amount_cents INTEGER NOT NULL, ref TEXT NOT NULL
);
CREATE TABLE bank_lines (
    line_id TEXT PRIMARY KEY, account TEXT NOT NULL REFERENCES accounts,
    posted_on TEXT NOT NULL,          -- when the bank posted it
    file_period TEXT NOT NULL,        -- which monthly activity file delivered it
    description TEXT NOT NULL, amount_cents INTEGER NOT NULL, ref TEXT NOT NULL
);
CREATE TABLE bank_statements (
    account TEXT NOT NULL REFERENCES accounts, period TEXT NOT NULL,
    statement_date TEXT NOT NULL, ending_balance_cents INTEGER NOT NULL,
    PRIMARY KEY (account, period)
);
CREATE INDEX gl_by_account_period ON gl_entries (account, period);
CREATE INDEX bank_by_account ON bank_lines (account, file_period);
"""


@dataclass(frozen=True)
class Txn:
    account: str
    description: str
    amount_cents: int
    ref: str
    gl_date: str | None  # None: bank-only
    bank_date: str | None  # None: not (yet) at the bank
    bank_file: str | None = None  # defaults to the bank_date's month


def _period(day: str) -> str:
    return day[:7]


def _month_end(period: str) -> str:
    year, month = int(period[:4]), int(period[5:])
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    return date.fromordinal(nxt.toordinal() - 1).isoformat()


def _routine(rng: random.Random, account: str, period: str, count: int) -> list[Txn]:
    """Ordinary activity that clears in the same month and matches one-to-one."""
    customers = ("Lumen Retail", "Brightline Foods", "Orbit Health", "Cedar Labs", "Pioneer Auto")
    vendors = ("Northwind Logistics", "Atlas Cloud", "Harbor Office Supply", "Keystone Power")
    month = period[5:]
    out = []
    for i in range(count):
        day = rng.randint(1, 26)
        posted = f"{period}-{day:02d}"
        cleared = f"{period}-{min(day + rng.randint(0, 2), 28):02d}"
        if account == "1020":
            if i == 0:
                amount, desc, ref = 18_500_000, "Transfer from operating", f"TRF-{month}-{i:04d}"
            else:
                amount = -rng.randint(400_000, 2_400_000)
                desc, ref = "Payroll ACH batch", f"PAY-{month}-{i:04d}"
        elif i % 2 == 0:
            amount = rng.randint(500_000, 6_000_000)
            desc, ref = f"Customer deposit - {rng.choice(customers)}", f"DEP-{month}-{i:04d}"
        else:
            amount = -rng.randint(300_000, 4_500_000)
            desc, ref = f"ACH payment - {rng.choice(vendors)}", f"ACH-{month}-{i:04d}"
        out.append(Txn(account, desc, amount, ref, posted, cleared))
    return out


def _designed() -> list[Txn]:
    return [
        # October: an outstanding check that never clears, and a deposit in transit.
        Txn("1010", "Check #4471 - Harbor Office Supply", -200_000, "CHK-4471", "2026-10-28", None),
        Txn(
            "1010",
            "Customer deposit - Lumen Retail",
            75_000,
            "DEP-10-0931",
            "2026-10-31",
            "2026-11-02",
        ),
        # November: a bank charge on the statement, delivered late in December's file
        # and not booked until December.
        Txn(
            "1010",
            "Bank service charge",
            -31_000,
            "BK-11-0999",
            "2026-12-02",
            "2026-11-30",
            bank_file="2026-12",
        ),
        # December: a deposit in transit at year end.
        Txn(
            "1010", "Customer deposit - Orbit Health", 1_240_000, "DEP-12-1188", "2026-12-31", None
        ),
    ]


def _duplicate_payment() -> tuple[Txn, str]:
    """One payment, cleared once at the bank, posted twice in the GL."""
    return (
        Txn(
            "1010",
            "ACH payment - Northwind Logistics",
            -418_000,
            "ACH-12-0412",
            "2026-12-10",
            "2026-12-11",
        ),
        "2026-12-10",
    )


# (account, period) -> list of (description, amount in cents). Expense debits positive,
# revenue credits negative. Recurring lines repeat each month so flux drivers line up.
_PNL: dict[str, dict[str, list[tuple[str, int]]]] = {
    "6200": {
        "2026-09": [
            ("Monthly SaaS - Atlas CRM", 1_850_000),
            ("Monthly SaaS - Ledgerly", 1_470_000),
        ],
        "2026-10": [
            ("Monthly SaaS - Atlas CRM", 1_880_000),
            ("Monthly SaaS - Ledgerly", 1_470_000),
        ],
        "2026-11": [
            ("Monthly SaaS - Atlas CRM", 1_880_000),
            ("Monthly SaaS - Ledgerly", 1_470_000),
            ("Annual license renewal - DataCo", 900_000),
        ],
        "2026-12": [
            ("Monthly SaaS - Atlas CRM", 1_910_000),
            ("Monthly SaaS - Ledgerly", 1_470_000),
        ],
    },
    "6100": {
        "2026-09": [("Employee travel", 1_240_000), ("Client meals", 600_000)],
        "2026-10": [("Employee travel", 1_290_000), ("Client meals", 620_000)],
        "2026-11": [("Employee travel", 1_380_000), ("Client meals", 650_000)],
        "2026-12": [
            ("Employee travel", 1_420_000),
            ("Client meals", 670_000),
            ("Sales kickoff offsite - Denver", 600_000),
        ],
    },
    "6300": {
        "2026-09": [
            ("Contractor - QA services", 2_500_000),
            ("Contractor - Data engineering", 2_800_000),
        ],
        "2026-10": [
            ("Contractor - QA services", 2_550_000),
            ("Contractor - Data engineering", 2_850_000),
        ],
        "2026-11": [
            ("Contractor - QA services", 2_550_000),
            ("Contractor - Data engineering", 2_850_000),
            ("Contractor - FinSys implementation", 700_000),
        ],
        "2026-12": [
            ("Contractor - QA services", 2_600_000),
            ("Contractor - Data engineering", 2_850_000),
            ("Contractor - FinSys implementation", 700_000),
        ],
    },
    "4000": {
        "2026-09": [("Product revenue", -98_000_000), ("Services revenue", -24_000_000)],
        "2026-10": [("Product revenue", -100_000_000), ("Services revenue", -25_000_000)],
        "2026-11": [("Product revenue", -103_500_000), ("Services revenue", -25_500_000)],
        "2026-12": [("Product revenue", -104_000_000), ("Services revenue", -25_000_000)],
    },
}


def build_ledger(path: str | Path) -> Path:
    """Create (or replace) the ledger database at `path`. Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.unlink(missing_ok=True)
    rng = random.Random(SEED)

    txns: list[Txn] = []
    for period in CASH_PERIODS:
        txns += _routine(rng, "1010", period, 14)
        txns += _routine(rng, "1020", period, 6)
    txns += _designed()
    duplicate, duplicate_date = _duplicate_payment()
    txns.append(duplicate)

    gl_rows, bank_rows = [], []
    seq = {"je": 0, "bk": 0}

    def gl(account: str, posted: str, description: str, amount: int, ref: str) -> None:
        seq["je"] += 1
        n = seq["je"]
        gl_rows.append(
            (
                f"GL-{n:05d}",
                f"JE-{n:05d}",
                account,
                _period(posted),
                posted,
                description,
                amount,
                ref,
            )
        )

    for t in txns:
        if t.gl_date:
            gl(t.account, t.gl_date, t.description, t.amount_cents, t.ref)
        if t.bank_date:
            seq["bk"] += 1
            bank_rows.append(
                (
                    f"BK-{seq['bk']:05d}",
                    t.account,
                    t.bank_date,
                    t.bank_file or _period(t.bank_date),
                    t.description,
                    t.amount_cents,
                    t.ref,
                )
            )
    # The duplicate: the same payment journaled a second time.
    gl(
        duplicate.account,
        duplicate_date,
        duplicate.description,
        duplicate.amount_cents,
        duplicate.ref,
    )

    for account, by_period in _PNL.items():
        for period, lines in by_period.items():
            for i, (description, amount) in enumerate(lines):
                gl(
                    account,
                    f"{period}-{15 + i:02d}",
                    description,
                    amount,
                    f"PNL-{account}-{period[5:]}-{i}",
                )

    statements = []
    for account, opening in OPENING.items():
        for period in CASH_PERIODS:
            if account == "1020" and period == "2026-11":
                continue  # statement not received
            end = _month_end(period)
            posted = sum(r[5] for r in bank_rows if r[1] == account and r[2] <= end)
            statements.append((account, period, end, opening + posted))

    db = sqlite3.connect(tmp)
    try:
        db.executescript(SCHEMA)
        db.executemany("INSERT INTO accounts VALUES (?, ?, ?)", ACCOUNTS)
        db.executemany(
            "INSERT INTO opening_balances VALUES (?, '2026-10-01', ?)", list(OPENING.items())
        )
        db.executemany("INSERT INTO gl_entries VALUES (?, ?, ?, ?, ?, ?, ?, ?)", gl_rows)
        db.executemany("INSERT INTO bank_lines VALUES (?, ?, ?, ?, ?, ?, ?)", bank_rows)
        db.executemany("INSERT INTO bank_statements VALUES (?, ?, ?, ?)", statements)
        db.commit()
    finally:
        db.close()
    tmp.replace(path)
    return path
