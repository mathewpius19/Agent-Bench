# Ledgerly guide for the close

Status: active
Revision: sys-v3
Owner: IT Systems Administrator, with the Senior Accountant

How to do the common close tasks in Ledgerly. Menu names are as they appear in
the current Ledgerly release.

## Reports

- Trial Balance: Reports > Financial > Trial Balance. Choose the period and
  "include unposted entries: no". Run it after accruals and again before
  sign-off.
- GL Detail: Reports > Ledger > GL Detail. Choose one account and a period range.
  Shows every posted line with date, description, amount, journal ID and
  reference. Use it to find the driver of a flux change.
- Flux Comparison: Reports > Financial > Flux Comparison. Choose two periods.
  Highlighting uses the thresholds stored in Settings > Close > Flux, which the
  Accounting Manager updates when the flux policy changes.
- Open Checks: Reports > Payables > Open Checks. Lists checks issued and not
  cleared, with issue date, payee and age in days at the report date.
- Journal Approval Log: Reports > Audit > Journal Approvals. Shows who prepared
  and who approved each entry.

## Journal entries

- New entry: Journals > New. Pick the period first; Ledgerly will not let you
  post to a locked period.
- Attach support with the paperclip icon before submitting.
- Reversing entries: tick "auto-reverse" and Ledgerly creates the reversal
  automatically in the next period. To reverse an earlier entry by hand, use
  Journals > Reverse and enter the original journal ID, so the link to the
  original is kept.
- Ledgerly does not allow deleting a posted entry. That is deliberate.

## Period status

- Periods are Open, Soft-closed or Locked.
- Soft-closed: only the Accounting Manager and the Controller can post. The
  Accounting Manager soft-closes the period when the close package is assembled.
- Locked: nobody can post. Only the Controller can lock a period, and only the
  Controller can reopen one. Reopening is logged and reported to Internal Audit.

## Bank data

Ledgerly does not connect to First Harbor Online. Bank statements are saved to
the close folder as PDFs and matched in the reconciliation workbook. When FinSys
goes live, bank activity will be imported into FinSys, not Ledgerly.

## Access

Ledgerly roles and what each can do are set out in the system access and
segregation of duties policy. Ask the IT Systems Administrator for changes,
through an IT ticket with your manager's approval.

## Known issues

- The Flux Comparison report shows revenue percent changes with the wrong sign
  when revenue decreases. Read the dollar change to see the direction.
- The Open Checks report ages checks from the print date, which is the issue
  date for all checks printed since March 2025.
