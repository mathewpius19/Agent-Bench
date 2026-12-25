# Internal controls narrative: cash

Status: active
Revision: icfr-2026
Owner: Controller
Tested by: Internal Audit

This narrative describes the key controls over cash for the US parent company:
what each control does, who performs it, how often, and what evidence it leaves.
It describes controls; the rules they enforce are in the cash reconciliation
policy, the bank account management policy and the treasury procedures.

## C-CASH-01 Monthly bank reconciliation

What: each bank account is reconciled to its month-end bank statement under the
cash reconciliation policy.
Who: prepared by the Staff Accountant, reviewed by the Senior Accountant.
When: monthly, by the reconciliation deadline in the close calendar.
Evidence: the signed reconciliation workbook, the bank statement PDF and the
open-check report, saved in the close folder.
What the reviewer checks: the statement balance agrees to the PDF; the GL
balance agrees to Ledgerly; every reconciling item is of a type the policy
allows and is supported; aging is correct; and any exception has been handled
as the policy requires.

## C-CASH-02 Exception escalation and sign-off memo

What: unexplained differences, stale items and missing statements are escalated
as the cash reconciliation policy requires and listed in the close sign-off memo
with an owner and next step.
Who: Staff Accountant raises; Controller receives and decides.
When: monthly.
Evidence: the escalation email and the sign-off memo.
Design note: this control exists so that a cash exception can never be closed
quietly inside a workbook. An account with an open exception is reported as not
reconciled in the close tracker until the exception is resolved.

## C-CASH-03 Segregation of payments and recording

What: Treasury users can create and approve payments in First Harbor Online but
cannot post journal entries in Ledgerly; accounting users can post entries but
have read-only bank access.
Who: Ledgerly administrator and Treasury Manager maintain the roles.
When: continuous; reviewed quarterly in C-ACC-01.
Evidence: role reports from Ledgerly and First Harbor Online.

## C-CASH-04 Dual approval of payments

What: every outgoing payment needs two different Treasury users in First Harbor
Online.
Who: Treasury.
When: every payment.
Evidence: the bank portal's approval log.

## C-CASH-05 Positive pay

What: the bank pays only checks reported as issued; exceptions are decided by
Treasury the same day.
Who: AP reports issued checks; Treasury decides exceptions.
When: daily.
Evidence: the positive pay exception log.

## C-CASH-06 Bank statement retrieval

What: month-end statements are downloaded from the bank portal by Treasury and
saved unchanged; missing statements are chased with the bank the same day.
Who: Treasury Analyst.
When: monthly.
Evidence: statement PDFs with download date; close tracker entries.
Design note: added after the 2025 internal audit, which found the payroll account
statement had arrived late twice.

## Testing

Internal Audit tests C-CASH-01 and C-CASH-02 for three months each year,
selected at random, and C-CASH-03 to C-CASH-06 once a year.
