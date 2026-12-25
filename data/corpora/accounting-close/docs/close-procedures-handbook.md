# Month-end close procedures handbook

Status: active
Revision: close-v2
Owner: Accounting Manager
Applies to: the US parent company books in Ledgerly

## 1. Purpose and scope

This handbook describes how the accounting team runs the month-end close for
the US parent company. It explains who does what, in which order, and where the
work is recorded. It is a procedures document: the rules themselves live in the
policies it points to. When this handbook and a policy disagree, the policy
applies and the handbook should be corrected.

The Canadian subsidiary closes its own books under the Canadian subsidiary
close addendum and is consolidated afterwards. Nothing in this handbook changes
the subsidiary's local deadlines.

The close covers every balance sheet and income statement account in the
close-scope ledger, including the two cash accounts, revenue, and the operating
expense accounts maintained by Accounts Payable. The account list and account
owners are in the chart of accounts.

## 2. Systems used during the close

Ledgerly is the general ledger. All journal entries, trial balances and period
locks are made in Ledgerly. Only the Ledgerly administrator can change user
roles, and only the Controller can lock or reopen a period.

FinSys is the reconciliation and close-management tool being implemented. Until
FinSys goes live, reconciliations are prepared on the standard reconciliation
workbook template and saved in the close folder for the period, named
"YYYY-MM Close". After go-live, the same reconciliations are prepared and signed
off inside FinSys. See the FinSys implementation plan for dates.

Atlas CRM is the source of customer billing. Revenue Accounting exports the
monthly billing register from Atlas CRM and agrees it to revenue in Ledgerly.

First Harbor Online is the bank portal for both company bank accounts. Treasury
downloads statements and daily activity files from it. Accountants have
read-only access; they cannot initiate payments.

PayStream is the payroll provider. It produces the payroll register and the ACH
batch files that fund employee pay from the payroll account.

## 3. The close at a glance

The binding deadlines are set in the month-end close calendar. This handbook
does not repeat them, so that there is only one place to change a date. The
general order of work is:

1. Cutoff. Accounts Payable stops booking new invoices as payables for the
   period that is closing. Late invoices for goods or services already received
   are handled through accruals.
2. Bank data. Treasury makes the month-end bank statements available to the
   accounting team.
3. Accruals. Expense accruals are prepared, reviewed and booked.
4. Revenue. Revenue Accounting closes revenue and hands the billing
   reconciliation to the Accounting Manager.
5. Reconciliations. All balance sheet reconciliations, cash included, are
   prepared and reviewed.
6. Flux. Income statement accounts are compared with the prior month and
   explanations are written where policy requires them.
7. Review and sign-off. The Controller reviews the close package, signs off and
   locks the period in Ledgerly.

Work can overlap. For example, cash reconciliations usually start as soon as
statements are available, before accruals are booked, because cash accounts are
not affected by accruals.

## 4. Before the close starts

During the last week of the month the Senior Accountant sends the close kickoff
email. It lists the deadlines for the coming close, any holidays that move a
business day, the open items carried from the prior close, and any one-time
events the team already knows about, such as an offsite, a contract renewal or
a large customer deposit.

Preparers should use the kickoff email to plan their work, but they must still
check the close calendar: the kickoff email is a reminder, not the authority.

Open items carried forward are listed in the close tracker with an owner and a
target date. Typical carried items are outstanding checks that have not cleared,
reconciliation differences still under investigation, and accruals waiting for
an invoice.

## 5. Cutoff and accounts payable

Accounts Payable owns the cutoff. After cutoff, AP stops entering new invoices
for the closing period. Invoices that arrive after cutoff but relate to goods or
services received in the period are sent to the preparer responsible for
accruals with the invoice attached.

AP also produces the open-check report from Ledgerly at cutoff. The report lists
every check issued and not yet cleared, with its issue date and payee. The cash
preparer uses it when building the cash reconciliation.

Payment runs scheduled for the last two days of the month still go ahead. They
are recorded in the ledger on the payment date even if the bank posts them in
the following month; such items show up as reconciling items on the cash
reconciliation.

## 6. Bank data and cash

Treasury downloads the month-end statements for both bank accounts from First
Harbor Online and saves them to the close folder. If a statement is missing,
Treasury contacts the bank relationship manager the same day and tells the cash
preparer when it is expected.

The cash preparer, normally the Staff Accountant, prepares one reconciliation
per cash account per month. The rules for what may appear as a reconciling item,
how old an item may get, and what to do with a difference are in the cash
reconciliation policy. In practice:

- Start from the GL balance in Ledgerly and the ending balance on the bank
  statement.
- Match ledger activity to bank activity. The FinSys matching rules, once live,
  will do most of this automatically; until then it is done in the workbook.
- List every unmatched item and classify it using the categories the policy
  allows.
- Age every outstanding item from its ledger date.
- If anything remains unexplained, stop and follow the policy. Do not adjust the
  workbook to make it balance.

The reviewer, normally the Senior Accountant, checks the statement balance
against the PDF statement, re-performs the aging, and confirms that every item
is supported. The reviewer signs and dates the workbook.

## 7. Accruals

The accruals policy sets the threshold and the reversal rule. The accruals
procedures document explains how to estimate an accrual, which evidence to keep
and how recurring accruals are set up. During the close, the preparer collects
the list of receipts without invoices from AP and the list of open purchase
orders from department budget owners, and prepares the accrual journal entry in
Ledgerly with the support attached.

## 8. Revenue

Revenue Accounting follows the revenue close procedures. The output handed to
the Accounting Manager is the billing reconciliation: Atlas CRM billing register
agreed to revenue in Ledgerly, with every difference explained. Product and
services revenue are shown separately because they are recognized on different
patterns; see the revenue recognition policy.

## 9. Journal entries during the close

Manual journal entries are prepared and approved under the journal entry policy
and the journal entry procedures. Two practical points for the close:

- Enter the entry in Ledgerly with the support attached before asking for
  approval. An entry without support is returned unapproved.
- Do not wait until the last close day to submit entries that need a senior
  approver. Approval queues are longest on the day before sign-off.

## 10. Balance sheet reconciliations other than cash

Non-cash balance sheet accounts are reconciled under the balance sheet
reconciliation policy, which sets their frequency and how small differences on
non-cash accounts are handled. Those rules do not apply to cash. Cash follows
its own policy.

## 11. Flux analysis

The flux analysis policy sets when an explanation is required and what counts
as an acceptable explanation. The flux analysis procedures describe how to pull
the comparison from Ledgerly and where to record explanations. Explanations are
written by the account owner named in the chart of accounts and reviewed by the
Accounting Manager.

## 12. Review, sign-off and period lock

The Accounting Manager assembles the close package: the trial balance, all
reconciliations with sign-offs, the accrual schedule, the revenue billing
reconciliation, the flux report with explanations, and the list of open items.

The Controller reviews the package. Anything that blocks sign-off, such as an
unreconciled cash account, is listed in the sign-off memo with its owner and
next step. The Controller then signs off and locks the period in Ledgerly. After
the lock, corrections follow the rule in the close calendar.

## 13. After the close

Within three business days after sign-off the Accounting Manager runs a short
close retrospective. The notes are saved with the period's close folder and
record what went well, what went wrong, and the actions agreed. Recurring
problems are raised with the Controller as candidate policy or procedure
changes.

## 14. Changing this handbook

Anyone on the team may propose a change. The Accounting Manager approves changes
to procedures. Changes to a policy need Controller approval and a new policy
revision. A draft policy has no effect until the Controller approves it and it
is published with a new revision number.
