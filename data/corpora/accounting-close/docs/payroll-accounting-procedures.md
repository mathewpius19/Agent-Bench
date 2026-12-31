# Payroll accounting procedures

Status: active
Revision: close-v2
Owner: Accounting Manager

## Overview

Payroll is run by PayStream. The Payroll Specialist enters changes and approves
each pay run in PayStream; PayStream then debits the payroll bank account by
ACH and pays employees, tax authorities and benefit providers. Accounting
records payroll in Ledgerly from the PayStream registers and reconciles the
payroll bank account and the payroll liability accounts.

## Pay runs

Employees are paid semi-monthly. PayStream splits each pay run into several ACH
batches: net pay, federal and state taxes, and benefits. Each batch debits the
payroll bank account separately, usually on or a day or two after the pay date.
The ledger records each batch from the register on the pay date, so the bank
posting date can be a day or two later than the ledger date.

Off-cycle runs, such as a correction or a final paycheck, are separate pay runs
with their own register and their own ACH batch.

## Recording payroll

1. The Payroll Specialist sends the register for each pay run to accounting on
   the pay date.
2. The Staff Accountant records the gross pay, employer taxes and benefits by
   department, and the payroll liabilities.
3. When PayStream debits the payroll account, the batch is recorded against the
   payroll liability, using the batch reference from the register, which starts
   with PAY.
4. The Senior Accountant approves the payroll entries under the journal entry
   policy.

## Funding

The payroll bank account is funded from the operating account under the
treasury cash management procedures. Funding transfers start with TRF in the
ledger reference. The payroll account receives no customer deposits and makes
no vendor payments.

## Month-end

- The payroll bank account is reconciled under the cash reconciliation policy,
  like any other cash account. Batches recorded in the ledger but not yet debited
  by the bank are the usual reconciling items.
- The payroll liability accounts are reconciled under the balance sheet
  reconciliation policy and are always high risk.
- Accrued wages for days worked but not yet paid at month end are recorded as
  an accrual.

## Questions about pay

Accounting does not answer employees' questions about their own pay or
deductions. Those go to the Payroll Specialist.
