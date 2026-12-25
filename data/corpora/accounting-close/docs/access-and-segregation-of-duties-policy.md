# System access and segregation of duties policy

Status: active
Revision: it-fin-v2
Owner: Controller
Administered by: IT Systems Administrator

## Principle

No one person should be able to start a transaction, approve it, record it and
reconcile it. Finance system access is granted by role, and roles are set up so
that incompatible duties sit with different people.

## Roles in Ledgerly

| Role | Can | Cannot |
|---|---|---|
| Preparer | Create journal entries, attach support, run reports | Approve entries, lock periods |
| Approver | Approve entries routed to them | Approve an entry they prepared |
| AP clerk | Enter invoices, prepare payment runs | Post journal entries, change vendor bank details |
| AP Lead | Approve invoices within limits, approve vendor master changes | Post journal entries |
| Controller | Lock and reopen periods, approve entries | Change user roles |
| Administrator | Create users, change roles | Post or approve any entry |
| Read-only | View reports | Change anything |

Treasury, Payroll and FP&A staff have read-only Ledgerly access.

## Incompatible duties

- Preparing and approving the same journal entry.
- Entering an invoice and approving payment of it.
- Changing vendor bank details and approving the change.
- Creating payments at the bank and recording cash in the ledger.
- Administering Ledgerly users and posting entries.

Where the team is too small to separate two duties, the Controller documents a
compensating review, such as a monthly review of all entries posted by that
person.

## Requesting access

Access is requested through an IT ticket with the manager's approval and the
role needed. The IT Systems Administrator grants it and records the ticket
number. Access is never shared, and passwords are never sent by email.

## Removing access

Access is removed on the employee's last day, or the day their role changes if
the new role does not need it. Contractors lose access on their statement of
work end date.

## Review

The Controller reviews all Ledgerly users and roles every quarter, as described
in control C-ACC-01. The review covers people who left, people who changed role,
and any user holding two incompatible roles.
