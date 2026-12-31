# FinSys implementation plan

Status: active
Revision: proj-v2
Owner: Controller (project sponsor)
Project lead: Marcus Lee, Senior Accountant
Implementation partner: FinSys implementation contractor (fixed fee, see the contractor services policy)

## Goal

Move bank and balance sheet reconciliations, close task tracking and
reconciliation sign-off from workbooks and the close tracker into FinSys, so that
matching, aging and escalation are automatic and every sign-off is recorded in
one place.

## Scope

In scope: both US bank accounts, all US high-risk balance sheet accounts, the
close checklist, and reconciliation sign-off.
Out of scope for this phase: the Canadian subsidiary, flux analysis (stays in
Ledgerly), and journal entries (stay in Ledgerly).

## Timeline

| Phase | Months | Work |
|---|---|---|
| 1. Design and build | November to December 2026 | Account mapping from Ledgerly, bank activity import from First Harbor Online, matching rules, reconciliation templates, user roles |
| 2. Parallel run | January to February 2027 | The December 2026 and January 2027 closes are reconciled in both the workbooks and FinSys; differences are investigated |
| 3. Cutover | March 2027 | Training, final fixes, sign-off by the Controller to go live |
| Go-live | First live close: March 2027, performed in April 2027 | Workbooks retired for in-scope accounts |

The implementation contractor's fixed monthly fee runs for the five months from
November 2026 to March 2027.

## How FinSys will handle cash

- Bank activity is imported daily from First Harbor Online.
- Ledger activity is imported from Ledgerly nightly.
- Matching rules match ledger and bank lines by amount and reference, allowing for
  a posting-date difference of up to five days.
- Unmatched items are classified by the preparer into the reconciling item types
  the cash reconciliation policy allows. FinSys will not let a preparer certify a
  cash reconciliation with an unexplained difference.
- Outstanding items are aged automatically and flagged when they reach the
  stale-item limit configured from the policy.

## Risks

- Bank import format changes from First Harbor could break matching. Mitigation:
  Treasury tells the project of any bank notice about file formats.
- The parallel run doubles reconciliation work for two closes. Mitigation: the
  contractor prepares the FinSys side during the parallel run.
- Policy changes during the project, such as a new stale-item limit, must be
  configured before go-live.

## Decisions log

- 2026-11-10: Flux analysis stays in Ledgerly for this phase.
- 2026-12-11: Any change to the stale-item limit waits until after go-live (see
  the November close retrospective).
