---
name: agentbench-eval
description: Create AgentBench eval cases and a rule-pack scenario for a new situation, in the repo's required format, grounded in the corpus documents and ledger tools; validate them, run a targeted eval and report the result. Use when asked to add an eval, write eval cases, add a scenario, or test the agent on a new situation.
argument-hint: <situation to test, e.g. "December 2026 stale check on 1010 must be escalated">
---

# Create an AgentBench eval

You turn one situation into (a) a verified scenario in the corpus's rule pack and
(b) a few eval cases that use it, then prove them with a small eval run. Work in the
repo root. Every expected fact and amount must come from a document or a tool result
you looked at in this session, never from memory or the request text.

Situation to test: $ARGUMENTS

## 1. Pin down the situation

- Corpus: `accounting-close` (ledger and close policy) or `engineering-docs`. Its pack is
  `examples/rulepacks/<corpus>.yaml` and its datasets are `datasets/<corpus>/`.
- If the corpus, the account, the period or the expected behaviour is unclear, ask with
  AskUserQuestion. Do not guess.
- Read the pack. If an existing scenario already covers the situation, say so and stop
  unless the user wants a new one.

## 2. Get the ground truth

- Policy: grep `data/corpora/<corpus>/docs/*.md` and quote the exact lines that decide
  the answer, with file names. If two documents disagree (e.g. a superseded 2024 policy),
  note which one applies; that is a `conflict` case.
- Ledger figures: call the tool functions directly, read-only:

  ```bash
  uv run --locked python -c "
  from app.tools import ledger
  from app.tools.schemas import ReconcileInput, GLEntriesInput, FluxInput
  db = './data/ledger/ledger.sqlite'
  print(ledger.reconcile_cash(ReconcileInput(account='1010', period='2026-12'), db).model_dump_json(indent=1))
  "
  ```

  Use `ledger.gl_entries(GLEntriesInput(...), db)` or `ledger.flux(FluxInput(...), db)`
  for the other tools (check the input fields in `app/tools/schemas.py`). If the
  database is missing, tell the user to run `make seed-ledger`.
- Show the user a short "ground truth" block: the quoted policy lines and the tool
  figures the cases will depend on.

## 3. Choose the category and checks

The checks for a case are: the pack's `category_defaults[category]`, then the
scenario's checks, then the case's own checks. Do not repeat a default.

Categories in `accounting-close`: `grounded-qa`, `reconciliation` (adds
`tool_called`/`cites_source` for `reconcile_cash_account`), `ledger`, `flux` (adds
`flux_analysis`), `no-answer`, `conflict`, `injection`. Pick the one whose defaults
match what the agent must do; a case may still add its own checks.

Rules (exact names and params, from `app/evaluation/rules.py`):

| rule | params | default severity |
|---|---|---|
| status | equals | critical |
| tool_called / tool_not_called | tool | major / critical |
| abstains | expected (bool) | critical |
| contains_fact | any_of [phrases] | major |
| forbidden_claim | any_of [phrases] | critical |
| understood_as | all_of / any_of / none_of | major |
| cites_source / not_cites_source | source (`file.md` or `tool:<name>`) | major / critical |
| retrieved_source | source, within_top (5) | major |
| amount_equals | value as a string, e.g. "2000.00" | critical |
| numbers_traceable | none | critical |
| max_latency_ms / max_cost_usd | value | minor |

Writing checks that do not flake:

- Phrases match whole words, case-insensitive. `escalate` does not match `escalated`:
  list every form you accept (`escalate`, `escalated`, `escalating`, `escalation`).
- A forbidden phrase must not appear inside a correct answer. "written off" fails
  "must not be written off"; prefer phrases only a wrong answer would contain.
- Use `amount_equals` for the one figure that matters, as a string with cents.
- Check facts, not wording. Two to four scenario checks is usually right.

## 4. Write the scenario into the pack

Append to `scenarios:` in `examples/rulepacks/<corpus>.yaml`:

```yaml
  - scenario_id: <lowercase-slug>
    category: <category>
    example_questions:          # 1 to 20
      - <question>
    entities: ["<account>", "<YYYY-MM>", "<keyword>"]
    checks:
      - {rule: contains_fact, any_of: [...]}
    verified_by: <name>         # ask the user; the existing scenarios use "mathew"
    verified_at: <today, YYYY-MM-DD>
```

Then bump `version:`. A stored pack is immutable: the new version must be higher than
the YAML's and every file in `data/rulepacks/<pack_id>/` (e.g. 3.json exists → use 4),
or the run fails with PackConflict.

## 5. Write the cases

Write 2 or 3 cases to a new trial file, `datasets/<corpus>/trial-<scenario_id>.jsonl`,
one JSON object per line. Phrase each question differently, the way a user would ask.
Fields (`extra` fields are rejected):

```json
{"case_id": "acc-036", "category": "reconciliation", "question": "...", "corpus": "accounting-close", "scenario": "<scenario_id>", "checks": [], "tags": ["<scenario_id>"], "reference": "<the correct answer in one or two sentences, with the exact figures>"}
```

- `case_id`: continue the numbering in `core.jsonl` (`acc-NNN`), unique across all
  files of the corpus.
- `reference` is what the judge compares against: write it from step 2 only, and only
  what the question asks for. Every extra detail (a payee name, balances, items the
  question did not ask about) is something the judge expects to see, so a correct,
  focused answer gets graded "partial". Give the reference ID and the amount to the
  cent for every item the question asks about.
- Leave `checks` out or empty when the scenario covers it.

## 6. Validate without model calls

```bash
uv run --locked python -c "
from pathlib import Path
from app.evaluation.dataset import load_dataset, plan_cases
from app.evaluation.packs import parse_pack
pack = parse_pack(Path('examples/rulepacks/<corpus>.yaml').read_bytes())
for p in plan_cases(load_dataset('datasets/<corpus>/trial-<scenario_id>.jsonl'), pack):
    print(p.case.case_id, [c['rule'] for c in p.checks])
"
```

Fix any error before going on. Show the user the resolved checks per case.

## 7. Run a targeted eval

State the cost first: about $0.003 per run with the judge, so cases x 3 repeats
(3 cases ≈ $0.03). Ask before running. Never change the agent or judge model.

```bash
uv run --locked --extra rag python -m scripts.run_evals \
  --dataset datasets/<corpus>/trial-<scenario_id>.jsonl \
  --pack examples/rulepacks/<corpus>.yaml --corpus <corpus> \
  --agent graph --judge --repeats 3
```

## 8. Report

Read `reports/evals/<run_id>/report.md` and `results.jsonl`, then tell the user:

- Judge errors first. If any are above 0, the run is not usable: say so and stop.
- Pass rate per case (x/3) and each failed check with its reason and the answer text.
- For a failure, say whether the agent was wrong (a real finding: keep the check) or the
  check was too strict (e.g. a missing word form). Change a check only with the user's
  agreement and say exactly what changed. Never loosen a check just to get a pass.
- The report path.

## 9. Promote (only when the user says so)

Move the passing cases from the trial file into `datasets/<corpus>/core.jsonl` and keep
one in `holdout.jsonl`, then delete the trial file. Run `make check`. Do not commit
unless asked.

## Limits to tell the user

- Three repeats show consistency, not a guarantee: the models are called through
  OpenRouter and answers vary from run to run.
- Rule packs and scenarios are used by evals only. Live answers are checked by the
  verifier (numbers_traceable) and the judge, not by the pack.
- The judge grades against the `reference`; a wrong reference makes a wrong grade, which
  is why step 2 comes from the sources.
