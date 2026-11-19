# Judge guides

The eval judge grades every answer against its team's guide: `<team>/team.md`,
where the team is the corpus name. A guide says what a good answer looks like
for that team. The judge code is the same for every team; only this file changes.

## How a guide grows

1. The judge grades an eval run. Runs where the judge and the deterministic rules
   disagree are listed in the report.
2. A reviewer looks at each disagreement. If the judge was wrong, or a new kind of
   mistake shows up, they write a lesson: the case, what went wrong, the rule.
3. The team manager approves it and it is added under "Lessons (approved)".
4. The next eval run records the guide's new hash, so scores before and after the
   change are never compared as if nothing changed.
