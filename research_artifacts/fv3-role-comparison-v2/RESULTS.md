# Registered translation experiments

These results test workflow benefits; acceptance alone does not establish specialist superiority.
Numerical cases are checks within a trial, not independent model trials.

## analysis

Analysis SHA-256: `0b19699761845ac40bed36d73e7c47c7d710ca6b931dfe69ece41399d1902561`

| Task | Workflow | Accepted / completed | Calls | Known tokens | Other outcomes |
|---|---|---:|---:|---:|---|
| ppm | one-shot | 0 / 2 | 2 | 73,124 | heldout_rejection, supervision_timeout |
| ppm | single-repair | 2 / 2 | 3 | 116,612 | None |
| ppm | self-review | 2 / 2 | 8 | 297,516 | None |
| ppm | multi-agent | 2 / 2 | 12 | 458,086 | None |
| fillz | one-shot | 1 / 2 | 2 | 35,595 | supervision_timeout |
| fillz | single-repair | 2 / 2 | 2 | 34,307 | None |
| fillz | self-review | 2 / 2 | 8 | 135,054 | None |
| fillz | multi-agent | 2 / 2 | 8 | 135,506 | None |

Matched team versus self-review: 0 wins, 0 losses, 4 ties in 4 completed task/repeat blocks.

Exploratory related-FV3-task sample. Pairing is by task/repeat, not a shared model seed. Missing trials are excluded explicitly. Completed supervision failures remain in workflow completion counts, separately classified; they are not numerical failures. The exact paired calculation treats blocks as independent and does not establish generalization across GEOS algorithms. No favorable stopping or retrospective trial exclusion.

## Interpretation boundaries

- Report supervision timeouts separately from numerical rejection; retain both in operational completion counts.
- Delayed numerical audits are supplemental and cannot replace registered outcomes.
- Token and call counts describe inference effort. Trial wall time includes supervision and evaluation, not kernel acceleration.
- The specialist arm uses generation/revision plus validation and adversarial review, not every available GEOS role.
- Related FV3 entrypoints do not establish transfer to ECCO, ModelE or LIS.
- No full-model science certification, GPU speedup, new physics or state-of-the-art superiority follows from these results.
