# Registered translation experiments

These results test workflow benefits; acceptance alone does not establish specialist superiority.
Numerical cases are checks within a trial, not independent model trials.

## analysis

Analysis SHA-256: `0b19699761845ac40bed36d73e7c47c7d710ca6b931dfe69ece41399d1902561`

| Task | Workflow | Accepted / completed | Calls | Known tokens | Other outcomes |
|---|---|---:|---:|---:|---|
| fillz | one-shot | 1 / 2 | 2 | 35,595 | supervision_timeout |
| fillz | single-repair | 2 / 2 | 2 | 34,307 | None |
| fillz | self-review | 2 / 2 | 8 | 135,054 | None |
| fillz | multi-agent | 2 / 2 | 8 | 135,506 | None |
| ppm | one-shot | 0 / 2 | 2 | 73,124 | heldout_rejection, supervision_timeout |
| ppm | single-repair | 2 / 2 | 3 | 116,612 | None |
| ppm | self-review | 2 / 2 | 8 | 297,516 | None |
| ppm | multi-agent | 2 / 2 | 12 | 458,086 | None |

Matched team versus self-review: 0 wins, 0 losses, 4 ties in 4 completed task/repeat blocks.

Exploratory related-FV3-task sample. Pairing is by task/repeat, not a shared model seed. Missing trials are excluded explicitly. Completed supervision failures remain in workflow completion counts, separately classified; they are not numerical failures. The exact paired calculation treats blocks as independent and does not establish generalization across GEOS algorithms. No favorable stopping or retrospective trial exclusion.

## analysis

Analysis SHA-256: `d9be3f5443018b724a05591e9cca6a5024235f060a14cb5d0f25d2f461a5dea5`

| Task | Workflow | Accepted / completed | Calls | Known tokens | Other outcomes |
|---|---|---:|---:|---:|---|
| pert_ppm | one-shot | 1 / 1 | 1 | 31,857 | None |
| pert_ppm | single-repair | 1 / 1 | 1 | 31,436 | None |
| pert_ppm | self-review | 1 / 1 | 4 | 126,126 | None |
| pert_ppm | multi-agent | 1 / 1 | 4 | 126,755 | None |
| fill_gfs | one-shot | 1 / 1 | 1 | 15,656 | None |
| fill_gfs | single-repair | 1 / 1 | 1 | 14,908 | None |
| fill_gfs | self-review | 1 / 1 | 4 | 61,420 | None |
| fill_gfs | multi-agent | 1 / 1 | 4 | 60,943 | None |
| fv_tp_2d | one-shot | 0 / 1 | 1 | 34,323 | candidate_execution_failure |
| fv_tp_2d | single-repair | 1 / 1 | 2 | 68,698 | None |
| fv_tp_2d | self-review | 1 / 1 | 4 | 135,711 | None |
| fv_tp_2d | multi-agent | 1 / 1 | 4 | 135,350 | None |

Matched team versus self-review: 0 wins, 0 losses, 3 ties in 3 completed task/repeat blocks.

Exploratory related-FV3-task sample. Pairing is by task/repeat, not a shared model seed. Missing trials are excluded explicitly. Completed supervision failures remain in workflow completion counts, separately classified; they are not numerical failures. The exact paired calculation treats blocks as independent and does not establish generalization across GEOS algorithms. No favorable stopping or retrospective trial exclusion.

## Interpretation boundaries

- Report supervision timeouts separately from numerical rejection; retain both in operational completion counts.
- Delayed numerical audits are supplemental and cannot replace registered outcomes.
- Token and call counts describe inference effort. Trial wall time includes supervision and evaluation, not kernel acceleration.
- The specialist arm uses generation/revision plus validation and adversarial review, not every available GEOS role.
- Related FV3 entrypoints do not establish transfer to ECCO, ModelE or LIS.
- One requested model alias is studied; model-independent interfaces do not constitute a cross-model evaluation.
- No full-model science certification, GPU speedup, new physics or state-of-the-art superiority follows from these results.
