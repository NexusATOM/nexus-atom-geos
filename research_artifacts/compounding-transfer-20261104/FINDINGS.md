# Outcome of the accumulated-memory transfer cohort

All **45 registered trials** reached a terminal state. The source-free,
hash-checked [summary](summary.json) contains every arm, task, repeat, held-out
receipt, guidance binding, call count, and reported token count. Three
EvidenceCuratorAgent calls used 132,427 reported tokens in total.

| Condition | `pert_ppm` | `fill_gfs` | `fv_tp_2d` | Total accepted |
|---|---:|---:|---:|---:|
| No guidance | 1/3 | 3/3 | 0/3 | 4/9 |
| Length-matched neutral | 3/3 | 3/3 | 0/3 | 6/9 |
| First lesson | 3/3 | 3/3 | 3/3 | 9/9 |
| First two lessons | 1/3 | 3/3 | 0/3 | 4/9 |
| All three lessons | 0/3 | 3/3 | 0/3 | 3/9 |

The [hash-bound safety audit](screen-audit.json) classifies all 19
non-accepted trials, which **did not reach numerical evaluation**. The
deterministic candidate safety screen rejected 12 for imports outside its
pure-JAX allowlist, four for `getattr` use outside its input-dtype exception,
and two for `with` statements. One additional trial failed NOOA structured
output validation before a candidate reached the screen. These are candidate
or communication failures, not demonstrated Fortran-to-JAX numerical
disagreements. Accepted trials passed their registered compiled-Fortran and
physical held-out checks.

The first staged lesson coincided with the highest acceptance across these
fresh runs, but adding the second and third lessons sharply reduced
acceptance. The controls and fixed registration make this a useful negative
result for the **naive accumulation** hypothesis. They do not isolate a
scientific mechanism: a common pre-validation failure mode dominates, there
are three repeats per task, and the task sources had appeared in earlier
studies. The study cannot support a claim that compounding knowledge was
achieved. The three lessons remain unapproved and must not be activated in
ordinary GEOS agent guidance.

A follow-on cohort should first align the generation instructions with the
deterministic safety screen and verify, on separately registered preflight
tasks, that a rejected candidate can receive actionable feedback and repair.
Then select genuinely new source tasks, pre-register the controls, and measure
acceptance and curator-inclusive effort. This cohort remains immutable; any
changed prompt or evaluator requires a new registration and fresh trials.
