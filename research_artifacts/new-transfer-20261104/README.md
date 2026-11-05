# New-routine accumulated-memory transfer study

This prospective study asks whether three staged strategies learned from
independently verified GEOS Fortran-to-JAX translations improve translation
of **different GEOS entry points**. It follows the completed
[accumulated-memory cohort](../compounding-transfer-20261104/FINDINGS.md),
which did not show compounding improvement. That earlier cohort remains
immutable; these runs use a changed prompt and a repairable safety screen.

The tasks are `ppm_limiters` and `steepz` from the pinned `fv_mapz.F90`, and
`copy_corners` from the pinned `tp_core.F90`. Each task starts from the Fortran
routine without a supplied JAX implementation. The functions were selected
before live results. `ppm_limiters` appeared as supporting source context in
earlier work, so this is a new **entry-point evaluation**, not a claim that all
source text was unseen. None of the three tasks was a lesson origin. This
tests within-GEOS transfer, not generalization to ECCO, ModelE, LIS, or ISSM.

Five arms are compared in three randomized blocks per task: no guidance,
length-matched neutral text, and accumulated snapshots with one, two, or
three staged lessons. All arms use the same pinned source, model, APL
Stateful-Orchestration dispatch, two reviewers, three-candidate limit, and
independent compiled-Fortran checks. Development and held-out input splits
are disjoint. The primary outcome is held-out acceptance by task and arm.
Calls, reported tokens, candidate iterations, and elapsed time are secondary
and are compared for matched accepted translations. The total cost of
curating all three lessons is included in net-effort accounting. Every
registered trial must run; a failed low-cost translation is not an efficiency
gain.

The deterministic AST screen writes a candidate-hash-bound decision before
isolated execution. A safety rejection never executes the candidate; its
specific reason now enters the ordinary development feedback sent to the
generating agent on the next attempt. This change addresses the dominant
pre-validation failure in the preceding cohort. An unresolved safety
rejection is still a failed trial. Inference has no artificial timeout;
candidate execution is capped at 3,600 wall and 1,800 CPU seconds.

The registration binds the Fortran source and upstream file hashes, input
splits, lesson files, APL revision, NOOA version, prompt, model settings,
and implementation hashes. It must be frozen before the first live call.
No outcome-dependent task, prompt, stopping, or evaluator changes are
allowed. Lessons remain staged and unapproved for ordinary GEOS use.

The [reproduction instructions](../../docs/NEW_TRANSFER_STUDY.md) distinguish
offline plumbing tests from live evidence. Candidate source, private oracle
arrays, and detailed call receipts remain under ignored `.geos-agent/`.

The completed [findings](FINDINGS.md) and [source-free summary](summary.json)
report 45/45 accepted translations across all arms. Accumulating the three
staged lessons did not improve acceptance or curation-inclusive effort.
