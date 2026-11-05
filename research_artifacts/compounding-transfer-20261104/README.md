# Accumulated translation-memory transfer cohort

This study asks whether accumulating three independently evidence-curated
GEOS Fortran-to-JAX strategies reduces the effort needed for fresh translations
of other GEOS routines. The lessons originate in completed `mapn_tracer`,
`remap_z`, and `remap_2d` studies, in that order. The third lesson was staged
from a hash-verified accepted `remap_2d` trial before this cohort was frozen.
None of the three lessons is approved for ordinary agent guidance.

The evaluation tasks are `pert_ppm` (local limiter), `fill_gfs` (sequential
vertical correction), and `fv_tp_2d` (coupled directional transport). All have
independently compiled Fortran references, disjoint development/held-out
inputs, and task-specific physical checks. These tasks were investigated in
earlier studies; the present runs start without a JAX candidate but **are not
blind source selection**. The three entry points come from two GEOS source
files. This cohort tests cross-routine fresh-run transfer, not cross-model
generalization or a new-task discovery claim.

For each task, three randomized blocks contain five arms: baseline, neutral
guidance of comparable length, and memory snapshots containing the first one,
first two, or all three lessons. Every arm uses the same pinned GEOS source,
model, APL state-machine orchestration, two reviewer roles, candidate limit,
and independent acceptance checks. The candidate safety screen records a
hash-bound decision before isolated execution. Inference has no artificial
timeout; candidate execution is bounded to 3,600 wall and 1,800 CPU seconds.
The 45 arm/task/repeat combinations are registered before the first live
candidate. No results may be selected to alter task membership or stopping.

Held-out acceptance is primary. Compare calls, reported tokens, iterations,
and time only for matched accepted translations. Charge all three curator
calls and reported tokens in net memory accounting. A failed low-cost
translation is not an improvement. Show each task and repeat; do not infer a
compounding trend from a favorable aggregate if a single task drives it.
The old learning-task translation costs are reported separately because their
translations were completed before this follow-on study and would be common
to both an accumulating-memory and a no-memory workflow.

The [runner instructions](../../docs/COMPOUNDING_TRANSFER_STUDY.md) explain
how to reproduce and audit this cohort. Private live outputs contain generated
candidate code and oracle arrays and stay under `.geos-agent/`.

The completed [findings](FINDINGS.md) and [source-free summary](summary.json)
show that the expanded memory did not compound improvements. Candidate safety
and structured-output failures dominated the non-accepted trials; no lesson
is promoted from these results.
