# Outcome-informed GEOS PPM Fortran-parity follow-up

This directory is the allowlisted public export of the registered
`ppm-fresh-fortran-precision-20261017c-ppm-combined-1` run. It begins with
pinned GEOS `tp_core.F90` and **no JAX candidate seed**. The prompt explicitly
includes the Fortran float64 compiler flags after a separate failed trial
revealed a precision misunderstanding. It is an outcome-informed follow-up,
not an independent replicate.

The APL Stateful Orchestration checkout at `69623c4e7acaddea2e0f2db56873bf3bd81d621a`
delegated the request using a scripted coordinator. Live NOOA inference ran
RepositoryAgent, ValidationAgent, AdversarialAgent, PerformanceAgent,
AccelerationAgent and a post-run EvidenceCuratorAgent. The latter staged an
unapproved, cited lesson; it did not modify this trial or any agent prompt.

| Check | Recorded outcome |
|---|---:|
| Generated baseline development | 1,368/1,368 pass |
| Acceleration revision development | 1,368/1,368 pass |
| Acceleration revision held-out | 1,368/1,368 pass |
| Maximum held-out absolute error | 2.3842 × 10⁻⁷ |
| Baseline minimum Fortran/JAX ratio, 512×128 | 0.334 |
| Revision minimum Fortran/JAX ratio, 512×128 | **1.526** |
| Registered primary requirement | ≥1.01 in each of four paired blocks |
| Revision ratio range, 256×64 diagnostic | 0.326–0.675 |
| Physical inference calls / reported tokens | 7 / 254,748 |
| Whole workflow including inspection | 449.6 s |

Ratios above one mean JAX is faster than compiled Fortran. The primary gate is
the **minimum over four 512×128 cases and four order-balanced blocks**, not a
selected median. The smaller diagnostic tiles remained slower. Measurements
are warmed, synchronized, resident-input CPU component timings and exclude
compilation, process launch, transfer and full GEOS integration. They do not
establish GPU, end-to-end model, or cross-model performance. Numerical checks
compare with the pinned Fortran implementation, not an independent physics
theory or climate simulation.

The [summary](summary.json) contains call accounting and artifact hashes.
`development-profile.json`, `performance-comparison-1.json`,
`optimization.json` and `validation.json` contain the measured decision path;
`curation/staged-lesson.json` records the unapproved lesson. Exact requests,
responses, candidate files and inspection records remain here. The compact
[metrics table](../../docs/ppm-fresh-fortran-precision-20261017c-metrics.json)
is derived by `examples/research/summarize_fortran_goal.py`, and the
[interactive handoff view](../../docs/ppm-fresh-fortran-precision-20261017c-handoffs.html)
names the agents that actually ran. The private full output, which also
contains APL source and numerical oracle arrays, is outside this repository.

The preceding [`20261017a` trial](../ppm-fresh-fortran-20261017a/) failed
development validation in both allowed attempts. An intermediate `20261017b`
run was interrupted after a dispatch bug omitted the Fortran profiler; it is
excluded from performance results. Neither outcome was rewritten as a pass.
