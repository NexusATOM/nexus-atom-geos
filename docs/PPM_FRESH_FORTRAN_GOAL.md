# From-source GEOS PPM translation with a Fortran performance goal

This prospective run starts with the SHA-256-pinned `model/tp_core.F90` extraction
of `xppm` and `yppm`. It supplies **no JAX candidate or seed**. APL's Stateful
Orchestration delegates the translation request; RepositoryAgent must produce a
new JAX implementation. ValidationAgent and AdversarialAgent review that
proposal, and independently compiled Fortran supplies the numerical oracle.
Development feedback may guide a second translation attempt; held-out results
never enter agent prompts.

After a valid baseline translation, the driver compares warmed resident-input
JAX with in-process `gfortran -O3` on the same CPU. Four order-balanced blocks
measure eight registered order-9 nested tiles. The **primary target** is a
Fortran/JAX ratio of at least 1.01 on every 512×128 float32/float64 x/y case
in every block. The 256×64 cases are reported separately, without affecting
promotion. The larger size was selected after earlier exploratory measurements;
this run does not erase that selection history or establish full-GEOS speed.
Compilation, process launch, JIT first call, and transfers are excluded from
the kernel comparison and must be reported separately for an end-to-end claim.

If the generated baseline already passes the numerical and performance gates,
it is retained and AccelerationAgent is not called. Otherwise PerformanceAgent
receives the measured baseline profile, and AccelerationAgent may propose up to
five revisions. Each new proposal faces development and independent profiling
case numerical checks before timing. Only a candidate that passes the primary
timing gate is promoted to held-out validation. A miss or exhausted budget is
recorded as a miss, not as a successful acceleration.

After APL records a terminal translation result, EvidenceCuratorAgent is a
separate APL delegate. It sees only the allowlisted, hash-verified
`optimization.json`, `validation.json`, and `development-profile.json` files.
It stages one advisory lesson for a later study; a person must review and
approve it before any future run can load it. Curation cannot change the
current result.

The [frozen registration](ppm-fresh-fortran-20261017a-registration.json) binds
the pinned source, numerical splits, timing tiles, software files, APL dispatch
adapter, model/runtime settings, 15-call ceiling, and the above decision rule.
This is a new study rather than an amendment to the earlier seeded 3× study.

The prepared launch command intentionally has **no `--seed-candidate`**:

```sh
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu ../.venv/bin/python \
  examples/research/nooa_trial.py \
  --manifest docs/ppm-fresh-fortran-20261017a-registration.json \
  --trial ppm-fresh-fortran-20261017a-ppm-combined-1 \
  --output /private/tmp/ppm-fresh-fortran-20261017a \
  --apl-checkout ../Stateful-Orchestration \
  --apl-demo ../nexus-atom/packages/nexus-atom-controller/examples/translation/apl_demo.py \
  --site-packages /private/tmp/atom-minimal-jax/site-packages \
  --runtime nooa --inspection-dir /private/tmp/ppm-fresh-fortran-inspections \
  --protected-path /absolute/path/to/NexusATOM
```

Each generated candidate requires a source-hash-bound inspection record before
execution. The trial output includes private APL source and numerical oracle
data and must stay outside the public repository. The registered run completed
on 17 October 2026. Both newly generated JAX candidates failed development
validation (416/1,368 and 402/1,368 cases), so the performance and held-out
stages were correctly skipped. Eight live model calls were recorded.
EvidenceCuratorAgent was delegated after the terminal result, but its
success-only evidence allowlist required an `optimization.json` file that
does not exist for a development failure; no lesson was staged. The public
evidence is in
[`research_artifacts/ppm-fresh-fortran-20261017a`](../research_artifacts/ppm-fresh-fortran-20261017a),
with an [interactive handoff view](ppm-fresh-fortran-20261017a-handoffs.html).
The private full run, including APL source snapshot and oracle arrays, remains
at `/private/tmp/ppm-fresh-fortran-20261017a-relaunch/live/ppm-fresh-fortran-20261017a-ppm-combined-1`.

Post-run diagnosis found that both candidates rounded unkinded Fortran
coefficients through float32 even for the float64 build. The oracle actually
uses `gfortran -fdefault-real-8 -fdefault-double-8` in that branch. A manual,
**post-hoc diagnostic copy** of candidate 2 changed only that conversion and
passed all 1,368 development cases; it is not an autonomous translation or a
registered trial outcome. A separate, outcome-informed follow-up is registered
in [`ppm-fresh-fortran-precision-20261017b-registration.json`](ppm-fresh-fortran-precision-20261017b-registration.json).
That intermediate follow-up was interrupted after five calls because its
driver omitted the registered Fortran profiler. The corrected, separately
registered [`20261017c` run](ppm-fresh-fortran-precision-20261017c-registration.json)
passed development and held-out checks, and its first AccelerationAgent
revision met the primary 512×128 CPU target at a minimum Fortran/JAX ratio
of 1.526 across four paired timing blocks. The smaller 256×64 cases remained
below parity. See the [public evidence and limitations](../research_artifacts/ppm-fresh-fortran-precision-20261017c/README.md),
[compact metrics](ppm-fresh-fortran-precision-20261017c-metrics.json) and
[interactive handoffs](ppm-fresh-fortran-precision-20261017c-handoffs.html).
For a new operator-led run and exact GEOS agent method map, follow the
[manual Fortran-to-JAX tutorial](PPM_FORTRAN_TO_JAX_MANUAL_TUTORIAL.md).
