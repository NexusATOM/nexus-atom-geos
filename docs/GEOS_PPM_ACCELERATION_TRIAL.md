# APL-orchestrated GEOS PPM translation and acceleration trial

This is a fresh, model-generated translation of the pinned GEOS FV3 `xppm`
and `yppm` routines to JAX CPU. The initial APL request named acceleration as
an objective. RepositoryAgent generated and revised a complete candidate after
ValidationAgent and AdversarialAgent critiques. After the first candidate
passed the development split, AccelerationAgent returned a distinct JAX
module. The same development evaluator checked it before the final held-out
evaluation. APL's scripted coordinator retained the request, result, artifact
hashes and terminal state; NOOA carried all five agent calls. No APL source or
oracle arrays are published here.

The [frozen trial registration](ppm-optimization-20261017a-registration.json)
sets the source, roles, objective, numerical splits, call ceiling and runner
hashes. The [verified metrics](ppm-optimization-20261017a-metrics.json),
[interactive handoffs](ppm-optimization-20261017a-handoffs.html), and
[public artifact export](../research_artifacts/ppm-optimization-20261017a/summary.json)
give a reproducible account of this one run. The full raw trial, including
private APL material and reference arrays, is preserved locally at
`../../private-trials/ppm-optimization-20261017a/` outside every Git repository.

## Observed outcome

| Stage | Recorded outcome |
|---|---:|
| Model calls | 5: generation, two critiques, revision, acceleration |
| Initial translated candidate | 1,368 / 1,368 development cases passed |
| Accelerated proposal | distinct source hash; 1,368 / 1,368 development cases passed |
| Final candidate | 1,368 / 1,368 held-out cases passed |
| Maximum held-out error | float32 `2.384185791015625e-7`; float64 `4.440892098500626e-16` |
| Reported tokens | 195,196 input plus output |
| Total workflow time | 324.4 seconds, including source inspection and evaluations |

The registration hashes the original Fortran, which is still the compiled
numerical reference. Both generated candidates and their review records are
retained. Each candidate was statically inspected with a source-hash-bound
record before execution. Those records are Codex assistant inspections, **not
independent human reviews**. The evaluator, not an agent's assertion, awarded
development and held-out acceptance. Acceptance applies to the registered
full-tile routines and cases, not `fv_tp_2d` integration or GEOS science
certification.

## Matched CPU timing

The earlier 7.5 µs JAX and 3.08 ms Fortran numbers had incompatible timing
scopes. This trial instead times the original compiled Fortran routines with
resident arrays *inside one process*, and the JAX `compute` function with
resident CPU device arrays and synchronized completion. Compilation, process
launch, input parsing and the JAX first call are excluded from the steady
medians. Both axes, both precisions, order 9, nested mode and smooth fields
were tested on 32×8 and 64×16 tiles. The Fortran benchmark uses `-O3`, no
fast math and no FMA contraction; its exact command is recorded for each run.

The initial two benchmark runs disagreed about whether AccelerationAgent's
proposal helped. We therefore froze a separate
[balanced timing protocol](ppm-optimization-20261017a-benchmark-registration.json)
and alternated candidate order in six zero-model-call runs. The median of the
six run-level geometric-mean baseline/optimized ratios is **1.03×**, with a
run-level range of **0.95–1.12×**. This is not a dependable optimization gain.
Across those small tiles the optimized JAX kernel is approximately 5–11×
slower than in-process Fortran; the exact per-case and per-run numbers, JAX
sample arrays, compiler commands, and checksums are retained in the
[benchmark evidence](../research_artifacts/ppm-optimization-20261017a/benchmark/summary.json).
The checked public JAX API includes input validation and transfer, so it is
excluded from this kernel-only comparison. First-call JAX times are recorded
separately. These local CPU cases cannot establish GPU or full-model speed.

This result makes a useful methodological point for ATOM-Translate: the
orchestration can request, generate, inspect and numerically qualify an
optimization, while measured performance can still reject a speedup claim.
Future workflows should retain the numerically accepted baseline unless a
separately measured performance gate shows an improvement on representative
inputs. A PerformanceAgent can diagnose that measurement before another
versioned acceleration attempt; this registered trial did not invoke that
role.

## Reproduce and inspect

The existing [PPM orchestration tutorial](GEOS_PPM_ORCHESTRATION_TUTORIAL.md)
describes the required isolated JAX environment and inspection records. The
registration here used a 1,800-second ceiling, nine reserved model calls, the
`gpt-6-sol` requested alias through NOOA/Codex, and no paid API fallback. A
fresh run must use a **new study ID, registration and output directory**; do
not rerun a started trial or replace these results.

To regenerate the paper metrics and visualization from the archived public
export without model calls:

```sh
../.venv/bin/python examples/ppm/tutorial_metrics.py \
  --manifest docs/ppm-optimization-20261017a-registration.json \
  --export research_artifacts/ppm-optimization-20261017a \
  --output /tmp/ppm-optimization-metrics.json
../.venv/bin/python examples/ppm/visualize_orchestration.py \
  --export research_artifacts/ppm-optimization-20261017a \
  --json /tmp/ppm-optimization-handoffs.json \
  --html /tmp/ppm-optimization-handoffs.html
```

The viewer displays logical handoff order, not invented per-message timestamps.
Public agent requests and responses preserve their original bytes and hashes.
The APL report shown in the committed visualization is only a verified,
path-free projection of the private raw report. The complete original logs
must remain local because the APL export and numerical oracle arrays are not
publication artifacts.
