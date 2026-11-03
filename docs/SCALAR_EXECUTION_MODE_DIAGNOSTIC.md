# Why the scalar-profile JAX candidates disagreed with Fortran

The registered `scalar_profile` transfer study found that five of eight
fresh translations exhausted their candidate budgets. Several first
candidates missed the same order-10 step profiles. This document describes a
**post-hoc** diagnostic of that observation. It does not turn a rejected
registered trial into an accepted one or demonstrate that a curated lesson
helped a new task.

We retained two safety-screened candidate sources: the first baseline
candidate, which passed 54 development and 54 held-out Fortran comparisons,
and the first strategy-guided candidate, which failed development checks.
Each source was evaluated against the same independently compiled Fortran
with only its JAX execution mode changed:

| Saved candidate | Execution mode | Development | Held-out |
| --- | --- | ---: | ---: |
| Baseline source | Eager | 54/54 | 54/54 |
| Same baseline source | Wrapped in `jax.jit` | 50/54 | 48/54 |
| Guided source | Original JIT mode | 50/54 | 48/54 |
| Same guided source | `jax_disable_jit=True` | 54/54 | 54/54 |

The failed development cases were the four registered order-10 step cases;
the failed held-out cases were the six order-10 step cases. Both JIT variants
had the same maximum absolute errors, 2.260279 on development and 1.099453
on held-out. The source-preserving mode toggles added no model calls or
manual algorithm repair. The public
[`execution-mode-diagnostic.json`](../research_artifacts/scalar-learning-unbounded-20261103/execution-mode-diagnostic.json)
records candidate, case, report, and wrapper hashes without publishing the
candidate code, oracle arrays, or model requests.

This establishes **execution-mode sensitivity** for these two candidates and
the tested cases. It does not identify the exact compiler operation that
changes the result; fused arithmetic, rounding, and branch thresholds remain
hypotheses requiring narrower instrumentation. It also does not imply that
eager JAX is fast enough for production. The practical translation lesson to
test next is to validate the *compiled execution path* against Fortran,
including threshold-sensitive cases, before making a performance claim.

To reproduce the matrix with a private copy of the registered run tree:

```sh
PYTHONPATH=src ../.venv/bin/python \
  examples/research/run_scalar_execution_mode_diagnostic.py \
  --registration research_artifacts/scalar-learning-unbounded-20261103/registration.json \
  --campaign .geos-agent/scalar-learning-unbounded-live \
  --site-packages ../.venv/lib/python3.13/site-packages \
  --output .geos-agent/scalar-execution-mode-matrix-replay \
  --summary .geos-agent/scalar-execution-mode-matrix-replay-summary.json
```

The command performs eight isolated, no-model evaluations, refuses to reuse
an output directory, and compares both modes against compiled Fortran on the
frozen development and held-out splits. The first run's private source and
oracle files remain under `.geos-agent/`; only the source-free summary is
committed. macOS must permit its `sandbox-exec` subprocess for candidate
evaluation. A new candidate or model version requires a new study rather
than editing these results.
