# Does specialist review help as translation becomes more coupled?

The `fv3-complexity-v1` extension tests this hypothesis rather than assuming it.
It adds three FV3 entrypoints to the separately registered 16-trial PPM/fillz
comparison. Selection happened after viewing early comparison outcomes, but the
extension's tasks, inputs, tolerances, workflow arms and execution order were
frozen before generating any extension candidate.

## Design

| Task | Prospectively assigned complexity | Development / held-out cases | Independent checks |
|---|---|---:|---|
| `pert_ppm` | Local, elementwise limiter | 16 / 16 | Nonpositive-cell flattening, flat-field preservation, opposite-signed standard perturbations |
| `fill_gfs` | Sequential vertical transfers | 20 / 20 | Pressure-weighted column mass conservation, including insufficient-mass cases |
| `fv_tp_2d` | Coupled two-dimensional transport | 128 / 128 | Periodic flux continuity, global mass conservation, constant-field preservation |

Both float32 and float64 are included. Held-out inputs use different sizes and
random seeds; coupled transport also changes flow directions. Original Fortran
routine bodies are extracted unchanged from the pinned upstream sources. The
coupled driver supplies geometry types and an unreachable damping guard that
raises an error if called. It does not silently replace damping with a no-op.

The coupled scope is **periodic uniform Cartesian geometry, nested=true,
grid_type=3, no damping, orders 1/5/8/10**, with both optional mass-flux branches.
It is not a full cubed-sphere or coupled GEOS integration. These are related FV3
routines, not three independent models or new physical parameterizations.

Each task has four arms: one-shot, single-agent numerical repair, two general
self-reviews plus revision, and validation/adversarial specialist reviews plus
revision. The last two have identical four-call round structure and two-candidate
ceilings. The specialist arm invokes RepositoryAgent for generation/revision,
ValidationAgent for specialist review, and AdversarialAgent for independent
challenge. It does not invoke all seven available GEOS roles. All use the same NOOA client, model, compiler context and numerical
inputs. One repetition per task/arm gives **12 new trials**, with an upper bound
of **96 physical inference calls**. Actual call and token use must be reported.
This exploratory extension cannot establish a statistically reliable complexity
interaction or state-of-the-art superiority on its own.

## Execution and reproducibility

The immutable registration is [complexity-v1-registration.json](complexity-v1-registration.json).
`examples/research/complexity_trial.py` verifies its source/evaluator/role hashes
before dispatching through the pinned State Machine Structured Agents runner.
NOOA retains model-independent role interfaces; the experiment chooses one
fixed native inference transport without API fallback.

Run `examples/research/run_campaign.py --help` for required checkout, runtime,
output and protected-path arguments. The campaign runs in frozen order and
retains existing terminal trials; it never replays a started trial. A supervisor
must inspect each exact candidate and record a hash-bound decision within 600
seconds, inside the common 1800-second overall deadline. This gate authorizes
isolated execution only. It does not supply correctness feedback or modify code.

The older comparison retains its original 120-second inspection gate. Missed
inspection deadlines are supervision failures and must not be described as
numerical failures or evidence that an agent architecture is worse.

Use `examples/research/export_trial.py` to export allowlisted evidence. Never
publish raw trial trees containing private orchestration source or oracle data.
Use `examples/research/analyze_comparison.py` for integrity-checked descriptive
results. Report all trials, including supervision, transport and numerical
failures. Do not stop because results favor one hypothesis.

## Qualification before live inference

Seven tests verify disjoint input shapes, exact source extraction, both-precision
reference execution, invariant checks, and deliberately corrupted outputs.
Independent invariants also reject selected corruptions even when the supplied
reference is corrupted identically. A separate scripted NOOA negative-control
run exercises orchestration and isolated candidate rejection; it is not counted
as a live experiment. Kernel invariants complement numerical equivalence; they
do not certify full-model climate, hydrology or energy budgets.

## Delayed inspection audit

`examples/research/audit_delayed_candidate.py` can evaluate an unchanged candidate
from a completed inspection-timeout trial after explicit source inspection. It
makes zero inference calls and writes a separate post-hoc record. Such results
must never overwrite the frozen trial outcome or be pooled into its primary
completion rate. They distinguish candidate correctness from supervisor latency.

## Supplemental mechanism audits

Two audits use no new inference and do not replace registered trial outcomes:

- `audit_transport_arithmetic.py` changes only two arithmetic expressions in a
  copy of an accepted transport candidate. It compares source-order and factored
  forms on both frozen splits. This is a controlled, explicitly authored mutation,
  not a model-generated candidate or evidence of new physics.
- `audit_review_effect.py` replays the exact initial and revised source from the
  first candidate round of **all six** reviewed extension trials. Selection is
  fixed regardless of outcomes, including both self-review and specialist-team
  arms. This tests whether the observed revision changed correctness, without
  pretending that independent trials shared an initial candidate or model seed.

Per-task source contexts differ in length. Resource comparisons should primarily
be made within a task; context volume is not itself a measure of algorithmic
complexity. Failed candidate execution is distinct from transport or agent
communication failure. The frozen backend retries numerical rejections, but an
exception during candidate execution currently terminates the trial; runtime-error
repair is a framework improvement to qualify separately, not retrofit into these
registered outcomes.
