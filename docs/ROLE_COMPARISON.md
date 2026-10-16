# Prospective comparison of translation workflows

The hypothesis is that specialized multi-agent review improves verified translation
relative to a single translator. Superiority is an outcome to test, not an acceptance
condition for the experiment. All registered outcomes, including ties and failures,
will be retained. Earlier studies and their failures remain unchanged.

The frozen `role-comparison-v2-registration.json` defines 16 trials: two algorithms
(PPM and fillz), four arms, two repetitions. Complete blocks use a fixed shuffled
order (seed 20261008). The trial, not each numerical array case, is the experimental
unit. These two routines are an initial comparison, not a representative GEOS sample.

| Arm | Workflow | Candidate limit |
|---|---|---|
| one-shot | Generate, then evaluate | 1 |
| single-repair | Generate; repair using development failures if necessary | 2 |
| self-review | Generate, two independent repository-role critiques, revise, evaluate | 2 |
| multi-agent | Generate, validation critique, adversarial critique, revise, evaluate | 2 |

Self-review and multi-agent have the same four-call round topology and fresh
conversation boundaries; only critique roles differ. Self-review is a single-role
control, not a continuously stateful autonomous coding session. Both can perform
one further round after development failure. All arms use the same model, precision
context, input splits, evaluator, eight-call ceiling and 1,800-second wall ceiling.
Each physical inference call has a 600-second ceiling. Actual calls/tokens/time are
reported, rather than assumed equal. No hard token ceiling is claimed.

The primary comparison is held-out acceptance of multi-agent versus self-review,
reported separately per algorithm. Secondary comparisons distinguish numerical
repair availability (single-repair versus one-shot) from the overall multi-agent
workflow (multi-agent versus single-repair). Report effect sizes and all failures;
with two repetitions per cell, do not infer broad statistical superiority. More
independent algorithms and repetitions are required for general claims.

The new transport supplies the actual NOOA response schema to inference instead
of hiding the typed object in a JSON string. NOOA still validates the returned
object; no string/list coercion or silent source correction is permitted. All
physical attempts consume the recorded allowance. Original Fortran compiler
precision switches are supplied equally to every arm. These changes mean the
old and new studies are not a controlled before/after experiment.

Only development failure flags and bounded failed-case IDs can reach repair.
Held-out outputs remain unavailable to every model role. A supervising assistant
inspects exact candidate bytes before isolated execution; it never edits a candidate.
Acceptance comes from the frozen numerical evaluator, including mass checks for
fillz. State Machine Structured Agents dispatches the capability through the pinned
local Stateful-Orchestration implementation. Coordinator decisions are scripted;
this experiment tests translation workflows, not autonomous project planning.

Run `examples/research/comparison_trial.py --help` for the per-trial runner. A started
live trial cannot be overwritten or automatically retried. Use the existing
`export_trial.py` to publish only selected evidence; the private run tree contains
oracle arrays and APL material and must not be published. No paid API fallback,
Discover access, or CUDA execution is part of this study.

The v1 registration was superseded before any live inference: offline preflight
found the request contract still capped wall time at 600 seconds. That failed
offline receipt remains private, and the v1 manifest is retained for provenance.
V2 raises the component bound to 1,800 seconds and binds its contract hash.
