# Prospective transfer to GEOS `scalar_profile`

This tutorial reproduces the registered test of whether a strategy proposed
by `EvidenceCuratorAgent` helps translate a different GEOS routine. The
strategy came from independently evaluated `cs_profile` work. It asks the
generator to trace predicate inputs, value snapshots, and branch precedence
before implementing the source in JAX. It is staged evidence, **not** an
approved change to the ordinary GEOS agents.

The new target is the pinned `scalar_profile` routine and its required
`cs_limiters` helper in `fv_mapz.F90`. It is distinct from the lesson-origin
routine but in the same source file and model family. Every arm starts from
the Fortran source with no JAX seed. This is a within-family transfer study,
not evidence of transfer to another Earth system model.

## What is held fixed

The frozen registration in
`research_artifacts/scalar-learning-unbounded-20261103/registration.json`
specifies the source and code hashes, lesson and control texts, APL dispatch,
model settings, order, case splits, and resource policy. There are two
randomized blocks, each with four independent trials:

| Arm | Added guidance to the generating role |
| --- | --- |
| Baseline | None |
| Neutral | Extra instructions without numerical advice |
| Strategy | The staged, source-grounded curator strategy |
| Negative | A deliberately wrong local-only/late-positivity idea |

The negative text is an authored experimental control, not an agent lesson.
All four arms use the same subscription-backed model through NOOA, the same
APL state machine and GEOS roles, three candidate attempts, at most 12
physical inference calls, and the same validation policy. A generated
candidate must pass a deterministic, hash-bound safety screen before its
isolated evaluation. The screen checks executable-code safety, not scientific
correctness.

`wall_seconds: null` means the experiment, inference, and inspection steps
have no elapsed-time deadline. The candidate sandbox retains execution
resource guards so a hung generated program is reported as an execution
outcome. Transport interruption or operator cancellation does not count as a
scientific rejection. Do not pool the earlier finite-deadline pilot with this
amended registration.

## Independent acceptance and measurements

`scalar_profile` is compiled from the pinned Fortran source separately for
float32 and float64. The 54 development and 54 disjoint held-out cases span
three variable modes, three order branches, and constant, smooth, and step
profiles. Candidate outputs are compared elementwise to compiled Fortran
with registered precision tolerances. Separate checks cover unchanged layer
means, constant columns, and reconstruction cell means. This is
routine-level numerical validation; it does not establish full-GEOS
scientific equivalence.

The primary endpoint is held-out acceptance. For matched accepted trials,
compare candidate iterations, physical inference calls, reported tokens, and
elapsed time. A strategy-versus-baseline improvement that neutral guidance
also achieves cannot be attributed to the lesson. The deliberately wrong arm
tests the qualification process, but its success or failure alone does not
show whether the model followed the wrong instruction. No lesson is promoted
without a separate review and qualified replay evidence.

## Run and inspect

From the GEOS repository, with the repository's Python environment and local
APL checkout available, run the frozen campaign:

```sh
../.venv/bin/python examples/research/run_scalar_campaign.py \
  --manifest research_artifacts/scalar-learning-unbounded-20261103/registration.json \
  --lesson research_artifacts/scalar-learning-unbounded-20261103/320964f89f4aa179b9e8b61e3063b2b250dc722aa1ffd6e9f66e6503ef65ad92.staged.json \
  --output .geos-agent/scalar-learning-unbounded-live \
  --apl-checkout ../Stateful-Orchestration \
  --apl-demo ../nexus-atom/packages/nexus-atom-controller/examples/translation/apl_demo.py \
  --site-packages ../.venv/lib/python3.13/site-packages
```

The launcher writes `campaign-progress.json` after each terminal trial.
Private outputs under `.geos-agent/` include generated candidates, model-call
receipts, APL event/state records, safety inspections, Fortran oracle values,
and numerical reports. The launcher refuses to overwrite a nonterminal trial;
inspect a stopped run before resuming. Do not commit the private run tree.

After all eight trials finish, export a source-free, hash-checked summary:

```sh
../.venv/bin/python examples/research/analyze_scalar_learning.py \
  --manifest research_artifacts/scalar-learning-unbounded-20261103/registration.json \
  --private-runs .geos-agent/scalar-learning-unbounded-live \
  --output research_artifacts/scalar-learning-unbounded-20261103/summary.json
```

The analyzer checks registration and source identity and verifies that only
the generating role received the arm's specified guidance. Interpret the
result with its trial status: an incomplete run is not a held-out failure or
success. Report null and adverse results along with any improvement.

## Registered outcome

All eight amended trials finished on the same GEOS and APL revisions without
an orchestration, inference, inspection, or transport timeout. The following
counts are held-out acceptances out of two fresh trials per arm:

| Baseline | Neutral | Curated strategy | Authored negative |
| ---: | ---: | ---: | ---: |
| 1/2 | 1/2 | 0/2 | 1/2 |

The first baseline passed on its first candidate in four physical calls. In
the second block, neutral guidance passed after one repair in eight calls.
Both strategy trials exhausted three candidates and 12 calls without passing
development validation. Each of their first candidates failed the same four
order-10 step cases seen in the neutral first candidates. The two strategy
runs used 601,704 reported tokens in total, versus 508,308 for neutral and
393,954 for baseline; these totals mix accepted and rejected runs and are
**not** a cost comparison at matched acceptance. End-to-end trial times are
recorded in `summary.json` and include model inference, inspection, execution,
and orchestration. The authored negative control passed one repeat after
repair and failed the other; its passing repeat does not validate the wrong
instruction.

This experiment **does not demonstrate transferable benefit** from the
curator's proposed branch-audit strategy. Its explicit prediction of fewer
failed first candidates did not hold on this new target. The guidance remains
unapproved and unqualified. The repeated order-10 discrepancy is a useful
source-grounded diagnostic for a future, separately preregistered strategy,
but no new strategy's effectiveness can be inferred from these results.

An independent [post-hoc execution-mode diagnostic](SCALAR_EXECUTION_MODE_DIAGNOSTIC.md)
found that JIT compilation changed the result of one passing saved candidate,
while disabling JIT restored agreement for one rejected candidate on both
case splits. This narrows the next hypothesis without altering the eight
registered outcomes.
