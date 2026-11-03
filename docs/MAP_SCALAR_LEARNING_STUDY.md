# Replay the `map_scalar` lesson-transfer study

This is a prospective test of a strategy learned from the completed GEOS
`mappm` translation. The EvidenceCuratorAgent produced a cited, staged lesson
from verified origin evidence. The later `map_scalar` source and evaluation
cases were excluded from its input. `map_scalar` maps a single-latitude
three-dimensional source slice onto a new vertical pressure grid and includes
optional GMAO top and bottom branches. The qualified JAX interface presents
that slice as a two-dimensional `(im, km)` array and computes pressure
thicknesses from edge arrays. This reduction is explicit in the frozen task
contract; it is not full-model GEOS validation.

The [amended registration](../research_artifacts/map-scalar-learning-20261103/registration-amended.json)
specifies eight trials in two randomized blocks. Each condition uses the same
NOOA model and settings, 12 physical calls at most, up to three candidates,
and the same compiled-Fortran and physics checks. The four conditions are no
added guidance, neutral presentation guidance, the staged curator strategy,
and an authored wrong shortcut. No arm starts with JAX code. The agent sees
development feedback only; the independent evaluator controls the 48
disjoint held-out cases. The local APL checkout is used for orchestration and
is never pushed by this workflow.

The original frozen pilot exposed an unintended 600-second timeout on an
inner agent task, despite the requested unlimited inference deadline. It was
stopped after two terminal trials and one interrupted trial, with all receipts
retained and the [abort record](../research_artifacts/map-scalar-learning-20261103/pilot-abort.json)
published. None of those outcomes enters the amended comparison. The
translation backend now propagates the outer deadline to every agent task;
the amended registration hashes that fix and gives every arm a fresh run.

The amended study completed all eight trials. The
[source-free summary](../research_artifacts/map-scalar-learning-20261103/summary.json)
records acceptance, candidates, physical inference calls, reported tokens,
elapsed time, guidance handoffs, and hashed validation reports. Baseline,
neutral, strategy, and authored-negative guidance passed 1/2, 2/2, 1/2,
and 2/2 held-out trials, respectively. The first guided trial passed on its
first candidate in four calls, versus eight for the matched neutral run.
The second guided trial stopped after a syntactically invalid generation
output, before numerical evaluation. Thus the first-run saving did not
replicate, and the lesson remains staged rather than qualified. The platform
backend now returns generated syntax errors for repair, but this post-study
change does not revise the registered outcome. Both
negative-guidance passes used overlap integration instead of the suggested
midpoint shortcut; the separately checked shortcut failed the compiled
Fortran development comparison on two distinct routines.

From the GEOS repository with the project virtual environment, start a fresh
campaign output directory:

```sh
PYTHONPATH=src ../.venv/bin/python examples/research/run_scalar_campaign.py \
  --trial-script map_scalar_learning_trial.py \
  --manifest research_artifacts/map-scalar-learning-20261103/registration-amended.json \
  --lesson research_artifacts/map-scalar-learning-20261103/a9282879d1edf12430dd5c0bd3f97171f5ebfa68e6a7f6870c2b51695e49d61d.staged.json \
  --output .geos-agent/map-scalar-learning-amended-replay \
  --apl-checkout ../Stateful-Orchestration \
  --apl-demo ../nexus-atom/packages/nexus-atom-controller/examples/translation/apl_demo.py \
  --site-packages ../.venv/lib/python3.13/site-packages
```

The launcher runs trials in registration order, writes a progress record after
each terminal result, and refuses to overwrite an unfinished trial. The
private output contains generated candidates, APL state, safety decisions,
model-call receipts, and isolated Fortran/JAX evaluations. After all eight
trials finish, export a source-free, hash-checked summary:

```sh
PYTHONPATH=src:examples/research ../.venv/bin/python \
  examples/research/analyze_map_scalar_learning.py \
  --manifest research_artifacts/map-scalar-learning-20261103/registration-amended.json \
  --private-runs .geos-agent/map-scalar-learning-amended-replay \
  --output /tmp/map-scalar-replay-summary.json
```

The [private inventory](../research_artifacts/map-scalar-learning-20261103/private-inventory.json)
hashes every retained file in the recorded campaign. Verify it against the
original private tree with:

```sh
../.venv/bin/python examples/research/freeze_private_campaign.py \
  --private-runs .geos-agent/map-scalar-learning-amended-live \
  --registration research_artifacts/map-scalar-learning-20261103/registration-amended.json \
  --summary research_artifacts/map-scalar-learning-20261103/summary.json \
  --output research_artifacts/map-scalar-learning-20261103/private-inventory.json \
  --verify
```

Read acceptance before efficiency. Compare candidate iterations, inference
calls, reported tokens, and elapsed time as savings only where matched arms
all passed. Distinguish generated syntax and safety-screen rejection from
numerical failures. The curated lesson remains unapproved unless later
replay on at least two distinct targets clears the no-regression and
improvement gate with human review.

The authored midpoint shortcut is evaluated separately from the agent arms.
The development-only [negative-lesson decision](../research_artifacts/map-scalar-learning-20261103/negative-lesson-rejection.json)
binds deterministic implementations and compiled-Fortran validation on both
`mappm` and `map_scalar`; each fails 16 of 48 cases. This supports rejecting
that shortcut for future guidance. It does not turn the control prompt into
evidence that a generating agent actually used the shortcut.
