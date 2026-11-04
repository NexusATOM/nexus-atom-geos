# Replay the GEOS multi-tracer lesson-transfer study

This prospective experiment tests whether a strategy curated from independently
verified `map_scalar` translations improves a later GEOS Fortran-to-JAX
translation of `mapn_tracer`. Unlike the earlier single-tracer case, this
routine maps three tracers with mixed reconstruction orders and optional
sequential mass-conservative filling. The curator received only the earlier
study's hash-checked source, accepted and failed candidates, validation
reports, and negative-lesson decision. The new target and both evaluation
splits were withheld from that curation call.

The [amended registration](../research_artifacts/mapn-tracer-learning-20261103/registration-amended.json)
specifies 12 trials in three randomized blocks: baseline, neutral guidance,
curated strategy, and authored wrong guidance. Each arm starts from the same
pinned Fortran without a JAX candidate and uses the same model settings and
up to three candidates/12 physical calls. The 48 development and 48 disjoint
held-out cases cover float32/float64, tracer shapes, aligned/remapped pressure
grids, mixed order 6/9, and fill on/off. A compiled Fortran oracle and
independent constant-tracer, identity-grid, positivity, and per-tracer mass
checks determine acceptance. The local APL Stateful Orchestration checkout
dispatches the task to the GEOS agents; it is never pushed by this workflow.

The [original registration](../research_artifacts/mapn-tracer-learning-20261103/registration.json)
was stopped after two terminal trials because its generated-code sandbox
inherited a hidden 60-second CPU cap. Both candidates exhausted that cap
before numerical evaluation. The [abort record](../research_artifacts/mapn-tracer-learning-20261103/pilot-abort.json)
excludes them from analysis. A [development-only preflight](../research_artifacts/mapn-tracer-learning-20261103/candidate-limit-preflight.json)
reran the exact saved neutral candidate under an explicit 1,800-second CPU
cap and passed all 48 cases. No model call or held-out case was used in that
diagnosis. The amended campaign starts every condition from scratch, with
the new 3,600-second wall and 1,800-second CPU candidate guards frozen.

The [deterministic negative audit](../research_artifacts/mapn-tracer-learning-20261103/midpoint-audit.json)
uses only the development cases. It shows that midpoint sampling plus local
clipping fails 32 of 48 numerical and physical cases. It is a counterexample
to the authored shortcut, not a model-generated translation or a study arm.

From the GEOS repository with the project virtual environment, run the
preregistered campaign into a fresh private output directory:

```sh
PYTHONPATH=src ../.venv/bin/python -u examples/research/run_scalar_campaign.py \
  --trial-script mapn_tracer_learning_trial.py \
  --manifest research_artifacts/mapn-tracer-learning-20261103/registration-amended.json \
  --lesson research_artifacts/mapn-tracer-learning-20261103/ec0c22d75fbd5050f60005989b30d3912d7ea5a327248a14e5021cfe4434314b.staged.json \
  --output .geos-agent/mapn-tracer-learning-replay \
  --apl-checkout ../Stateful-Orchestration \
  --apl-demo ../nexus-atom/packages/nexus-atom-controller/examples/translation/apl_demo.py \
  --site-packages ../.venv/lib/python3.13/site-packages
```

The launcher writes `campaign-progress.json` after each terminal trial and
refuses to overwrite unfinished work. It preserves generated source, agent
handoffs, APL state, model-call receipts, and isolated evaluations locally.
The original amended campaign completed all 12 trials. Its
[hash-checked summary](../research_artifacts/mapn-tracer-learning-20261103/summary.json)
records 3/3 held-out acceptance in every arm. Strategy used one candidate
and four calls in every repeat; baseline used 4, 4, 8 calls and neutral used
8, 4, 4. The aggregate strategy total was 12 calls versus 16 in each
control, but a four-call paired saving occurred only once against each
control. This is not a repeatable lesson-specific advantage. The strategy
remains staged and unqualified. The
[negative-control decision](../research_artifacts/mapn-tracer-learning-20261103/negative-control-decision.json)
rejects the authored shortcut, while recording that accepted negative-prompt
candidates did not implement it.

For a new replay, once every registered trial is terminal, export its
source-free summary:

```sh
PYTHONPATH=src:examples/research ../.venv/bin/python \
  examples/research/analyze_mapn_tracer_learning.py \
  --manifest research_artifacts/mapn-tracer-learning-20261103/registration-amended.json \
  --private-runs .geos-agent/mapn-tracer-learning-replay \
  --output /tmp/mapn-tracer-replay-summary.json
```

The original campaign's
[private inventory](../research_artifacts/mapn-tracer-learning-20261103/private-inventory.json)
hashes 2,049 local files without publishing candidate source or oracle arrays.
Verify it against the retained original execution tree:

```sh
../.venv/bin/python examples/research/freeze_private_campaign.py \
  --private-runs .geos-agent/mapn-tracer-learning-amended-live \
  --registration research_artifacts/mapn-tracer-learning-20261103/registration-amended.json \
  --summary research_artifacts/mapn-tracer-learning-20261103/summary.json \
  --output research_artifacts/mapn-tracer-learning-20261103/private-inventory.json \
  --verify
```

Read held-out acceptance first. Interpret lower calls, tokens, or time as a
gain only among matched accepted arms. A failed fast trial is not an
efficiency success. This one-target study can show within-family transfer;
ordinary promotion of the lesson to production requires another distinct
source and human review.
