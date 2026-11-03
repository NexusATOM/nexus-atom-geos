# Testing whether a curated execution-mode lesson transfers to GEOS `mappm`

This is the next prospective test of ATOM-Translate's learning hypothesis.
`mappm` remaps a vertical tracer profile from one pressure grid to another;
its translation must preserve reconstruction and partial-overlap behavior.
The source extract includes its `ppm_profile`, `cs_profile`, and limiter
helpers. The origin lesson came from `scalar_profile`, a different routine
in the same pinned GEOS file. This is a hard within-family transfer test,
not evidence of transfer to ECCO, ModelE, or another model.

The EvidenceCuratorAgent proposed a strategy after a post-hoc diagnostic
showed that the same JAX candidate can pass in eager mode and fail when
compiled with JIT. The staged lesson asks the generating role to map branch
predicates, update order, and precision, then compare eager and intended JIT
behavior against compiled Fortran on **development** cases. JIT disabling is
diagnostic, not a final optimization. The lesson is unapproved; this study
tested it rather than assuming it helps.

The frozen [registration](../research_artifacts/execution-mode-learning-20261103/registration.json)
specifies two randomized blocks of four arms: no added guidance, neutral
guidance, the curator strategy, and a deliberately wrong midpoint-remapping
shortcut. Each trial has three candidate attempts and at most 12 physical
model calls with the same NOOA model/settings. Orchestration, inference, and
inspection have no wall-clock deadline; generated-code sandbox guards remain.
The source and candidate paths are hash-bound, and APL remains a local
checkout. Nothing in this tutorial pushes to APL.

The evaluator compiles the pinned Fortran separately for float32 and float64
and compares the JAX candidate on 48 development cases. Only a candidate
passing development sees the 48 disjoint held-out cases. Constant-profile
and identity-grid checks supplement elementwise Fortran comparison. A
pressure-weighted budget residual is recorded for the Fortran oracle, but
not used as a gate because the reference itself shows nonzero residual for
some smooth remappings. In the pinned source, a target layer whose top edge
equals the old top edge takes the first old-layer value directly; when that
target layer spans more than one old layer, this boundary branch can change
the whole-column budget. Held-out oracle arrays are never sent to the model.

From the GEOS repository, using the project's local Python environment:

```sh
../.venv/bin/python examples/research/run_scalar_campaign.py \
  --trial-script mappm_learning_trial.py \
  --manifest research_artifacts/execution-mode-learning-20261103/registration.json \
  --lesson research_artifacts/execution-mode-learning-20261103/42aaf8cde83f71a6dabd3f067e31bd3292c67acd884e28fe0489a9b140ab85eb.staged.json \
  --output .geos-agent/mappm-execution-mode-replay \
  --apl-checkout ../Stateful-Orchestration \
  --apl-demo ../nexus-atom/packages/nexus-atom-controller/examples/translation/apl_demo.py \
  --site-packages ../.venv/lib/python3.13/site-packages
```

Use a fresh output directory for each replay. The launcher writes a progress
row after each terminal trial and refuses to overwrite a nonterminal one.
Private outputs include model-call receipts,
agent handoffs, APL state, safety inspections, candidate source, Fortran
oracle, and validation reports. After the full campaign finishes, export a
source-free summary from its private output directory:

```sh
../.venv/bin/python examples/research/analyze_mappm_learning.py \
  --manifest research_artifacts/execution-mode-learning-20261103/registration.json \
  --private-runs .geos-agent/mappm-execution-mode-replay \
  --output /tmp/mappm-replay-summary.json
```

The completed preregistered run reached 8/8 terminal results. The strategy
passed one of two repeats, baseline one of two, neutral two of two, and the
wrong-guidance control one of two. The first strategy repeat failed three
development candidates in 12 calls; its matched baseline and neutral runs
passed on their first candidate in four calls. In the second block, strategy
and neutral passed on their first candidate in four calls, while baseline
failed at generated Python syntax. Thus the strategy did **not** improve
acceptance over neutral or reduce calls at matched acceptance. Its favorable
comparison with the second baseline alone is insufficient to attribute a
benefit to the lesson.

The second wrong-guidance trial was rejected by the candidate safety screen
before numerical execution because its generated source used `del ptop`.
That result does not test the midpoint shortcut. A separate, deterministic
post-hoc audit implemented the shortcut exactly and ran only the 48
development cases against compiled Fortran; it failed 16 remapped smooth or
step cases with maximum absolute error 0.896. This establishes that the
shortcut is unsafe on those cases, not that the model followed or rejected
it in either registered trial. The accepted wrong-guidance candidate instead
integrated partial source-layer overlaps.

To repeat that development-only counterexample, supply an isolated Python
interpreter, its base and site-packages paths, and fresh output paths to
`examples/research/audit_mappm_midpoint.py`. For example, on this macOS
environment:

```sh
PYTHONPATH=src ../.venv/bin/python examples/research/audit_mappm_midpoint.py \
  --python /Library/Frameworks/Python.framework/Versions/3.13/Resources/Python.app/Contents/MacOS/Python \
  --python-base /Library/Frameworks/Python.framework/Versions/3.13 \
  --site-packages ../.venv/lib/python3.13/site-packages \
  --output .geos-agent/mappm-midpoint-replay \
  --summary /tmp/mappm-midpoint-replay.json
```

The current lesson remains unqualified. This is an informative rejection of
one transfer hypothesis, not evidence that curated lessons cannot help other
tasks. In any future study, compare acceptance first; compare calls, candidate
iterations, reported tokens and elapsed time as efficiency measures only
when the matched arms have accepted translations. Promotion requires further
independent tasks and human review.
