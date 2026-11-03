# Prospective study: does a verified translation teach a reusable strategy?

This protocol is fixed **before** generating candidates for the transfer tasks.
It tests a narrower claim than autonomous self-improvement: whether one
source-cited strategy curated after an accepted PPM translation improves later,
different GEOS translations when the strategy is the only planned change.
The strategy is staged, not approved or qualified. A study can inject that
staged text only through the explicit experimental binding; ordinary runs load
only qualified lessons. The curator cannot change acceptance criteria.

## Tasks and difficulty

The origin is the pinned `tp_core.F90` `xppm`/`yppm` translation. The primary
transfer targets are the pinned `fv_fill.F90` routines `fillz` and `fill_gfs`.
They are distinct from PPM: `fillz` transfers tracer mass across vertical
layers, including insufficient-mass and multi-tracer cases; `fill_gfs` has two
ordered vertical sweeps with pressure-weighted transfers and a nonzero floor.
Both require sequential update semantics, float32/float64 handling, and
conservation/positivity checks. Their exact **routine-body** SHA-256 hashes
are the distinct task-source identifiers; the shared full-file SHA-256 is
recorded separately. Thus this is cross-routine and cross-file relative to
PPM, but the two transfer tasks are not independent source files. A later
cross-model result would be needed for a Nexus-wide generalization claim.

The already registered `fv_tp_2d` task is a secondary complexity stress test:
it composes two directional transports and PPM calls. Because it reuses the
PPM source family, it is **not** counted as an independent transfer target.

## Comparison

For each primary task, run three independently started conditions in randomized
complete blocks, initially three blocks (18 total runs):

* **Baseline:** original role prompt and source, with no lesson.
* **Strategy:** identical prompt, source, model, settings, and call ceiling, with
  the frozen staged strategy supplied only to its declared GEOS agent role.
* **Neutral prompt control:** roughly matched additional prompt length, without
  translation or numerical advice. This tests whether an extra instruction,
  rather than the learned strategy, explains an apparent gain.

No arm receives a prior JAX candidate. Use the same NOOA version, subscription
transport, model identity, reasoning setting, interface, development/held-out
splits, reviewer topology, candidate limit, physical-call limit, and fixed
evaluation policy within each block. Freeze and hash the lesson, neutral text,
source, full-file context, task interface, evaluator, split definitions, model
settings, and run order before the first live transfer candidate. Preserve
every attempted run, including transport errors and timeouts; never silently
replace a failed run. Do not stop after a favorable result.

The primary outcome is independently evaluated held-out acceptance. The
efficiency outcome is physical inference calls **among pairs where both
conditions pass**; report iterations, reported tokens, and wall time as
secondary costs. Report task-level results and the full distribution, not
only a pooled success rate. With three blocks, uncertainty remains large;
this is a controlled pilot, not a statistically conclusive superiority test.

## Independent checks and qualification

Each candidate is checked against separately compiled pinned Fortran in
float32 and float64. The existing evaluators check elementwise numerical
parity plus task-specific column mass and non-negativity conditions where
applicable. These are bounded numerical/physical invariants, not full GEOS
climate validation. Development feedback may drive repair; held-out values
must never reach the agent. Save complete APL state-machine trace, NOOA
handoffs, role names, candidate/source hashes, build flags, raw evaluator
reports, inference ledger, and intervention records. The user-facing receipt
must point to these artifacts; a summary alone is not scientific evidence.

A lesson qualifies for ordinary future use only after separate human review
and paired replay on both distinct transfer routines. Acceptance qualification
requires at least one new held-out acceptance and no regression. A call-cost
qualification requires both arms accepted on every task, fewer calls on at
least one, and no call increase on either. Failed or neutral lessons remain
archived as **rejected transfer hypotheses**; they do not modify agent
instructions. Any result from the neutral prompt arm is reported alongside
the strategy arm, even if it weakens the learning claim.

The first complete block produced a ceiling effect: all six `fillz`/`fill_gfs`
runs passed with four calls each. The remaining registered blocks were not run,
and no learning-benefit claim follows from that pilot. After seeing this
ceiling, we registered an **adaptive follow-up** with `fillz` as an easy control
and the more demanding [`fill2D` target](FILL2D_TRANSLATION_CASE.md). The
follow-up has two complete randomized blocks (12 runs), the same staged
strategy, model, role topology and call ceiling, and a separately frozen
manifest at `research_artifacts/learning-transfer-20261103/registration-hard.json`.
Its `fill2D` evaluator compiled the original Fortran and rejected a scripted
incorrect JAX candidate before any live `fill2D` generation. This follow-up
is prospective with respect to `fill2D` candidate outcomes, but its task
selection was informed by the easier pilot; report that distinction.
Accumulated domain expertise remains a hypothesis until the harder study
produces a positive, auditable difference. A still later study should test
another model (for example, ModelE or ECCO) with its own reference and
physical validation.

## Observed transfer result and decision

The harder follow-up completed all 12 registered trials. For `fillz`, all six
baseline, neutral, and strategy runs passed on their first candidate. For
`fill2D`, five of six passed; the first baseline produced an invalid JAX
decorator and failed before numerical evaluation, whereas its second repeat
passed. Both neutral and both strategy runs passed. Every trial used four
physical inference calls and one candidate iteration. Thus the strategy and
neutral arms have identical observed acceptance (4/4 each) and identical call
cost; neither provides a unique gain over baseline. The one baseline failure
cannot be attributed to the strategy because the neutral control also passed.
The staged lesson **does not qualify for ordinary use** under the registered
acceptance or efficiency criteria. It remains a recorded transfer hypothesis,
not a change to the GEOS agents.

The independent `fill2D` oracle covers a single global nested tile with a
prepopulated periodic halo, float32/float64, and no inter-process exchange.
Passing these cases establishes bounded routine-level parity and conservation,
not complete GEOS scientific equivalence. Two blocks and two related routines
also cannot establish a population-level null effect. A later
[vertical-profile study](MAPZ_LEARNING_STUDY.md) increased task difficulty
under its own frozen four-arm design, but the same strategy still did not
outperform neutral guidance. The next lesson should make a narrower,
task-specific prediction before another prospective replay. This study
demonstrates an important guardrail: ATOM can
retain a plausible lesson without promoting it when controlled replay does
not show transferable benefit. The source-free, hash-bound record is
`research_artifacts/learning-transfer-20261103/hard-summary.json`.

## Reproducing the orchestration path

From the `nexus-atom-geos` checkout, install the sibling ATOM packages and
`.[translation,nooa,dev]` in a Python 3.13 environment with pinned JAX 0.8.0,
and ensure `gfortran` is available. This repository contains the staged
strategy and frozen registration in
`research_artifacts/learning-transfer-20261103/`. The strategy was generated
by `EvidenceCuratorAgent` through NOOA; its cited completed PPM records and
physical-call receipt are retained separately. The public staged file contains
the proposal and evidence hashes, not any APL source or private oracle arrays.

Set `ATOM_LESSON` to that directory's `.staged.json` file and run one registered
trial at a time. `--runtime offline-nooa` exercises the APL state machine with
a scripted rejected candidate and makes **no** inference call. It establishes
that role guidance reaches the intended agent and appears as a hash in the
handoff trace. For a live trial, use `--runtime nooa`, an inspection directory,
and `--protected-path ..`; the latter hides sibling checkouts and prior
candidates from the proposal subprocess. The runner will wait for an explicit
`<candidate-sha256>.review.json` record with `sha256`, `decision: "execute"`,
`reviewer`, and `notes` before evaluating generated Python. Review the pending
candidate before writing that record. Keep live output private: it includes
APL trace files and oracle arrays.

```sh
export ATOM_LESSON=research_artifacts/learning-transfer-20261103/1d7a512667d5e4dd827a74a897437bf9599cf5d8901ac31f78604564ec3ba600.staged.json
export ATOM_MANIFEST=research_artifacts/learning-transfer-20261103/registration-hard.json
export ATOM_APL_DEMO=../nexus-atom/packages/nexus-atom-controller/examples/translation/apl_demo.py
export ATOM_NUMERICAL_SITE=../.venv/lib/python3.13/site-packages

JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu ../.venv/bin/python \
  examples/research/learning_transfer_trial.py \
  --manifest "$ATOM_MANIFEST" --lesson "$ATOM_LESSON" \
  --trial geos-transfer-hard-20261103-fill2d-baseline-1 \
  --output .geos-agent/learning-transfer-runs \
  --apl-checkout ../Stateful-Orchestration --apl-demo "$ATOM_APL_DEMO" \
  --site-packages "$ATOM_NUMERICAL_SITE" --runtime offline-nooa
```

The manifest fixes the trial list and run order. For live work, replace the
runtime and output path and add `--inspection-dir` plus `--protected-path ..`.
The runner refuses to replay an existing trial directory. Never use the
scripted offline rejection as a scientific trial result.
