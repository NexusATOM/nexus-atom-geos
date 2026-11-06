# Explore setup and fixed-candidate portability pilot

This small pilot ran on `adaptlogin201` at the user's request. It evaluates a
**site-setup lesson**, not whether a model learned a better GEOS translation.
No new model calls were made. The candidate was the locally accepted `steepz`
JAX artifact from the registered new-transfer study, pinned here by SHA-256
`5408acbda443f336aca1351aabfa6954f93980e786298aeb6d2182688ce84d7b`.
The public GEOS source came from this repository at commit `d0fec1b`; the
source archive transferred to Explore had SHA-256
`6e2f2a4b0a7ad5dca1fb6a68e07535cb5c896d34ac6e0e8db985df3b5142f385`.
No APL source or private oracle arrays were transferred.

## Observation and candidate lesson

`module load gcc/12.1.0 python/3.12` provided `gfortran` and Python 3.12.11,
but a `uv` venv built from that Python could not import JAX: `ctypes` failed
to load `libffi.so.8`. The module's `libffi.so.8` was not accessible to this
user. The same pinned JAX installation in a `uv` venv built from the readable
system `/usr/bin/python3.12` (3.12.15) imported on the CPU. Retain the GCC
module for Fortran, but bind `uv` explicitly to the system interpreter:

```sh
module load gcc/12.1.0
uv venv --python /usr/bin/python3.12 .venv-system
uv pip install --python .venv-system/bin/python 'jax[cpu]==0.8.0'
.venv-system/bin/python -c 'import ctypes, jax; print(jax.__version__, jax.devices())'
```

This is a **provisional environment recipe for this Explore image and account**.
It should be version-checked and requalified after site module changes. It is
not a scientific translation rule and has not been promoted to the GEOS agents.

## Evidence

`oracle-receipt.json` records six passing Fortran smoke cases: one development
case at each precision for `ppm_limiters`, `steepz`, and `copy_corners`. The
checks include the task invariants, but compare the Fortran oracle with itself;
they do not establish translation correctness.

The same fixed JAX candidate was then replayed on the `steepz` held-out split.
The module-based venv failed before candidate execution with the `libffi`
error in `module-attempt.stderr`. The system-Python venv completed all eight
held-out cases, with no numerical or physical failures and maximum absolute
difference 0 under the registered routine-level check. See
`steepz-replay-receipt.json`. This establishes that the setup recipe removed
the observed **environment blocker** for a different GEOS routine. It does
not establish that a learned lesson reduced inference calls, improved source
translation, or generalized across HPC systems.

The receipt contains wall times for each candidate and Fortran driver call.
These include JAX dispatch/startup and Fortran process overhead, so they are
**not** valid kernel performance comparisons and should not be used to claim
JAX speedup.

## Reproduction and next qualification

The committed scripts are
[`explore_oracle_probe.py`](../../examples/research/explore_oracle_probe.py)
and [`explore_candidate_replay.py`](../../examples/research/explore_candidate_replay.py).
The latter requires the inspected candidate artifact and its exact SHA-256;
it deliberately emits an array-free receipt. The tested `uv` environment used
`jax==0.8.0` and the source-pinned evaluator. Generated candidates should only
be run after inspection and hash verification. This login host did not provide
the project's usual `bubblewrap` isolation, so this pilot replayed a fixed,
previously accepted candidate rather than executing a fresh model response.

## Matched execution-lesson test

The preliminary baseline/neutral/guided triplet produced the same pattern as
the confirmation below, but is excluded from its aggregate. The separate
[`confirmation-registration.json`](confirmation-registration.json) fixed the
target, candidate hash, model (`gpt-6-sol`, medium reasoning), guidance texts,
two-call limit, and rotated nine-trial execution order before those runs. The
NOOA `ExploreExecutionAgent` selected one of two allowlisted interpreters. A
deterministic executor then created a clean `uv` environment and ran the same
fixed `copy_corners` JAX translation against all 24 held-out compiled-Fortran
and physical checks. Failed execution feedback was returned for one repair
attempt. No generated shell commands were executed.
An initial inference call before the preliminary triplet was rejected by the
transport's strict response-schema validator; it made no Explore attempt and
is retained privately as an infrastructure diagnostic, not counted as an arm.
The execution-choice instrument is a separate NOOA/remote-executor study; it
does not claim that the APL state-machine planner independently scheduled
these remote setup steps.

| Arm | Successful trials | Model calls | Reported tokens | Failed environment attempts |
| --- | ---: | ---: | ---: | ---: |
| No guidance | 3/3 | 6 | 61,340 | 3 |
| Neutral execution reminder | 3/3 | 6 | 61,926 | 3 |
| Explore setup lesson | 3/3 | 3 | 29,190 | 0 |

Every baseline and neutral run first selected the module Python, failed at
`libffi.so.8`, then selected `/usr/bin/python3.12` and passed. Every guided run
selected the system Python first and passed. All nine final replays passed the
24-case held-out comparison with maximum absolute difference 0. Relative to
the no-guidance arm, guidance removed three failed setups and halved model
calls (6 to 3) across these three repeats; reported tokens fell 52.4%.
The audited source-free rows are in
[`confirmation-summary.json`](confirmation-summary.json), with one array-free
Fortran/JAX receipt per trial in [`confirmation-receipts`](confirmation-receipts).
Private model transcripts and exact rationales remain in `.geos-agent/` and
are not published.

To rerun one registered arm, first provision the pinned public source,
inspected fixed candidate and two probe scripts in the documented Explore
pilot directory. Log in to the local subscription-backed Codex transport and
confirm the remote `adapt` SSH alias. From the GEOS repository, run:

```sh
PYTHONPATH=src:../nexus-atom/packages/nexus-atom-agents/src:../nexus-atom/packages/nexus-atom-core/src \
  ../.venv/bin/python examples/research/explore_setup_lesson_trial.py \
  --cohort confirmation \
  --manifest research_artifacts/explore-setup-20261106/confirmation-registration.json \
  --trial r1-baseline --output .geos-agent/explore-setup-replay
```

The other registered trial names and order are in the manifest. New model
responses can differ; do not overwrite or pool new trials with the archived
ones. To re-audit the archived source-free outcome from retained private arms:

```sh
python3 examples/research/analyze_explore_setup_lesson.py \
  --manifest research_artifacts/explore-setup-20261106/confirmation-registration.json \
  --private .geos-agent/explore-setup-confirmation-20261106 \
  --receipts research_artifacts/explore-setup-20261106/confirmation-receipts \
  --output /tmp/explore-setup-summary-check.json
```

This is a **positive cross-routine transfer of an operational setup lesson**:
the lesson arose while running `steepz` and helped execute `copy_corners`.
It does **not** show that an unguided agent cannot solve the task; all
unguided runs repaired it after feedback. It also does not show that a lesson
improves *fresh code generation*: the JAX candidate was deliberately held
fixed to isolate the execution step. Repeats used one target, one login image,
and one model, so they are not nine independent scientific tasks. The setup
lesson remains provisional and site-specific, outside the qualified
scientific-translation lesson gate.

To test a stronger publication claim, pre-register distinct unseen GEOS
translation targets in baseline, neutral, and guided arms and include remote
execution in the APL-orchestrated acceptance loop. Measure full time and
model effort from source to verified result, with candidate quality and
independent physics checks. Test another site or changed module image to
establish when the site lesson should be rejected as inapplicable.
