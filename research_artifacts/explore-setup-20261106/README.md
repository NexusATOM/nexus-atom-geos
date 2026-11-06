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

To assess *learning* for publication, pre-register a separate matched trial:
give a fresh GEOS target the same model, source, tools, and budget in baseline,
neutral-guidance, and site-lesson arms. Build each arm from a clean environment;
measure setup failures, time to first verified result, model calls and tokens,
and independent held-out numerical acceptance. Use a second site or changed
module image to test whether the recipe should be rejected as too specific.
Do not count this pilot as that trial.
