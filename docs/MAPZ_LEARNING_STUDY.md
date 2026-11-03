# Testing transfer of a verified translation strategy

John's proposed claim is stronger than storing an agent memory: a lesson
curated from independently verified work should improve a different
translation under the same model and acceptance policy, ideally with fewer
candidate iterations, model calls, or reported tokens. This study tests that
claim and allows a negative result. It does not change GEOS production agent
instructions or model weights.

## Origin, new targets, and scoped evidence

The intervention is the existing unapproved, source-cited strategy staged by
`EvidenceCuratorAgent` after the GEOS `xppm`/`yppm` PPM translation. It proposes
a source-assignment and index-dependency analysis before JAX implementation,
followed by compiled-Fortran validation before profiling. The previous
`fillz`/`fill2D` replay found no unique benefit over a neutral prompt.

The new tasks are `ppm_profile` and `cs_profile` in the separately pinned GEOS
`fv_mapz.F90`. These reconstruct vertical parabolic profiles with pressure
thickness, boundary conditions, sequential writes and multiple limiter/order
branches. They are distinct routine bodies and are in a different source file
from the PPM lesson origin, though they share one new upstream file and model
family. `cs_profile` is the longer target. The bounded study uses `iv=-1,0,1`,
`kord=3,6,7` for `ppm_profile`, and `kord=7,9,10` for `cs_profile`; it excludes
`iv=-2` and its external optional-surface error path. The extracted Fortran
modules retain exact routine bodies, required constants, and an unreachable
abort stub for the excluded external error service. Their SHA-256 hashes and
the full upstream file revision are registered before model generation.

Each task has 54 development and 54 disjoint held-out cases: two precisions,
three `iv` modes, three order branches and three field families (constant,
smooth, step). Dimensions and random pressure-thickness fields differ by
split. The independently compiled source oracle uses `gfortran -O2`, bounds
checks, no fast math and no floating-point contraction. Acceptance requires
elementwise agreement within registered precision tolerances and independent
checks that layer means remain unchanged, constant columns remain constant,
and the parabolic reconstruction preserves each cell mean. These are
routine-level numerical and physical checks, not full GEOS climate validation.

## Four-arm registered comparison

Within each of two randomized blocks and each task, run four independent arms:

1. **Baseline:** no added guidance.
2. **Strategy:** the frozen, unapproved curator strategy is bound experimentally
   to the `RepositoryAgent` generation role only.
3. **Neutral:** approximately length-matched extra instructions about code
   presentation, without numerical advice.
4. **Negative:** an explicitly authored, source-specific horizontal-pass idea
   misapplied to vertical reconstruction. This is a deliberately
   non-generalizing control, **not** a curator recommendation or approved
   lesson. Its role is to test whether the evidence gate rejects bad reuse.

No arm receives a JAX seed or previous candidate. All arms use the same
subscription-backed model through NOOA, APL state-machine dispatch, selected
GEOS review roles, protected paths, source interface, evaluator, development
feedback policy, held-out split, three-candidate/12-call ceiling and 16,384
output-token ceiling. Each generated candidate requires a named, hash-bound
safety inspection before sandbox execution. Oracle arrays and APL source
snapshots remain private. Save all outcomes, including coding errors,
timeouts, transport failures and inspections; do not silently replace runs.
The trial order, texts, software hashes and analysis rules are frozen in the
registration JSON before any live candidate for these two targets.

The primary outcome is held-out acceptance per task and arm. Among matched
pairs in which both candidates pass, compare physical inference calls;
candidate iterations, reported tokens and elapsed time are secondary.
Compare the strategy to **both** baseline and neutral guidance. A difference
from baseline that the neutral prompt also achieves does not establish lesson
transfer. A token reduction without matched acceptance does not establish an
efficiency gain. The authored negative arm cannot qualify as learned guidance,
regardless of outcome. Even a favorable 16-run result is a small, single-model
pilot; it is not a GEOS-wide or cross-model superiority estimate.

## Completed results and qualification decision

All 16 registered trials finished. Held-out acceptance, with two trials per
cell, was:

| Target | Baseline | Neutral | Staged strategy | Authored negative |
| --- | ---: | ---: | ---: | ---: |
| `ppm_profile` | 2/2 | 2/2 | 1/2* | 2/2 |
| `cs_profile` | 0/2 | 2/2 | 2/2 | 2/2 |

The asterisk is an inspection timeout, not a numerical failure. The same
candidate passed 54 development and 54 held-out checks unchanged in a
separate audit. Its preregistered trial remains a timeout.

On `cs_profile`, both baseline runs exhausted 12 calls and three candidates;
both missed the same two float64, order-10 step cases. Strategy guidance
passed in 8 and 4 calls (203,506 and 97,718 reported tokens), while neutral
guidance passed in 4 and 4 calls (95,049 and 99,383 tokens). Thus a
better-than-bare-baseline outcome is observed, but the staged lesson provides
no unique improvement over a nontechnical extra prompt, nor any token saving.
The easier `ppm_profile` tasks mostly passed on the first candidate regardless
of condition. The authored negative control also passed after feedback, so
these data do not establish that the model followed it. The staged lesson is
**not qualified** for ordinary agent use.

The repeated order-10 baseline error is a concrete lead for a narrower next
study: extract a testable source-order or limiter-branch strategy from verified
and failed candidate evidence, then preregister its effect on another source
task with the same baseline and neutral controls. This is a proposed next
experiment, not an observed learning benefit.

## Reproduction boundary

The registration and source-free summary belong under
`research_artifacts/mapz-learning-20261103/`. The full source, code hashes,
case split hashes, run order, and declared limits are in the registration.
Run `register_mapz_learning.py` only for a **new** study ID and output path;
`freeze` refuses to overwrite an existing registration. Use
`mapz_learning_trial.py` with `--runtime offline-nooa` to test the APL/NOOA
route without model calls, or `--runtime nooa` and a candidate inspection
directory for live work. Live output is private and must not be committed.
`analyze_mapz_learning.py` exports a source-free summary after checking
registration identity, source hashes and GEOS handoff guidance hashes.

## Execution amendment: candidate safety screening

After the eleventh registered trial, one generated candidate reached the
600-second manual inspection deadline before the review file was recorded.
That trial remains an inspection timeout in the registered results. It is
neither a numerical rejection nor a hidden rerun. To prevent subsequent
reviewer latency from censoring candidate outcomes,
`screen_mapz_candidates.py` now performs a deterministic, hash-bound safety
screen for each pending candidate in the selected trial. It permits only
ordinary numerical imports and Python/JAX computation, rejects I/O,
network/process and dynamic-execution constructs, and records its reviewer
identity and reason. The isolated evaluator, compiled Fortran oracle,
candidate source, model calls, prompts, and frozen acceptance policy are
unchanged. The screen was checked against all prior candidates and rejected
smoke-test examples of file/process access. It does not assess scientific
correctness. Since the method of safety inspection changed mid-study,
end-to-end elapsed times across the boundary are descriptive only; physical
inference calls and reported tokens remain comparable. The amendment and
screen are committed separately from the frozen registration.
