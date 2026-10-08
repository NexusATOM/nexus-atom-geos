# Second study kernel: FV3 fillz

`fillz` is selected before target generation as an algorithmically distinct second scientific kernel. It repairs negative tracer mixing ratios by transferring mass vertically between levels and, where applicable, applying a nonlocal redistribution. Its sequential updates, tracer dimension and conservation requirements differ from xppm/yppm reconstruction. Both tasks still come from FV3: this is not evidence of ECCO, ModelE or cross-model generalization.

The unmodified source is pinned at [GEOS revision 019ce53](https://github.com/GEOS-ESM/GFDL_atmos_cubed_sphere/blob/019ce53fa646442ba026a3ebc3512709a6f04612/model/fv_fill.F90). Source hash: `386e6526848f404d152a702cbea0b2a45b1dbda88a2ed6ffa4302068b33ca0c4`. The routine body is copied verbatim into a standalone Fortran module; module dependencies used by other routines are unnecessary for this extraction. The original `DEV_GFS_PHYS` branch remains in the source but is **undefined during reference compilation**. Only the default branch is qualified.

## Domain and cases

Inputs are `q(im, km, nq)` and positive pressure thickness `dp(im, km)`, with `im,nq >= 1` and `km >= 2`. Arrays are finite float32 or float64. The output is the updated tracer array, preserving shape and precision. Column/tracer mass is `sum(q * dp, axis=levels)`.

Development uses shape `(2,6,2)` and seed 1219; held-out uses `(3,9,3)` and seed 4429. Each has seven field families in both precisions: positive, zero, top negative, interior negative, bottom negative, a deficit requiring nonlocal redistribution, and insufficient mass. Fourteen cases per split are fixed before any live target proposal. These arrays must remain unavailable to the model except for approved development feedback.

Acceptance compares all outputs to compiled original Fortran, verifies finite values/shapes/precision, and independently checks column-mass conservation. The selected feasible families additionally check nonnegativity. Insufficient-mass cases deliberately preserve the original routine's possible negative outputs; blindly demanding positivity or clipping them would change the method. Tolerances are explicit in `fillz.validation.TOLERANCES` and must not be relaxed after observing a target failure.

## Reproduce reference qualification

Install the GEOS package with NumPy and GNU Fortran available, then run:

```sh
python examples/fillz/reference_demo.py --output /tmp/new-fillz-reference-run
python -m pytest tests/test_fillz_reference.py -q
```

The reference compiler uses bounds checks, disabled fast math/contraction, and explicit default-real promotion for float64. Each build saves its command and logs. A hand-calculated three-level example checks local borrowing independently of the implementation. Across 28 cases, the original conserves mass; the deliberately incorrect clipping candidate fails conservation in 10 cases per split. See [recorded summary](fillz-reference-summary.json). Reference-vs-itself comparisons only exercise the comparison protocol; they are not an independent proof that Fortran is scientifically correct.

## Remaining work

No JAX translation of fillz has been generated or accepted yet. This milestone supplies original-source provenance, a reference executable, frozen inputs and independent invariants. The target driver, isolated model adapter, matched-budget agent runs and held-out result reporting still need implementation. Neither the reference qualification nor a future small-kernel pass establishes full GEOS science validity.

## Isolated target evaluation and workflow adapter

`fillz.isolated.evaluate(candidate, specs, directory, **runtime)` now uses the same trusted driver and sandbox as PPM. Its target interface is `checked_compute(q, dp) -> JAX array` with the same shape and precision as `q`. The parent retains the compiled Fortran outputs and checks both numerical agreement and column-mass conservation. The candidate never receives expected outputs or a pass/fail evaluator.

`fillz.study.IsolatedFillzStudyModel` snapshots separate development/held-out inputs, rejects renamed duplicates/overlap and provides `validate_development` plus final `validate` to `AgenticTranslationBackend`. Both methods require the pinned original source. The driver artifacts and root evidence names match the existing translation service so its artifact store can seal them.

The shared `kernel_evaluation` implementation preserves PPM's public evaluation entry point. It records setup failures in fresh directories and retains bounded stdout/stderr on failed candidate processes. Reusing an existing directory fails without overwriting prior evidence. This requires the platform sandbox error-evidence update alongside the existing sandbox API.

Actual macOS integration tests passed for both kernels (four tests). For fillz, an identity candidate passed four positive/zero controls, and a clipping candidate was rejected with 10 mass-conservation failures. Neither is a full JAX fillz translation. PPM's reviewed-port pass, zero-output rejection and denied oracle read still passed after the shared-runner refactor. Nine focused tests passed in the base environment with two opt-in skips.

The macOS hard-RAM limitation and supervised-execution caveat remain. No new model calls were made for this evaluator work.
