# Isolated PPM numerical evaluation

The research module `nexus_atom_geos.ppm.isolated.evaluate` compares a supplied candidate against the pinned original Fortran xppm/yppm routines while keeping reference outputs outside the candidate process. It does not generate code, invoke a model, choose an evaluation split or certify a GEOS simulation.

This work depends on the platform's `nexus_atom_hpc.sandbox` module, merged in [platform PR #8](https://github.com/NexusATOM/nexus-atom-translate/pull/8). Install matching platform/GEOS revisions; the tested platform commit is `22b8729f61bd14633e194139d439a6f778855609`. The implementation currently supports a macOS local research runner; it has tested file/network/process restrictions and CPU/wall/output limits, but **no verified hard RAM cap**.

## Interface

```python
from pathlib import Path
from nexus_atom_geos.ppm.isolated import evaluate

result = await evaluate(
    candidate_source, frozen_cases, Path("new-private-evaluation-directory"),
    python=Path("/path/to/native/python"),
    python_base=Path("/path/to/trusted/python/runtime"),
    site_packages=Path("/path/to/jax/environment/site-packages"),
)
```

The directory must not exist; results are never silently overwritten. Cases follow the existing `ppm.validation.cases` schema. They are provided to the candidate as inputs. Expected results, compiled Fortran binaries and the comparator stay outside its readable directory. Do not put the evaluation directory inside an allowed runtime directory.

The candidate implements `checked_compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac)`, returning a JAX array with the same shape as `c` and requested precision. The trusted driver provides NumPy inputs, enables JAX float64 support, synchronizes the result and serializes raw values. The parent checks shape, precision, finite values, tolerances and case identities against retained Fortran results. Candidate-generated pass flags are never consumed. A candidate can still fabricate its output stream; it must match reference values it cannot read to be accepted.

Artifacts include candidate source, input cases, compiler commands/logs, the reference output, driver, sandbox policy, captured successful-run output, hash manifest and evaluation. These are private experiment records and are not yet sealed by the controller artifact store. An execution failure is recorded in the manifest and raised to the caller; no acceptance result is manufactured. Setup/reference failures now receive a `setup_failed` manifest from the shared kernel evaluator. Nonzero candidate exits preserve bounded stdout/stderr via the platform sandbox error-evidence API. Timeouts and output-overflow failures retain their failure classification; partial streams for those paths are not yet retained.

## Verified scope

The opt-in integration test exercised eight smoke cases: both axes and precisions, order 9, nested grid, positive and signed fields. The reviewed checked-in JAX port passed; an all-zero implementation was rejected; an explicit attempt to read the oracle failed with `PermissionError`. This is infrastructure/negative-control evidence. The existing port was supplied by the developer and must not be counted as a model-generated translation.

```sh
ATOM_TEST_MACOS_SANDBOX=1 \
ATOM_JAX_SITE_PACKAGES=/path/to/jax/environment/site-packages \
python -m pytest tests/test_ppm_isolated.py -q
```

Use a Python.org framework interpreter with JAX installed for this specific integration test. The runtime API accepts an explicitly tested alternative layout. Default tests skip actual sandbox execution when the opt-in is absent. The tested host used macOS 26.6.2, Python 3.13, JAX 0.8.0 and GNU Fortran. No speedup or full-matrix claim follows from these eight cases.

Still required for publication: frozen independent development/held-out cases, actual source-generated candidates, bounded repair paths, model-context isolation, a runtime with appropriate memory controls, durable evidence ingestion and matched-condition repeated experiments. Keep the reviewed-port regression separate from live-agent results.

## Frozen split and full APL repair demonstration

`IsolatedPPMStudyModel` now binds separate development/held-out inputs to the agentic translation service. It snapshots canonical case data, rejects duplicate IDs and overlapping numerical inputs even if IDs were renamed, checks the pinned Fortran source, and incorporates split/runtime hashes into the adapter version. The caller's later list mutations do not change frozen cases.

The pilot has 16 development cases (8×3 interior tile, seed 1907, positive/signed fields) and 16 held-out cases (11×4 tile, seed 271828, smooth/step fields). Both include axes x/y, float32/64 and orders 2/9 with nested-grid handling. It is a plumbing pilot, not a full branch-coverage or model-generalization study. `frozen_splits(pilot=False)` provides 1,368 cases per split covering all supported orders and grid modes; those larger split suites have not yet been executed through this new workflow.

With the platform's `research/agentic-translation` implementation installed, run the scripted end-to-end example:

```sh
python examples/ppm/agentic_apl_demo.py \
  --apl-checkout /path/to/Stateful-Orchestration \
  --apl-demo /path/to/nexus-atom/packages/nexus-atom-controller/examples/translation/apl_demo.py \
  --site-packages /path/to/jax/environment/site-packages \
  --output /tmp/new-private-ppm-apl-run \
  --reviewers specialist adversarial
```

The actual pinned APL runner uses a scripted orchestration model. The proposal runtime deliberately supplies an incorrect zero-output implementation, then the existing developer-reviewed port. Eight scripted role calls exercise generation, both reviews, revision and numerical repair. Development validation rejects the first candidate; the replacement passes development and then held-out evaluation. The run also verifies completed-request resume and rejects an unexecuted success claim. All arrays and source artifacts stay in component evidence, not APL shared-state summaries.

Observed run: eight scripted calls, 16+16 frozen cases, validated final candidate, 93 sealed artifacts, and one rejected unexecuted-success claim. The [sanitized evidence record](ppm-scripted-split-evidence.json) explicitly sets `live_model_calls: 0` and `publication_translation_success: false`. This proves an integrated control path, not autonomous translation quality or statistical superiority of reviewers.

The output directory includes private APL source, held-out arrays and oracle results. Do not publish it wholesale or make it readable to a live model. Only inspected, sanitized evidence should be committed. The publication study must freeze its final split and budget configuration before confirmatory trials; revising cases after inspecting failures creates a new exploratory study version.
