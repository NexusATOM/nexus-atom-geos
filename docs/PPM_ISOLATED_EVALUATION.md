# Isolated PPM numerical evaluation

The research module `nexus_atom_geos.ppm.isolated.evaluate` compares a supplied candidate against the pinned original Fortran xppm/yppm routines while keeping reference outputs outside the candidate process. It does not generate code, invoke a model, choose an evaluation split or certify a GEOS simulation.

This work depends on the platform's `nexus_atom_hpc.sandbox` module, merged in [platform PR #8](https://github.com/NexusATOM/nexus-atom/pull/8). Install matching platform/GEOS revisions; the tested platform commit is `22b8729f61bd14633e194139d439a6f778855609`. The implementation currently supports a macOS local research runner; it has tested file/network/process restrictions and CPU/wall/output limits, but **no verified hard RAM cap**.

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

Artifacts include candidate source, input cases, compiler commands/logs, the reference output, driver, sandbox policy, captured successful-run output, hash manifest and evaluation. These are private experiment records and are not yet sealed by the controller artifact store. An execution failure is recorded in the manifest and raised to the caller; no acceptance result is manufactured. Failures during setup/reference compilation may precede that manifest and must be captured by the enclosing study runner. Full failed-process streams are not retained by the current sandbox API.

## Verified scope

The opt-in integration test exercised eight smoke cases: both axes and precisions, order 9, nested grid, positive and signed fields. The reviewed checked-in JAX port passed; an all-zero implementation was rejected; an explicit attempt to read the oracle failed with `PermissionError`. This is infrastructure/negative-control evidence. The existing port was supplied by the developer and must not be counted as a model-generated translation.

```sh
ATOM_TEST_MACOS_SANDBOX=1 \
ATOM_JAX_SITE_PACKAGES=/path/to/jax/environment/site-packages \
python -m pytest tests/test_ppm_isolated.py -q
```

Use a Python.org framework interpreter with JAX installed for this specific integration test. The runtime API accepts an explicitly tested alternative layout. Default tests skip actual sandbox execution when the opt-in is absent. The tested host used macOS 26.6.2, Python 3.13, JAX 0.8.0 and GNU Fortran. No speedup or full-matrix claim follows from these eight cases.

Still required for publication: frozen independent development/held-out cases, actual source-generated candidates, bounded repair paths, model-context isolation, a runtime with appropriate memory controls, durable evidence ingestion and matched-condition repeated experiments. Keep the reviewed-port regression separate from live-agent results.
