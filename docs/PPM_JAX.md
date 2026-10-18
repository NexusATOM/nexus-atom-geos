# GEOS FV3 xppm/yppm → JAX: offline case

This case ports the pinned `xppm`, `yppm` and required `pert_ppm` behavior to JAX CPU and checks it against compiled original Fortran. It is a reviewed implementation of these particular routines, **not a general Fortran translator or a measurement of autonomous agent translation ability**. APL can delegate the complete qualification through the existing translation request/result boundary.

For a **model-generated** translation with NOOA roles, actual APL delegation,
recorded calls and an interactive handoff view, use the
[PPM orchestration tutorial](GEOS_PPM_ORCHESTRATION_TUTORIAL.md). The reviewed
implementation on this page is a separate offline control.

## Supported interface and qualification matrix

Upstream: GEOS-ESM/GFDL_atmos_cubed_sphere at `019ce53fa646442ba026a3ebc3512709a6f04612`, `model/tp_core.F90`. The source, SHA-256 manifest, upstream license and notices ship in `nexus_atom_geos/ppm/upstream`. Original routine bodies and module constants are extracted verbatim into a minimal module. The wrapper exposes originally private routines without changing their bodies. GNU Fortran bounds checks are enabled; double precision uses explicit default-real promotion flags recorded with the build.

The public host entry point is `checked_compute(q, c, spacing, axis=..., order=..., nested=..., grid_type=..., lim_fac=...)`. It validates the supported layout and finite inputs before calling the JIT primitive `compute`.

| Property | Contract / tested scope |
|---|---|
| Direction | axis 0 = xppm; axis 1 = yppm; arrays retain logical Fortran `(i,j)` axis order |
| Tile layout | Full normalized active interval `1:n`, exactly three halo cells each side along the transport axis; at least six interior cells |
| Input/output | X: q/spacing `(n+6,m)`, c/output `(n+1,m)`; Y: q/spacing `(m,n+6)`, c/output `(m,n+1)` |
| Orders | Positive 1–13 and negative -1 through -6; all others rejected |
| Precision | Matching float32 or float64; float64 requires explicit JAX x64 enablement |
| Grid | Nested; non-nested periodic (`grid_type=3`); non-nested cubed-sphere (`grid_type=0`, both physical ends). Types 1/2 follow the same `<3` branch but are not separate matrix entries |
| Data | Finite values; positive spacing; Courant magnitude at most 1; finite limiter factor |
| Matrix | Two non-square shapes: `(n,m)=(8,3),(17,5)`; both axes, 19 orders, 3 grid modes, 2 precisions, 6 field patterns = **2,736 cases** |
| Fields | Constant, smooth, step, random positive, random signed, tiny values; nonuniform spacing and mixed Courant signs including ±1 and zero |
| Acceptance | Each output element: float64 `abs(error) <= 2e-12 + 2e-12*abs(reference)`; float32 `3e-6 + 3e-6*abs(reference)`; exact case IDs, shapes and dtypes; finite results; constant-field check |

These tolerances are engineering qualification thresholds, not GEOS science-owner-approved production tolerances. The test matrix uses `lim_fac=1.5`. Arbitrary subdomain offsets, MPI decomposition, distributed halos/corner exchange, full `fv_tp_2d` transport, GPU execution, gradients, Julia and CUDA are outside this milestone. The host API rejects malformed shapes/configurations; it cannot infer whether caller-supplied halos represent valid physical data.

`pert_ppm` implements both the positive-definite and standard boundary limiter. JAX selects may evaluate inactive expressions, so zero denominators in inactive limiter expressions are replaced with harmless values. This preserves tested forward outputs; it is not gradient certification.

## Install and run

Use Python 3.12/3.13, GNU Fortran on PATH, and the two active Nexus checkouts.
The consolidated platform includes the translation service and generic APL
example. No credentials or model configuration are required for component execution.

From the workspace root:

```bash
python3 -m venv .ppm-venv
.ppm-venv/bin/python -m pip install \
  -e ./nexus-atom-translate/packages/nexus-atom-core -e ./nexus-atom-translate/packages/nexus-atom-hpc \
  -e ./nexus-atom-translate/packages/nexus-atom-science -e ./nexus-atom-translate/packages/nexus-atom-agents \
  -e './nexus-atom-translate/packages/nexus-atom-controller[dev,translation,apl-test]' \
  -e './nexus-atom-geos[dev,translation]'

JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu .ppm-venv/bin/python \
  -m nexus_atom_geos.ppm.demo --output /tmp/fv3-ppm-example
```

Repeating the component command with the same output directory verifies and reuses its sealed result. Changing request identity or pinned source is not a silent retry. Interrupted execution requires the explicit recovery procedure in the Controller integration guide.

For the actual local APL orchestrator with a scripted model, choose a fresh output directory:

```bash
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu .ppm-venv/bin/python \
  -m nexus_atom_geos.ppm.demo --output /tmp/fv3-ppm-apl \
  --apl-checkout Stateful-Orchestration \
  --apl-demo nexus-atom-translate/packages/nexus-atom-controller/examples/translation/apl_demo.py
```

The example first rejects an unexecuted success claim, delegates the registered PPM request, validates original Fortran versus JAX, then verifies completed-result reuse. APL source is exported from the authorized local checkout to the output directory. Do not commit that private source or its transcripts. No APL pushes occur.

## Agent improvements and use

The new offline `routine-context` command collects **complete** requested Fortran subroutine bodies, same-file CALL dependencies, exact line ranges, source hashes, declarations including array bounds, module parameters and unresolved dependencies. It fails on insufficient budget instead of silently truncating a routine. It is a lexical free-form inventory, not a Fortran parser or proof of complete dependencies.

```bash
.ppm-venv/bin/geos-agent routine-context \
  --root nexus-atom-geos/src/nexus_atom_geos/ppm/upstream \
  --file tp_core.F90 --routine xppm --routine yppm > /tmp/ppm-context.json
```

Review this packet before proposing changes. `examples/ppm/specialists.yaml` supplies optional Fortran translation, JAX numerics and adversarial review profiles for the existing `--specialists` / `--objective-tag jax` mechanism. Profiles are advisory and require an explicitly enabled model to reason; loading them does not itself translate code or establish acceptance. Existing offline investigation remains provider-free. No live specialist calls were made during qualification.

## Evidence and benchmarking

`report.json` links the component receipt, acceptance evaluations and sealed artifact hashes. Within its experiment directory:

- `cases.json`: the complete input/configuration matrix.
- `float32/` and `float64/`: extracted original reference, driver, binary and compiler commands/logs.
- `reference.json`: original Fortran outputs and process-level elapsed times.
- `candidate.py`: the exact reviewed JAX port executed.
- `observations.json`: candidate outputs, dtype, JAX/Python/device metadata, first-call and five synchronized resident-input timings.
- `validation.json`: per-precision maximum errors, rejected cases and limitations.

The first-call metric includes host validation and transfer, and compilation on cache misses. Steady timings exclude host validation and transfer. Fortran process timings include launch and text I/O. **Do not divide these different timing scopes to claim speedup.** These small tiles qualify correctness and workflow plumbing; a meaningful performance experiment needs larger representative tiles and equivalent resident-data Fortran timings.

Tests also reject deliberately wrong/nonfinite outputs, missing cases, and candidate overwrites of the reference evidence. This is an integrity check, not a sandbox for hostile Python: the backend and candidate remain operator-reviewed code. A separate manufactured periodic uniform-grid update checks mass preservation and nonnegative output for one positive order-9 case in both directions. That limited invariant test does not certify the full model's transport or conservation.

```bash
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu .ppm-venv/bin/python -m pytest \
  nexus-atom-geos/tests/test_ppm.py nexus-atom-geos/tests/test_fortran_packet.py \
  nexus-atom-geos/tests/test_ppm_integration.py -q
```

See `PPM_JAX_VALIDATION.md` for the executed checkpoint. Hosted CI requires access to private Nexus sibling repositories; local results must not be described as hosted CI success.

## Ownership and next stage

APL coordinates the project. Nexus's bounded component owns request identity, execution, recorded evidence and deterministic acceptance. The GEOS adapter owns reference cases and policy; the backend supplies the pinned-source port. No new repository is introduced.

Next: have the GEOS owner confirm production precision, order/grid configurations and tolerances; add captured representative inputs and subdomain support; then evaluate model-generated candidate patches against this fixed oracle. Keep held-out cases for that experiment. Full GEOS integration and GPU qualification require separately authorized work.
