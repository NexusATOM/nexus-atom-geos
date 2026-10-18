# Offline PPM qualification checkpoint — 2026-10-07

The actual local APL runner delegated the registered GEOS FV3 PPM request. It rejected one unexecuted completion claim, accepted independently validated evidence, and verified completed-result reuse. No paid model, CUDA, Discover or other GPU execution occurred. APL's checkout was unchanged.

## Executed numerical results

All **2,736** reference comparisons passed across the documented two-shape matrix:

| Precision | Maximum absolute error |
|---|---:|
| float64 | 4.440892098500626e-16 |
| float32 | 2.384185791015625e-7 |

The reference used original `xppm`, `yppm`, `pert_ppm` bodies and module constants from GEOS revision `019ce53fa646442ba026a3ebc3512709a6f04612`, compiled independently with GNU Fortran, bounds checks, no fast math, and recorded precision flags. JAX 0.8.0 ran on CPU with Python 3.13.1. These are forward-value engineering results under the stated tolerances, not bitwise equivalence or full GEOS science acceptance.

The PPM and routine-context suite passed **19 tests**, including the full matrix, wrong-output/nonfinite/missing-case negative controls, unsupported inputs, explicit precision handling, complete dependency packets, and the limited manufactured periodic-update invariants. The 16 non-matrix kernel tests also passed against the installed wheel after moving to the nondeprecated JAX precision context API. The Controller translation regression suite passed **18 tests**, including the existing AXPY APL example after generalizing its request/registry inputs. A further adapter test passed, verifying that candidate execution cannot overwrite the recorded reference unnoticed (20 focused tests total across these runs). These test counts describe different suites; the 2,736 comparisons are inside one matrix test.

The broader GEOS regression run passed **108 tests**, with **1 optional-JAX module skipped**, and **92.12% GEOS Agent coverage** (80% required). That JAX module was exercised separately in the focused environment above. Ruff, formatting, repository documentation links, migration-history checks and source/wheel builds passed. The wheel includes pinned reference source and license files.

## Timing evidence

[Machine-readable summary](ppm-validation.json) records the environment and result. Small qualification tiles produced a median resident-input JAX dispatch of about **7.50 microseconds**, measured with synchronization. The median first host call was about **34.0 microseconds**, including validation/transfer and compilation on cache misses. The median Fortran process time was about **3.08 milliseconds**, including process launch and text I/O.

**These are different scopes and do not establish speedup.** A performance qualification needs larger representative inputs and comparable in-process resident-data reference measurements. Compilation is not isolated by the current first-call measurement.

Raw component artifacts remain local under the demo output directory. They include original/candidate source, compiler commands, outputs, timings and sealed hashes. The APL demo directory also contains private APL source and transcripts and must not be published. Only the sanitized aggregate summary is committed here.

## Remaining qualification

- Production-owner agreement on precision, supported configurations and tolerances.
- Captured GEOS inputs; arbitrary subdomain layouts and MPI/corner/halo integration.
- Full transport-update and scientific diagnostics; gradients and GPU execution.
- A controlled live-model translation experiment using held-out validation cases.
- Hosted GEOS CI access to the private consolidated platform repository;
  configuring a workflow is not evidence that it ran.

The port is reviewed code tied to the pinned source, not a general source-to-source compiler. Optional specialist profiles were validated as configuration; no live specialist reasoning was invoked.
