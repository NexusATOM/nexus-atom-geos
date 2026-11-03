# A harder GEOS translation target: `fill2D`

`fill2D` is copied verbatim from the pinned GEOS-ESM/FV3 `fv_fill.F90` source
inside this repository. It updates a three-dimensional tracer field using
sign-sensitive x and y fluxes on each vertical level. A candidate must map
Fortran's one-cell halo and face indexing to JAX, preserve the source's
float32/float64 arithmetic, and return the full tile without modifying halo
cells. This is a larger spatial translation problem than the vertical-only
`fillz` or `fill_gfs` examples.

The independent Fortran oracle is compiled with a small harness. Its
qualification scope is one global nested tile with one-cell **prepopulated
periodic halos**. In that exact scope, the source populates every cell used by
the computation before calling `mpp_update_domains`, so the harness provides
a no-op halo routine. It does not model multi-tile MPI exchange. Development
and held-out splits use different shapes and random fields. Both precisions
include constant, positive, isolated-negative, checkerboard and signed-stripe
cases. Acceptance checks full-array parity with compiled Fortran, periodic
interior mass conservation, unchanged halos, and constant-field preservation.

The source and evaluator live in [`fill2d/`](../src/nexus_atom_geos/fill2d/).
The oracle test compiles the pinned Fortran and verifies that a deliberately
corrupted result fails the mass check. The sandbox preflight also rejects a
scripted zero-output JAX candidate. Those checks validate the test harness;
they do not establish that an agent has translated `fill2D` or that a learned
strategy improves it. Any such claim requires a prospective baseline,
strategy, and neutral-prompt comparison with the same model and evaluation
policy.
