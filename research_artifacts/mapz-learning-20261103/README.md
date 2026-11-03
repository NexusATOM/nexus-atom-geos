# Frozen vertical-profile transfer study

`registration.json` was frozen before any live `ppm_profile` or `cs_profile`
candidate was generated. It binds the PPM-derived staged strategy, a neutral
prompt, and an explicitly authored negative control to two different routines
from pinned `fv_mapz.F90`. The randomized two-block design contains 16 trials.
The file hashes bind the evaluator, runner, GEOS agent methods, APL dispatch,
controller, source bodies, split inputs and inference settings. The APL
repository is referenced by revision and is not redistributed here.

An offline NOOA/APL control with a scripted wrong JAX candidate was executed
after freezing and rejected. It used no model calls and is not a scientific
translation result. Live trial trees contain source prompts, APL snapshots,
private oracle arrays and model receipts; keep them under ignored
`.geos-agent/` rather than committing them. `summary.json` is the source-free
export of all 16 registered outcomes, and `delayed-audit.json` records a
separate check of the unchanged candidate from one inspection timeout.

The harder `cs_profile` routine exposed a stable baseline failure in two
float64/order-10 step cases: both unguided runs exhausted 12 calls and three
candidates without passing. The staged strategy passed in two runs using
8 and 4 calls, but neutral presentation guidance passed both in 4 calls.
Neither this contrast nor the easier `ppm_profile` trials establishes a
benefit specific to the curated lesson or token savings. The negative guidance
was deliberately authored for this test and is not a curator-produced lesson.
The staged strategy remains unapproved and unqualified.

One registered `ppm_profile` strategy trial stopped at a 600-second manual
inspection deadline after generation. Its candidate later passed all 54
development and all 54 held-out cases unchanged. That audit clarifies
numerical behavior but does not convert the registered timeout into a win.
After the timeout, a separately committed deterministic candidate screen
replaced manual safety inspection. This operational amendment changes
inspection latency, so end-to-end wall times across the boundary are
descriptive; calls and reported tokens remain directly recorded.
