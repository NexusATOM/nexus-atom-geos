# NOOA integration pilot evidence

These exports belong to the separately preregistered `fv3-nooa-pilot-v1` study.
They must not be pooled with `fv3-exploratory-v1` as if the runtime were unchanged.
All eight registered trials have terminal exports: six accepted translations and
two timeouts. The single configuration accepted four of four trials; combined
review accepted both fillz trials and timed out in both PPM trials. These small
counts do not establish a causal reviewer ranking.

Each `summary.json` hashes its retained files. Candidate modules and original
responses are unchanged. Private state-machine source and raw reference arrays
are excluded. The numerical environment is separate from provider dependencies.
This pilot does not qualify a representative GEOS benchmark or validate coupled
model science. See `docs/NOOA_PILOT.md` and `docs/nooa-pilot-registration.json`.

All four fillz trials passed 14 development and 14 held-out checks, including
mass and applicable nonnegativity criteria. The first PPM single trial repaired
216 development failures and then passed all 1,368 held-out cases; the second
passed on its first candidate. The final reviewed PPM trial retained 402 float64
development failures before reaching its total 600-second limit during repair.
The earlier reviewed PPM trial timed out in adversarial review.

Twenty-four physical calls report 615,940 known input/output tokens; usage for
two interrupted calls is unknown. Counts exclude supervising and implementation
work, and do not establish a billing cost. Supervising-assistant source inspection occurred before execution;
this is not independent human scientific approval.

Host timing note: local platform/GEOS regression checks ran during the first two
trials. Elapsed times include inspection and are workflow observations, not
controlled inference or numerical performance benchmarks.
