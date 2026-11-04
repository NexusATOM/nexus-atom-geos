# Prospective multi-tracer lesson-transfer study

This study asks whether an evidence-curated strategy from the completed GEOS
`map_scalar` translation improves a different Fortran-to-JAX translation:
`mapn_tracer`. The target maps three tracers with mixed reconstruction orders
and an optional sequential, mass-conservative fill. The curator saw the
completed `map_scalar` evidence and did not see this target source or its
development and held-out inputs. The [staged lesson](ec0c22d75fbd5050f60005989b30d3912d7ea5a327248a14e5021cfe4434314b.staged.json)
is experimental, not production agent guidance. Its evidence hashes and one
curation call are recorded in [curation-run.json](curation-run.json).

The original [registration](registration.json) froze three randomized blocks of four
conditions: baseline, curated strategy, neutral guidance, and deliberately
wrong midpoint/local-clipping guidance. Every trial starts from pinned Fortran
without a JAX seed, using the same model/settings and a maximum of three
candidates and 12 physical inference calls. There is no inference or
inspection deadline. The evaluator keeps its generated-code resource guard.
The primary endpoint is independent held-out acceptance; effort among matched
accepted trials is secondary. No optional stopping or promotion from this
single target is permitted.

Forty-eight development and 48 disjoint held-out cases cover two precisions,
constant/smooth/step tracers, aligned/remapped grids, two mixed order plans,
and fill enabled/disabled. Acceptance requires agreement with compiled
Fortran plus separate constant-tracer, identity-grid, nonnegativity, and
per-tracer mass checks. The local APL stateful orchestrator dispatches the
task to the GEOS agent workflow. Generated JAX runs in an isolated sandbox;
held-out arrays are never supplied to the agents.

The original live run was stopped as an invalid infrastructure pilot after
its first two terminal trials. Both reached sandbox signal `-24` before
numerical output because the generated-code CPU limit silently defaulted to
60 seconds. [pilot-abort.json](pilot-abort.json) records the two trial and
evaluator hashes; neither outcome enters the amended comparison. A
development-only [preflight](candidate-limit-preflight.json) then reran the
*same* neutral candidate with an explicit 1,800-second CPU / 3,600-second
wall limit. It passed all 48 compiled-Fortran and physics cases without any
additional model call or access to held-out cases. This demonstrates that the
pilot failure was a compute-limit artifact, not a numerical rejection.

The [amended registration](registration-amended.json) binds the excluded pilot,
preflight, updated evaluator, and explicit compute limits. It retains the
same source, cases, model settings, four conditions, randomization seed, and
acceptance policy, and starts every arm afresh. Inference and inspection
remain without a deadline. The generated-code sandbox still has an explicit
resource guard. Analyze only the amended run as the prospective comparison.

The [negative-control audit](midpoint-audit.json) is a deterministic,
development-only JAX counterexample, not a generated trial. Replacing
partial-overlap integration with a source-layer midpoint and replacing
sequential fill with local clipping failed 32 of 48 numerical and 32 of 48
physical development checks. This demonstrates why the shortcut must not
become reusable guidance; it does not predict how a model will respond to
the negative prompt.

Offline, scripted zero-output candidates reached terminal rejection through
the same local APL and GEOS path both before the pilot and under the amended
registration. Those preflights check the wiring only. Amended live findings
and the complete private-file inventory will
be added after all registered trials reach terminal outcomes. Full candidate
source, APL state, inference receipts, and oracle arrays are kept in the
ignored local `.geos-agent/` execution tree, not in this public directory.
See the [operator tutorial](../../docs/MAPN_TRACER_LEARNING_STUDY.md) for the
replay and analysis commands.
