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
registration. Those preflights check the wiring only. All 12 amended live
trials then reached terminal results. The [source-free summary](summary.json)
checks the registration, pinned source, guidance handoffs, trial receipts and
evaluator reports. All arms passed all 48 held-out cases after at most two
candidates. The values below are in preregistered repeat order; tokens are
reported by the inference service and elapsed time includes inspection.

| Guidance | Held-out acceptance | Candidates | Physical calls | Reported tokens | Elapsed seconds |
| --- | ---: | --- | --- | --- | --- |
| Baseline | 3/3 | 1, 1, 2 | 4, 4, 8 | 136,694; 137,302; 276,687 | 723; 507; 707 |
| Neutral | 3/3 | 2, 1, 1 | 8, 4, 4 | 278,145; 135,484; 136,023 | 725; 414; 356 |
| Curated strategy | 3/3 | 1, 1, 1 | 4, 4, 4 | 140,347; 136,871; 135,955 | 418; 387; 376 |
| Authored negative | 3/3 | 2, 2, 1 | 8, 8, 4 | 280,054; 273,343; 137,504 | 889; 770; 376 |

The strategy passed on its first candidate in every repeat and used 12 calls
in total, versus 16 for baseline and 16 for neutral guidance. That is a
descriptive 25% aggregate call reduction among accepted trials. The paired
savings occurred in different blocks: strategy saved four calls versus
neutral in repeat one and four versus baseline in repeat three; repeat two
was a four-call tie across all three. It therefore did **not** show a
repeatable lesson-specific advantage over both controls. The third baseline
candidate initially failed a JAX branch-type check, a failure mode the
lesson anticipated, but the matched neutral candidate passed first try.
This supports a plausible mechanism, not causal attribution to the lesson.
The strategy remains staged and unqualified for production reuse.

All three negative-prompt translations passed, but their accepted code used
partial-overlap integration and sequential fill instead of the suggested
shortcut. The [post-study decision](negative-control-decision.json) records
the three candidate hashes and rejects the authored shortcut based on the
pre-study deterministic audit. A passing model response to a bad prompt is
not evidence that the bad rule works.

The [private file inventory](private-inventory.json) hashes all 2,049 files
in the completed local execution tree, including generated candidates, APL
state, inference receipts and evaluator outputs. It was made after the
study, so it is provenance rather than a preregistered result. Full candidate
source and oracle arrays remain in the ignored `.geos-agent/` execution tree.
Keep that private tree to verify the public hashes; the inventory alone
cannot reconstruct its contents.
See the [operator tutorial](../../docs/MAPN_TRACER_LEARNING_STUDY.md) for the
replay and analysis commands.
