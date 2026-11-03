# Prospective `map_scalar` strategy-transfer study

This study asks whether a new EvidenceCuratorAgent strategy derived from the
completed `mappm` translation improves a fresh GEOS Fortran-to-JAX task.
`map_scalar` is a separate 153-line routine with optional top and bottom
extension branches; its compiled source extract with profile helpers has
1,016 lines. It remains within the same GEOS vertical-mapping component, so
this is within-family transfer, not cross-model generalization.

The curator saw only completed origin artifacts: pinned `mappm` Fortran,
accepted and failed JAX candidates, a hash-checked eight-trial summary,
repair-feedback audit, and a deterministic negative-control audit. It did not
see the `map_scalar` source or any of its cases. The staged lesson advises the
generating role to normalize array inputs to JAX arrays, preserve source
branch order and partial-overlap integration, and check compiled behavior on
development cases. It is unapproved and not installed as production agent
guidance. `curation-run.json` records the model call and evidence hashes.

The first `registration.json` was stopped as an invalid infrastructure pilot:
an inner translation-agent task used a hidden 600-second default timeout.
`pilot-abort.json` records its two terminal outcomes and one interrupted
trial, the original and fixed code hashes, and the exclusion rule. No pilot
outcome is pooled with the amended study. The translation backend fix is
independently tested in the NexusATOM platform repository.

`registration-amended.json` freezes two randomized blocks of baseline, neutral,
strategy, and deliberately wrong midpoint/ignored-boundary guidance. Every
arm starts from Fortran without a JAX seed, with the same model, inference
settings, 12-call/three-candidate ceiling, source, and acceptance policy.
Forty-eight development and 48 disjoint held-out cases cover two precisions,
two variable modes, two reconstruction orders, constant/smooth/step fields,
and aligned versus extended remapped pressure grids. Independent compiled
Fortran, constant-field preservation, and identity-grid behavior determine
acceptance. Generated code runs in an isolated sandbox after hash-bound
screening. Inference and inspection have no wall-clock deadline; the
generated-code sandbox retains its resource guard. No held-out oracle arrays
are supplied to the agents.

An offline APL/GEOS trial with a scripted zero-output candidate reached a
terminal rejection before live inference. This qualifies the plumbing, not
the numerical success of any model-generated candidate. All eight amended
live trials then reached terminal outcomes. The [source-free summary](summary.json)
hash-checks the registration, source snapshot, guidance handoffs, trial
records and numerical reports. Results below retain the preregistered
repeat order; tokens are reported by the inference service, not a monetary
cost estimate.

| Guidance | Held-out acceptance | Candidates | Physical calls | Reported tokens | Elapsed seconds |
| --- | ---: | --- | --- | --- | --- |
| Baseline | 1/2 | 2, 2 | 8, 8 | 287,787; 284,991 | 908; 903 |
| Neutral | 2/2 | 2, 3 | 8, 12 | 284,785; 436,878 | 941; 1,268 |
| Curated strategy | 1/2 | 1, 1 | 4, 1 | 144,241; 35,676 | 505; 184 |
| Authored negative | 2/2 | 1, 2 | 4, 8 | 137,067; 298,651 | 436; 1,028 |

The first strategy run passed all 48 development and 48 held-out cases on
its first candidate, saving four calls against the accepted neutral run.
The second strategy run produced Python with an unmatched parenthesis on its
first generation call and stopped before development or held-out evaluation;
its low call and token counts are therefore *not* an efficiency success.
The platform backend was corrected after this study to feed generated syntax
errors into the next repair attempt; the registered rejection remains unchanged.
Both neutral runs passed after repair. The strategy did not improve
acceptance over neutral guidance, and its first-run effort advantage did
not replicate. It remains staged and unqualified. This is a negative result
for the specific compounding-improvement hypothesis tested here, not proof
that reusable lessons cannot help on other tasks.

Both authored-negative runs passed, but their accepted candidates computed
partial-layer overlap integrals rather than following the suggested midpoint
shortcut. The second required repair of a float64 discrepancy. Those passes
show that the wrong prompt did not force the wrong algorithm; they do not
validate the shortcut or establish that the negative guidance was beneficial.

The separate post-registration `midpoint-audit.json` evaluates the authored
wrong shortcut as a deterministic JAX implementation on development cases
only. It disagrees with compiled `map_scalar` Fortran on 16 of 48 cases.
`negative-lesson-rejection.json` binds that audit and the prior `mappm`
midpoint audit to their distinct frozen sources, splits, candidate hashes and
private validation reports. Both fail 16 of 48 cases, so the shortcut is
explicitly rejected for reuse. These audits neither change the registered
agent trials nor prove that a model-generated candidate followed the rule.

The [private file inventory](private-inventory.json) hashes all 1,382 files
in the completed local execution tree, including candidate sources, APL
state, inference receipts and evaluator outputs, without publishing their
contents. It was generated after the study, so it is provenance rather than
a preregistered analysis. Keep that private tree to verify the inventory;
the public hashes alone cannot recreate it.

See [the operator tutorial](../../docs/MAP_SCALAR_LEARNING_STUDY.md) for
replay and analysis commands. Full candidate source, APL state, inference
requests, and oracle arrays remain in the ignored private `.geos-agent/`
execution tree; this directory retains source-free provenance and results.
