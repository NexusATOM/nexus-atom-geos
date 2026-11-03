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
the numerical success of any model-generated candidate. The prospective
study will report all registered trials, including syntax, safety, transport,
and numerical failures separately. A positive transfer claim requires the
strategy to beat both baseline and neutral; a passing wrong-guidance run
does not mean the generated candidate followed the wrong instruction.

The separate post-registration `midpoint-audit.json` evaluates the authored
wrong shortcut as a deterministic JAX implementation on development cases
only. It disagrees with compiled `map_scalar` Fortran on 16 of 48 cases.
`negative-lesson-rejection.json` binds that audit and the prior `mappm`
midpoint audit to their distinct frozen sources, splits, candidate hashes and
private validation reports. Both fail 16 of 48 cases, so the shortcut is
explicitly rejected for reuse. These audits neither change the registered
agent trials nor prove that a model-generated candidate followed the rule.

See [the operator tutorial](../../docs/MAP_SCALAR_LEARNING_STUDY.md) for
replay and analysis commands. Full candidate source, APL state, inference
requests, and oracle arrays remain in the ignored private `.geos-agent/`
execution tree; this directory retains source-free provenance and results.
