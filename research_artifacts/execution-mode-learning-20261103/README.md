# Prospective execution-mode lesson transfer

This study tests whether an **unapproved** EvidenceCuratorAgent strategy from
the completed `scalar_profile` execution-mode diagnostic helps a fresh
translation of GEOS `mappm`, a pressure-grid remapping routine. The prior
diagnostic was post-hoc and does not itself establish learning or transfer.

`registration.json` freezes the source and helper hashes, 48 development and
48 held-out cases, the staged lesson and neutral/negative control text, APL
dispatch revision, model settings, randomized blocks, code hashes, and limits.
Two repeats each compare baseline, neutral, strategy, and an authored wrong
midpoint shortcut. Every arm begins from Fortran without a JAX seed. The
generating agent never sees held-out cases or compiled oracle arrays.

The target's independent Fortran reference is compiled for float32 and
float64. Checks include elementwise agreement with Fortran, constant tracer
preservation, and identity when source and target pressure grids coincide.
The pinned Fortran routine itself has nonzero pressure-weighted budget
residual on some smooth remappings; that residual is recorded descriptively
and is **not** used as a false conservation acceptance gate. These are
routine-level checks, not full GEOS or cross-model science validation.

`curation-run.json` records the successful NOOA curator call for the final
staged lesson. `curation-attempts.json` records all three attempts by request,
receipt, and result hash: one transport-start failure under the default shell
sandbox, one proposal declined because it asked the generator to run held-out
checks, and the final corrected proposal. All full attempts remain in the
ignored private evidence tree; only the corrected, unapproved lesson is
registered. The candidate sources, private model requests, oracle arrays,
and complete APL event logs remain under `.geos-agent/` and are not
published here. `summary.json` is the hash-checked, source-free export of all
eight completed registered trials. Strategy and baseline each accepted one
of two, neutral accepted two of two, and the wrong-guidance arm accepted one
of two. The first guided repeat regressed relative to both controls. The
second baseline failed at generated Python syntax, while the second
wrong-guidance run was rejected by the safety screen before numerical
evaluation. Consequently, the study does not establish a lesson-specific
gain or justify promotion.

`midpoint-audit.json` is a separate post-hoc, deterministic, development-only
counterexample: the exact midpoint shortcut failed 16 of 48 cases against
compiled Fortran. It does not revise the registered negative-control result
or show that the generating agent actually used that shortcut.

See [the runnable tutorial](../../docs/MAPPM_LEARNING_STUDY.md) for commands
and interpretation rules.

The separate `repair-feedback-audit.json` is a post-hoc check of the first
guided trial. Two candidate execution failures were sent to repair roles as
the generic JAX traceback-filtering footer. The saved stderr contains a
specific `TracerArrayConversionError` in both cases. The audit binds this
observation to candidate, report, stderr, and trial hashes without exposing
private source or changing the registered result. A subsequent code fix
extracts the actionable exception for future, separately registered runs.
