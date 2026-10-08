# Post-hoc controlled arithmetic audit

This supplemental experiment changes exactly two transverse flux-divergence
expressions in the accepted coupled-transport candidate. It invokes no model,
alters no original candidate or registered outcome, and is excluded from agent
success counts. The complete mutation and split hashes were written before
executing control and mutant.

The control passes all 128 development and 128 held-out cases. Factoring the two
expressions fails 2 development and 6 held-out cases, despite passing the frozen
physical-invariant checks. The maximum held-out absolute flux difference is
0.002237170934677124. These observations demonstrate sensitivity to arithmetic
reassociation in this implementation and workload. They do not establish a new
physical parameterization or climate-level impact.

`factored-mutant.py` is an explicitly authored experimental mutation, not a
model-generated candidate. `manifest.json` binds its source and replacements;
`audit.json` retains both versions' numerical reports. Raw oracle arrays remain
private. Reproduce with `examples/research/audit_transport_arithmetic.py` and the
candidate identified by the manifest hash.
