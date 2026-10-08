# Frozen exploratory FV3 study

The checked-in [registration](fv3-study-registration.json) describes **unrun**
experiments. Creating this file performs no inference and grants no additional
billing authorization. It does not replace the exhausted two-call subscription
pilot ledger or retrospectively reclassify that pilot's rejected PPM proposal.

The eight planned trials cover PPM and fillz, each with single, specialist,
adversarial and combined configurations. Each receives the same ceiling of eight
native subscription calls, two numerically evaluated candidates and 600 seconds.
At most 64 calls are possible across the registration. Early success stops a
trial. A single-agent attempt costs one call; a reviewed attempt costs three or
four, so actual usage is intentionally reported separately. This is a comparison
under equal ceilings, **not equal consumed tokens or dollars**. Hard token limits
are unavailable in the current native runtime; subscription dollar cost is unknown.

There is one trial per kernel/condition. This is an exploratory demonstration,
not enough replication for a reliable superiority claim. Report individual
outcomes and actual calls/tokens, not confidence intervals treating numerical
cases as independent agent trials. Fixed execution order and model-alias drift
are additional limitations. Further replication requires a new registration,
with its count chosen before observing those outcomes.

PPM uses the full split rather than the 16-case pilot: all qualified order/mode
combinations, separate development and held-out tile sizes/seeds. Fillz uses
14 development and 14 held-out cases. Both are FV3 routines; this does not
establish ECCO, ModelE, Julia, GPU or full-model science support. Source,
evaluator-file and case hashes are frozen without exposing held-out inputs in
agent prompts. Source isolation must also protect the registration, evaluators,
prior candidates and reviewed ports at runtime.

Generate a separate registration offline from the repository root:

```sh
python -m nexus_atom_geos.research_study \
  --study-id my-fv3-study --output /tmp/my-fv3-study.json
```

The output must not exist. The loader verifies the specification digest; exclusive
creation prevents accidental overwrite. These checks are not tamper-proof against
an operator who rewrites both content and hash. Git provides the reviewable
registration history. Never amend a registration after observing its held-out
results; use a new version and disclose the change.

## Remaining execution gates

The registration is not yet a live study runner. Before running it, bind each
trial to a persistent ledger and the APL dispatch path, verify protected paths,
record exact platform/GEOS revisions and dependency versions, and retain all
prompts, proposals, errors and deterministic evidence. A global study wall-clock
limit must not be confused with each trial's limit.

The macOS evaluator still lacks a verified hard RAM limit. Any human inspection
of generated source must be retained as intervention; such trials cannot be
described as unattended. Held-out evaluation occurs only after development
acceptance and never feeds repairs. Transport, syntax, timeout, execution and
budget failures remain outcomes. Unrun trials remain explicitly unrun.

Current actual evidence is documented separately in the
[subscription pilot](../research_artifacts/subscription-pilot-v1/README.md),
[fillz reference qualification](FILLZ_REFERENCE.md) and
[isolated evaluator](PPM_ISOLATED_EVALUATION.md).
