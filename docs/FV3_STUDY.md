# Frozen exploratory FV3 study

The checked-in [registration](fv3-study-registration.json) preserves the design
as registered before execution. Actual outcomes are recorded separately; the
all eight registered trials now have terminal exported outcomes. Creating this file performs no inference and grants no additional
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

The launcher below binds trials to persistent ledgers and APL dispatch. Before
each live run, verify protected paths and retain exact revisions, dependencies,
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

## Registered APL trial launcher

`examples/research/apl_trial.py` now binds one registered trial to the pinned APL
runner and persistent call ledger. Its coordinator uses scripted FunctionModel
dispatch; candidate inference is a separate runtime. Do not describe this as a
live-model APL planner. A terminal rejection is recorded as an outcome rather
than raising a success-only demonstration assertion.

For example, with the translation dependencies installed:

```sh
python examples/research/apl_trial.py \
  --manifest docs/fv3-study-registration.json \
  --trial fv3-exploratory-v1-fillz-combined-1 \
  --output /tmp/fv3-study-controls \
  --apl-checkout /path/to/Stateful-Orchestration \
  --apl-demo /path/to/nexus-atom/packages/nexus-atom-controller/examples/translation/apl_demo.py \
  --site-packages /path/to/jax/environment/lib/python3.13/site-packages
```

The default `offline-reject` runtime emits deliberately wrong code. This actual
APL/Fortran/JAX negative control was run: eight scripted calls, two rejected
candidates, 67 sealed component artifacts, one rejected unexecuted-success claim
and unchanged terminal replay. It is not a model-generated study result.

`--runtime codex` selects native ChatGPT subscription inference. It additionally
requires repeated `--protected-path` arguments covering solution checkouts,
installed copies, sessions/memories, prior candidates and reference evidence,
and `--inspection-dir`. The output root, manifest and inspection directory are
also protected. The current runtime protects only listed paths: a nonempty list
alone is not proof of complete isolation. Review that inventory before launch.
No API fallback or credit purchases are performed.

Before executing each live development candidate the launcher writes
`<sha256>.pending.json` in the inspection directory. An operator must inspect
that exact source and write `<sha256>.review.json` within 120 seconds:

```json
{"sha256":"<candidate digest>","decision":"execute","reviewer":"<actual reviewer identity/type>","notes":"<scope and findings of inspection>"}
```

The gate verifies the digest and saves the record with candidate evidence.
Inspection time counts against the trial deadline. Missing/rejected inspection
fails the trial. This is an intervention, not a security certification; identify
human versus supervising-assistant review accurately. Never edit a generated
candidate to make it pass. The sandbox remains mandatory after inspection.

Use a single output root per registration. Offline and live trials are separated
under that root; an existing trial directory is never automatically replayed or
overwritten. Interrupted trials retain their consumed reservations and require
inspection of actual process state before classification. This launcher does
not yet resume interrupted generation. A filesystem owner can duplicate roots;
local ledgers are not a tamper-proof global account budget. Trial JSON preserves
terminal/driver failure, call receipts, environment and revision metadata.
Keep the output tree private: it contains APL source, prompts and oracle data.
Publish only reviewed, sanitized evidence exports.

## First live outcome

The [fillz single-agent trial](../research_artifacts/fv3-exploratory-v1/fillz-single-1/README.md)
passed both 14-case splits on its first candidate, using one subscription call
and 14,262 reported input-plus-output tokens. No candidate edits or repairs were
made. Supervising-assistant source inspection is recorded as intervention.
The full registered outcomes are now available in FV3_RESULTS.md; no statistical
advantage for any configuration has been established. The earlier PPM pilot rejection remains separate evidence.


The [fillz specialist trial](../research_artifacts/fv3-exploratory-v1/fillz-specialist-1/README.md)
failed the revision response contract before numerical evaluation. All three
calls remain consumed; saved completion events report 43,725 tokens. The response
was not repaired or rerun. This failure remains part of the comparison.

Export a terminal trial without copying private APL code or oracle arrays:

```sh
python examples/research/export_trial.py \
  --trial-root /tmp/fv3-study/live/TRIAL-ID --output /tmp/reviewed-export
```

The output directory must be new. Review every export before publication. Exact
requests, final responses and candidates are preserved; local-path-bearing text
fails export rather than being silently rewritten. Failed receipts remain failed
when token observations can be recovered from saved completion events.


The remaining fillz outcomes are now retained: adversarial review failed the
revision response contract after three calls (42,091 reported tokens); combined
review passed both 14-case splits after four calls (58,660 tokens), with recorded
supervising-assistant inspection and no source edits. See [the result table](FV3_RESULTS.md).
These are four individual outcomes, not a statistically established ranking.


The [registered PPM single-agent trial](../research_artifacts/fv3-exploratory-v1/ppm-single-1/README.md)
now demonstrates a live bounded repair: the first candidate failed 12 development
checks, and the second passed all 1,368 development and 1,368 held-out checks.
Two calls reported 69,457 tokens. Both candidates and inspections are retained,
with no reviewer edits and no held-out feedback into repair.


## Completed registered comparison

All eight trials are now terminal; see [the complete results and protocol note](FV3_RESULTS.md).
The registration file stays unchanged as the pre-run design. Four trials passed
finite numerical checks and four failed response contracts. Publication artifacts
and the final evidence audit remain separate completion requirements.
