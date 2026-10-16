# Shared-proposal mechanism pilot (separate from translation study)

This directory contains allowlisted exports for the prospectively registered
`fv3-mechanism-v1` pilot. Read `analysis.json` for all eight registered slots;
unrun or unexported trials are explicitly null, never implicit failures/successes.
Each completed trial retains exact requests, responses, sources, probe requests,
executed smoke/probe reports, inspections and artifact hashes. Raw orchestration
source and oracle arrays remain private. All model calls use NOOA with the same
inference model and four-call maximum; no paid fallback is configured.

The starting cases are an accepted earlier coupled FV3 candidate and an authored
two-expression mutation. They are intervention/retention cases, not new source
translations. Source, checklist and tools are shared across all arms. The final
128-case reference split is never feedback to agents. A generated test request
cannot change its oracle, tolerance or acceptance policy.

Implementation at registration: GEOS commit `a6ff01c`, platform commit `9db631f`.
The registration also hashes the relevant implementation files. Use these exact
revisions to replay the frozen protocol; subsequent interface fixes are separate.
See `docs/MECHANISM_PILOT.md` and `docs/mechanism-v1-registration.json`.

The pilot has exposed contract issues (combined Courant constraints were enforced
but absent from the agent-visible JSON Schema; the independent-proposal source
field was nullable although the backend required a complete source). Such failures
are workflow failures, not numerical evidence of a bad translation or evidence
against a particular role. They must remain in the record. Do not pool these
outcomes with the 28-trial fresh-translation comparison or interpret them as
confirmatory evidence of multi-agent superiority.

## Completed outcomes

All eight registered trials reached terminal records. Three accepted candidates,
four stopped at the combined-Courant probe constraint, and one stopped because
independent sampling required complete source despite its nullable output schema.
There were 28 physical inference calls and 986,000 reported tokens; no unknown
usage records. These are protocol failures, not failed numerical comparisons.

| Workflow | Accepted-control case | Authored-mutation case | Calls | Tokens |
| --- | --- | --- | ---: | ---: |
| repair | probe contract | accepted | 7 | 248,443 |
| checklist | probe contract | probe contract | 8 | 279,835 |
| independent | proposal contract | accepted | 5 | 176,354 |
| team | probe contract | accepted | 8 | 281,368 |

The team mutation trace supplies one concrete mechanism observation. Architecture
requested four probes; one failed despite all four smoke cases passing. The
validation action expanded coverage to eight probes while the same failure
persisted. The adversarial action restored source-order arithmetic: all nine
accumulated probes passed. Repository review extended that to 13 passing probes,
and the unchanged selected source passed the independent 128-case final split.
The original failing probe is float32, order 5, a discontinuous signed field,
`cx=-0.44`, `cy=0.43`, mass mode enabled, mass scale 0.6, background -0.4 and
amplitude 2.8. Its original maximum error was 0.00797128677368164, then zero after
repair. The same failing case appeared in two feedback steps; it is one unique
counterexample, not two independent discoveries.

General repair and independent proposals also corrected the mutation, before
any failing probe feedback. This trace demonstrates an executable collaboration
mechanism, not a team advantage. The known mutation and one observation per
case/arm limit inference; the contract failures preclude a quality ranking.

## Subsequent interface correction

After every trial terminated, a separate implementation revision made the
combined constraint visible in agent schemas, made null-source retention
consistent across all four workflows, and linked returned failed-probe IDs to
the exact submitted parameters without exposing oracle arrays. Nineteen focused
unit tests pass. This revision has not been evaluated in new live trials and does
not change any result above. Replaying the original protocol requires the pinned
implementation commits; a revised live study needs a new registration identity.
