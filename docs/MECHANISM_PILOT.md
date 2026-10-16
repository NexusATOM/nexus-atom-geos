# Shared-proposal executable-evidence pilot

This prospective eight-trial pilot follows the completed 28-trial comparison; it
must not replace or be pooled with those fresh-translation outcomes. It tests
retention and repair of the same two starting proposals: a previously accepted
coupled FV3 transport translation and its explicitly authored arithmetic mutation.
The mutation's existence was known to the investigator before registration.

Four workflows receive identical source, interface, checklist, probe tools and
four inference-call ceilings: sequential general repair, checklist-guided general
repair, four independent proposals, and architecture → validation → adversarial
→ repository role-conditioned workers. The team uses the same NOOA worker class
and model with different role context, not independently trained experts. The
independent arm selects its first development-passing proposal; sequential arms
select their last. Agents receive executed smoke/probe feedback, never final-test
inputs, oracle arrays, case-origin labels or the earlier mutation audit.

Agents request bounded data-only probe parameters. Trusted code generates 6×8
periodic inputs and compares the candidate to original Fortran and physical
invariants. The four constant-field smoke cases do not reveal the seeded defect.
The final 128-case split is fixed and separate. Source revisions require a human
or supervising assistant's recorded inspection bound to the exact source hash.
No inspection may correct generated source silently.

The frozen [registration](mechanism-v1-registration.json) contains source and
implementation hashes, randomized order, resource ceilings and stopping rule.
There is one observation per case/arm, no significance claim, and no independent
model-family replication. Equal call ceilings are not matched token cost.
Unrun trials and failures remain visible. No new trial starts after 22:00 UTC on
8 October 2026; model access failures stop the campaign. No paid fallback exists.

Qualification before live inference: 13 unit tests pass; original control passes
smoke, discriminating probes and final checks; the mutation passes smoke but
fails probes and final checks. A provider-free FakeLLMClient run traverses NOOA,
the pinned Stateful-Orchestration adapter and final validation successfully.

Run `examples/research/run_mechanism_campaign.py --help` for the explicit paths.
A live supervisor must inspect pending sources in `--inspection-dir` within the
registered 180 seconds. Raw output contains private orchestration files and
oracle data: publish only allowlisted source, actions, summaries and reports.
This pilot can identify mechanisms, but cannot establish general multi-agent
superiority, new physics, or full-GEOS readiness.

## Completed pilot and subsequent fixes

The [complete results](../research_artifacts/fv3-mechanism-v1/README.md) retain all
eight outcomes: three acceptances, four probe-contract failures and one
proposal-contract failure, using 28 calls and 986,000 reported tokens. The team
mutation trial supplies one executed counterexample-to-repair trace; general
repair and independent proposals also correct that same mutation. No team
superiority is established.

After completion, the interface was revised to expose the combined Courant
constraint, give null a consistent retain-source meaning, and return probe IDs
with their original parameters. Nineteen focused tests pass. These fixes have no
new live evaluation. The frozen manifest intentionally rejects this revised code;
use GEOS commit `a6ff01c` and platform commit `9db631f` to replay the original
protocol. Any corrected live study requires a new identity and registration.

## Corrected-interface replication (v2)

The new `mechanism-v2-registration.json` prospectively repeats all eight case/arm
combinations with the corrected interface, a newly randomized order, and the same
four-call ceiling, model, source inputs, and numerical policy. The v1 outcomes
remain immutable. This jointly evaluates the three interface fixes; it cannot
isolate their individual causal effects. The known starting proposals and reused
final split make this interface qualification, not new generalization evidence.
No model receives the prior trial results or final-test arrays.

All outcomes, including unrun trials and infrastructure failures, will be retained.
No new trial starts after 22:00 UTC on 8 October 2026. Further difficult-case
experiments require a distinct registration before inference; none is implicitly
part of this eight-trial replication.

### Completed corrected-interface results

The [v2 evidence archive](../research_artifacts/fv3-mechanism-v2/README.md) retains
7/8 accepted outcomes, one transport failure, 30 calls and 1,101,903 tokens. The
three earlier interface problems did not recur in these eight observations. A
new progress-message parsing defect was fixed after the campaign and checked
against the original response without resuming or rescoring its failed trial.
The subsequent compound-v2 protocol includes that fix.
