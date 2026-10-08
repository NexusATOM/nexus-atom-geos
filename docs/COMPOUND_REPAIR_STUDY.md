# Compound-defect repair study

This prospective eight-trial follow-up compares general sequential repair and
architecture → validation → adversarial → repository workers, with the same
model, tools, source, checklist and four-call ceilings. Actual tokens and wall
time are measured; this is not a matched-token or matched-compute experiment.

The four starting sources are explicitly authored mutations of one previously
accepted FV3 transport implementation. C removes x-flux mass scaling; D changes
the inner order-10 reconstruction; E combines both; F additionally includes two
arithmetic reassociations from the earlier audit. Defect count is a construction
label, not an established difficulty measure. Source creation and registration
precede inference. All cases remain in the record regardless of workflow results.

Offline qualification: all four pass the four constant-field smoke tests. They
fail 64, 16, 72 and 75 of the 128 reference checks, respectively. Full reports and
exact source substitutions are in `research_artifacts/fv3-compound-v1-starts`.
Agents do not receive these labels, qualification results or final inputs. They
can request bounded development probes; acceptance belongs to the independent
executor. The final split has been used in earlier studies, so this is a repair
stress test rather than new held-out generalization evidence.

`compound-v2-registration.json` freezes the implementation, randomized order,
source hashes, outcome policy and deadline. Run `run_compound_campaign.py` with
the same explicit arguments as the mechanism pilot, after corrected-interface
qualification. No new trial starts after 22:00 UTC on 8 October 2026; access
failures stop the campaign. Every unrun or failed trial remains visible. There
is no paid API fallback, autonomous unsupervised source execution, or final-test
feedback to inference. A supervising assistant inspects each new source hash.

This is four paired, correlated cases with one observation per arm. A difference
would be descriptive evidence on these cases, not proof of population-level
multi-agent superiority, new physics, full GEOS validation or cross-model transfer.

## Pre-inference protocol revision

All eight `compound-v1` trials remain unrun. Before any compound-study inference,
the corrected pilot exposed an unrelated transport parsing defect: progress prose
and the final structured object appeared as two assistant messages. The transport
now permits introductory prose before one unambiguous terminal JSON object while
retaining the tool, completion, usage, error and ambiguity checks. The recorded
failed response passes offline replay; its original outcome remains unchanged.
Forty-two focused tests pass, with one existing opt-in sandbox test skipped.

The unchanged cases, randomized order and limits are frozen under `compound-v2`.
The v1 registration is retained as superseded before execution, not silently
rewritten or counted as observed evidence.

## Completed outcomes

All eight v2 trials completed before publication preparation. Both workflows
repaired all four mutants: four paired ties, no exclusive team or general wins.
The 32 calls report 1,195,586 tokens. Exact final accepted source was already
present after action one in every trial. See
[complete outcomes](../research_artifacts/fv3-compound-v2/README.md) for every
trial, measured effort and interpretation limits.
