# Actual registered fillz specialist trial: response-contract failure

This registered live trial consumed three native subscription calls: generation,
specialist critique and revision. The revision response put Python source directly
in `proposal_json` rather than a JSON-encoded object containing `source`. The
runtime rejected it with `JSONDecodeError`. No development or held-out candidate
execution occurred. The initial generated source and specialist critique are
retained in the agent records; the unmodified final revision response is retained
in `responses/1.revise.txt`. It was not repaired, reinterpreted or executed.

The trial remains failed, with no automatic retry and no refunded reservation.
Saved completion events report 43,725 input-plus-output tokens across all three
calls, including the failed response. The failed runtime receipt has unknown
usage because parsing failed before its normal usage assignment; the export
preserves that fact while recording completion-event usage separately. Dollar
cost remains unknown. This outcome is counted in the study, not excluded as an
inconvenient infrastructure error.

The APL coordinator used scripted FunctionModel dispatch. No inspection approval
was issued because no final candidate reached the execution gate. Requests and
model final responses are exact application evidence, without private APL source
or oracle arrays. `summary.json` hashes every exported evidence file. Text outputs
may include LGPL-derived FV3 translations; see upstream provenance and repository
licenses. One failed specialist trial versus one successful single-agent trial
is insufficient to establish comparative superiority.
