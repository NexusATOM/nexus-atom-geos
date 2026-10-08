# Registered PPM combined-review trial: numerical pass with protocol note

Four live subscription calls performed generation, specialist critique,
adversarial critique and revision. The first evaluated candidate passed all
1,368 development and 1,368 held-out cases. There was no repair round and no
reviewer edit to the generated source. The supervising Codex assistant inspected
the entire final module before sandbox execution; that intervention is retained.

Reported experimental role-call usage was 133,510 input-plus-output tokens;
workflow time was approximately 293.02 seconds including inspection/evaluation.
Held-out maximum absolute errors were zero for float64 and
1.1920928955078125e-7 for float32 on the tested inputs. Dollar cost is unknown;
supervising-assistant and implementation tokens are not included in role-call usage.

`protocol-note.json` records a protected-path inventory deviation: a separate
fixed-candidate replay temporarily created an additional copy outside the denied
roots while this trial was running. Its path was not supplied to the model and
tool use was disabled, but that copy was not explicitly denied by the recorded
filesystem profile. The replay files were subsequently moved into the protected
study root. Do not claim exhaustive filesystem withholding for this condition.
The numerical result is retained with this limitation, not silently rerun.

APL dispatch was scripted; candidate/reviewer inference was live. This single
outcome does not establish reviewer superiority, full GEOS science, gradients or
GPU performance. Exact outputs, prompts, inspection and checks are hashed in
summary.json. Private APL source/oracle arrays are excluded. FV3-derived source
retains the upstream LGPL provenance.
