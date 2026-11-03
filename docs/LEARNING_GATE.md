# Qualifying a GEOS agent lesson

`EvidenceCuratorAgent` can propose one narrow change to a future agent's
guidance after a translation run has finished. This is an advisory learning
path: the agent cannot edit its own instructions, change the current result,
or promote its own lesson. The curator reads only operator-selected finished
artifacts whose bytes are hashed in the evidence packet.

The promotion sequence is **stage → human approve → paired replay qualify →
load in a new run**. The implementation is in
[`evidence_learning.py`](../src/nexus_atom_geos/evidence_learning.py).
The [first transfer study](LEARNING_TRANSFER_STUDY.md) and
[vertical-profile follow-up](MAPZ_LEARNING_STUDY.md) tested a PPM-derived
strategy. A [third registered study](SCALAR_LEARNING_STUDY.md) tested a narrower
strategy curated from the vertical-profile evidence on a different routine.
Neither strategy established an advantage over neutral guidance, so both
remain unapproved and unqualified. Experimental bindings are
explicitly marked unapproved and cannot be mistaken for routine qualified
guidance.

1. Stage a `LearningProposal` with `stage_lesson(...)` or run the APL-delegated
   curator in the [PPM tutorial](PPM_FORTRAN_TO_JAX_MANUAL_TUTORIAL.md). Supply
   the origin source SHA-256. The staged file binds the proposal and cited
   completed evidence to its filename hash.
2. Inspect the proposed guidance and cited evidence. A named reviewer calls
   `approve_lesson(staged_path, reviewer=..., notes=...)`. Approval alone does
   **not** make the guidance available to future agents.
3. On at least two other, distinct source tasks, run matched baseline and
   guided trials. Use the same source, model, split and policy within each
   pair, with the lesson as the only planned difference. Run the normal
   deterministic software and numerical checks for each trial. Write one
   JSON receipt for each result, using this schema:

   ```json
   {
     "schema": "atom-geos-lesson-replay-v1",
     "task_id": "held-out-case-a",
     "source_sha256": "<64 lowercase hex characters>",
     "split_sha256": "<64 lowercase hex characters>",
     "policy_sha256": "<64 lowercase hex characters>",
     "model_id": "provider/model-version",
     "condition": "baseline",
     "accepted": false,
     "model_calls": 4,
     "lesson_id": null
   }
   ```

   For the neutral member, use `"condition": "neutral"` with no lesson ID.
   For the guided member, use `"condition": "guided"` and set `lesson_id`
   to the stem before `.approved.json` in the approved filename. Keep the
   underlying trial artifacts and evaluator results so a reviewer can audit
   how each `accepted` value was obtained. A receipt is a summary, not a
   replacement for sealed execution evidence.
4. Call `qualify_lesson(approved_path, [(baseline_a, neutral_a, guided_a),
   (baseline_b, neutral_b, guided_b)], reviewer=..., notes=..., max_extra_calls=2)`.
   Qualification checks distinct tasks and sources, a source other than the
   lesson origin, matched three-arm identities, no acceptance regression against
   either control, at least one acceptance improvement over **both** controls,
   and the total extra-call budget. It hashes the supplied
   receipts into a `.qualified.json` record.
   If the predeclared outcome is efficiency among **accepted** pairs, use
   `improvement_metric="model_calls"`. This requires all three conditions to
   pass on every replay task, no per-task increase in calls relative to either
   control, and at least one reduction below both. A rejected lesson stays
   staged/approved but is never loaded.
5. Only after reviewing that record, pass its path to
   `bind_guidance_for_run(source_sha256, qualified_paths=(qualified_path,))`
   and supply its returned role map to
   `AgenticTranslationBackend(role_guidance=...)` when constructing a **new**
   version. Record the returned binding metadata. The loader rejects merely
   staged or approved files. For controlled studies only,
   `experimental_staged_path=...` creates a binding labeled
   `experimental-unapproved` and rejects origin-source reuse.

The gate checks receipt consistency and hash binding. It does not independently
attest that receipts came from a trusted evaluator or that selected tasks are
representative. For a publishable improvement claim, pre-register unseen
tasks, preserve original execution artifacts, use independent scientific
references, and report failures and model-call costs alongside successes.

The existing [comparison study](../src/nexus_atom_geos/comparison_study.py)
and [analysis tool](../examples/research/analyze_comparison.py) provide matched
single-agent and multi-agent arms. They are the evaluation instrument for
testing when specialists help; the existence of agent roles alone is not a
superiority result.
