# Profile-guided translation and evidence curation

The [October 17 acceleration trial](GEOS_PPM_ACCELERATION_TRIAL.md) demonstrated a
numerically correct alternative but **did not establish a speedup**. Its
AccelerationAgent had no measured baseline profile, and the workflow selected
the new candidate on numerical acceptance alone. The prospective
`atom-ppm-profile-study-v1` protocol changes both points.

For each condition, APL dispatches a fresh translation of the same pinned
`xppm/yppm` Fortran source. The translated baseline must pass the development
split. An isolated, warmed, synchronized JAX CPU profile of resident-input
`compute` calls is then supplied to a performance reviewer and an optimizer.
The baseline and proposed revision must also pass compiled-Fortran numerical
checks on the profiling cases before their timings count.
The proposed revision must pass the same numerical development split. Four
paired timing runs alternate candidate order on eight separate profiling
inputs; **all four** run-level geometric-mean baseline/optimized ratios must
reach 3.0 before the optimized code is selected. The 3× target is relative to
the accepted JAX baseline, and Fortran is measured separately. Otherwise the passing
baseline is retained. The selected candidate alone reaches the held-out
numerical split. Timing and held-out data never enter a repair prompt.

The two registered conditions use the same requested model, source, numerical
splits, timing cases, 10-call ceiling and acceptance rule. The generalist
condition uses RepositoryAgent for two self-reviews, performance interpretation
and optimization. The specialist condition uses ValidationAgent,
AdversarialAgent, PerformanceAgent and AccelerationAgent. This is a **paired
pilot**, not a claim that multi-agent work is better. Each condition must
report actual calls, tokens, wall time, correctness, every timing ratio and
failures. Runs cannot be selected for publication based on their outcome.
These small CPU tiles cannot establish full GEOS, GPU or science performance.

The [frozen pilot registration](ppm-profile-3x-20261017a-registration.json)
was produced from `nexus_atom_geos.profile_study.specification` with
`research_study.freeze` before either trial begins. The
`examples/research/nooa_trial.py` driver accepts the frozen manifest and trial
ID. Live generated candidates still require source-hash-bound inspection before
execution. The private trial output includes APL source and numerical oracle
data and must remain outside the public repository.

The completed outcome and both interactive handoff views are in the
[registered 3× pilot report](PPM_PROFILE_3X_PILOT.md). The AccelerationAgent's
candidate preserved the tested numbers but missed the target; the promotion
gate retained the accepted baseline.

## Goal-aware follow-up

The platform now supports up to three measured optimization proposals within a
new registered request. A missed 3× comparison is passed to the next
AccelerationAgent proposal together with the previous candidate and numerical
development feedback. A distinct timing and validation record is retained for
each proposal. The APL-facing `target_met` result now stays false when the
numerical translation passes but the measured performance goal does not. This
does not make 3× inevitable: the workflow stops at a verified 3× result or a
published attempt, call, or wall-time bound. The completed single-proposal
pilot remains unchanged; any follow-up requires a new frozen registration.

The first [goal-aware follow-up](PPM_GOAL_LOOP_RESULT.md) exercised all three
optimization proposals. Its best measured ratio was 1.062×, and the APL-facing
goal result remained false as required.

## EvidenceCuratorAgent

An optional **eighth** NOOA role, `EvidenceCuratorAgent`, can inspect completed,
hash-verified trial artifacts and propose one narrow lesson for a later role.
The APL translation demonstration now accepts a second registered agent,
`evidence_curator`, after `translation` returns a terminal result. Its scripted
coordinator delegates to the curator, reads shared state again, and records the
staged lesson separately from translation acceptance. The GEOS trial driver
enables this path only when a **new frozen registration** contains
`curation.enabled: true`. It supplies an explicit allowlist of the completed
optimization, numerical-validation, and baseline-profile JSON artifacts.
The earlier registered optimization and goal-loop trials did not invoke the
curator. The later, separately registered
[`ppm-fresh-fortran-precision-20261017c` run](../research_artifacts/ppm-fresh-fortran-precision-20261017c/README.md)
did invoke it through APL after terminal translation, using one live NOOA call.
It staged [a precision-handling lesson](../research_artifacts/ppm-fresh-fortran-precision-20261017c/curation/staged-lesson.json)
that cites the completed optimization and numerical-validation records. The
lesson remains unapproved and was not used by a subsequent translation.

It cannot change the current trial, numerical thresholds, role code, or the
published record. `verified_packet` binds each cited evidence ID to artifact
bytes, `curate_and_stage` stores the typed proposal, and `approve_lesson`
requires a named reviewer and notes. Only `load_approved_guidance` returns
advisory text for a new `AgenticTranslationBackend(role_guidance=...)` version.
That backend includes the guidance in its version hash and exposes it to the
selected role in the next run. The guidance never awards acceptance; executed
numerical and timing gates remain authoritative.

Example for a *completed public artifact export*:

```python
from pathlib import Path
from geos_agents.agents import EvidenceCuratorAgent
from nexus_atom_geos.evidence_learning import (
    approve_lesson, curate_and_stage, load_approved_guidance,
)

agent = EvidenceCuratorAgent(llm=client)  # any configured NOOA UnifiedLLM
staged = await curate_and_stage(
    agent,
    Path("research_artifacts/ppm-optimization-20261017a"),
    {"optimization": "optimization.json", "timing": "benchmark/summary.json"},
    Path("private-lessons"),
)
# Review the staged JSON and its cited artifacts before approving it.
approved = approve_lesson(staged, reviewer="reviewer name", notes="reason for future use")
guidance = load_approved_guidance([approved])
# Pass role_guidance=guidance when constructing the *next* backend.
```

This is controlled, prospective learning from evidence. No claim is made that
the curator has already improved translation accuracy or performance. Testing
that effect requires a separately registered comparison of future runs with
and without an approved lesson.
