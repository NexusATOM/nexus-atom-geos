# Bounded 3× acceleration goal: live follow-up

The [registered request](ppm-goal-loop-20261017a-registration.json) was dispatched by the pinned APL Stateful Orchestration adapter to the GEOS translation backend. This was a new prospective run; the earlier single-proposal pilot was not reopened or rewritten. The APL coordinator remained scripted. The translation component owned a bounded local optimization loop with three proposals, one shared model-call ceiling of 12, a 30-minute wall deadline, and the fixed requirement of at least 3× faster warm resident-input JAX CPU execution than the accepted JAX baseline. No paid API fallback was used.

The baseline passed 1,368 development cases and 1,368 held-out cases against compiled Fortran. Each AccelerationAgent proposal passed numerical development checks. The measured baseline/optimized ratios were:

| Proposal | Conservative paired ratio | Gate |
| --- | ---: | --- |
| 1 | 0.871× | Rejected; slower |
| 2 | 1.062× | Rejected; below 3× |
| 3 | 0.879× | Rejected; slower |

The second and third proposals received the preceding candidate and measured failure as feedback. None reached 3×, so the baseline was retained. The APL-facing result reports `candidate_status=validated` for the numerically accepted translation and **`target_met=false`** for the combined numerical and performance goal. Its independent evaluations report `translation.numerical=true` and `translation.performance=false`. The run used eight physical model calls, 330,803 reported tokens, and 578 seconds including source-inspection waits and evaluation. These are workflow costs, not kernel timing measurements.

The result demonstrates that the integration can keep an unmet performance goal active across measured proposals, preserve every failure, and stop truthfully at a declared limit. It does **not** demonstrate a 3× acceleration. Additional experiments or a different optimization strategy would be needed to meet that target; an unbounded loop would not guarantee it.

Review the [interactive agent handoffs](ppm-goal-loop-20261017a-handoffs.html), [public trial summary](../research_artifacts/ppm-goal-loop-20261017a/combined/summary.json), [optimization attempt record](../research_artifacts/ppm-goal-loop-20261017a/combined/optimization.json), and [per-attempt timing evidence](../research_artifacts/ppm-goal-loop-20261017a/combined/performance-comparison-2.json). The export is hash-indexed and excludes private APL source, local paths, and numerical oracle arrays.
