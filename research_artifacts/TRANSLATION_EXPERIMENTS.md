# ATOM-Translate workflow experiments

This evidence package compares translation workflows on pinned FV3 Fortran
source translated to JAX. It separates workflow completion, numerical fidelity,
physical invariants, and inference effort. More agents are a hypothesis to test,
not an acceptance criterion.

## Completed live results

All 28 registered trials finished. They consumed 76 physical inference calls
and 2,128,983 reported input-plus-output tokens. The table aggregates the two
cohorts descriptively; their supervision deadlines differ, and their tasks are
related. It is not a pooled causal-effect estimate.

| Workflow | Accepted / completed | Calls | Reported tokens |
|---|---:|---:|---:|
| One shot | 3 / 7 | 7 | 190,555 |
| Numerical repair | 7 / 7 | 9 | 265,961 |
| Self-review | 7 / 7 | 28 | 755,827 |
| Specialist team | 7 / 7 | 32 | 916,640 |

The four one-shot non-acceptances comprise one held-out numerical rejection,
one candidate array-shape failure, and **two supervision timeouts**. Both timed-out
candidates later passed unchanged in separate deterministic audits; those audits
do not change the registered counts. No typed agent-communication failure was
observed in these 28 trials.

The matched specialist-versus-self-review comparison has seven ties, no wins,
and no losses. Numerical repair reached the same acceptance with fewer calls
and tokens. Thus the evidence supports an executed validation-and-repair loop,
but **does not establish specialist superiority or a complexity-dependent
multi-agent advantage**. The simple limiter and tracer-filling extension tasks
passed in every arm. Coupled transport failed one-shot and passed in all three
feedback/review arms; this is one trial per arm, not a reliable interaction estimate.

See the [complete task-level results](WORKFLOW_RESULTS.md) and
[outcome/cost figure](workflow-comparison.png).

The [six paired review replays](fv3-review-effect-audit/README.md) all passed
before and after review on both frozen splits. They show no correctness rescue
attributable to review in these six cases. The controlled arithmetic audit gives
a different, useful finding: factoring two transverse-transport expressions
caused two development and six held-out reference failures while every frozen
physical invariant still passed. Conservation checks and numerical-reference
checks provide complementary evidence; neither alone is a complete science claim.

## Experimental design

The registered role comparison has 16 trials: `fillz` and the paired `xppm/yppm`
task, four workflows, and two repetitions. The registered complexity extension
adds 12 trials: `pert_ppm`, `fill_gfs`, and `fv_tp_2d`, four workflows, and one
repetition. These are five related FV3 tasks, not five independent models.

| Workflow | Generation and feedback |
|---|---|
| One shot | One generated candidate, without repair |
| Numerical repair | One agent, up to two candidates, with executed development-test feedback |
| Self-review | Generation, two general reviews, and revision; up to two candidate rounds |
| Specialist team | Generation, ValidationAgent review, AdversarialAgent review, and revision; up to two candidate rounds |

The review arms have the same call structure and candidate ceiling, but their
measured token costs can differ. Candidate generation and revision use the
RepositoryAgent interface. This is not an ablation of all seven GEOS roles.
Every arm uses the same requested model alias and NOOA transport. The native
model alias is not an immutable model snapshot. No second model provider was
tested, although the framework interface is model-independent.

The pinned State Machine Structured Agents runner dispatches the translation
component through a **scripted coordinator**. Candidate reasoning and review use
live inference. This exercises the integration and evidence gates; it does not
measure a learned planner's advantage over another orchestrator.

## Evidence map

- [Role-comparison results](fv3-role-comparison-v2/RESULTS.md): all 16 original
  outcomes, exact responses and candidates, split hashes, and measured usage.
- [Complexity registration](../docs/complexity-v1-registration.json) and
  [protocol](../docs/COMPLEXITY_EXPERIMENTS.md): frozen scope, order, limits and
  validation policy for the 12 additional trials.
- [Complexity evidence](fv3-complexity-v1/): qualification, environment and
  allowlisted trial exports. Private oracle arrays are not exported.
- [Delayed-inspection audits](fv3-delayed-inspection-audits/README.md): two
  unchanged candidates from supervision-timeout trials, evaluated separately.
- [Arithmetic audit](fv3-transport-arithmetic-audit/README.md): an explicitly
  authored two-expression mutation tests reference fidelity versus conservation.
- [Review-effect selection](fv3-review-effect-audit/selection.json): all six
  reviewed extension trials, selected without excluding unfavorable outcomes.

## Interpretation rules

Count numerical cases as checks within a trial, not additional independent
agent trials. Preserve failed and timed-out trials. A delayed audit does not
retroactively turn a timed-out registered trial into an accepted trial.
Acceptance is specific to the tested source, branches, precision and input
domain; it does not certify a full GEOS simulation or another Nexus model.

The coupled transport workload uses periodic uniform Cartesian geometry,
`nested=true`, `grid_type=3`, no damping, and orders 1/5/8/10. It is not a full
cubed-sphere integration. Kernel timings and GPU acceleration are not measured.
Physical invariants check selected transport and tracer properties, not full
climate or energy budgets. No new physical parameterization is claimed.

Supervised source inspection authorizes isolated execution, not correctness.
The local isolation environment does not have a verified hard memory cap.
The frozen backend repairs failed numerical reports, while a candidate execution
exception terminates a trial. Neither limitation is silently removed from the
reported results.

## Reproduce the analysis

With the documented ATOM-Translate/GEOS Python environment, run
`examples/research/analyze_comparison.py` with `--manifest`, `--exports`, and
`--output`. It checks artifact hashes and exact model provenance of candidate
bytes before calculating outcomes. Use `report_comparison.py` and
`plot_comparison.py` with one `--analysis` argument per cohort. These analysis
steps make no inference calls.

Live reruns use `run_campaign.py` and require the configured inference runtime,
compiler, numerical environment, pinned local orchestration checkout, and
explicit source-inspection supervision. Reruns receive a new study identity;
they must not overwrite these registered observations.

## Separate executable-probe pilot

The completed [shared-proposal mechanism pilot](fv3-mechanism-v1/README.md) retains
all eight registered outcomes: three accepted repairs and five contract failures,
with 28 physical calls and 986,000 reported tokens. It is not pooled with the
28 fresh-translation trials. One team trace shows an agent-requested counterexample
missed by smoke tests, repair after executed feedback, and 128 final passes.
General repair and independent proposals also correct the same authored mutation;
this is not comparative superiority. The [analysis](fv3-mechanism-v1/analysis.json)
and all exact responses, candidates and evidence are hash-checked. Subsequent
interface corrections have 19 focused passing tests, without new live outcomes.

## Separately registered shared-proposal follow-ups

- [Original mechanism pilot](fv3-mechanism-v1/README.md): 3/8 accepted; five
  contract failures retained. One executed team counterexample-to-repair trace.
- [Corrected-interface replication](fv3-mechanism-v2/README.md): 7/8 accepted,
  30 calls, 1,101,903 tokens. Earlier Courant/null-retention failures do not recur;
  one transport failure remains failed despite a subsequent successful parser replay.
- [Compound-defect comparison](fv3-compound-v2/README.md): 8/8 accepted,
  32 calls, 1,195,586 tokens; four general/team ties. In every trial the final
  accepted source is already present after the first action.
- [Starting-source qualification](fv3-compound-v1-starts/README.md): all four
  mutations pass physical checks but fail 64, 16, 72 and 75 reference cases.

These studies retain separate registrations and are not pooled with the 28
fresh translations. Compound-v1 was superseded before inference and contributes
no observed trials. No multi-agent superiority is demonstrated.

## Separate Fortran-parity PPM sequence

The [first no-seed trial](ppm-fresh-fortran-20261017a/) failed development
validation in both attempts (416 and 402 failures among 1,368 cases). Its
post-hoc diagnostic identified a Fortran float64 compiler-precision mismatch;
that manual diagnostic is not an agent success. A registered intermediate
follow-up, [`ppm-fresh-fortran-precision-20261017b`](ppm-fresh-fortran-precision-20261017b/README.md),
was interrupted after five calls when its driver was found to omit the
registered Fortran profiler. It has no performance result.

The separately registered [corrected follow-up](ppm-fresh-fortran-precision-20261017c/README.md)
began from Fortran without a JAX seed, but supplied the observed compiler
precision rule. Its generated baseline and AccelerationAgent revision passed
development checks; the revision also passed all 1,368 held-out cases. Across
four order-balanced paired CPU blocks, the minimum 512×128 Fortran/JAX ratio
was 1.526, above the registered 1.01 target. All 256×64 diagnostic cases
remained below parity. Seven physical inference calls, exact candidate hashes,
source inspections, per-case timings and a staged EvidenceCuratorAgent lesson
are retained. This outcome-informed component demonstration is neither a
GEOS-wide speed claim nor a controlled multi-agent superiority comparison.

## Sequential evidence-curated memory pilot

The [two-stage pilot](sequential-memory-20261103/README.md) tested a first
lesson on fresh `remap_z`, curated a second lesson only from completed accepted
evidence, then compared the frozen one-lesson and expanded two-lesson memory
on fresh `remap_2d`. All 21 registered trials passed 48 held-out cases each.
Expanded memory tied the earlier snapshot twice and saved four translation
calls once on the second target. After both curator calls and both target
tasks, it cost two more calls and 95,057 more reported tokens than neutral
guidance. Neither lesson is qualified for ordinary agent use. Frozen
registrations, source-free summaries, 1,387- and 2,155-file private inventories,
and curator-inclusive accounting are linked from the pilot README.
