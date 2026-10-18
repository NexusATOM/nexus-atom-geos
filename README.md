> Shared dependencies now live in [NexusATOM/nexus-atom-translate](https://github.com/NexusATOM/nexus-atom-translate). The two-repository setup below is the supported path. GEOS remains in this canonical repository.

# Nexus ATOM GEOS Agent and Model Plugin

The first ATOM model plugin and the flagship modernization workflow. It exposes `geos.inspect`, `build`, `test`, `sanitize`, `run`, `profile`, `benchmark`, `optimize`, `repair`, `reproduce`, `validate` and `diagnose` through Core capabilities. The shared controller never imports GEOS compilation logic.

The workflow inspects the repository federation, creates detached worktrees, builds/runs/benchmarks/profiles a baseline, applies a checked proposal, then builds/runs/benchmarks the candidate and evaluates software, numerical, science and performance evidence. Regression workflows omit performance stages. Debug workflows reproduce a specified failure and verify a repair against a trusted reference; see the [debugging example](docs/USAGE.md#reproduce-and-repair-a-failure). Failed candidates remain rejected. Source commits, policies, job logs, generated fields, repeated timing samples, proposals and patches become sealed experiment evidence.

```bash
atom run --system geos --demo --state .atom/geos-demo --target speedup=1 \
  'Optimize a synthetic kernel while preserving exact results'
```

This runs a real local engineering lifecycle on a **synthetic Python kernel**, not a GEOS model or GPU. Performance numbers from this example must not be reported as GEOS speedups. [Discover setup and actual model execution](docs/DISCOVER.md) require your allocation, GEOS checkout, baselibs/modules, model inputs, commands and approved science criteria.

The plugin supports prepared file proposals and configured local/NOOA agents with explicit source targets. It imports mepo layouts through the preserved repository registry and rejects dirty baselines, stale source hashes, path escapes and changes outside selected agent targets. Commands run in detached worktrees. Baseline/candidate commands and Slurm resources can differ, while experiment identity and data must remain comparable. Slurm benchmarks require fresh application timing files; queue time is never treated as compute speedup.

This repository is the canonical home of the GEOS Agent. It includes all seven core NOOA
specialists, source tools, durable sessions, and the `geos-agent` CLI, alongside
the `nexus_atom_geos` plugin. You can use the agent CLI without running ATOM
Controller. [Agent usage](docs/AGENTS.md) explains the roles and tool composition;
[readiness and setup](docs/READINESS.md) gives runnable commands.
The implementation originated in `nasa-nccs-hpda/nexus-geos-agent` under Apache-2.0;
its source, tests, fixtures, history, and release tags are preserved here. See
[migration coverage](docs/MIGRATION.md). The old repository is no longer required.
Install `[nooa]` for live specialist reasoning and the scripted NOOA example.

ECCO, LIS, ISSM and ModelE entry points are included as small **synthetic plugin contract examples** in `nexus_atom_geos.examples`. Run them with `atom run --system ecco --demo ...` (substitute the model name). They exercise the shared controller/evaluator/artifact protocol and do not claim upstream model execution. Separate production model repositories are deliberately deferred as specified in the plan.

## Install

Python 3.12–3.13, Git, and Linux or macOS. The six Python distributions live in two repositories and are not published to PyPI. Both repositories are private and require NexusATOM access. From a new parent directory:

```bash
git clone https://github.com/NexusATOM/nexus-atom-translate.git
git clone https://github.com/NexusATOM/nexus-atom-geos.git
cd nexus-atom-translate
python3 scripts/bootstrap.py --dev --jax --geos ../nexus-atom-geos
.venv/bin/atom plugins
```

Run the platform checks with `.venv/bin/python scripts/test.py` from `nexus-atom-translate` and GEOS checks with `../nexus-atom-translate/.venv/bin/python -m pytest tests -q` from `nexus-atom-geos`. GEOS CI needs a read-only secret for the private platform checkout. See the [architecture and implementation map](https://github.com/NexusATOM/nexus-atom-translate/blob/main/packages/nexus-atom-controller/docs/ARCHITECTURE.md).

Apache-2.0. This is an independent implementation for model orchestration, not an official NASA model distribution or endorsement.

## Documentation

- [How to use and orchestrate the agents](docs/AGENTS.md)
- [Getting started with a GEOS agent on your own checkout](docs/GEOS_AGENT_GETTING_STARTED.md)
- [EvidenceCurator lesson qualification and replay](docs/LEARNING_GATE.md)
- [Optional repository/science specialists and improvement inputs](docs/SPECIALISTS.md)
- [Setup and readiness](docs/READINESS.md)
- [Migration coverage and preserved history](docs/MIGRATION.md)

- [Discover configuration](docs/DISCOVER.md)
- [Usage and configuration](docs/USAGE.md)
- [Python API reference](docs/API.md)
- [Contributing](CONTRIBUTING.md)
- [Execution boundaries](SECURITY.md)
- [Changes](CHANGELOG.md)

Configured `software_checks: [test, sanitize]` add required baseline/candidate check stages and separate acceptance evidence. See [required tests and sanitizers](docs/USAGE.md#required-software-tests-and-sanitizers); the default empty list makes no test/sanitizer coverage claim.

Use `workflow: regression` for baseline/candidate software and scientific comparisons
without performance stages. See [regression usage](docs/USAGE.md#regression-checks-without-an-optimization-objective).

## Offline FV3 PPM → JAX case

For APL collaborators, begin with the [two-repository handoff](docs/APL_HANDOFF.md): it separates the replayable demonstration from a fresh model-backed run and identifies the remaining access and CI prerequisites.

For a model-generated translation through the local APL orchestrator and NOOA,
start with the [step-by-step PPM orchestration tutorial](docs/GEOS_PPM_ORCHESTRATION_TUTORIAL.md).
The [fresh translation and acceleration trial](docs/GEOS_PPM_ACCELERATION_TRIAL.md)
adds an AccelerationAgent handoff, separate validation of the new candidate,
and matched Fortran/JAX CPU timings with a balanced repeatability check.
It includes reproducible metrics extraction and an interactive agent-handoff
viewer built from hash-checked trial evidence.
The [profile-guided follow-up](docs/PROFILE_GUIDED_TRANSLATION.md) specifies
a measured promotion gate, a matched generalist/specialist pilot, and an
opt-in EvidenceCuratorAgent for reviewed lessons in later runs.
The [from-source Fortran-parity sequence](docs/PPM_FRESH_FORTRAN_GOAL.md)
records both a failed no-seed translation and an outcome-informed corrected
run. The latter passed 1,368 held-out cases and exceeded compiled Fortran
on every registered 512×128 CPU case in four paired blocks, while 256×64
cases remained slower. Its [public evidence](research_artifacts/ppm-fresh-fortran-precision-20261017c/README.md),
[metrics](docs/ppm-fresh-fortran-precision-20261017c-metrics.json) and
[interactive agent handoffs](docs/ppm-fresh-fortran-precision-20261017c-handoffs.html)
preserve the exact measured scope and agent contributions.
The [Nexus mission-control exhibit](docs/ppm-fresh-fortran-precision-20261017c-mission-control.html)
shows the same recorded handoffs in a presentation-friendly view; its
[PowerPoint assets and usage guide](docs/presentation/README.md) include a
16:9 MP4 and still image.
The separate [cinematic agent story](docs/ppm-fresh-fortran-precision-20261017c-mission-story.html)
uses titled human characters, a five-chapter mission, and illustrated evidence
exchanges; its [slide video and guide](docs/presentation/MISSION_STORY.md)
retain the same verified event order and scientific limits.
The [persistent pixel-crew quest](docs/ppm-fresh-fortran-precision-20261017c-mission-quest.html)
keeps every agent and system station visible while active roles move between
handoffs; its [PowerPoint replay and guide](docs/presentation/PIXEL_QUEST.md)
offer an original game-style alternative.
To run this sequence manually from a new registration, follow the
[Fortran-to-JAX operator tutorial](docs/PPM_FORTRAN_TO_JAX_MANUAL_TUTORIAL.md).

The [PPM guide](docs/PPM_JAX.md) documents the pinned `xppm`/`yppm` reference, reviewed JAX CPU port, 2,736-case qualification matrix, optional APL workflow, and new `geos-agent routine-context` command. This is a standalone full-tile numerical case, not full GEOS certification or a general Fortran translator. The derived PPM port and upstream source retain LGPL-3.0-or-later; the rest of the existing project retains its existing licensing. See [validation evidence](docs/PPM_JAX_VALIDATION.md).

## Controlled translation comparison

The [registered role comparison](docs/ROLE_COMPARISON.md) separates one-shot
translation, numerical repair, single-role self-review and specialist/adversarial
review. It uses common source, precision context and acceptance policies. Results
must establish any advantage; the study does not assume multi-agent superiority.

The [completed 28-trial evidence package](research_artifacts/TRANSLATION_EXPERIMENTS.md)
adds limiter, sequential tracer-filling and coupled transport tasks, exact generated
sources, physical-invariant checks, outcome/cost figures and independent audits.
All three feedback/review workflows accepted 7/7 trials; these results support
validation and repair but do not establish specialist-team superiority.
