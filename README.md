# ATOM GEOS agents and translation workflows

[![DOI](https://zenodo.org/badge/github/1376099952.svg)](https://doi.org/10.5281/zenodo.25418817)

This repository supplies the GEOS agents, model integration, and numerical
reference cases for **ATOM-Translate**. The shared platform lives in
[nexus-atom-translate](https://github.com/NexusATOM/nexus-atom-translate).
APL Stateful-Orchestration remains the external owner of project orchestration.

**Manual installation and demo:** [numbered walkthrough](examples/README.md).

**Start here:** [APL handoff](docs/APL_HANDOFF.md) →
[agent getting-started tutorial](docs/GEOS_AGENT_GETTING_STARTED.md) →
[supervised Fortran-to-JAX tutorial](docs/PPM_FORTRAN_TO_JAX_MANUAL_TUTORIAL.md).
The first two paths offer demonstrations without inference. A fresh translation
requires a configured model transport and human candidate inspection.

## What is where

| Location | Responsibility |
|---|---|
| [`src/geos_agents/`](src/geos_agents) | GEOS specialist classes, source context, repository registry, patch/execution tools, durable agent sessions, and the `geos-agent` CLI |
| [`src/nexus_atom_geos/`](src/nexus_atom_geos) | ATOM model plugin and workflows, translation adapters, study registrations, numerical evaluation, performance studies, and evidence-learning gates |
| [`src/nexus_atom_geos/ppm/`](src/nexus_atom_geos/ppm) | Pinned `xppm`/`yppm` Fortran source, independent reference harness, reviewed JAX implementation, and numerical cases |
| [`src/nexus_atom_geos/fillz/`](src/nexus_atom_geos/fillz), [`complexity/`](src/nexus_atom_geos/complexity), [`mechanism/`](src/nexus_atom_geos/mechanism) | Additional FV3 reference cases and research protocols |
| [`examples/legacy/`](examples/legacy) | Supported standalone agent demos and synthetic site fixtures retained from the original GEOS Agent repository |
| [`examples/ppm/`](examples/ppm), [`examples/research/`](examples/research) | PPM demonstrations, supervised study runners, evidence export, metrics, and visualization tools |
| [`tests/`](tests) | Plugin, translation, numerical, and evidence tests; `tests/legacy/` retains standalone agent regression coverage |
| [`research_artifacts/`](research_artifacts) | Recorded study evidence, including failed trials and generated candidate code; reference material, not installed runtime modules |
| [`docs/`](docs) | Tutorials, contracts, readiness, study explanations, and presentation assets |
| [`scripts/check_migration.py`](scripts/check_migration.py) | Verification of preserved original source history and release tags |

### Why two Python packages?

One distribution, `nexus-atom-geos`, installs **both** `geos_agents` and
`nexus_atom_geos`. `geos_agents` originated in the former GEOS Agent repository;
its import names and CLI remain supported. `nexus_atom_geos` connects those
tools and agents to ATOM contracts and adds model-specific translation studies.
For example, `nexus_atom_geos.plugin` imports the registry, patch manager,
workspace, and tracing tools from `geos_agents`.

Use `geos_agents.agents` to invoke an individual specialist. Use
`nexus_atom_geos.plugin.GEOSPlugin` for ATOM capabilities, or the documented
research runners for the GEOS/APL translation experiment. The `geos-agent` CLI
can run without Controller. Agent sessions and Controller experiment stores
are separate formats. The `legacy` directory name records migration origin;
it does not mean the agent API is retired. See [migration details](docs/MIGRATION.md).

Shared model-independent runtimes, orchestration adapters, execution, and
comparison contracts belong in the platform repository. GEOS-specific source
semantics, reference harnesses, agents, and acceptance cases belong here.
The ECCO/LIS/ISSM/ModelE entry points in `nexus_atom_geos.examples` are retained
**synthetic plugin-contract fixtures**, not integrations with those models.

## Install and run without inference

Use Python 3.12 or 3.13, Git, and Linux or macOS. GNU Fortran is required for
Fortran reference demos. Both repositories are private; collaborators need read
access. The six distributions are installed together from source, not PyPI:

```sh
git clone https://github.com/NexusATOM/nexus-atom-translate.git
git clone https://github.com/NexusATOM/nexus-atom-geos.git
cd nexus-atom-translate
python3 scripts/bootstrap.py --dev --jax --geos ../nexus-atom-geos
.venv/bin/atom plugins
cd ../nexus-atom-geos
../nexus-atom-translate/.venv/bin/geos-agent --version
../nexus-atom-translate/.venv/bin/python examples/legacy/run_agents_demo.py
../nexus-atom-translate/.venv/bin/geos-agent investigate \
  'Trace pressure_log' --workspace examples/legacy/demo/workspace.yaml \
  --repo fvdycore --offline
```

These agent examples use synthetic source and scripted responses. To inspect
real source, follow [the getting-started tutorial](docs/GEOS_AGENT_GETTING_STARTED.md).
To exercise actual APL delegation with a compiled Fortran/JAX fixture and zero
model calls, follow [the handoff guide](docs/APL_HANDOFF.md#install-and-exercise-the-actual-apl-boundary).
The [live from-source tutorial](docs/PPM_FORTRAN_TO_JAX_MANUAL_TUTORIAL.md) supports
Linux with bubblewrap and macOS with sandbox-exec. Supply your own API key and
provider/model or custom OpenAI-compatible endpoint; Codex is optional. Live
runs require the minimal numerical environment and manual candidate inspection.

## Verify a change

From the platform root, run `.venv/bin/python scripts/test.py`. From this
repository, using the same environment:

```sh
../nexus-atom-translate/.venv/bin/python -m pytest tests -q
../nexus-atom-translate/.venv/bin/ruff check src tests examples scripts
../nexus-atom-translate/.venv/bin/ruff format --check src tests examples scripts
../nexus-atom-translate/.venv/bin/python -m build
../nexus-atom-translate/.venv/bin/python scripts/check_migration.py
```

GEOS hosted CI requires `ATOM_PLATFORM_READ_TOKEN` with read access to the
private platform repository. See [handoff verification](docs/HANDOFF_AUDIT.md)
for executed checks and unresolved delivery prerequisites.

## Evidence and limits

The [reviewed PPM implementation](docs/PPM_JAX.md) has a 2,736-case numerical
qualification. A separate [agent-generated from-source trial](docs/PPM_FRESH_FORTRAN_GOAL.md)
passed 1,368 held-out comparisons and exceeded compiled Fortran by at least
1.526× on registered larger CPU cases; smaller cases remained slower.
The [28-trial comparison](research_artifacts/TRANSLATION_EXPERIMENTS.md)
supports numerical feedback and repair, without establishing specialist superiority.
These are component results, not full-model or GPU qualification.

Continual-learning infrastructure extracts, reviews, and qualifies lessons for
future agent guidance. The PPM-derived strategy was bound experimentally in
two prospective transfer studies, but it did not outperform neutral guidance.
The [first replay](docs/LEARNING_TRANSFER_STUDY.md) covers `fillz` and `fill2D`;
the [vertical-profile replay](docs/MAPZ_LEARNING_STUDY.md) covers
`ppm_profile` and `cs_profile`, including an independent audit of one
inspection timeout. A narrower strategy curated from the latter evidence was
then tested on a distinct, branch-sensitive `scalar_profile` routine in the
[third replay](docs/SCALAR_LEARNING_STUDY.md). It passed neither of two fresh
trials, while baseline and neutral guidance each passed once. Neither strategy
is qualified for ordinary agent use. See
[learning and qualification](docs/LEARNING_GATE.md) for the promotion gate.
An execution-mode lesson from the scalar diagnostic was tested on
[`mappm`](docs/MAPPM_LEARNING_STUDY.md), then a new lesson from that completed
translation was tested on the separate
[`map_scalar` mapping routine](docs/MAP_SCALAR_LEARNING_STUDY.md). The latter
saved calls in one accepted repeat, but its second guided repeat failed on
generated syntax while both neutral controls passed. No repeatable
lesson-specific benefit or qualified guidance is claimed. Independent
development-set audits rejected the same midpoint shortcut on both mapping
routines.

The [sequential-memory pilot](docs/SEQUENTIAL_MEMORY_STUDY.md) tested whether
curating a second lesson after one fresh translation improved a different
fresh GEOS routine. All 21 trials passed held-out checks. The added lesson
saved calls over the frozen one-lesson snapshot in one of three matched
repeats, but the two-task, curator-inclusive result cost more than neutral
guidance. Both lessons remain staged, not qualified for ordinary agent use.

The follow-on [accumulated-memory transfer cohort](research_artifacts/compounding-transfer-20261104/FINDINGS.md)
ran 45 fresh translations across three GEOS routines with zero to three
staged lessons. The one-lesson arm accepted 9/9, but the two- and three-lesson
arms accepted 4/9 and 3/9. All 19 non-accepted trials stopped before numerical
validation because of candidate safety or structured-output failures. These
results do not support compounding improvement in this cohort.

The [documentation index](docs/README.md) links the study reports, visualizations,
API, site configuration, and engineering workflows. Consult
[execution boundaries](SECURITY.md) before running generated code and
[contribution guidance](CONTRIBUTING.md) before changing interfaces.

## Licensing

The original agents and platform integration retain Apache-2.0. Pinned FV3
sources and derived PPM code retain their LGPL-3.0-or-later notices; see
[`ppm/upstream/`](src/nexus_atom_geos/ppm/upstream) and
[`fillz/upstream/`](src/nexus_atom_geos/fillz/upstream), and
[`mapz/upstream/`](src/nexus_atom_geos/mapz/upstream). The distribution declares
`Apache-2.0 AND LGPL-3.0-or-later`. This is not an official NASA model distribution
or endorsement.
