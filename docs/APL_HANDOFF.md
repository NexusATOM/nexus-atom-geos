# APL collaborator handoff: ATOM-Translate and GEOS agents

**Share status:** ready for a supervised technical demonstration and code review.
The recorded PPM-to-JAX result is replayable without a model account. A fresh
model-backed translation needs a configured NOOA transport, an operator to
inspect generated code, and the pinned APL checkout. This is a research
prototype, not a qualified full-GEOS or autonomous production translator.

## Repository and ownership map

| Checkout | Owner and purpose |
|---|---|
| [NexusATOM/nexus-atom-translate](https://github.com/NexusATOM/nexus-atom-translate) | Nexus shared contracts, translation service, deterministic evaluation, local/HPC tools, evidence store, and the APL adapter/example. The bounded Controller is an execution compatibility layer, not a replacement for APL project orchestration. |
| [NexusATOM/nexus-atom-geos](https://github.com/NexusATOM/nexus-atom-geos) | GEOS specialist agents, source/Fortran reference harness, PPM-to-JAX trials, metrics, and presentation assets. |
| [JHUAPL-ATOM/Stateful-Orchestration](https://github.com/JHUAPL-ATOM/Stateful-Orchestration) | APL's stateful coordinator, delegation, shared state, and event history. Its repository remains APL-owned; Nexus does not publish its source. |

The two Nexus repositories are **private**. The five former Nexus shared
repositories are archived; cloning them is unnecessary. The APL checkout is
needed only to execute the actual APL integration, not to replay public trial
evidence. Repository owners must arrange access for each collaborator before
using GitHub links or the clone commands below. Do not copy credentials into
issues, reports, or demo artifacts.

For complete installation and commands to run one by one, use the
[manual demo README](../examples/README.md). See the
[handoff audit](HANDOFF_AUDIT.md) for the latest verification checkpoint.

## Five-minute walkthrough without inference

1. Open the [persistent pixel-crew quest](ppm-fresh-fortran-precision-20261017c-mission-quest.html)
   or insert its [silent MP4](presentation/mission-quest.mp4) in a slide. Every
   GEOS agent and the separate APL/tool stations remain visible; the animation
   is a replay of **logical** recorded handoffs, not a live message bus.
   New runs additionally save native, hash-chained GEOS role events with UTC
   timestamps; the archived animation predates that event format.
2. Show the [machine-readable handoffs](ppm-fresh-fortran-precision-20261017c-handoffs.json)
   and the [hash-checked evidence export](../research_artifacts/ppm-fresh-fortran-precision-20261017c/README.md).
   The source began at pinned Fortran `xppm`/`yppm` with no supplied JAX
   candidate. RepositoryAgent generated and repaired code; ValidationAgent
   and AdversarialAgent reviewed it; PerformanceAgent analyzed a measured
   profile; AccelerationAgent proposed a revision; EvidenceCuratorAgent
   staged an **unapproved** lesson. The orchestrator delegated and logged;
   deterministic checks made the acceptance decision.
3. State the measured scope precisely: the accepted JAX revision passed
   1,368/1,368 held-out routine cases. Its worst registered Fortran/JAX
   ratio was **1.526** across the larger 512×128 warm CPU cases. The smaller
   256×64 cases were slower. This is not a whole-model, GPU, or general
   translator result. The [trial summary](../research_artifacts/ppm-fresh-fortran-precision-20261017c/README.md)
   includes failures, token accounting, and the outcome-informed follow-up
   qualification.

To independently verify the export on an installed workspace, from
`nexus-atom-geos` run:

```sh
../nexus-atom-translate/.venv/bin/python examples/research/summarize_fortran_goal.py \
  --export research_artifacts/ppm-fresh-fortran-precision-20261017c \
  --output /tmp/apl-ppm-metrics.json
../nexus-atom-translate/.venv/bin/python examples/ppm/visualize_orchestration.py \
  --export research_artifacts/ppm-fresh-fortran-precision-20261017c \
  --json /tmp/apl-ppm-handoffs.json --html /tmp/apl-ppm-handoffs.html
```

These commands use no inference, APL checkout, or new model run. The generated
HTML is a local file and can be opened in a browser; the MP4 works in
PowerPoint without internet access.

## Install and exercise the actual APL boundary

Use Python 3.13 and GNU Fortran. From a new parent directory with access to
both private Nexus repositories and the APL repository:

```sh
git clone https://github.com/NexusATOM/nexus-atom-translate.git
git clone https://github.com/NexusATOM/nexus-atom-geos.git
git clone https://github.com/JHUAPL-ATOM/Stateful-Orchestration.git
git -C Stateful-Orchestration checkout --detach 69623c4e7acaddea2e0f2db56873bf3bd81d621a
cd nexus-atom-translate
python3 scripts/bootstrap.py --dev --jax --geos ../nexus-atom-geos
.venv/bin/python packages/nexus-atom-controller/examples/translation/apl_demo.py \
  --apl-checkout ../Stateful-Orchestration --output /tmp/apl-atom-offline-demo
```

The offline APL example uses a scripted coordinator with **zero model calls**.
It proves the delegation/receipt boundary, completion guard, compiled Fortran
reference, JAX candidate evaluation, and persistent report. It is a small
AXPY fixture, not the GEOS PPM experiment. The example pins APL commit
`69623c4e7acaddea2e0f2db56873bf3bd81d621a`; if the APL checkout has
changed, inspect and agree on an updated pin before attributing a new run to
the same protocol. See the [integration contract](https://github.com/NexusATOM/nexus-atom-translate/blob/main/packages/nexus-atom-controller/docs/APL_OFFLINE_INTEGRATION.md).

For a **new GEOS translation**, use the
[operator tutorial](PPM_FORTRAN_TO_JAX_MANUAL_TUTORIAL.md). It freezes a new
registration, starts from Fortran without a JAX seed, dispatches the actual
GEOS methods through NOOA and APL, requires human code inspection, and retains
both successful and failed attempts. Its model transport, pinned numerical
environment, private output directory, and 120-second inspection gate are
additional prerequisites. A new result is not guaranteed to reproduce the
recorded speedup. The validated export excludes private APL source and oracle
arrays; review any new export before sharing it.

## What to review together

- **Interface and ownership:** Does the [APL adapter](https://github.com/NexusATOM/nexus-atom-translate/blob/main/packages/nexus-atom-controller/docs/APL_OFFLINE_INTEGRATION.md)
  fit APL's desired request/result schema, state transitions, completion guard,
  and event provenance? APL should continue to own high-level orchestration.
- **Agent semantics:** The [agent guide](AGENTS.md) and
  [manual tutorial](PPM_FORTRAN_TO_JAX_MANUAL_TUTORIAL.md) identify invoked
  classes and methods. The animated characters are explanatory, not evidence
  of autonomous person-to-person conversations.
- **Scientific boundary:** GEOS experts should approve broader `fv_tp_2d`
  field comparisons and model acceptance criteria before extrapolating from
  standalone `xppm`/`yppm` routine tests.
- **Repeatability:** Agree on pinned APL/Nexus commits, runtime versions,
  source hash, trial registration, failure accounting, and which event fields
  APL wants to emit natively rather than reconstructing logical handoffs.

## Readiness gaps

1. Confirm each APL participant has read access to the two private Nexus repos
   and that Nexus participants have authorized access to APL's repo.
2. Configure `ATOM_PLATFORM_READ_TOKEN` with contents:read on the private
   platform repo for GEOS GitHub Actions. Without it the GEOS workflow stops
   before tests; local test success is not a green hosted CI run.
3. Re-run the pinned APL integration against the APL revision chosen jointly
   for collaboration. Its current offline example is tested locally; APL
   upstream changes require contract review.
4. For a live shared translation, provision the approved NOOA/model transport,
   pinned JAX and compiler environment, and a named operator for candidate
   inspection. No public export should contain private APL code or oracle
   arrays.
5. Full GEOS production/readiness claims require model-scale inputs, science
   owner criteria, site execution, and independent replication. Those are
   separate from this shareable technical demo.

The [platform README](https://github.com/NexusATOM/nexus-atom-translate)
is the entry point for all retained packages. [GEOS setup](READINESS.md)
contains current two-repository install and local test commands.
