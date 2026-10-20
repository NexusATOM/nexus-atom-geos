# Run the GEOS / ATOM / APL demos manually

Follow the numbered steps in order. Each shell block states its working directory.
Steps 1–8 install the development environment, exercise the real agents with
scripted responses, inspect recorded evidence, and run the APL integration with
**zero inference calls**. A new model-generated translation is a separate,
supervised workflow in step 9.

## Review branch before merge

Until the paired handoff PRs are merged, use these clone commands **in place of**
the two clone commands in step 2. This keeps the tutorial and its required
platform dependency fixes together:

```sh
git clone --branch codex/apl-handoff-readiness https://github.com/NexusATOM/nexus-atom-translate.git
git clone --branch codex/apl-handoff-readiness https://github.com/NexusATOM/nexus-atom-geos.git
```

After both PRs are merged, the normal `main` clone commands in step 2 apply.

## 1. Prepare the host and repository access

Use Python **3.13**, Git, GNU Fortran (`gfortran`), and a shell. Python 3.12 is
also supported for the portable offline demos; the pinned live research setup
uses 3.13 on macOS. Installation needs package-index network access.

On macOS with Homebrew already installed:

```sh
brew install python@3.13 gcc git
python3.13 --version
gfortran --version
git --version
```

On a Linux host with Python 3.13 already installed, install Git, GNU Fortran,
and that interpreter's venv support using your site's package manager. For
example, on a Debian/Ubuntu release that provides Python 3.13:

```sh
sudo apt-get update
sudo apt-get install git gfortran python3.13 python3.13-venv
python3.13 --version
gfortran --version
```

You need authorized read access to `NexusATOM/nexus-atom-translate` and
`NexusATOM/nexus-atom-geos`. Step 7 additionally requires access to
`JHUAPL-ATOM/Stateful-Orchestration`. Authenticate using your normal GitHub
workflow; never put credentials in command arguments, config files, or reports.

## 2. Clone into a new parent directory

Run from a directory where you keep projects. Do not clone over existing work:

```sh
mkdir atom-apl-demo
cd atom-apl-demo
git clone https://github.com/NexusATOM/nexus-atom-translate.git
git clone https://github.com/NexusATOM/nexus-atom-geos.git
```

The resulting layout will be:

```text
atom-apl-demo/
  nexus-atom-translate/       # shared platform, bootstrap, and .venv
  nexus-atom-geos/            # agents, GEOS plugin, examples and recorded evidence
  Stateful-Orchestration/    # added in step 7, owned by APL
```

If you already have both repositories, use their actual paths in the commands
below. The local development checkout may be named `nexus-atom`; the GitHub
clone name is `nexus-atom-translate`.

## 3. Install the complete development environment

From `atom-apl-demo/nexus-atom-translate`:

```sh
cd nexus-atom-translate
python3.13 scripts/bootstrap.py --dev --jax --geos ../nexus-atom-geos
.venv/bin/python -m pip check
export LITELLM_LOCAL_MODEL_COST_MAP=True
.venv/bin/atom plugins
.venv/bin/geos-agent --version
```

The bootstrap creates `.venv` and installs all six local distributions in
editable mode. `--dev` includes pytest, coverage, Ruff, build tooling, NOOA,
the OpenAI adapter, and science plotting/NetCDF extras. `--jax` adds CPU JAX
0.8.0 and the APL demo dependencies, including pinned `pydantic-ai` 2.42.0.
The GEOS NOOA extra pins NOOA 0.0.10. GNU Fortran remains a system prerequisite.
The bootstrap applies the platform's `scripts/development-constraints.txt`.
It explicitly selects LiteLLM **1.107.0.dev3** and OpenAI **3.31.0** because
stable LiteLLM 1.106 and the pinned APL dependency have incompatible OpenAI
requirements. This prerelease is part of the tested research environment;
do not substitute an unrecorded version or use a blanket `--pre` install.
The constraints pin critical integration/numerical dependencies, not every
transitive dependency. Installing model clients does not invoke them or
require provider credentials.

The environment variable uses LiteLLM's bundled model metadata and avoids an
unrelated network fetch. Set it again in each new shell used for these demos.

Expected: `pip check` reports no broken requirements; `atom plugins` lists
`geos` plus synthetic example plugins; `geos-agent --version` reports the
retained agent interface version. There is one environment for both repos.
Do not install the old standalone `nexus-geos-agent` distribution into it.

If you prefer an activated shell, run `source .venv/bin/activate`; the remaining
examples use explicit interpreter paths so activation is unnecessary. Record
installed versions when sharing a result:

```sh
.venv/bin/python -m pip freeze > /tmp/atom-demo-environment.txt
git rev-parse HEAD
git -C ../nexus-atom-geos rev-parse HEAD
```

## 4. Run the shared platform demo

Still in `nexus-atom-translate`:

```sh
.venv/bin/atom demo --state /tmp/atom-apl-platform-demo
```

Expected: a completed synthetic workflow with persistent evidence in the
selected state directory. It uses prepared candidates, not inference or GEOS
physics. Use a new output path for an independent repeat.

## 5. Exercise the standalone GEOS agents

From `atom-apl-demo/nexus-atom-geos`:

```sh
cd ../nexus-atom-geos
../nexus-atom-translate/.venv/bin/python examples/legacy/run_agents_demo.py
../nexus-atom-translate/.venv/bin/python examples/legacy/run_agents_demo.py --with-specialists
../nexus-atom-translate/.venv/bin/geos-agent investigate \
  'Trace pressure_log' --workspace examples/legacy/demo/workspace.yaml \
  --repo fvdycore --offline --output /tmp/atom-apl-investigation
../nexus-atom-translate/.venv/bin/python examples/legacy/run_engineering_demo.py
```

Expected: the agent demos print role results and trace paths. They use real
NOOA agent classes with scripted responses. The investigation inventories a
synthetic source fixture; the engineering demo applies a prepared change in
an isolated worktree and runs its checks. None establishes a GEOS speedup.
Inspect the printed result and trace paths before proceeding.

For your own source checkout, continue with
[the source-investigation tutorial](../docs/GEOS_AGENT_GETTING_STARTED.md).

## 6. Inspect the recorded translation without rerunning inference

Still in `nexus-atom-geos`:

```sh
../nexus-atom-translate/.venv/bin/python examples/research/summarize_fortran_goal.py \
  --export research_artifacts/ppm-fresh-fortran-precision-20261017c \
  --output /tmp/atom-apl-recorded-metrics.json
../nexus-atom-translate/.venv/bin/python examples/ppm/visualize_orchestration.py \
  --export research_artifacts/ppm-fresh-fortran-precision-20261017c \
  --json /tmp/atom-apl-recorded-handoffs.json \
  --html /tmp/atom-apl-recorded-handoffs.html
```

Open `/tmp/atom-apl-recorded-handoffs.html` in your browser (`open` on macOS,
`xdg-open` on a graphical Linux desktop). The tools verify the export's hashes.
Expected: recorded numerical acceptance of 1,368 held-out cases, larger-tile
CPU speedup evidence, and a logical handoff view. This is evidence inspection,
not a new translation or fresh performance reproduction. The original curator
lesson was staged, not activated in a subsequent experiment.

## 7. Run the actual APL integration offline

From `atom-apl-demo/nexus-atom-geos`, move to the parent and clone APL:

```sh
cd ..
git clone https://github.com/JHUAPL-ATOM/Stateful-Orchestration.git
cd Stateful-Orchestration
git checkout --detach 69623c4e7acaddea2e0f2db56873bf3bd81d621a
cd ../nexus-atom-translate
.venv/bin/python packages/nexus-atom-controller/examples/translation/apl_demo.py \
  --apl-checkout ../Stateful-Orchestration \
  --output /tmp/atom-apl-offline-demo
```

The checkout command is for the **new clone**, not an existing APL working tree.
Expected: JSON containing `candidate_status: validated`, an artifact count,
and one rejected unexecuted success claim. Read
`/tmp/atom-apl-offline-demo/report.json` for the persistent report. The example
uses actual pinned APL classes, a scripted coordinator, compiled Fortran, and
JAX. Its small AXPY fixture tests the delegation and acceptance boundary;
it is distinct from the recorded GEOS PPM translation.

This step exports APL source into its local output. Keep that output private.
It does not modify or push to APL's repository. Use a new output directory to
repeat. Agree an updated pin with APL before testing a different revision.

## 8. Run development checks

From `nexus-atom-translate`:

```sh
.venv/bin/python scripts/test.py
.venv/bin/ruff check packages/*/src packages/*/tests scripts
.venv/bin/ruff format --check packages/*/src packages/*/tests scripts
NEXUS_APL_CHECKOUT="$(cd ../Stateful-Orchestration && pwd)" \
  .venv/bin/python -m pytest packages/nexus-atom-controller/tests/translation/test_apl_integration.py -q
cd ../nexus-atom-geos
../nexus-atom-translate/.venv/bin/python -m pytest tests -q
../nexus-atom-translate/.venv/bin/ruff check src tests examples scripts
../nexus-atom-translate/.venv/bin/ruff format --check src tests examples scripts
../nexus-atom-translate/.venv/bin/python -m build
../nexus-atom-translate/.venv/bin/python scripts/check_migration.py
```

Expected: passing checks. Optional sandbox integration tests require explicit
opt-in; a skip is not qualification of that execution backend. Numerical tests
compile Fortran and may take several minutes. GEOS GitHub Actions additionally
requires the repository secret `ATOM_PLATFORM_READ_TOKEN`; your local Git
login does not automatically configure that CI secret.

On a provisioned macOS host, after creating the separate numerical environment
in the operator tutorial, the optional isolation checks can be run explicitly
from `nexus-atom-geos` (they make no model calls):

```sh
ATOM_TEST_MACOS_SANDBOX=1 ATOM_JAX_SITE_PACKAGES="$ATOM_NUMERICAL_SITE" \
  ../nexus-atom-translate/.venv/bin/python -m pytest \
  tests/test_ppm_isolated.py tests/test_fillz_isolated.py \
  ../nexus-atom-translate/packages/nexus-atom-hpc/tests/test_sandbox.py \
  ../nexus-atom-translate/packages/nexus-atom-agents/tests/test_codex.py -q
```

## 9. Start a new supervised translation only after the offline path works

Follow [the complete Fortran-to-JAX operator tutorial](../docs/PPM_FORTRAN_TO_JAX_MANUAL_TUTORIAL.md).
It adds a separate minimal numerical environment, the pinned Codex transport,
a new immutable study registration, private output paths, and a second terminal
for hash-bound human review of each generated candidate. It currently requires
macOS and its candidate sandbox. Never run the historical registration against
modified code, reuse a started run directory, or automatically approve candidates.
A new run may fail; a new speedup is not guaranteed.

## Troubleshooting

| Symptom | Check |
|---|---|
| Clone denied | Ask the repository owner for read access; both Nexus repos and APL are private |
| `ModuleNotFoundError` | Use the platform `.venv/bin/python` and rerun step 3 with both local checkouts |
| `gfortran` missing | Install GNU Fortran and verify it is on `PATH` before numerical demos |
| APL revision mismatch | Verify the fresh APL clone is at the pinned commit in step 7 |
| Existing output rejected | Choose a new output path; retain earlier evidence |
| Live numerical inventory mismatch | Follow the exact separate numerical environment in the operator tutorial |
| Live candidate inspection timeout | Read the failure record; inspect within the next run's gate, never bypass it |

For package ownership and layout, see [the repository README](../README.md).
For audited checks and outstanding access/CI prerequisites, see
[the handoff audit](../docs/HANDOFF_AUDIT.md).
