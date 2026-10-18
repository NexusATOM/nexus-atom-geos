# Use a GEOS agent on your own checkout

This tutorial takes a new collaborator from installation to a source-grounded
GEOS investigation. It then shows how to call one specialist from Python and
where to go for an APL-orchestrated Fortran-to-JAX translation. The standalone
agent path does **not** require the APL repository or a GEOS build allocation.

## 1. Install the two Nexus repositories

You need read access to the private `NexusATOM` repositories, Python 3.12 or
3.13, and Git. In a new parent directory, run:

```sh
git clone https://github.com/NexusATOM/nexus-atom-translate.git
git clone https://github.com/NexusATOM/nexus-atom-geos.git
cd nexus-atom-translate
python3 scripts/bootstrap.py --dev --jax --geos ../nexus-atom-geos
cd ../nexus-atom-geos
../nexus-atom-translate/.venv/bin/geos-agent --version
```

The `--dev` installation includes the NOOA agent runtime and the GEOS agent
package. No model call occurs during the steps below unless you explicitly
select `--model`. If you only need the agent package and already have both
checkouts, [the lighter installation](READINESS.md#install-the-current-workspace)
omits the Controller at runtime.

## 2. See the agents work without a model account

From the `nexus-atom-geos` root:

```sh
../nexus-atom-translate/.venv/bin/python examples/legacy/run_agents_demo.py
../nexus-atom-translate/.venv/bin/geos-agent investigate \
  'Trace pressure_log' \
  --workspace examples/legacy/demo/workspace.yaml \
  --repo fvdycore --offline
```

The first command dispatches scripted NOOA responses through the specialist
workflow and prints paths to its result and trace. The second inventories a
small synthetic source fixture. Neither uses a provider or runs GEOS. This is
the safest way to learn the result and evidence format before supplying a real
checkout.

## 3. Bind a real GEOS source checkout

If you have a populated GEOSgcm `mepo` checkout, import its components:

```sh
../nexus-atom-translate/.venv/bin/geos-agent init \
  --mepo /absolute/path/to/GEOSgcm \
  --output workspace.local.yaml
```

Inspect `workspace.local.yaml` and confirm the component paths exist. The
file is a local binding from repository names to source directories; its
presence does not compile or execute those components.

For a single checkout of `GFDL_atmos_cubed_sphere`, instead create
`workspace.local.yaml` in the GEOS agent root with this content, replacing
the path with your actual checkout:

```yaml
repositories:
  - name: GFDL_atmos_cubed_sphere
    path: /absolute/path/to/GFDL_atmos_cubed_sphere
```

You can now inspect bounded, cited source context without inference:

```sh
../nexus-atom-translate/.venv/bin/geos-agent inspect \
  GFDL_atmos_cubed_sphere --query 'xppm yppm tp_core' \
  --workspace workspace.local.yaml

../nexus-atom-translate/.venv/bin/geos-agent routine-context \
  --root /absolute/path/to/GFDL_atmos_cubed_sphere \
  --file model/tp_core.F90 --routine xppm --routine yppm
```

`routine-context` extracts complete requested routines and same-file `CALL`
dependencies. Check its unresolved-dependency notices before claiming that
the packet covers all GEOS context. Keep the workspace profile out of a
shared commit if it contains personal filesystem paths.

## 4. Ask the GEOS workflow a question

Start with an offline source inventory:

```sh
../nexus-atom-translate/.venv/bin/geos-agent investigate \
  'Find the xppm and yppm interfaces, boundary branches, and validation gaps' \
  --workspace workspace.local.yaml \
  --repo GFDL_atmos_cubed_sphere --offline \
  --output .geos-agent/my-first-run
```

For model-backed specialist reasoning, configure a provider supported by
your NOOA client, then run the same task with its explicit model identifier:

```sh
../nexus-atom-translate/.venv/bin/geos-agent investigate \
  'Find the xppm and yppm interfaces, boundary branches, and validation gaps' \
  --workspace workspace.local.yaml \
  --repo GFDL_atmos_cubed_sphere \
  --model provider/model --call-timeout 120 \
  --output .geos-agent/my-first-reasoning-run
```

Replace `provider/model` with an installed and configured NOOA model. The CLI
has no default paid model. It prints the actual trace directory; inspect its
`result.json` and `events.jsonl` for findings, evidence IDs, role activity and
errors. The workflow checks cited evidence IDs, but its conclusions remain
advisory. This command does not modify source or validate scientific fidelity.

## 5. Call one specialist from Python

The CLI selects roles for a workflow. If another orchestrator needs just
`RepositoryAgent`, it can construct the role directly. The following snippet
uses the same workspace profile and checks its returned citations:

```python
import asyncio
import os
from pathlib import Path

# Use the bundled model metadata; avoid an unrelated price-map network fetch.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from geos_agents.agents import RepositoryAgent
from geos_agents.context import ContextLoader
from geos_agents.models import GEOSTask
from geos_agents.registry import RepositoryRegistry
from geos_agents.workflows import check_citations
from nooa.unifiedllm.registry import get_llm_client


async def main():
    registry = RepositoryRegistry.from_file(Path("workspace.local.yaml"))
    task = GEOSTask(
        description="Identify xppm/yppm boundary behavior and unresolved context",
        repositories=("GFDL_atmos_cubed_sphere",),
    )
    context = ContextLoader(registry, max_chars=24000).load(
        "GFDL_atmos_cubed_sphere", task.description
    )
    client = get_llm_client("provider/model")  # Configure this provider first.
    report = await asyncio.wait_for(
        RepositoryAgent(llm=client).investigate(task, context), timeout=120
    )
    check_citations(report, (context,))
    print(report.model_dump_json(indent=2))


asyncio.run(main())
```

Each specialist receives an explicit `llm` client and bounded evidence; the
caller decides which roles to invoke. A custom orchestrator must also manage
timeouts, records and validation. [The agent guide](AGENTS.md) lists all seven
core roles, the optional EvidenceCuratorAgent, and available deterministic
tools. Its [session section](AGENTS.md#save-and-resume-orchestrated-work) shows how to
retain a task queue and findings across runs.

## 6. Move from analysis to translation or engineering

- To generate, review, run and numerically qualify a fresh `xppm`/`yppm` JAX
  translation through APL Stateful-Orchestration, follow the
  [Fortran-to-JAX operator tutorial](PPM_FORTRAN_TO_JAX_MANUAL_TUTORIAL.md).
  That path requires an authorized APL checkout, a configured inference client,
  GNU Fortran, JAX, an inspection gate and the registered reference cases.
- To propose a bounded edit to explicitly selected GEOS files, use the
  [`implement` workflow](AGENTS.md#use-a-live-model) with `--file
  REPOSITORY:relative/path`. To execute build and validation commands, first
  configure the named commands and engineering policy, then use the
  [controlled engineering workflow](AGENTS.md#tools-and-execution).

Agent assessments and proposed code are not executed checks. Record the
baseline, candidate, compiler/runtime settings and independent numerical and
science checks before claiming a GEOS improvement.
