# Manually run the GEOS `xppm`/`yppm` translation workflow

This tutorial lets an operator inspect the published run without inference, then
start a **new** Fortran-to-JAX run through APL Stateful Orchestration and the
GEOS agents. The source is the pinned GEOS FV3 `tp_core.F90`; no previous JAX
candidate is supplied. The new run may fail its numerical or performance gate.
It does not replay the recorded 1.526× result.

The state machine delegates and records the request. The model-backed methods
come from this repository's `geos_agents.agents` package, through NOOA:

| Recorded task | GEOS method | What the method returns |
|---|---|---|
| Generate and revise | `RepositoryAgent.translate` | JAX source proposal |
| Numerical review | `ValidationAgent.review_translation` | Critique; no test execution |
| Counterexample review | `AdversarialAgent.review_translation` | Critique; no test execution |
| Baseline performance review | `PerformanceAgent.review_translation_performance` | Optimization advice from measured profile |
| Optimization | `AccelerationAgent.optimize_translation` | Revised JAX source proposal |
| Post-run lesson | `EvidenceCuratorAgent.propose_lesson` | Unapproved guidance for a later run |

APL's coordinator, the operator's source-inspection gate, the compiled Fortran
oracle, numerical evaluator, and paired timing tool are **not GEOS model
agents**. The evaluator, rather than a review response, decides acceptance.
`ArchitectureAgent` and the standalone `GEOSAgent` coordinator were not called
in the published run.

New registrations also hash a compact [PPM semantics contract](../src/nexus_atom_geos/ppm/semantics.py).
The runner writes `source-semantics.json` and includes its cited facts in the
agent interface. It refuses a changed source or contract hash. For each NOOA
role call it writes a hash-chained `agent-records/handoffs.jsonl` with actual
class/method and timestamps, without embedding source or prompts. The exporter
verifies and includes both artifacts. The APL coordinator and deterministic
evaluators retain separate provenance; the native GEOS log does not imply a
direct conversation between agents.

## 1. Inspect the published run (zero model calls)

First complete steps 1–7 of the [manual demo setup](../examples/README.md).
They create the shared development environment and verify APL without inference.
From the parent containing both clones:

```sh
cd nexus-atom-geos
../nexus-atom-translate/.venv/bin/python examples/research/summarize_fortran_goal.py \
  --export research_artifacts/ppm-fresh-fortran-precision-20261017c \
  --output /tmp/ppm-published-metrics.json
../nexus-atom-translate/.venv/bin/python examples/ppm/visualize_orchestration.py \
  --export research_artifacts/ppm-fresh-fortran-precision-20261017c \
  --json /tmp/ppm-published-handoffs.json \
  --html /tmp/ppm-published-handoffs.html
open /tmp/ppm-published-handoffs.html
```

Both scripts check the selected export's SHA-256 artifact hashes. Select any
handoff to see the GEOS class and method, saved role record, and whether a step
was performed by APL or a deterministic tool. The view is a *logical sequence*;
the retained data do not contain timestamps for each inter-agent message. The
[registration](ppm-fresh-fortran-precision-20261017c-registration.json),
[public export](../research_artifacts/ppm-fresh-fortran-precision-20261017c/README.md)
and [measured outcome](PPM_FRESH_FORTRAN_GOAL.md) describe the published case.
Do not use that old registration for a new run: it pins the code revisions used
on 17 October 2026.

## 2. Prepare a new live run

Use Python **3.12 or 3.13**, GNU Fortran, the sibling platform and authorized
`Stateful-Orchestration` checkouts. Follow the [development installation](../examples/README.md)
first. Linux needs `bubblewrap` (`sudo apt-get install bubblewrap` on Ubuntu)
and permission to create user namespaces. macOS uses `sandbox-exec`.
A restricted cluster may prohibit namespaces: the preflight below fails before
any inference. Ask the site administrator for a supported execution host; do
not disable the sandbox. No CUDA/GPU setup is needed for this CPU tutorial.

### Choose your model and supply your own API key

The default tutorial route uses an API, without Codex or a ChatGPT subscription.
Any text/chat model supported by the installed LiteLLM provider adapters, or an
OpenAI-compatible chat-completions endpoint, can be selected. The model must
return JSON matching the supplied schema and have enough context/output capacity
for the source. There is no model-name allowlist and no guarantee that every
model can produce a correct translation. Invalid output is rejected and consumes
a call. Native Responses-only endpoints need a separate adapter.

From `nexus-atom-geos`, choose a model identifier that your account can access:

```sh
export ATOM_MODEL='openai/YOUR_MODEL_ID'
export ATOM_MODEL_API_KEY_ENV=ATOM_MODEL_API_KEY
# Prompt without putting the key in shell history; works in bash and zsh.
printf 'Model API key: '
stty -echo
IFS= read -r ATOM_MODEL_API_KEY
stty echo
printf '\n'
export ATOM_MODEL_API_KEY
```

Use `anthropic/YOUR_MODEL_ID`, `gemini/YOUR_MODEL_ID`, or another
[LiteLLM provider/model](https://docs.litellm.ai/docs/providers) identifier for
those providers, with the corresponding provider's key. For your institution's
OpenAI-compatible gateway or a local vLLM server:

```sh
export ATOM_MODEL='openai/YOUR_SERVED_MODEL_ID'
export ATOM_API_BASE='https://your-gateway.example/v1'
# Local example: http://localhost:8000/v1
```

The endpoint must implement chat completions; HTTPS is required except for
loopback hosts. A local server that ignores authentication can use a nonsecret
placeholder key. Alternatively set `ATOM_MODEL_API_KEY_ENV` to the name of an
existing credential variable. Keys are read only from the environment; the
registration stores the variable name, model and endpoint, never the key. Do
not embed a key in a URL or commit it. Prompts contain the supplied GEOS source
and development feedback, which are sent to the chosen provider. This route
sends no filesystem tools to the model. It has no automatic provider fallback
or SDK retries; the durable budget counts each attempted request.

Codex remains optional: set `ATOM_TRANSPORT=codex`, set `ATOM_MODEL` to an
accessible Codex model, install `@openai/codex@0.155.1` with npm and complete
`codex login`. This route requires the registered ChatGPT subscription login
and additionally masks protected filesystem paths from its CLI subprocess.
The API route needs neither Node/npm nor Codex. Leave `ATOM_TRANSPORT` unset
(or set it to `api`) for the API instructions below.

The numerical subprocess needs a **separate minimal directory** containing
exactly the registered dependencies.
Do not point it at the full development environment, which contains agent tools
and editable checkout paths.

From `nexus-atom-geos`, create a fresh directory (change the path if it already
exists):

```sh
export LITELLM_LOCAL_MODEL_COST_MAP=True
export ATOM_NUMERICAL_SITE=/tmp/atom-minimal-jax-handoff/site-packages
../nexus-atom-translate/.venv/bin/python -m pip install \
  --target "$ATOM_NUMERICAL_SITE" --only-binary=:all: --no-deps \
  'jax==0.8.0' 'jaxlib==0.8.0' 'numpy==2.5.3' \
  'ml_dtypes==0.6.0' 'opt_einsum==3.4.0' 'scipy==1.18.1'
../nexus-atom-translate/.venv/bin/python - <<'PYTHON'
import importlib.metadata
import os
import sys
from pathlib import Path
from nexus_atom_geos.nooa_study import specification
expected = specification(study_id="environment-check", model="gpt-6-sol")["numerical_dependencies"]
actual = {
    d.metadata["Name"].lower().replace("-", "_"): d.version
    for d in importlib.metadata.distributions(path=[os.environ["ATOM_NUMERICAL_SITE"]])
}
assert actual == expected, (actual, expected)
import asyncio
from nexus_atom_hpc.sandbox import check_candidate_sandbox
asyncio.run(check_candidate_sandbox())
print("Numerical inventory and live-runner executable are ready")
PYTHON
```

The preflight does not call a model. If these exact wheels are unavailable for
your host, stop and agree a separately registered environment rather than
silently changing dependency versions. Linux execution uses bubblewrap with a read-only runtime/input allowlist,
private process and network namespaces, and no inherited API credentials.
Subprocesses inherit that boundary. Wall time and output are bounded; CPU limits
are per process and an aggregate memory limit is not provided. Use a dedicated
research host for these supervised runs. macOS retains its existing sandbox.

Check the local dependencies and use a new study ID. The example ID and private
paths below are placeholders; change the ID for every new run. Registration
uses exclusive creation, and the runner refuses to reuse an output directory.

Still in `nexus-atom-geos`:

```sh
gfortran --version
../nexus-atom-translate/.venv/bin/python - <<'PY'
import importlib.metadata
for name in ("jax", "jaxlib", "numpy", "ml_dtypes", "opt_einsum", "scipy", "nooa"):
    print(name, importlib.metadata.version(name))
PY

export ATOM_STUDY_ID=ppm-manual-unique-run-id
export ATOM_PRIVATE_RUN="/tmp/${ATOM_STUDY_ID}"
export ATOM_INSPECTIONS="/tmp/${ATOM_STUDY_ID}-inspections"
export ATOM_REGISTRATION="/tmp/${ATOM_STUDY_ID}-registration.json"
export ATOM_APL_DEMO=../nexus-atom-translate/packages/nexus-atom-controller/examples/translation/apl_demo.py
../nexus-atom-translate/.venv/bin/python - <<'PY'
import os
from pathlib import Path
from nexus_atom_geos.fortran_precision_study import specification
from nexus_atom_geos.research_study import freeze
study = os.environ["ATOM_STUDY_ID"]
transport = os.environ.get("ATOM_TRANSPORT", "api")
if transport not in {"api", "codex"}:
    raise ValueError("ATOM_TRANSPORT must be api or codex")
model = os.environ["ATOM_MODEL"]
api = None if transport == "codex" else dict(
    model=model,
    api_key_env=os.environ.get("ATOM_MODEL_API_KEY_ENV", "ATOM_MODEL_API_KEY"),
    api_base=os.environ.get("ATOM_API_BASE") or None,
)
spec = specification(
    study_id=study, model=model, reasoning="medium", api=api,
    apl_demo=Path(os.environ["ATOM_APL_DEMO"]),
)
print(freeze(os.environ["ATOM_REGISTRATION"], spec))
print(spec["trials"][0]["id"])
PY
```

The registration fixes the source, evaluator, splits, numerical dependencies,
provider/model/endpoint, and a ceiling of 15 physical inference calls and one
hour. API inference uses the provider's default reasoning setting; the Codex
route retains its explicit reasoning setting and CLI version pin. Preserve the
registration even if a run fails. Changing models, endpoints or code requires a
new registration and output directory. The call ceiling is not a dollar limit;
configure spending limits with your provider. No paid inference is performed by
the setup or sandbox preflight.

## 3. Launch and manually inspect each generated candidate

Run the command below in terminal A from `nexus-atom-geos`. Add a repeated
`--protected-path` for every other local copy of previous JAX solutions or
research artifacts. The runner automatically protects its output, inspection
directory and manifest from the optional Codex inference subprocess. API models receive only the supplied messages and no local filesystem tools. `--seed-candidate` is
intentionally absent and forbidden for this study. Keep `--runtime nooa` for
both API and Codex: it selects the typed GEOS agents; the registration selects
the inference transport.

```sh
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu ../nexus-atom-translate/.venv/bin/python \
  examples/research/nooa_trial.py \
  --manifest "$ATOM_REGISTRATION" \
  --trial "${ATOM_STUDY_ID}-ppm-combined-1" \
  --output "$ATOM_PRIVATE_RUN" \
  --apl-checkout ../Stateful-Orchestration \
  --apl-demo "$ATOM_APL_DEMO" \
  --site-packages "$ATOM_NUMERICAL_SITE" \
  --runtime nooa --inspection-dir "$ATOM_INSPECTIONS" \
  --protected-path ..
```

In terminal B, set `ATOM_INSPECTIONS` to the same absolute path used in
terminal A; shell variables are not automatically shared between terminals.
Keep terminal B available. Before the runner executes a newly generated
candidate, it writes `SHA256.pending.json` under `$ATOM_INSPECTIONS` and waits
up to 120 seconds. Read its `candidate` path, inspect the **entire** Python
file for unsafe imports or side effects, verify its SHA-256, and decide whether
to execute it. For an acceptable candidate, write the corresponding
`SHA256.review.json` with the exact hash, `"decision": "execute"`, a named
reviewer and substantive notes. The runner checks that the file has not
changed. For example, after inspecting the candidate:

```sh
cat "$ATOM_INSPECTIONS"/*.pending.json
# Open the candidate path shown above and inspect its complete contents.
# Verify the file hash, substituting the candidate path printed above.
shasum -a 256 /absolute/path/to/candidate.py
```

After reviewing the full candidate, create `$ATOM_INSPECTIONS/SHA256.review.json`
in your editor, replacing `SHA256` in both the filename and content with the
actual hash and supplying your own name and review notes:

```json
{
  "sha256": "SHA256",
  "decision": "execute",
  "reviewer": "Your name",
  "notes": "Describe what you inspected and why execution is acceptable."
}
```

If you do not approve execution, do not write an execute record. Preserve the
failed or timed-out trial and its evidence. Do not auto-create review files or approve by pattern. A missing review times
out and becomes part of the failed trial record. The private run tree can
contain APL source and Fortran oracle arrays; keep it outside Git. No code is
pushed to the APL repository.

## 4. Export and inspect the result

When terminal A finishes, read its status and `accepted` result, then run the commands
below using **new** output paths. The exporter omits private APL source and
oracle arrays and refuses path-bearing public evidence; review the exported
files before sharing them.

```sh
../nexus-atom-translate/.venv/bin/python examples/research/export_trial.py \
  --trial-root "$ATOM_PRIVATE_RUN/live/${ATOM_STUDY_ID}-ppm-combined-1" \
  --output "/tmp/${ATOM_STUDY_ID}-public"
../nexus-atom-translate/.venv/bin/python examples/research/summarize_fortran_goal.py \
  --export "/tmp/${ATOM_STUDY_ID}-public" \
  --output "/tmp/${ATOM_STUDY_ID}-metrics.json"
../nexus-atom-translate/.venv/bin/python examples/ppm/visualize_orchestration.py \
  --export "/tmp/${ATOM_STUDY_ID}-public" \
  --json "/tmp/${ATOM_STUDY_ID}-handoffs.json" \
  --html "/tmp/${ATOM_STUDY_ID}-handoffs.html"
open "/tmp/${ATOM_STUDY_ID}-handoffs.html"
```

The metrics summarizer requires a completed baseline, acceleration revision,
and timing comparison. If a run fails earlier, keep its exported `summary.json`
and visualize the handoffs, but do not claim a speedup or fabricate missing
metrics. Record all calls and failures. A staged EvidenceCuratorAgent lesson
remains unapproved and does not alter the trial or future agent prompts.
For a later experiment, a human must approve the lesson, run paired baseline
and lesson-guided evaluations on at least two distinct unseen source tasks,
then call `qualify_lesson` on their matched receipts. Only a qualified lesson
can be loaded as advisory `role_guidance` in a newly registered backend
version. The current archived lesson has not passed that gate.

The saved 1.526× ratio is a warm, synchronized, resident-input CPU result for
the registered 512×128 order-9 tiles. Whole-GEOS physics, GPU performance and
independent reproduction require separate experiments.
