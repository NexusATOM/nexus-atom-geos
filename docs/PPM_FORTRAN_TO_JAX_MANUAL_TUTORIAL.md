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

From the NexusATOM workspace, with the existing Python environment:

```sh
cd nexus-atom-geos
../.venv/bin/python examples/research/summarize_fortran_goal.py \
  --export research_artifacts/ppm-fresh-fortran-precision-20261017c \
  --output /private/tmp/ppm-published-metrics.json
../.venv/bin/python examples/ppm/visualize_orchestration.py \
  --export research_artifacts/ppm-fresh-fortran-precision-20261017c \
  --json /private/tmp/ppm-published-handoffs.json \
  --html /private/tmp/ppm-published-handoffs.html
open /private/tmp/ppm-published-handoffs.html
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

Use Python 3.13, GNU Fortran, the sibling `nexus-atom` and locally authorized
`Stateful-Orchestration` checkouts, and a configured Codex model transport. The
agent environment must have the platform, GEOS, NOOA 0.0.10 and JAX installed;
[installation commands](PPM_JAX.md#install-and-run) cover the platform and
GEOS packages. The numerical subprocess also needs a separate `site-packages`
directory containing **exactly** JAX/JAXlib 0.8.0, NumPy 2.5.3, `ml_dtypes`
0.6.0, `opt_einsum` 3.4.0 and SciPy 1.18.1. The runner checks this inventory
before inference. On the current development host that directory is
`/private/tmp/atom-minimal-jax/site-packages`; on another host, create an
equivalent directory and substitute its path. The runner currently resolves a
macOS Python base executable, so these exact commands target the development
Mac. A separate port is needed for Discover.

Check the local dependencies and use a new study ID. The example ID and private
paths below are placeholders; change the ID for every new run. Registration
uses exclusive creation, and the runner refuses to reuse an output directory.

```sh
cd nexus-atom-geos
codex --version
gfortran --version
../.venv/bin/python - <<'PY'
import importlib.metadata
for name in ("jax", "jaxlib", "numpy", "ml_dtypes", "opt_einsum", "scipy", "nooa"):
    print(name, importlib.metadata.version(name))
PY

export ATOM_STUDY_ID=ppm-manual-20261018a
export ATOM_PRIVATE_RUN=/private/tmp/ppm-manual-20261018a
export ATOM_INSPECTIONS=/private/tmp/ppm-manual-20261018a-inspections
../.venv/bin/python - <<'PY'
import os
from nexus_atom_geos.fortran_precision_study import specification
from nexus_atom_geos.research_study import freeze
study = os.environ["ATOM_STUDY_ID"]
spec = specification(study_id=study, model="gpt-6-sol", reasoning="medium")
print(freeze(f"docs/{study}-registration.json", spec))
print(spec["trials"][0]["id"])
PY
```

The registration fixes the current source, code, numerical splits, performance
policy, model setting and a ceiling of 15 physical inference calls and one hour.
It does not authorize paid API fallback. Preserve the registration even if the
run fails. If the installed Codex CLI or pinned dependencies differ from the
registration, stop and create a new protocol version rather than editing a
started registration.

## 3. Launch and manually inspect each generated candidate

Run the command below in terminal A from `nexus-atom-geos`. Add a repeated
`--protected-path` for every other local copy of previous JAX solutions or
research artifacts. The runner automatically protects its output, inspection
directory and manifest from the inference subprocess. `--seed-candidate` is
intentionally absent and forbidden for this study.

```sh
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu ../.venv/bin/python \
  examples/research/nooa_trial.py \
  --manifest "docs/${ATOM_STUDY_ID}-registration.json" \
  --trial "${ATOM_STUDY_ID}-ppm-combined-1" \
  --output "$ATOM_PRIVATE_RUN" \
  --apl-checkout ../Stateful-Orchestration \
  --apl-demo ../nexus-atom/packages/nexus-atom-controller/examples/translation/apl_demo.py \
  --site-packages /private/tmp/atom-minimal-jax/site-packages \
  --runtime nooa --inspection-dir "$ATOM_INSPECTIONS" \
  --protected-path ..
```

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
# Then create SHA256.review.json with matching sha256, reviewer and notes.
```

Do not auto-create review files or approve by pattern. A missing review times
out and becomes part of the failed trial record. The private run tree can
contain APL source and Fortran oracle arrays; keep it outside Git. No code is
pushed to the APL repository.

## 4. Export and inspect the result

When terminal A finishes, confirm its `accepted` result, then run the commands
below using **new** output paths. The exporter omits private APL source and
oracle arrays and refuses path-bearing public evidence; review the exported
files before sharing them.

```sh
../.venv/bin/python examples/research/export_trial.py \
  --trial-root "$ATOM_PRIVATE_RUN/live/${ATOM_STUDY_ID}-ppm-combined-1" \
  --output "/private/tmp/${ATOM_STUDY_ID}-public"
../.venv/bin/python examples/research/summarize_fortran_goal.py \
  --export "/private/tmp/${ATOM_STUDY_ID}-public" \
  --output "/private/tmp/${ATOM_STUDY_ID}-metrics.json"
../.venv/bin/python examples/ppm/visualize_orchestration.py \
  --export "/private/tmp/${ATOM_STUDY_ID}-public" \
  --json "/private/tmp/${ATOM_STUDY_ID}-handoffs.json" \
  --html "/private/tmp/${ATOM_STUDY_ID}-handoffs.html"
open "/private/tmp/${ATOM_STUDY_ID}-handoffs.html"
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
