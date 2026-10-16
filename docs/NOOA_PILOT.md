# NOOA integration pilot

This pilot tests the revised model-independent reasoning path before the larger
GEOS science study. It is not evidence of GEOS-wide or cross-model superiority.
The original `fv3-exploratory-v1` registration and exports remain unchanged.

## Design

Two algorithms (full PPM and fillz), two conditions (single generator and generator
with validation plus adversarial reviews), two repeats: eight registered trials.
`RepositoryAgent.translate` generates/revises; `ValidationAgent.review_translation`
and `AdversarialAgent.review_translation` critique. NOOA validates typed outputs.
The deterministic state-machine runner delegates translation. Each trial permits
eight physical model calls, two evaluated candidates, and 600 seconds. Each typed
method permits one prediction attempt; no hidden schema retry is excluded from
accounting. A separate ledger records logical role steps. The registered trial
order alternates condition ordering across repeat blocks. Repeats are not shared
random seeds. Use the same source, held-out cases and acceptance criteria in both
conditions; failed calls/trials remain evidence. Historic direct-transport results
are contextual, not a randomized control for NOOA.

The selected inference client is a pilot configuration, not an architecture
requirement. Runtime and evaluator source hashes are frozen with the registration.
A larger campaign requires the benchmark selection and scientific acceptance work
in the platform's `docs/research/SCIENCE_VALIDATION_PLAN.md`.

## Reproduction and gates

Use separate environments for agent/orchestrator dependencies and candidate JAX
execution. The numerical environment contains exactly JAX/JAXlib 0.8.0, NumPy
2.5.3, ml_dtypes 0.6.0, opt_einsum 3.4.0 and SciPy 1.18.1. The runner checks this
set before generating anything. Install the platform and GEOS packages in the
agent environment with NOOA 0.0.10 and the pinned state-machine dependencies.

Register using `nexus_atom_geos.nooa_study.specification` and the existing exclusive
`research_study.freeze`; supply explicit study and model identifiers. Then run:

```sh
python examples/research/nooa_trial.py \
  --manifest docs/nooa-pilot-registration.json \
  --trial ATOM_TRIAL_ID --output /path/to/private/runs \
  --apl-checkout /path/to/Stateful-Orchestration \
  --apl-demo /path/to/nexus-atom/packages/nexus-atom-controller/examples/translation/apl_demo.py \
  --site-packages /path/to/numerical-environment/site-packages \
  --runtime nooa --inspection-dir /path/to/private/inspections \
  --protected-path /path/to/solution-and-artifact-root
```

Replace all paths/identifiers. Repeated protected paths must cover all known
solution copies, historical artifacts, stateful implementation and session files;
retain the exact inventory in the trial record. Inspect unchanged candidate bytes
and record the hash-bound decision before numerical execution. Do not bypass the
candidate sandbox or automatically approve candidates. Runtime quotas/auth failures
stop inference; no paid API fallback, purchase, Discover or CUDA execution.

`--runtime offline-nooa` uses real NOOA dispatch with scripted deliberately wrong
source and critiques, never model inference. It is a rejection control, not an
additional scientific trial. The exporter retains physical receipts separately
from logical role calls and excludes private state-machine source and oracle data.

## Offline gate observed

On 2026-10-08, the full state-machine → NOOA → numerical pathway rejected a zero
fillz candidate across two rounds, consumed eight scripted role calls, retained
67 artifacts and rejected the coordinator's deliberately premature success claim.
Both development rounds failed the numerical gates; no held-out acceptance was
awarded. No model inference was performed.

Two preflight failures are retained in private logs: missing JAX in the development
environment, then JAX's optional filelock import denied after provider dependencies
were installed in the shared environment. The corrected gate uses a separate minimal
numerical environment. An initial nested-sandbox denial required host execution of
the same restrictive sandbox; candidate code was never run unrestricted.
