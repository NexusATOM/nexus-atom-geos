# Fine-tile continuation of the PPM acceleration goal

The [first goal loop](PPM_GOAL_LOOP_RESULT.md) did not reach its registered 3×
CPU target. This follow-up starts from that run's hash-pinned, numerically
accepted JAX baseline instead of regenerating a translation. The backend
revalidates the baseline, profiles eight new tiles, records a PerformanceAgent
review, and permits up to five AccelerationAgent proposals. Each proposal
requires development numerical acceptance and four order-balanced paired
timing runs before promotion. A final accepted candidate also faces the
independent held-out comparison. Failed attempts remain in the run record.

The new timing tiles are 256×64 and 512×128 in both x and y, with float32 and
float64 inputs. They use the original order-9 nested smooth-field branch and
are disjoint from both numerical splits and the first timing study. The 3×
threshold applies to the conservative result at **each resolution**. This is
a component-level CPU experiment, not a whole-GEOS or GPU speedup claim.

## Offline engineering probe

Before the live continuation, an operator-authored slope rewrite of the prior
AccelerationAgent's second proposal was tested locally. It passed 1,368
development and 1,368 held-out comparisons with compiled Fortran, plus all
eight fine-tile comparisons. Four paired CPU runs measured a conservative
**1.24×** improvement at 256×64 and **1.37×** at 512×128. The worst-resolution
gate is **1.24×**, so the 3× target remains unmet. A separate no-scatter
rewrite measured 0.95× and was discarded. The retained source and sanitized
measurements are in the [offline probe](../research_artifacts/ppm-scale-20261017b/summary.json).
This probe made no NOOA model calls and did not execute the APL orchestration.
It must not be cited as an autonomous agent success.

![Conservative speedup at each tile resolution compared with the unmet 3× goal](ppm-scale-20261017b-speedup.svg)

The vector figure is regenerated from the public summary with
`examples/research/plot_scale_probe.py`.

Register a fresh study ID before the live run:

```sh
../.venv/bin/python - <<'PY'
from nexus_atom_geos.research_study import freeze
from nexus_atom_geos.scale_study import specification

study_id = "ppm-scale-20261017b"
spec = specification(study_id=study_id, model="gpt-6-sol")
print(freeze(f"docs/{study_id}-registration.json", spec))
PY
```

The runner command uses the existing local Stateful Orchestration checkout and
the same NOOA subscription-backed model transport as the first run:

```sh
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu ../.venv/bin/python \
  examples/research/nooa_trial.py \
  --manifest docs/ppm-scale-20261017b-registration.json \
  --trial ppm-scale-20261017b-ppm-combined-1 \
  --seed-candidate research_artifacts/ppm-goal-loop-20261017a/combined/development-1/candidate.py \
  --output /private/tmp/ppm-scale-20261017b \
  --apl-checkout ../Stateful-Orchestration \
  --apl-demo ../nexus-atom/packages/nexus-atom-controller/examples/translation/apl_demo.py \
  --site-packages /private/tmp/atom-minimal-jax/site-packages \
  --runtime nooa --inspection-dir /private/tmp/ppm-scale-20261017b-inspections \
  --protected-path /absolute/path/to/NexusATOM
```

Every generated candidate still needs hash-bound source inspection before
execution. The registration and trial output preserve the source, model-call
ledger, role handoffs, numerical evaluations and per-resolution timing; do
not place private trial output or APL source into the public repository.
