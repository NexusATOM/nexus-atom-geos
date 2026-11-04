# Run the sequential GEOS translation-memory pilot

This pilot tests whether evidence-curated translation guidance helps on fresh
GEOS Fortran-to-JAX tasks and whether adding a second lesson helps beyond a
frozen one-lesson snapshot. It uses the APL Stateful-Orchestration checkout
locally, the GEOS agent roles through NOOA, and independent compiled-Fortran
evaluation. The [prospective protocol](../research_artifacts/sequential-memory-20261103/README.md)
states the task order, checks, controls, and limits. Staged lessons in this
study are experimental; they are not approved agent instructions.

From this repository with `../.venv` installed, inspect the pinned source and
frozen registration before running. The first target is `remap_z`, with 48
development and 48 disjoint held-out cases. The launcher creates one private
directory per trial and refuses to overwrite an unfinished trial:

```sh
PYTHONPATH=src:examples/research ../.venv/bin/python -u \
  examples/research/run_scalar_campaign.py \
  --trial-script fresh_remap_trial.py \
  --manifest research_artifacts/sequential-memory-20261103/phase1-registration-amended.json \
  --lesson research_artifacts/sequential-memory-20261103/lessons/39299eaab4d757be22a2e008d17ce3cc04d199b45f8b877046ac2d889ccea291.staged.json \
  --output .geos-agent/sequential-memory-phase1-replay \
  --apl-checkout ../Stateful-Orchestration \
  --apl-demo ../nexus-atom/packages/nexus-atom-controller/examples/translation/apl_demo.py \
  --site-packages ../.venv/lib/python3.13/site-packages
```

The native Codex transport must already be signed in through the user's
subscription; the workflow has no paid API fallback. For every generated
candidate, the deterministic safety screen records an inspection decision
before the isolated evaluator runs. An operator should monitor the launcher's
progress and investigate any nonterminal result instead of silently retrying
it. The source, generated JAX, APL state, agent handoffs, call ledgers,
evaluations, and hashes remain in the private `.geos-agent` tree.

After all phase-one trials are terminal, export a source-free summary:

```sh
PYTHONPATH=src:examples/research ../.venv/bin/python \
  examples/research/analyze_sequential_memory.py \
  --manifest research_artifacts/sequential-memory-20261103/phase1-registration-amended.json \
  --private-runs .geos-agent/sequential-memory-phase1-replay \
  --output /tmp/atom-sequential-phase1-summary.json
```

Do not start the second phase if no phase-one candidate passed independent
held-out checks. Otherwise, the curator can stage a second lesson from only
completed phase-one evidence. Its script checks the source, accepted
candidate, report, summary, and prior lesson hashes before making one NOOA
call. The curator receives no `remap_2d` source or cases. Freeze phase two
using `register_fresh_remap_learning.py --phase 2 --task remap_2d` with both
`--lesson` paths, then run its four conditions per repeat with the same
launcher. The phase-two registration must be created before model generation;
the second lesson must originate from `remap_z`.

The completed amended phase-one study and its hash-checked, source-free
summary are archived under `research_artifacts/sequential-memory-20261103`.
It found no first-lesson benefit on `remap_z`: all arms passed, but the memory
arm needed an extra repair in one of three matched repeats. The second staged
lesson and phase-two registration were frozen only after that observation.
To replay the preregistered second task from Fortran, use a new private output
directory and the two archived lesson files:

```sh
PYTHONPATH=src:examples/research ../.venv/bin/python -u \
  examples/research/run_scalar_campaign.py \
  --trial-script fresh_remap_trial.py \
  --manifest research_artifacts/sequential-memory-20261103/phase2-registration.json \
  --lesson research_artifacts/sequential-memory-20261103/lessons/39299eaab4d757be22a2e008d17ce3cc04d199b45f8b877046ac2d889ccea291.staged.json \
  --lesson research_artifacts/sequential-memory-20261103/lessons/22ca54aa4a037715a8135d5ba0d3bb59047ca511e216dadde358596067c48972.staged.json \
  --output .geos-agent/sequential-memory-phase2-replay \
  --apl-checkout ../Stateful-Orchestration \
  --apl-demo ../nexus-atom/packages/nexus-atom-controller/examples/translation/apl_demo.py \
  --site-packages ../.venv/lib/python3.13/site-packages
```

After all twelve trials terminate, export the second source-free summary:

```sh
PYTHONPATH=src:examples/research ../.venv/bin/python \
  examples/research/analyze_sequential_memory.py \
  --manifest research_artifacts/sequential-memory-20261103/phase2-registration.json \
  --private-runs .geos-agent/sequential-memory-phase2-replay \
  --output /tmp/atom-sequential-phase2-summary.json
```

Use `analyze_compounding_memory.py` on the two complete summaries and the two
archived curation receipts to compute gross and curator-inclusive effort.
Positive savings mean the expanded memory used fewer calls or reported
tokens. A failed comparison arm leaves these effort savings undefined; an
inexpensive failed translation is not a win. This accounting is descriptive
for two within-family tasks and cannot establish a general compounding rate.

The archived study is complete. All 21 phase-one and phase-two trials passed
held-out checks, but the first lesson added a repair on `remap_z`. On
`remap_2d`, expanded memory tied the earlier snapshot in two repeats and
saved four calls in one. After both curator calls and both target tasks are
counted, expanded memory cost two more calls and 95,057 more reported tokens
than neutral guidance. The lessons therefore remain staged and unapproved.
The [research archive](../research_artifacts/sequential-memory-20261103/README.md)
contains both source-free summaries, hash inventories, and exact accounting.

Read held-out acceptance before costs. Compare calls, candidates, tokens, and
time only for matched accepted trials, including the curation calls and
tokens in any total. Phase two's `prior` arm is the one-lesson snapshot; it
helps distinguish an accumulated-memory effect from a generic prompt effect.
The neutral arm adds a similar amount of general presentation guidance with
no domain-specific translation rule. No lesson becomes production guidance
from this pilot alone; cross-task qualification and scientist review remain
required.
