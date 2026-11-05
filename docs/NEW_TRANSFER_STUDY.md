# Running the new-routine GEOS transfer study

From `nexus-atom-geos`, use the workspace virtual environment. The pinned
Fortran fixtures and three staged lessons are already in this checkout.
Read the [prospective protocol](../research_artifacts/new-transfer-20261104/README.md)
before interpreting an outcome. The live run uses subscription-backed Codex
through NOOA and has no paid API fallback. It does not push to the APL repo.

The checked-in registration binds the study. To audit it without running a
trial, recompute it into a temporary path and compare the registration hash:

```sh
PYTHONPATH=src:examples/research ../.venv/bin/python \
  examples/research/register_new_transfer.py \
  --study-id new-transfer-20261104 \
  --lesson research_artifacts/sequential-memory-20261103/lessons/39299eaab4d757be22a2e008d17ce3cc04d199b45f8b877046ac2d889ccea291.staged.json \
  --lesson research_artifacts/sequential-memory-20261103/lessons/22ca54aa4a037715a8135d5ba0d3bb59047ca511e216dadde358596067c48972.staged.json \
  --lesson research_artifacts/compounding-transfer-20261104/lessons/ce9b8145ee9f5f01d23dcbdeaf3d42e55c57e5d4a35176b709861ce3f07df8a0.staged.json \
  --apl-checkout ../Stateful-Orchestration \
  --apl-demo ../nexus-atom/packages/nexus-atom-controller/examples/translation/apl_demo.py \
  --output /tmp/new-transfer-registration-check.json
```

Launch the sequential 45-trial cohort from a shell able to run local Codex:

```sh
PYTHONPATH=src:examples/research ../.venv/bin/python -u \
  examples/research/run_scalar_campaign.py \
  --trial-script new_transfer_trial.py \
  --manifest research_artifacts/new-transfer-20261104/registration.json \
  --lesson research_artifacts/sequential-memory-20261103/lessons/39299eaab4d757be22a2e008d17ce3cc04d199b45f8b877046ac2d889ccea291.staged.json \
  --lesson research_artifacts/sequential-memory-20261103/lessons/22ca54aa4a037715a8135d5ba0d3bb59047ca511e216dadde358596067c48972.staged.json \
  --lesson research_artifacts/compounding-transfer-20261104/lessons/ce9b8145ee9f5f01d23dcbdeaf3d42e55c57e5d4a35176b709861ce3f07df8a0.staged.json \
  --output .geos-agent/new-transfer-20261104-live \
  --apl-checkout ../Stateful-Orchestration \
  --apl-demo ../nexus-atom/packages/nexus-atom-controller/examples/translation/apl_demo.py \
  --site-packages ../.venv/lib/python3.13/site-packages
```

The launcher writes `campaign-progress.json` after each terminal trial. If
external access or infrastructure fails, inspect `launcher-logs/` and the
trial receipt before resuming the same command; completed trials are skipped.
A scientifically rejected candidate remains a terminal, counted outcome.
Never delete or rerun a trial to favor an arm.

After all trials are terminal, export a source-free, hash-checked summary:

```sh
PYTHONPATH=src:examples/research ../.venv/bin/python \
  examples/research/analyze_new_transfer.py \
  --manifest research_artifacts/new-transfer-20261104/registration.json \
  --private-runs .geos-agent/new-transfer-20261104-live \
  --curation-receipt research_artifacts/sequential-memory-20261103/lessons/curation-run.json \
  --curation-receipt research_artifacts/sequential-memory-20261103/lessons/phase2-curation-run.json \
  --curation-receipt research_artifacts/compounding-transfer-20261104/lessons/third-curation-run.json \
  --output research_artifacts/new-transfer-20261104/summary.json
```

Report each routine and repeat, not only pooled acceptance. A three-lesson
gain over both controls and earlier snapshots across the registered tasks,
without a numerical regression or increased net effort, would support a
limited accumulated-learning claim. A single favorable task would support
selective transfer only. The frozen cohort does not test cross-model reuse.

All 45 registered trials have finished. The [findings](../research_artifacts/new-transfer-20261104/FINDINGS.md)
show that every arm passed held-out validation, while accumulated lessons
increased total effort relative to no guidance. The staged lessons remain
unapproved for ordinary agent use.
