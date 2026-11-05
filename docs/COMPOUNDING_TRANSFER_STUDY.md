# Fresh-run accumulated-memory GEOS experiment

This experiment uses three staged lessons from verified translation evidence
and tests all memory snapshots against fresh Fortran-to-JAX runs of three GEOS
routines. The [prospective protocol](../research_artifacts/compounding-transfer-20261104/README.md)
states the task selection caveat and acceptance rules. It is a research test
of staged hypotheses; it does not promote lessons into production agents.

From the `nexus-atom-geos` checkout, with the workspace `../.venv` installed,
the three lessons and their curator receipts are in the study archive. The
registration is frozen as `research_artifacts/compounding-transfer-20261104/registration.json`.
It binds source, task splits, lesson text, APL revision, NOOA version, and
driver/evaluator hashes. Use `--runtime offline-nooa` for a scripted plumbing
test; it does not produce translation evidence.

The live cohort runs sequentially and does not overwrite a trial. It requires
an active subscription-backed Codex transport through NOOA; there is no paid
API fallback. Run it from a shell with permission to launch the local Codex
subprocess:

```sh
PYTHONPATH=src:examples/research ../.venv/bin/python -u \
  examples/research/run_scalar_campaign.py \
  --trial-script compounding_transfer_trial.py \
  --manifest research_artifacts/compounding-transfer-20261104/registration.json \
  --lesson research_artifacts/sequential-memory-20261103/lessons/39299eaab4d757be22a2e008d17ce3cc04d199b45f8b877046ac2d889ccea291.staged.json \
  --lesson research_artifacts/sequential-memory-20261103/lessons/22ca54aa4a037715a8135d5ba0d3bb59047ca511e216dadde358596067c48972.staged.json \
  --lesson research_artifacts/compounding-transfer-20261104/lessons/ce9b8145ee9f5f01d23dcbdeaf3d42e55c57e5d4a35176b709861ce3f07df8a0.staged.json \
  --output .geos-agent/compounding-transfer-20261104-live \
  --apl-checkout ../Stateful-Orchestration \
  --apl-demo ../nexus-atom/packages/nexus-atom-controller/examples/translation/apl_demo.py \
  --site-packages ../.venv/lib/python3.13/site-packages
```

The launcher writes `campaign-progress.json` after every trial and stops on
driver or access failure. A scientifically rejected candidate is terminal and
retained. For each candidate, the deterministic safety screen records whether
the JAX code may run in the isolated evaluator. The private run directory
holds APL state, agent handoffs, source and candidate hashes, compiled-Fortran
comparisons, and call ledgers.

When all registered trials are terminal, export a source-free summary:

```sh
PYTHONPATH=src:examples/research ../.venv/bin/python \
  examples/research/analyze_compounding_transfer.py \
  --manifest research_artifacts/compounding-transfer-20261104/registration.json \
  --private-runs .geos-agent/compounding-transfer-20261104-live \
  --curation-receipt research_artifacts/sequential-memory-20261103/lessons/curation-run.json \
  --curation-receipt research_artifacts/sequential-memory-20261103/lessons/phase2-curation-run.json \
  --curation-receipt research_artifacts/compounding-transfer-20261104/lessons/third-curation-run.json \
  --output research_artifacts/compounding-transfer-20261104/summary.json
```

The summary verifies registered source hashes, held-out acceptance, guidance
binding to the generating agent, and curator receipt identity. Inspect
task-level comparisons before writing a paper claim. A single improved task
would support selective transfer, not compounding improvement.

All 45 live trials have now finished. The [findings](../research_artifacts/compounding-transfer-20261104/FINDINGS.md)
and [screen audit](../research_artifacts/compounding-transfer-20261104/screen-audit.json)
show that naive accumulation did not help: the one-lesson arm accepted every
trial, while the three-lesson arm accepted only one of the three tasks. The
non-accepted candidates stopped before numerical validation; see the audit
before interpreting the acceptance counts as evidence about numerical fidelity.
