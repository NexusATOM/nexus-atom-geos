# GEOS Agent setup and readiness

`NexusATOM/nexus-atom-geos` is the canonical home for both the GEOS Agent and
ATOM GEOS plugin. The agent includes its coordinator and specialist NOOA classes, deterministic repository
and execution tools, isolated engineering workflows, and SQLite sessions.
The old GitHub repository is not required. See [agent usage](AGENTS.md).

## Install the current workspace

Use Python 3.12 or 3.13, Git, and Linux or macOS. From a new parent directory:

```bash
git clone https://github.com/NexusATOM/nexus-atom-translate.git
git clone https://github.com/NexusATOM/nexus-atom-geos.git
cd nexus-atom-translate
python3 scripts/bootstrap.py --dev --jax --geos ../nexus-atom-geos
cd ../nexus-atom-geos
../nexus-atom-translate/.venv/bin/geos-agent --version
../nexus-atom-translate/.venv/bin/python examples/legacy/run_agents_demo.py
../nexus-atom-translate/.venv/bin/python examples/legacy/run_engineering_demo.py
```

`--dev` installs the GEOS NOOA extra and test dependencies. The packages are
not on PyPI. The five shared distributions live under `nexus-atom-translate/packages`;
the GEOS distribution lives here. The `geos-agent` CLI itself does not require
the Controller at runtime. For an existing two-repository workspace and an
agent-only environment, from the GEOS repository root:

```bash
python3 -m venv .venv-agent
source .venv-agent/bin/activate
python -m pip install -e ../nexus-atom-translate/packages/nexus-atom-core \
  -e ../nexus-atom-translate/packages/nexus-atom-agents \
  -e ../nexus-atom-translate/packages/nexus-atom-hpc \
  -e ../nexus-atom-translate/packages/nexus-atom-science -e '.[nooa]'
geos-agent catalog
```

Run that second block from the GEOS repository root, with the consolidated
platform checkout beside it. Do not co-install the old `nexus-geos-agent` distribution:
it owns the same import/CLI names. `geos-agent --version` reports the retained
agent interface version (0.2.0); the enclosing ATOM distribution is currently
0.1.0 with later main-branch improvements.

## Try it and inspect the evidence

The agent demo performs five specialist calls through actual NOOA using scripted
responses, without credentials or provider calls. It prints the specialist list
and paths to the saved result and trace. The engineering demo uses real local
Git worktrees and subprocesses to apply a prepared synthetic change, execute
gates, compare numerical output, benchmark, and write a report. Neither is a
GEOS model run or evidence of GPU acceleration.

```bash
geos-agent investigate 'Trace pressure_log' \
  --workspace examples/legacy/demo/workspace.yaml --repo fvdycore --offline
```

For live reasoning, add `--model provider/model` with an actual supported model
and credentials in the provider environment. There is no default paid call.
[Agent usage](AGENTS.md) explains workflows, individual methods, custom
orchestration, tool integration, and durable sessions.

## Reliability checks and limits

The agent tests exercise NOOA fake-client dispatch, citation rejection,
guarded patches, isolated worktrees, failing gates, stale outputs, command
deadlines, numerical errors, sessions, recovery, and artifact integrity.
The original migration tests remain under `tests/legacy`. The pre-handoff local GEOS
suite passed on Python 3.13 on 19 October 2026 (229 passed, two skipped).
See [the handoff audit](HANDOFF_AUDIT.md) for verification after the handoff fixes. CI enforces at least 80% coverage on Linux/Python
3.12 and 3.13, builds wheels, and checks a fresh installation. Its cross-repo
checkout needs `ATOM_PLATFORM_READ_TOKEN` with read access to the private
platform repository; local results do not establish a successful hosted run.

Sessions retain completed work across process exit. Interrupted tasks keep their
evidence and require explicit recovery/retry at task boundaries; they do not
resume arbitrary compiler/provider processes in place. Agent session databases
and Controller experiment stores are distinct interfaces. See
[sessions](legacy/SESSIONS.md) and [execution boundaries](../SECURITY.md).

Production readiness still requires the actual GEOS federation, compiler and
baselibs, Discover allocation/job configuration, representative inputs, and
approved numerical/scientific/performance criteria. Use [Discover](DISCOVER.md)
for the ATOM scheduler or [agent site integration](legacy/SITE-INTEGRATION.md)
for named job wrappers. Local tests do not establish production scheduler recovery or full-model
scientific validity. Separate recorded component trials establish only their
reported numerical and CPU performance scope; see [the recorded result](PPM_FRESH_FORTRAN_GOAL.md).
