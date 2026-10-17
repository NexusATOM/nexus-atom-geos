# Translate GEOS `xppm` and `yppm` with APL orchestration

For the subsequent fresh translation with an explicit acceleration objective,
AccelerationAgent proposal and matched Fortran/JAX timing, see the
[acceleration trial](GEOS_PPM_ACCELERATION_TRIAL.md).

This tutorial follows an actual model-generated translation of the `xppm` and
`yppm` routines in FV3's `model/tp_core.F90` into a JAX CPU module. The local
Johns Hopkins University Applied Physics Laboratory state-machine orchestrator
delegates a bounded translation request to ATOM-Translate. The GEOS adapter
supplies the pinned Fortran source, compiled reference, development cases and
held-out acceptance cases. NOOA routes typed generation and review roles to a
configured inference client. Numerical evaluations, not agent opinions, decide
whether a candidate passes.

**Scope:** this is end-to-end *routine translation and qualification*, from
Fortran source through generated JAX and comparison with a compiled Fortran
oracle. It does not replace `fv_tp_2d` inside a GEOS run, run a multi-day model
experiment, or establish full-model scientific equivalence. The linked
[`hs-dev-jl-jordan` branch](https://github.com/nasa-nccs-hpda/GFDL_atmos_cubed_sphere/tree/hs-dev-jl-jordan)
contains a CPU driver for full `fv_tp_2d`; its `tp_core.F90` is byte-identical
to the source pinned here (SHA-256
`95fc1f71010281f05ea520463670c002f5ad703d07d21b4e5e603f22a8804d26`).
The driver is useful for a later integration experiment, but its order-8
configuration and aggregate flux printout are not the independent per-routine
oracle used below.

## What the orchestrated translation does

```mermaid
sequenceDiagram
    participant Operator
    participant APL as APL state-machine orchestrator
    participant Service as ATOM-Translate
    participant Repo as RepositoryAgent via NOOA
    participant Val as ValidationAgent
    participant Adv as AdversarialAgent
    participant Gate as Compiled Fortran / JAX evaluator
    Operator->>APL: Registered request, source hash, limits
    APL->>Service: Delegate translation task
    Service->>Repo: Generate JAX module
    opt Combined-role condition
      Repo->>Val: Candidate for numerical critique
      Repo->>Adv: Candidate for counterexamples
      Val-->>Repo: Typed critique
      Adv-->>Repo: Typed critique
      Repo->>Service: Revised candidate
    end
    Service->>Gate: Run development cases
    Gate-->>Service: Errors and failed case IDs
    opt Development failure and budget remains
      Service->>Repo: Repair using development feedback
    end
    Service->>Gate: Run held-out cases once after development passes
    Gate-->>APL: Acceptance report and artifact hashes
    APL-->>Operator: Sealed result, call and timing records
```

The single-role condition omits the two reviewers. A combined-role run is
more informative about agent communication; it is **not assumed to outperform**
the single role. All failures and timeouts count in any comparison.

## New combined-role run: inspect the result

On 2026-10-16, a fresh registered combined-role run generated and revised a
JAX candidate using the actual APL delegation and NOOA transport. The recorded
sequence is RepositoryAgent generation → ValidationAgent critique →
AdversarialAgent critique → RepositoryAgent revision → independent numerical
evaluation. The **first evaluated candidate** passed all 1,368 development
cases and all 1,368 held-out cases. Maximum held-out absolute error was
`1.1920928955078125e-7` for float32 and zero for float64. The run used four
physical inference calls, 151,854 reported input-plus-output tokens, and 304.2
seconds of total workflow time including source inspection and evaluation.
The generated candidate is [retained with its source and review records](../research_artifacts/ppm-orchestration-demo-20261016/ppm-combined-1/summary.json).
Its candidate SHA-256 is
`641e4ac261b8420fd479198d7508ac86a7816e3d5c4f1c91cdcfc109f10b6c70`.
Both reviewers identified indexing problems in the initially generated
candidate. We subsequently evaluated those unchanged pre-review bytes against
the **development split only**: 24 of 1,368 cases failed, with maximum absolute
error 1.2282. The reviewed revision passed the same development split and the
separate held-out split. The [post-hoc audit record](ppm-orchestration-demo-20261016-pre-review-audit.json)
binds both candidate hashes and marks itself as zero-model-call evidence, not a
new agent trial. Because the initial candidate was not tested during the
registered run, this audit supports a within-case mechanism observation; it
does not estimate how a single agent would have repaired the same candidate.

Open the [interactive handoff viewer](ppm-orchestration-demo-20261016-handoffs.html),
or inspect its [machine-readable timeline](ppm-orchestration-demo-20261016-handoffs.json)
and [hash-checked metrics](ppm-orchestration-demo-20261016-metrics.json).
The viewer keeps the three invoked specialist roles visible throughout playback:
RepositoryAgent generated and revised the candidate, ValidationAgent and
AdversarialAgent each produced one critique. The active worker is highlighted
at every step; APL coordination and the independent evaluator occupy separate
lanes. ArchitectureAgent, AccelerationAgent and PerformanceAgent were defined
in the wider GEOS architecture but did not run in this trial.
The timeline includes a verified, path-free projection of the private APL
`report.json` (request receipt, candidate status, numerical decision and report
hash) combined with the public agent and evaluation records. Playback follows
logical order because the retained role files do not contain a full timestamped
message bus trace. The source-inspection record identifies the reviewer as the
Codex assistant performing static inspection, **not independent human review**.
This one successful demonstration is outside the paper's registered 28-trial
comparison; it cannot establish a multi-agent advantage over a single agent.

An initial local attempt failed before candidate generation because the host
sandbox blocked a nested Codex subprocess. It had no model tokens or numerical
outcome and remains in the private trial log. The successful attempt used the
same frozen registration with the required host permission and a new output
directory; no trial record was overwritten.

## Reproduce the archived successful example without inference

The retained
[`fv3-nooa-pilot-v1-ppm-single-1`](../research_artifacts/fv3-nooa-pilot-v1/ppm-single-1/summary.json)
trial is a real generated JAX candidate sent through APL and NOOA. It took two
physical model calls: the first candidate failed development validation, and
the second passed development and 1,368 held-out cases. The entire source and
individual call receipts remain in the linked export. This was a single-role
trial; it illustrates translation and repair, while the combined-role exports
illustrate specialist handoffs, including non-accepted outcomes.

From the NexusATOM workspace root, use a Python 3.13 environment with the
consolidated ATOM-Translate and GEOS packages, plus JAX 0.8.0 and GNU Fortran.
The repo setup in [the PPM guide](PPM_JAX.md#install-and-run) lists the package
dependencies. These commands read the archived evidence and make a self-contained
interactive page. They make **zero model calls**:

```sh
cd nexus-atom-geos
../.venv/bin/python examples/ppm/tutorial_metrics.py \
  --manifest docs/nooa-pilot-registration.json \
  --export research_artifacts/fv3-nooa-pilot-v1/ppm-single-1 \
  --output /tmp/ppm-metrics.json
../.venv/bin/python examples/ppm/visualize_orchestration.py \
  --export research_artifacts/fv3-nooa-pilot-v1/ppm-single-1 \
  --json /tmp/ppm-handoffs.json --html /tmp/ppm-handoffs.html
open /tmp/ppm-handoffs.html
```

`tutorial_metrics.py` verifies the frozen registration, every exported artifact
hash, development and held-out split hashes, candidate hash, and reconciled
call/token totals before writing the metrics JSON. The viewer verifies artifact
hashes and plays the **logical handoff order**; it does not fabricate per-agent
timestamps. It displays the already public, hash-checked specialist critique
text and candidate hashes, but never prompts, candidate source, private APL
source or oracle arrays. A combined trial can be viewed
by replacing the export path with a retained `ppm-combined-*` export, including
one that failed; a failure must remain labeled as such.
For a private fresh run, pass `--apl-report /path/to/private/report.json` to the
viewer to check its receipt and numerical decision against the public export;
only the verified projection enters the generated JSON and HTML.

For the post-hoc initial-candidate audit, first inspect
`agent-1-generate.json` and make an explicit hash-bound JSON inspection record.
Then run `examples/ppm/audit_pre_review.py` with `--manifest`, `--export`,
`--inspection`, `--site-packages` and a fresh private `--output` directory.
Its `audit.json` is the publishable summary; the rest of the output includes
private reference arrays. This audit uses the development split and makes no
model calls.

To rerun the unchanged accepted candidate against the held-out Fortran cases,
use [`replay_candidate.py`](../examples/research/replay_candidate.py) with the
matching frozen manifest and a **minimal numerical environment**. A replay
verifies the candidate; it does not constitute a new agent trial or a new
independent held-out split. The reviewed static port and larger 2,736-case
matrix are a separate control in [the PPM qualification guide](PPM_JAX.md).

## Start a fresh, registered translation

Do this only with an available model transport and an operator present to
inspect each generated candidate before code execution. The example uses a
subscription-backed Codex transport through NOOA; ATOM's request and evaluation
interfaces do not depend on that model. `nooa_trial.py` accepts a fresh study ID
and creates a **new output directory** for each trial. Do not rerun or overwrite
a started trial; retain failed and unrun records.

First freeze a new registration. The study ID below is an example; replace it
with a unique lowercase identifier. The registration includes single and
combined PPM conditions; choose one trial at a time. It also registers fillz
conditions, which remain explicitly unrun unless you execute them.

```sh
../.venv/bin/python - <<'PY'
from nexus_atom_geos.nooa_study import specification
from nexus_atom_geos.research_study import freeze
study_id = "ppm-my-new-run"
spec = specification(study_id=study_id, model="gpt-6-sol", repeats=1)
print(freeze(f"docs/{study_id}-registration.json", spec))
PY
```

Run the selected trial using the sibling local APL checkout and a numerical
environment containing **only** the registered JAX/JAXlib, NumPy, ml_dtypes,
opt_einsum and SciPy versions. See [NOOA pilot reproduction](NOOA_PILOT.md)
for the exact versions and inspection gate. Protect all known solution and
historical artifact locations from the model subprocess. In this repository's
runner, each candidate creates a `SHA256.pending.json` file in the inspection
directory. Inspect the candidate at the recorded path, then write the matching
`SHA256.review.json` with `sha256`, `decision: "execute"`, `reviewer`, and
substantive `notes` before the 120-second gate expires. The runner verifies the
candidate bytes again immediately before evaluation. Do not auto-approve.

```sh
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu ../.venv/bin/python \
  examples/research/nooa_trial.py \
  --manifest docs/ppm-my-new-run-registration.json \
  --trial ppm-my-new-run-ppm-combined-1 \
  --output /private/tmp/ppm-my-new-run \
  --apl-checkout ../Stateful-Orchestration \
  --apl-demo ../nexus-atom/packages/nexus-atom-controller/examples/translation/apl_demo.py \
  --site-packages /private/tmp/minimal-jax/lib/python3.13/site-packages \
  --runtime nooa --inspection-dir /private/tmp/ppm-my-new-run-inspections \
  --protected-path /absolute/path/to/NexusATOM
```

The run's private `trial.json`, call ledgers, APL receipt and evaluator files
are the authoritative record. Once terminal, use
[`export_trial.py`](../examples/research/export_trial.py) to make a reviewed
public export. This intentionally excludes the private APL source and oracle
arrays. It fails if selected artifacts contain known local paths; inspect and
resolve those rather than silently editing candidate or review bytes. Then run
the two commands above against the new export and its frozen registration.

## Metrics suitable for the paper

Report the denominator and outcome for **every registered trial**: accepted
candidate, development attempts and failures, held-out cases/failures,
maximum error by precision, source/candidate/split hashes, roles and handoffs,
physical inference calls, logical agent calls, reported tokens, unknown-usage
calls, total trial time including inspection, runtime versions and intervention.
Compare single and combined conditions on the same frozen problem, splits,
budget and acceptance policy. Cite the registration and exported evidence.

The saved trial wall time is orchestration effort, **not JAX kernel speed**.
Subscriber billing cost is unknown when no dollar receipt exists. Passing this
routine suite does not imply full GEOS science fidelity. For a full transport
claim, the next experiment must drive JAX and the original `fv_tp_2d` with
matched captured inputs, compare complete fields and conservation diagnostics,
then run representative model configurations under science-owner tolerances.
