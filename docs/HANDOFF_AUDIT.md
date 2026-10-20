# Handoff audit — 19 October 2026

The handoff targets a **supervised technical demonstration and code review**.
Use [the manual demo README](../examples/README.md) to install and execute each
step. This audit covers the shared platform and GEOS repository, not APL's
implementation, the retired recovery checkouts, or private experiment outputs.

## Inventory and ownership

The initial tracked inventory was 282 platform files and 2,257 GEOS files;
1,967 GEOS files are retained research evidence. Both working trees were clean.
The two Python namespaces are complementary: `geos_agents` preserves the
standalone agents/tools/API; `nexus_atom_geos` contains ATOM integration and
GEOS research workflows. Both ship in one distribution. Removing or renaming
one would break supported entry points.

Research artifacts, failed trials, presentation assets, migration bundles and
historical manuscript exports were retained as provenance. They are identified
in the README and do not enter the installed runtime wheels. Historical export
hashes were not rewritten. The platform manuscript exports remain earlier
snapshots, as documented in its research README; this code handoff does not
claim they are current. Synthetic other-model plugin examples remain explicit
fixtures rather than claims of real model integration.

## Repairs

- Rewrote the GEOS README around ownership, both Python namespaces, setup,
  validation, evidence, limitations and correct mixed-license attribution.
- Added the numbered demo README and complete development dependency setup.
- Corrected fresh study registration's hard-coded `nexus-atom` sibling path;
  resolve the installed source checkout or accept an explicit APL demo path.
  The live runner verifies the supplied dispatch file against its registration.
  The older mechanism/compound runners likewise resolve the installed checkout
  or accept `--apl-demo`, removing their developer-specific sibling path.
- Updated the live tutorial to use the supported clone names and environment,
  install and check the separate numerical dependencies, keep new registrations
  outside the repository, and explain manual inspection records and both terminals.
- Expanded developer installation to include the agent and science extras used
  in verification. Clean installation exposed an OpenAI/LiteLLM/APL conflict;
  the platform now records the working dependency constraints explicitly,
  including LiteLLM 1.107.0.dev3 and OpenAI 3.31.0. The OpenAI extra permits 3.x.
- Expanded GEOS CI lint/format coverage to all examples and corrected the
  previously uncovered formatting failure. CI uses the same development constraints.
- Reconciled older readiness claims with the recorded translation/performance
  evidence while preserving the distinction between component and full-model results.

## Verification

Executed on macOS / Python 3.13 in a newly created development environment:

| Check | Result |
|---|---|
| Full bootstrap with all development/APL/numerical extras | Passed; `pip check` found no conflicts |
| Platform hosted CI for [handoff PR #31](https://github.com/NexusATOM/nexus-atom-translate/pull/31) | Passed on Python 3.12 and 3.13 |
| Platform suite with authorized pinned APL checkout | 146 passed, two optional sandbox cases skipped in the normal suite |
| GEOS suite | 230 passed, two optional sandbox cases skipped in the normal suite |
| Optional macOS execution/numerical suite | 32 passed, including all four opt-in cases omitted by the normal suites; no inference |
| Manual platform, standalone agent, specialist, engineering and investigation demos | All passed |
| Recorded metrics and handoff visualization | Passed; numerical acceptance and 1.5261108261697172 minimum primary ratio recovered |
| Pinned APL offline Fortran/JAX demo | Validated; 22 artifacts; one false completion claim rejected |
| Package builds | All six distributions built as sdist and wheel; GEOS also built with isolated backend installation in the fresh environment |
| Standalone wheel environment without Controller | `pip check`, CLI, session creation/execution/resume/artifact verification, and scripted specialist demo passed |
| Minimal numerical environment and fresh registration | Exact six-package inventory and native executable checked; new registration frozen without inference |
| Ruff and formatting | Passed across platform code/tests/scripts and all GEOS code/tests/examples/scripts |
| Documentation paths | 511 relative file links checked; none broken at the checkpoint |
| Retained evidence | 1,759 SHA-256 entries checked across 76 manifests; all matched |
| Migration verification | All 52 original files and five historical release tags preserved |
| Tracked-file hygiene | No environment/key/cache filenames or common GitHub/OpenAI token/private-key patterns found |

The filename/pattern scan is a limited hygiene check, not a complete secret or
security audit. Source review and automated checks do not establish absence of
every defect, prove scientific equivalence, or qualify a new live model run.
The reviewed source baselines were platform `6354bf5` and GEOS `2f6be01`;
validation above includes the paired handoff changes. Generated local check
outputs remain outside version control, in temporary directories or ignored
`.geos-agent` demo directories, and contain no new model results.

## External delivery prerequisites

1. **Collaborator access:** read invitations were issued to `jenellemillison`,
   `jesleem`, and `chenaf2` for both private Nexus repositories at the owner's
   request. Each recipient must accept; arrange authorized APL checkout access
   separately. An invitation is not yet confirmed access.
2. **GEOS hosted CI:** the latest checked run failed before tests because
   `ATOM_PLATFORM_READ_TOKEN` was absent. Provision a scoped read credential for
   the private platform repo and rerun CI. Do not copy a personal CLI token into
   repository secrets as an implicit workaround.
3. **Use the paired handoff revisions:** platform PR #31 supplies the
   development constraints and is the prerequisite for GEOS PR #36. The
   delivered tutorial uses both repositories' `main` branches; record their
   exact commit IDs with each new run. The Linux/API follow-up requires platform
   PR #32 and GEOS PR #37, described below.
4. **Fresh live translation:** provision your selected API provider/model/key
   (or the optional Codex transport), Linux/bubblewrap or macOS sandbox,
   exact numerical dependencies and a human inspector. No paid inference or
   independent reproduction of the recorded speedup is claimed.

The [email draft](APL_TUTORIAL_EMAIL.md) is ready to adapt after access is resolved. No email or message has been sent.


## Linux and API follow-up qualification

The paired delivery changes are platform PR #32 and GEOS PR #37. The live
operator tutorial now uses an API key by default, supports provider/model
selection and custom OpenAI-compatible endpoints, and keeps Codex optional.
Only explicit NOOA messages and the response schema are sent to the API;
credentials are read from a named environment variable. Candidate execution
receives no inherited credentials. Model responses remain proposals, subject
to the existing manual inspection and independent numerical gates.

[Linux qualification run](https://github.com/NexusATOM/nexus-atom-translate/actions/runs/39362684996)
passed on Ubuntu 22.04 with Python 3.12 and 3.13: real candidate sandbox and
protected-path tests, API adapter tests (including an actual loopback HTTP
endpoint), GEOS PPM/fillz positive and negative numerical controls, and the resident-input
Fortran/JAX timing smoke check. Platform CI also passed on both Python versions.
The GEOS source snapshot was commit `1cf3d6e`; its archive SHA256 was
`a9d04a9ad0e4af8c6a97f816bd5ae8231e1126cea0b92afffc9f8a020859e8b1`.
Linux numerical wheel library directories are included explicitly in the
runtime allowlist. Site-specific namespace permissions and resource limits
still require local preflight. API model quality/access is not established by
these zero-spend tests.

GEOS's normal workflow now enables Linux numerical sandbox tests once its
cross-repository credential is configured. It remains blocked by issue #20.
A dedicated read-only deploy-key attempt was rejected by GitHub's repository
policy; the unusable secret was removed. Personal CLI credentials were not
copied into CI. The successful numerical qualification above used a private
source fixture in platform CI instead of bypassing that policy.

The final local GEOS regression run passed 231 tests with two opt-in sandbox
skips; both skipped numerical cases passed in the Linux matrix above. The
additional API-to-GEOS role test passed separately (13 role-adapter tests
passed together), including physical-call accounting and omission of the key
from the ledger. The GEOS wheel and source distribution built successfully.
No paid provider requests or new scientific performance claims were made.
