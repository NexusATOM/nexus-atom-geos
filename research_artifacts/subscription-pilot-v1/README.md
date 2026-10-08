# First native-subscription FV3 proposal: rejected

This is the **unchanged model-generated candidate**, not the reviewed port. `gpt-6-sol` received the pinned original Fortran routines and target interface through native ChatGPT-authenticated Codex. Known source/solution checkouts, installed target copies, prior session/memory paths and run/oracle artifacts were denied to the model process. No tool events were observed in the saved native response. Path controls cannot rule out training-data contamination or undiscovered copies.

The proposal consumed 27,713 reported tokens. The adapter completed successfully. An assistant inspected the source for execution hazards without modifying it, then evaluated the small frozen development split under the macOS candidate sandbox. This intervention is recorded: the host still has no verified hard RAM cap, so this is a supervised pilot, not evidence of fully unattended hostile-code execution.

**Result: rejected.** Eight of 16 development cases failed, all for order 9 across both axes and precisions. Maximum absolute error was `0.21928277996400336`. The order-2 checks passed. Held-out evaluation was not run after development failure. The two-call transport/source pilot budget was exhausted (the other call was the synthetic transport check); no repair call is represented here.

Files:

- `candidate.py`: verbatim generated module; SHA-256 in `provenance.json`.
- `request.json`: exact application prompt envelope, including original Fortran and target interface. Native CLI system context is not included; do not claim full hidden-context reproduction.
- `provenance.json`: inspected runtime/usage metadata, with local paths and transport diagnostics omitted.
- `evaluation.json`: actual development rejection and intervention record.

The source revision is `019ce53fa646442ba026a3ebc3512709a6f04612`. The candidate is derived from FV3 LGPL source; retain [upstream license and provenance](../../src/nexus_atom_geos/ppm/upstream/) when redistributing. This record supports one observed failed proposal and gate rejection. It establishes neither general model accuracy nor reviewer superiority. See [isolated evaluation instructions](../../docs/PPM_ISOLATED_EVALUATION.md) to reproduce the numerical comparison using `frozen_splits(pilot=True)[0]`; do not substitute the reviewed kernel for this file.
