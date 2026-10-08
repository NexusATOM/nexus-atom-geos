# Registered PPM single-agent trial: bounded repair and held-out pass

The first live-generated JAX candidate failed 12 of 1,368 development checks.
Failures were confined to non-nested grid-type-zero boundary cases for orders
6 and -6, across both axes and precisions. The runtime supplied only the
passed flag and failed development case IDs to the next generation call.
It did not expose reference arrays or held-out results.

The second candidate changed a right-boundary mask slice, two limiter-condition
expressions and a docstring. It passed all 1,368 development and 1,368 held-out
checks. Both source versions are unchanged model outputs. The supervising Codex
assistant inspected the first complete module and the complete repair diff,
recording hash-bound execution approvals; no reviewer edits were made.

Two native ChatGPT subscription calls reported 69,457 input-plus-output tokens.
The trial took approximately 267.12 seconds including inspection and evaluation;
this is workflow latency, not a kernel benchmark or speedup. Dollar cost is
unknown. The maximum held-out absolute error was 1.1920928955078125e-7 for float32
and zero for float64 on the tested inputs, under the predeclared tolerances.

This demonstrates one actual source-to-JAX repair through the APL delegation
boundary. APL dispatch was scripted FunctionModel coordination, not live-model
project planning. Numerical checks cover a finite full-tile domain and do not
establish full GEOS science, transport conservation, gradients or GPU readiness.
The earlier PPM pilot rejection is separate and has not been replaced or pooled
into this registered outcome.

Exact prompts, final responses, agent results, both candidates, inspection records
and evaluator reports are retained and hashed in summary.json. Private APL source
and oracle arrays are excluded. FV3-derived source remains under the upstream
LGPL provenance; see the repository licenses. Do not format generated candidates.

A separate replay from these exported candidate bytes reproduced all 1,368
held-out passes with zero model calls. `fixed-candidate-replay.json` records that
reproduction; it is not an additional agent trial or an independent generation.
