# Corrected-interface replication: all eight outcomes

The preregistered replication completed eight trials: seven acceptances and one
transport-contract failure. No Courant-domain or null-retention failure recurred.
It consumed 30 physical inference calls and 1,101,903 reported tokens. All 30 calls
have observed completion usage, including the failed parser call. The original
v1 pilot remains unchanged (3/8 accepted with five interface failures).

General repair, checklist and role team accept both starting states; independent
proposals accept the valid control and fail on the mutation at transport parsing.
The terminal parser assumed exactly one assistant message; this response contains
a progress sentence followed by a structured JSON object and one completed turn.
Both messages are retained byte-for-byte in the failed trial's `messages` folder.

After the campaign completed, the parser was revised to permit prose before a
unique terminal JSON object, while rejecting ambiguous objects, tool activity,
missing completion/usage and unexpected errors. `parser-audit.json` records a
provider-free replay of the original stream: parsing and typed validation pass,
and the unmodified source passes Python syntax checking. The candidate was not
executed in that audit; the failed trial was not resumed or reclassified.
Forty-two focused tests pass; one existing opt-in sandbox test was skipped.

These are repeated retention/repair cases with the same final split. Fresh
inference and the jointly changed interfaces prevent attribution to a particular
fix. The outcomes qualify observed interface behavior, not general reliability
or multi-agent superiority. No results are pooled with fresh-translation trials.

Replay the frozen v2 protocol with GEOS commit `78f98fc` and platform `ed88e64`.
The later transport fix is platform `850bf45`; the following compound study
registers it under a distinct identity before inference. See the versioned
registrations in `docs` and `examples/research/export_mechanism.py`.
