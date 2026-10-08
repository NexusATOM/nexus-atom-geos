# User-requested pause between trials

Six of eight planned trials completed; all six accepted. Two trials remain unrun:
compound-v2-C-repair, compound-v2-F-repair. This is 6/6 accepted among completed trials, not a finished
6/8 result. The partial paired comparison must not be presented as the complete
study. Current consumption: 24 calls and 896,972 reported tokens.

The launcher was explicitly paused at the user's request for travel without
internet. The active D-team trial finished and passed before this checkpoint.
No failed trial was replayed or discarded. The two remaining trials have not
reserved inference calls. Resume only on an explicit user request and after
verifying the launcher identity and records. The frozen start cutoff remains
2026-10-08 22:00 UTC (6 p.m. Eastern); do not silently extend it. Later trials
require a separately documented prospective continuation.

The implemented protocol is `docs/compound-v2-registration.json`, using GEOS
`43e71e3` and platform `850bf45`. Exact starting-source construction and offline
qualification are in `../fv3-compound-v1-starts`. The earlier compound-v1 plan
was superseded before inference and retains eight unrun identities.
