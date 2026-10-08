# Registered FV3 study: all eight observed outcomes

All eight registered trials have terminal exported outcomes. Four candidates
passed their development and held-out checks; four trials failed response
contracts before numerical acceptance. There is one trial per condition.

| Kernel | Condition | Exported outcome | Calls | Reported tokens | Held-out checks passed |
| --- | --- | --- | ---: | ---: | ---: |
| ppm | single | accepted | 2 | 69457 | 1368 |
| ppm | specialist | failed/rejected | 1 | 32375 | — |
| ppm | adversarial | failed/rejected | 2 | 64749 | — |
| ppm | combined | accepted | 4 | 133510 | 1368 |
| fillz | single | accepted | 1 | 14262 | 14 |
| fillz | specialist | failed/rejected | 3 | 43725 | — |
| fillz | adversarial | failed/rejected | 3 | 42091 | — |
| fillz | combined | accepted | 4 | 58660 | 14 |

The PPM specialist condition failed its initial generation envelope before review.
PPM adversarial returned review as a list instead of bounded text. The two fillz
review failures put raw Python in the revision envelope instead of a JSON proposal.
These are protocol failures, not evidence of numerically incorrect algorithms.
All outcomes and consumed reservations remain in the comparison.

PPM/single used one repair round: 12/1,368 development failures in the initial
candidate, followed by complete development and held-out passes. Other accepted
trials passed their first evaluated candidates. No generated source was edited
by the supervising assistant. Inspection was recorded as intervention; APL dispatch
was scripted for every trial and experimental candidate/reviewer inference was live.

Total observed experimental role-call usage: **20 calls and 458,829 input-plus-output
tokens**. This excludes supervising-assistant and implementation tokens, so it is
not a full workflow cost. Subscription dollars are unknown. Equal trial ceilings
do not mean equal consumed tokens; no statistical ranking is established.

**Protocol deviation:** PPM/combined includes an explicit protected-path inventory
note: a concurrent fixed-candidate replay briefly created a copy outside denied
roots. Its path was not supplied and tools were disabled, but exhaustive filesystem
withholding is not claimed. See that trial's README and protocol-note.json.

![Recorded outcomes and experimental role-call usage](figures/fv3-results.png)

The figure uses one observation per condition and no uncertainty bars. Reproduce
it and the table from hash-checked exports:

```sh
python examples/research/results_table.py \
  --manifest docs/fv3-study-registration.json \
  --evidence research_artifacts/fv3-exploratory-v1
MPLCONFIGDIR=/tmp/atom-matplotlib python examples/research/plot_results.py \
  --manifest docs/fv3-study-registration.json \
  --evidence research_artifacts/fv3-exploratory-v1 \
  --output docs/figures/fv3-results
```

PNG, SVG and PDF figures are produced. Use the optional plotting dependencies.
A fresh replay of the accepted PPM source reproduced all held-out checks with no
model calls; see [replay instructions](REPLAY_RESEARCH_CANDIDATES.md). It is not an
additional independent generation. Reviewed ports and preparatory pilots remain
separate from this registered comparison. Hashes support integrity, not tamper-proof
certification. Private APL code and oracle arrays remain outside the exports.
