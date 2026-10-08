# Registered FV3 study: current exported results

This table includes every registered condition. Missing exports are not counted
as successes or failures. All four fillz trials and PPM/single are terminal; the three remaining
PPM review trials have not yet run. The earlier rejected PPM pilot is separate evidence.

| Kernel | Condition | Exported outcome | Calls | Reported tokens | Held-out checks passed |
| --- | --- | --- | ---: | ---: | ---: |
| ppm | single | accepted | 2 | 69457 | 1368 |
| ppm | specialist | no exported result | — | — | — |
| ppm | adversarial | no exported result | — | — | — |
| ppm | combined | no exported result | — | — | — |
| fillz | single | accepted | 1 | 14262 | 14 |
| fillz | specialist | failed/rejected | 3 | 43725 | — |
| fillz | adversarial | failed/rejected | 3 | 42091 | — |
| fillz | combined | accepted | 4 | 58660 | 14 |

The fillz specialist/adversarial failures occurred before numerical execution:
the revision response violated the proposal contract. They are not numerical
rejections. Successful runs include supervising-assistant inspection of unchanged
source; APL dispatch was scripted for every condition. Token counts include all
observed call usage, including failed responses; subscription dollar cost is
unknown. A dash does not mean a zero. There is one trial per condition, so no
statistical superiority or generalization claim is supported.

Regenerate the table, checking artifact hashes and accepted held-out reports:

```sh
python examples/research/results_table.py \
  --manifest docs/fv3-study-registration.json \
  --evidence research_artifacts/fv3-exploratory-v1
```

The exporter hashes support integrity checks, not tamper-proof certification.
Reviewed ports, offline controls and preparatory pilots are deliberately excluded
from this registered comparison. Original trial artifacts remain private where
they contain APL source, oracle arrays or local runtime details.

PPM/single used one repair round: 12/1,368 development failures in its first
candidate, then 1,368 development and 1,368 held-out passes in the unchanged
second candidate. Both versions and the restricted development feedback are retained.
