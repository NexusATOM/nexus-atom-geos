# New-routine accumulated-memory transfer: completed findings

All **45 registered trials** reached a terminal state. Every translation
passed its registered development and held-out comparisons with independently
compiled GEOS Fortran. The [source-free summary](summary.json) verifies the
registration, source hashes, guidance handoffs, held-out case counts, and
curator receipts. Candidate code and oracle arrays remain in the ignored
private run directory.

| Guidance arm | Accepted | Inference calls | Reported tokens | Candidate iterations |
|---|---:|---:|---:|---:|
| No guidance | 9/9 | 36 | 491,494 | 9 |
| Length-matched neutral | 9/9 | 40 | 546,908 | 10 |
| One staged lesson | 9/9 | 44 | 599,488 | 11 |
| Two staged lessons | 9/9 | 44 | 597,566 | 11 |
| Three staged lessons | 9/9 | 40 | 548,388 | 10 |

The three-lesson arm had **no acceptance gain** over the no-guidance arm and
used four more inference calls, one more candidate iteration, and 56,894 more
reported tokens across the nine matched trials. The three original lesson
curation calls used another 132,427 reported tokens, bringing the three-lesson
arm's curation-inclusive total to 680,815 tokens versus 491,494 for no
guidance. These counts do not include the earlier translations that produced
the lesson evidence; including them would further increase the acquisition
cost. Reported tokens are model-service counters, not a dollar estimate.

All five arms accepted all three repeats of `ppm_limiters`, `steepz`, and
`copy_corners`. For `ppm_limiters` and `copy_corners`, every arm succeeded in
one candidate attempt. The extra iterations came from `steepz`: baseline
used three attempts total across its three trials, while the neutral and
three-lesson arms used four and the one- and two-lesson arms used five. Thus
the small efficiency differences are concentrated in one routine rather than
a consistent improvement across the task set. Timing totals also favor no
guidance in this run, but shared-service latency and trial order make elapsed
time a weak causal measure here.

The deterministic screen recorded 51 `execute` decisions and no safety
rejections. Consequently, the new mechanism that converts a hash-bound
screen rejection into repairable development feedback is unit-tested but **not
exercised by this live cohort**. The preceding cohort's safety-failure
confounder did not recur. The result therefore strengthens the negative
finding: on these newly evaluated entry points, adding curated lessons did
not improve acceptance or net effort even when all candidates reached the
numerical evaluator.

This is evidence against **naively accumulating these particular lessons**
as general translation guidance. It does not show that evidence-guided
learning is impossible, that all lessons are harmful, or that transfer will
behave the same on other GEOS or Nexus routines. The cohort has only three
entry points and three repeats per arm. `ppm_limiters` appeared as supporting
source context in earlier work, so the tasks are new evaluation entry points,
not wholly unseen source text. No lesson is promoted into ordinary GEOS agent
guidance on the basis of these results.
