# Reproduce the recorded numerical checks without model calls

Use the documented macOS research environment with Python 3.13, JAX 0.8.0,
NumPy, GNU Fortran and the current Nexus packages. This command uses the original
Fortran reference and isolated candidate runner; it does not need Codex, model
credentials, private APL source or a provider connection. Linux support is not
claimed by this macOS runner.

Read the exported candidate and inspection record first. Keep generated source
unchanged. The replay verifies its hash and checks the registration against the
installed source/evaluator implementation. It refuses existing output directories.

```sh
python examples/research/replay_candidate.py \
  --manifest docs/fv3-study-registration.json \
  --export research_artifacts/fv3-exploratory-v1/ppm-single-1 \
  --site-packages /path/to/jax/environment/lib/python3.13/site-packages \
  --output /tmp/your-new-replay
```

Default evaluation uses the held-out split; `--split development` selects the
frozen development cases. An actual fresh replay of the final PPM candidate
reproduced all 1,368 held-out passes, with the same error maxima and no model
calls. The report is retained with that candidate's research artifacts. This
replay does not increase the number of independent agent trials.

Use `fillz-single-1` or `fillz-combined-1` for the corresponding accepted fillz
exports. A trial that failed before producing a final candidate cannot be replayed
as a numerically accepted translation. The replay preserves errors and reports;
it never edits a candidate to make it pass.

The output contains oracle data and local paths. Keep it private and include its
parent in protected roots if further live inference will run on the same host.
The original research runner limitations still apply, including the unverified
hard RAM limit. A successful replay does not establish full-model science,
GPU/gradient behavior, or a speedup.
