# Registered role comparison

Protocol: `docs/ROLE_COMPARISON.md`; frozen manifest:
`docs/role-comparison-v2-registration.json`.

Each directory is one exact registered trial export. An absent directory denotes
unrun or unexported work, not a success or failure. Trials include all terminal
outcomes. Raw reference arrays and private APL source are not published.

Audit available exports with:

```sh
python examples/research/analyze_comparison.py \
  --manifest docs/role-comparison-v2-registration.json \
  --exports research_artifacts/fv3-role-comparison-v2 \
  --output comparison-analysis.json
```

The independent numerical evaluator determines acceptance. Model reviews and
supervising-assistant source inspections cannot certify numerical success.
