"""Export the preregistered mapn_tracer study's source-free trial summary."""

import argparse
import json
from pathlib import Path

from analyze_scalar_learning import analyze

from nexus_atom_geos.research_study import load

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--private-runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = load(args.manifest)
    result = analyze(
        spec, args.private_runs, json.loads(args.manifest.read_text())["sha256"]
    )
    result["schema"] = "atom-geos-mapn_tracer-learning-summary-v1"
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"completed": result["completed_trials"],
                      "registered": result["registered_trials"]}))
