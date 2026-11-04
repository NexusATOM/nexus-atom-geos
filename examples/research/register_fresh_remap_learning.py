"""Freeze a phase of the sequential GEOS lesson-memory pilot."""

import argparse
from pathlib import Path

from nexus_atom_geos.mapz.fresh_remap_learning import registration
from nexus_atom_geos.research_study import freeze


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-id", required=True)
    parser.add_argument("--phase", type=int, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--lesson", type=Path, action="append", required=True)
    parser.add_argument("--model", default="gpt-6-sol")
    parser.add_argument("--reasoning", default="medium")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--apl-checkout", type=Path, required=True)
    parser.add_argument("--apl-demo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(freeze(args.output, registration(
        study_id=args.study_id, phase=args.phase, task=args.task,
        lessons=tuple(args.lesson), model=args.model, reasoning=args.reasoning,
        repeats=args.repeats, apl_checkout=args.apl_checkout, apl_demo=args.apl_demo,
    )))
