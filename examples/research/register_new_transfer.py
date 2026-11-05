"""Freeze all arms of a new-routine GEOS accumulated-memory evaluation."""

import argparse
from pathlib import Path

from nexus_atom_geos.new_transfer.registration import registration
from nexus_atom_geos.research_study import freeze


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-id", required=True)
    parser.add_argument("--lesson", type=Path, action="append", required=True)
    parser.add_argument("--model", default="gpt-6-sol")
    parser.add_argument("--reasoning", default="medium")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--apl-checkout", type=Path, required=True)
    parser.add_argument("--apl-demo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(freeze(args.output, registration(
        study_id=args.study_id, lessons=tuple(args.lesson), model=args.model,
        reasoning=args.reasoning, repeats=args.repeats,
        apl_checkout=args.apl_checkout, apl_demo=args.apl_demo,
    )))
