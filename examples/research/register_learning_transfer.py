"""Freeze a strategy-transfer study before any transfer candidate is generated."""

import argparse
from pathlib import Path

from nexus_atom_geos.learning_transfer import registration
from nexus_atom_geos.research_study import freeze

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-id", required=True)
    parser.add_argument("--lesson", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default="gpt-6-sol")
    parser.add_argument("--apl-checkout", required=True, type=Path)
    parser.add_argument("--apl-demo", required=True, type=Path)
    parser.add_argument("--reasoning", default="medium")
    parser.add_argument("--repeats", default=2, type=int)
    args = parser.parse_args()
    print(
        freeze(
            args.output,
            registration(
                study_id=args.study_id,
                staged=args.lesson,
                model=args.model,
                apl_checkout=args.apl_checkout,
                apl_demo=args.apl_demo,
                reasoning=args.reasoning,
                repeats=args.repeats,
            ),
        )
    )
