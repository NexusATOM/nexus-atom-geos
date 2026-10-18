"""Render the verified GEOS handoffs as an offline, persistent-cast pixel quest."""

import argparse
import json
from pathlib import Path
from string import Template

from mission_control import load_handoffs


def page(data: dict) -> str:
    payload = (
        json.dumps(data, ensure_ascii=False, allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    return Template(Path(__file__).with_name("mission_quest_viewer.html").read_text()).substitute(
        payload=payload
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoffs", type=Path, required=True)
    parser.add_argument("--html", type=Path, required=True)
    args = parser.parse_args()
    data = load_handoffs(args.handoffs)
    args.html.write_text(page(data))
    print(f"Rendered {len(data['events'])} handoffs with a persistent 10-role cast to {args.html}")


if __name__ == "__main__":
    main()
