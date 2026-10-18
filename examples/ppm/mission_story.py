"""Render a cinematic, offline replay of a verified GEOS translation handoff log.

Characters and scenes illustrate logical events. The source handoff JSON remains
the authority for agent attribution, checks, metrics, and artifact references.
"""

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
    template = Path(__file__).with_name("mission_story_viewer.html").read_text()
    return Template(template).substitute(payload=payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoffs", type=Path, required=True)
    parser.add_argument("--html", type=Path, required=True)
    args = parser.parse_args()
    data = load_handoffs(args.handoffs)
    args.html.write_text(page(data))
    print(f"Rendered {len(data['events'])} recorded handoffs to {args.html}")


if __name__ == "__main__":
    main()
