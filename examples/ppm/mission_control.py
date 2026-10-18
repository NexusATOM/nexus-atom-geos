"""Render a recorded GEOS agent handoff as an offline mission-control exhibit.

The input is the public, hash-checked handoff JSON exported by
``visualize_orchestration.py``. This renderer makes no model calls and does not
embed candidate source, private orchestration code, or oracle arrays.
"""

import argparse
import json
from pathlib import Path
from string import Template


def load_handoffs(path: Path) -> dict:
    data = json.loads(path.read_text())
    if data.get("schema") != "atom-ppm-handoff-timeline-v1":
        raise ValueError("Expected a GEOS PPM handoff export")
    if not isinstance(data.get("events"), list) or not data["events"]:
        raise ValueError("Handoff export has no events")
    if not isinstance(data.get("actors"), list) or not data["actors"]:
        raise ValueError("Handoff export has no actors")
    actor_names = {actor.get("name") for actor in data["actors"]}
    for event in data["events"]:
        if event.get("worker") not in actor_names:
            raise ValueError("An event names an unknown executor")
        if event.get("executor", {}).get("name") != event["worker"]:
            raise ValueError("An event executor disagrees with its worker")
    return data


def page(data: dict) -> str:
    payload = (
        json.dumps(data, ensure_ascii=False, allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    template = Path(__file__).with_name("mission_control_viewer.html").read_text()
    return Template(template).substitute(payload=payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoffs", type=Path, required=True)
    parser.add_argument("--html", type=Path, required=True)
    args = parser.parse_args()
    data = load_handoffs(args.handoffs)
    args.html.write_text(page(data))
    print(f"Rendered {len(data['events'])} handoffs to {args.html}")


if __name__ == "__main__":
    main()
