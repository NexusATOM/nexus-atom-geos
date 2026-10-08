"""Allowlisted evidence export for the prospectively registered compound study."""

import argparse
import json
from pathlib import Path

from export_mechanism import analyze, export, read

from nexus_atom_geos.research_study import load


def main(args):
    spec = load(args.manifest)
    args.exports.mkdir(parents=True, exist_ok=True)
    for trial in spec["trials"]:
        root = args.private_root / "live" / trial["id"]
        out = args.exports / trial["id"]
        if out.exists() or not (root / "trial.json").exists():
            continue
        if read(root / "trial.json")["status"] in ("terminal", "driver_failed"):
            export(root, out)
    result = analyze(args.manifest, args.exports)
    result["interpretation"] = spec["interpretation"]
    result["paired"] = dict(team_wins=0, repair_wins=0, ties=0, incomplete=0)
    for case in spec["cases"]:
        rows = {r["arm"]: r for r in result["trials"] if r["case"] == case}
        if any(r["accepted"] is None for r in rows.values()):
            result["paired"]["incomplete"] += 1
        elif rows["team"]["accepted"] == rows["repair"]["accepted"]:
            result["paired"]["ties"] += 1
        else:
            result["paired"]["team_wins" if rows["team"]["accepted"] else "repair_wins"] += 1
    (args.exports / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "private-root", "exports"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
