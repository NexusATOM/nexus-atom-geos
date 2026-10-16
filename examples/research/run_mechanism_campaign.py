"""Run registered pilot trials once, sequentially, under active source inspection."""

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from nexus_atom_geos.research_study import load


def main(args):
    spec = load(args.manifest)
    for trial in spec["trials"]:
        target = args.output / "live" / trial["id"]
        if target.exists():
            summary = json.loads((target / "trial.json").read_text())
            if summary["status"] not in ("terminal", "driver_failed"):
                raise RuntimeError("Unfinished trial requires investigation")
            print("RETAIN " + trial["id"], flush=True)
            continue
        if datetime.now(UTC) >= datetime.fromisoformat(spec["start_cutoff_utc"]):
            print("CUTOFF: remaining registered trials unrun", flush=True)
            return
        command = [
            sys.executable,
            str(Path(__file__).with_name("mechanism_trial.py")),
            "--trial",
            trial["id"],
            "--runtime",
            "nooa",
        ]
        for name in ("workspace", "manifest", "output", "inspection_dir", "site_packages"):
            command += ["--" + name.replace("_", "-"), str(getattr(args, name))]
        for path in args.protected_path:
            command += ["--protected-path", str(path)]
        print("START " + trial["id"], flush=True)
        process = subprocess.run(command, check=False)
        summary = json.loads((target / "trial.json").read_text())
        print(json.dumps(summary), flush=True)
        raw = "\n".join(
            p.read_text(errors="replace")
            for pattern in ("inference/*/stderr.txt", "inference/*/events.jsonl")
            for p in target.glob(pattern)
        )
        markers = (
            "usage limit",
            "rate limit",
            "insufficient_quota",
            "unauthorized",
            "not logged in",
        )
        if any(marker in (raw + str(summary.get("error"))).lower() for marker in markers):
            raise RuntimeError("External inference access/capacity failure; remaining trials unrun")
        if process.returncode:
            raise RuntimeError("Driver failed; investigate before continuing")
    print("REGISTERED PILOT COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "manifest", "output", "inspection-dir", "site-packages"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--protected-path", type=Path, action="append", required=True)
    main(parser.parse_args())
