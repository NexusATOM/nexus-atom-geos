"""Run a frozen cohort sequentially, retaining failures and refusing replay.

Requires an active supervisor for hash-bound source inspection. Never approves
candidates, modifies a registration, or retries an existing live trial.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from nexus_atom_geos.research_study import load


def main(args):
    spec = load(args.manifest)
    directory = Path(__file__).resolve().parent
    drivers = {
        "atom-complexity-extension-v1": "complexity_trial.py",
        "atom-role-comparison-v1": "comparison_trial.py",
    }
    if spec["schema"] not in drivers:
        raise ValueError("Unsupported registered study")
    for trial in spec["trials"]:
        target = args.output / "live" / trial["id"]
        if target.exists():
            path = target / "trial.json"
            if not path.exists() or json.loads(path.read_text())["status"] not in (
                "terminal",
                "driver_failed",
            ):
                raise RuntimeError(
                    "Existing unfinished trial requires investigation: " + trial["id"]
                )
            print("RETAIN " + trial["id"], flush=True)
            continue
        command = [
            sys.executable,
            str(directory / drivers[spec["schema"]]),
            "--manifest",
            str(args.manifest),
            "--trial",
            trial["id"],
            "--output",
            str(args.output),
            "--apl-checkout",
            str(args.apl_checkout),
            "--apl-demo",
            str(args.apl_demo),
            "--site-packages",
            str(args.site_packages),
            "--runtime",
            "nooa",
            "--inspection-dir",
            str(args.inspection_dir),
        ]
        for path in args.protected_path:
            command += ["--protected-path", str(path)]
        print("START " + trial["id"], flush=True)
        proc = subprocess.run(command, check=False)
        summary = json.loads((target / "trial.json").read_text())
        print(
            json.dumps(
                dict(trial=trial["id"], accepted=summary["accepted"], error=summary.get("error"))
            ),
            flush=True,
        )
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
        if any(marker in (raw + "\n" + (summary.get("error") or "")).lower() for marker in markers):
            raise RuntimeError("External inference capacity/access failure; remaining trials unrun")
        if proc.returncode:
            raise RuntimeError("Driver failed; investigate before resuming remaining trials")
    print("REGISTERED COHORT COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "manifest",
        "output",
        "apl-checkout",
        "apl-demo",
        "site-packages",
        "inspection-dir",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--protected-path", type=Path, action="append", required=True)
    main(parser.parse_args())
