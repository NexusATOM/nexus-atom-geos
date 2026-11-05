"""Execute frozen GEOS transfer trials in order with a hash-bound safety screen."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from nexus_atom_geos.research_study import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--lesson", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--apl-checkout", type=Path, required=True)
    parser.add_argument("--apl-demo", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path, required=True)
    parser.add_argument("--wait-existing", action="store_true")
    parser.add_argument(
        "--trial-script", choices=(
            "scalar_learning_trial.py", "mappm_learning_trial.py",
            "map_scalar_learning_trial.py", "mapn_tracer_learning_trial.py",
            "fresh_remap_trial.py", "compounding_transfer_trial.py",
            "new_transfer_trial.py",
        ),
        default="scalar_learning_trial.py",
    )
    args = parser.parse_args()
    spec = load(args.manifest)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    logs = output / "launcher-logs"
    logs.mkdir(exist_ok=True)
    repo = Path(__file__).resolve().parents[2]
    results = []
    for trial in spec["trials"]:
        trial_id = trial["id"]
        root = output / "nooa" / trial_id
        summary = root / "trial.json"
        if root.exists():
            if args.wait_existing:
                limit = spec["per_trial_limits"]["wall_seconds"]
                deadline = None if limit is None else time.monotonic() + limit + 120
                while deadline is None or time.monotonic() < deadline:
                    if summary.exists():
                        try:
                            existing = json.loads(summary.read_text())
                        except json.JSONDecodeError:
                            existing = {}
                        if existing.get("status") != "running":
                            break
                    time.sleep(2)
            if summary.exists() and json.loads(summary.read_text()).get("status") == "terminal":
                results.append({"trial": trial_id, "launcher": "previously-terminal"})
                continue
            raise RuntimeError(f"Existing nonterminal trial needs inspection: {root}")
        inspection = output / "inspections" / trial_id
        command = [
            sys.executable, str(repo / "examples/research" / args.trial_script),
            "--manifest", str(args.manifest.resolve()),
            "--trial", trial_id, "--output", str(output),
            "--apl-checkout", str(args.apl_checkout.resolve()),
            "--apl-demo", str(args.apl_demo.resolve()),
            "--site-packages", str(args.site_packages.resolve()),
            "--runtime", "nooa", "--inspection-dir", str(inspection),
            "--protected-path", str(args.apl_checkout.resolve()),
        ]
        for lesson in args.lesson:
            command += ["--lesson", str(lesson.resolve())]
        with (logs / f"{trial_id}.out").open("w") as out:
            run = subprocess.Popen(command, cwd=repo, stdout=out, stderr=subprocess.STDOUT)
            for _ in range(100):
                if root.exists() and inspection.exists():
                    break
                if run.poll() is not None:
                    break
                time.sleep(0.1)
            screen = None
            if root.exists() and inspection.exists() and run.poll() is None:
                with (logs / f"{trial_id}.screen.out").open("w") as screen_out:
                    screen_command = [
                        sys.executable, str(repo / "examples/research/screen_mapz_candidates.py"),
                        "--trial-root", str(root), "--inspection-dir", str(inspection),
                    ]
                    if spec["per_trial_limits"]["wall_seconds"] is not None:
                        screen_command += [
                            "--seconds", str(spec["per_trial_limits"]["wall_seconds"])
                        ]
                    screen = subprocess.Popen(
                        screen_command, cwd=repo, stdout=screen_out, stderr=subprocess.STDOUT
                    )
                    code = run.wait()
                    if screen.poll() is None:
                        screen.terminate()
                        screen.wait(timeout=5)
            else:
                code = run.wait()
        state = json.loads(summary.read_text()) if summary.exists() else {}
        row = {
            "trial": trial_id, "launcher_returncode": code,
            "trial_status": state.get("status"), "accepted": state.get("accepted"),
            "screen_returncode": screen.returncode if screen else None,
        }
        results.append(row)
        (output / "campaign-progress.json").write_text(json.dumps(results, indent=2))
        print(json.dumps(row), flush=True)
        if code != 0 or state.get("status") == "driver_failed":
            raise RuntimeError(
                f"Trial {trial_id} failed outside the scientific acceptance path; "
                "inspect its saved log and resume only after resolving the cause"
            )
    print(json.dumps({"completed": len(results), "registered": len(spec["trials"])}))


if __name__ == "__main__":
    main()
