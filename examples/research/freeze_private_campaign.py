"""Hash a completed private campaign without publishing its source or prompts.

The resulting inventory is post-study provenance, not a registered outcome.
Keep the private directory itself to make later byte-for-byte verification
possible; the source-free inventory cannot reconstruct its contents.
"""

import argparse
import hashlib
import json
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(root: Path, registration: Path, summary: Path) -> dict:
    if not root.is_dir():
        raise ValueError("Private campaign directory is missing")
    result = json.loads(summary.read_text())
    if result["completed_trials"] != result["registered_trials"]:
        raise ValueError("Campaign is not terminal")
    if result["registration_sha256"] != json.loads(registration.read_text())["sha256"]:
        raise ValueError("Summary and registration disagree")
    files = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Private campaign contains a symlink: {path}")
        if path.is_file():
            files.append({
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": digest(path),
            })
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return {
        "schema": "atom-geos-private-campaign-inventory-v1",
        "scope": "post-study file inventory; private contents remain local",
        "registration_sha256": digest(registration),
        "summary_sha256": digest(summary),
        "file_count": len(files),
        "total_bytes": sum(item["bytes"] for item in files),
        "tree_sha256": hashlib.sha256(encoded).hexdigest(),
        "files": files,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-runs", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    actual = inventory(args.private_runs, args.registration, args.summary)
    if args.verify:
        if actual != json.loads(args.output.read_text()):
            raise ValueError("Private campaign differs from the frozen inventory")
        print(json.dumps({"verified_files": actual["file_count"],
                          "tree_sha256": actual["tree_sha256"]}))
    else:
        with args.output.open("x") as stream:
            stream.write(json.dumps(actual, indent=2, allow_nan=False) + "\n")
        print(json.dumps({"frozen_files": actual["file_count"],
                          "tree_sha256": actual["tree_sha256"]}))
