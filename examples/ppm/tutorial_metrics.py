"""Extract a paper-ready PPM trial summary from hash-checked retained evidence.

This reads exported evidence only. It never invokes inference or executes a candidate.
The optional replay is a separate zero-model-call verification, not a new trial.
"""

import argparse
import hashlib
import json
from pathlib import Path


def _read_json(path):
    return json.loads(Path(path).read_text())


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _verified_artifact(export, artifacts, name):
    if name not in artifacts:
        raise ValueError(f"Missing recorded artifact: {name}")
    path = (export / name).resolve()
    if not path.is_relative_to(export.resolve()) or not path.is_file():
        raise ValueError(f"Artifact is absent or leaves export: {name}")
    if _sha256(path) != artifacts[name]:
        raise ValueError(f"Artifact hash mismatch: {name}")
    return path


def summarize(manifest_path, export_dir, replay_path=None):
    envelope = _read_json(manifest_path)
    spec = envelope["specification"]
    canonical = json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if hashlib.sha256(canonical.encode()).hexdigest() != envelope["sha256"]:
        raise ValueError("Registration hash mismatch")

    export = Path(export_dir).resolve()
    summary = _read_json(export / "summary.json")
    trial = summary["trial"]
    if trial not in spec["trials"] or trial["kernel"] != "ppm":
        raise ValueError("Export is not a registered PPM trial")
    if summary["registration_sha256"] != envelope["sha256"]:
        raise ValueError("Trial uses a different registration")
    artifacts = summary["artifact_sha256"]
    for name in artifacts:
        _verified_artifact(export, artifacts, name)

    kernel = spec["kernels"]["ppm"]
    candidate_path = _verified_artifact(export, artifacts, "candidate.py")
    heldout = _read_json(_verified_artifact(export, artifacts, "validation.json"))
    if (
        heldout.get("split") != "heldout"
        or heldout.get("split_sha256") != kernel["heldout_sha256"]
        or heldout.get("cases") != kernel["heldout_cases"]
    ):
        raise ValueError("Held-out report differs from frozen registration")
    if bool(heldout["passed"]) != bool(summary["accepted"]):
        raise ValueError("Trial outcome disagrees with held-out report")

    development = []
    for name in sorted(artifacts):
        if name.startswith("development-") and name.endswith("/validation.json"):
            report = _read_json(_verified_artifact(export, artifacts, name))
            if (
                report.get("split") != "development"
                or report.get("split_sha256") != kernel["development_sha256"]
                or report.get("cases") != kernel["development_cases"]
            ):
                raise ValueError(f"Development report differs from registration: {name}")
            development.append(
                {
                    "attempt": int(name.split("/")[0].split("-")[1]),
                    "passed": report["passed"],
                    "cases": report["cases"],
                    "failed_cases": len(report["failed_cases"]),
                    "max_absolute_error": report["max_absolute_error"],
                    "candidate_sha256": artifacts[name.replace("validation.json", "candidate.py")],
                }
            )
    development.sort(key=lambda row: row["attempt"])
    if not development:
        raise ValueError("No development evaluation is retained")

    optimization = None
    if "optimization.json" in artifacts:
        record = _read_json(_verified_artifact(export, artifacts, "optimization.json"))
        baseline_path = _verified_artifact(export, artifacts, "pre-optimization-candidate.py")
        if _sha256(baseline_path) != record["baseline_sha256"]:
            raise ValueError("Optimization baseline hash mismatch")
        if record.get("candidate_sha256") != artifacts.get("optimization-development/candidate.py"):
            raise ValueError("Optimization proposal hash mismatch")
        report = _read_json(
            _verified_artifact(export, artifacts, "optimization-development/validation.json")
        )
        if (
            report.get("split") != "development"
            or report.get("split_sha256") != kernel["development_sha256"]
            or report.get("cases") != kernel["development_cases"]
            or bool(report["passed"]) != bool(record.get("development_passed"))
        ):
            raise ValueError("Optimization development report differs from registration")
        if (
            record["status"] == "development_accepted"
            and _sha256(candidate_path) != record["candidate_sha256"]
        ):
            raise ValueError("Accepted optimization differs from final candidate")
        optimization = {
            "role": trial.get("optimization_role"),
            "status": record["status"],
            "baseline_sha256": record["baseline_sha256"],
            "candidate_sha256": record.get("candidate_sha256"),
            "development_passed": report["passed"],
            "development_cases": report["cases"],
            "development_max_absolute_error": report["max_absolute_error"],
        }

    inference = summary.get("inference", [])
    if isinstance(inference, dict):
        inference = [inference]
    if len(inference) != summary["consumed_calls"]:
        raise ValueError("Inference receipts do not match consumed calls")
    total_tokens = sum(
        (call.get("observed_completion_usage") or call.get("usage") or {}).get("input_tokens", 0)
        + (call.get("observed_completion_usage") or call.get("usage") or {}).get("output_tokens", 0)
        for call in inference
    )
    if total_tokens != summary["reported_tokens"]:
        raise ValueError("Reported token total differs from call receipts")
    requested_models = sorted({call["requested_model"] for call in inference})
    environment = {
        key: value for key, value in summary["environment"].items() if key != "protected_paths"
    }

    result = {
        "schema": "atom-ppm-tutorial-metrics-v1",
        "kind": "recorded-model-generated-translation",
        "trial_id": trial["id"],
        "condition": trial["condition"],
        "specialist_roles": trial["reviewers"],
        "registration_sha256": envelope["sha256"],
        "source_revision": kernel["provenance"]["revision"],
        "source_sha256": kernel["source_sha256"],
        "candidate_sha256": _sha256(candidate_path),
        "apl_revision": summary["apl_revision"],
        "coordinator_runtime": summary["coordinator_runtime"],
        "candidate_runtime": summary["candidate_runtime"],
        "requested_models": requested_models,
        "returned_models": sorted(
            {call["returned_model"] for call in inference if call.get("returned_model")}
        ),
        "accepted": summary["accepted"],
        "candidate_status": summary["candidate_status"],
        "development": development,
        "heldout": {
            "passed": heldout["passed"],
            "cases": heldout["cases"],
            "failed_cases": len(heldout["failed_cases"]),
            "max_absolute_error": heldout["max_absolute_error"],
            "max_error_by_precision": heldout["max_error_by_precision"],
            "split_sha256": heldout["split_sha256"],
            "tolerances": heldout["tolerances"],
        },
        "effort": {
            "calls": summary["consumed_calls"],
            "logical_agent_calls": summary.get("logical_agent_calls", summary["consumed_calls"]),
            "calls_with_unknown_usage": summary.get("calls_with_unknown_usage", 0),
            "reported_input_output_tokens": total_tokens,
            "inference_wall_seconds": sum(call["wall_seconds"] for call in inference),
            "workflow_wall_seconds_including_inspection": summary[
                "elapsed_seconds_including_inspection"
            ],
            "dollar_cost": summary.get("dollar_cost"),
        },
        "human_or_supervisor_intervention": summary["intervention"],
        "environment": environment,
        "limitations": summary["limitations"],
    }
    if optimization is not None:
        result["optimization"] = optimization
    if replay_path is not None:
        replay = _read_json(replay_path)
        evaluation = replay["evaluation"]
        if (
            replay["kind"] != "fixed-candidate-replay"
            or replay["candidate_sha256"] != result["candidate_sha256"]
            or replay["registration_sha256"] != envelope["sha256"]
            or replay["model_calls"] != 0
            or replay["counts_as_new_agent_trial"] is not False
            or replay["split"] != "heldout"
            or evaluation["split_sha256"] != kernel["heldout_sha256"]
        ):
            raise ValueError("Replay does not match the registered final candidate")
        result["heldout_replay"] = {
            "model_calls": 0,
            "passed": evaluation["passed"],
            "cases": evaluation["cases"],
            "max_absolute_error": evaluation["max_absolute_error"],
            "counts_as_new_agent_trial": False,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.manifest, args.export, args.replay)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "trial_id": result["trial_id"],
                "accepted": result["accepted"],
                "development_attempts": len(result["development"]),
                "heldout_cases": result["heldout"]["cases"],
                "calls": result["effort"]["calls"],
            }
        )
    )
