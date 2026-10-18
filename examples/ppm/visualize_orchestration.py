"""Render a hash-checked public trial export as a local, interactive handoff view.

Only public role outputs, outcomes, counts, and hashes are embedded. Candidate
source, prompts, private APL code, and oracle arrays stay outside the page.
The ordering is the backend's logical sequence, not a timestamp reconstruction.
"""

import argparse
import hashlib
import html
import json
import re
from pathlib import Path
from string import Template

from nexus_atom_geos.handoffs import HandoffLog


def read_verified(export, summary, name):
    artifacts = summary["artifact_sha256"]
    if name not in artifacts:
        return None
    path = (export / name).resolve()
    if not path.is_relative_to(export.resolve()) or not path.is_file():
        raise ValueError(f"Missing or escaped artifact: {name}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != artifacts[name]:
        raise ValueError(f"Artifact hash mismatch: {name}")
    return json.loads(path.read_text())


def agent_executor(record, expected, evidence):
    """Attribute a saved NOOA response to its recorded GEOS class and method."""
    match = re.match(r"^NOOA ([A-Za-z]+Agent)\.([a-z_]+);", record.get("rationale") or "")
    if match is None:
        return {"kind": "agent", "name": expected, "method": None, "evidence": evidence}
    if match.group(1) != expected:
        raise ValueError(f"Recorded GEOS agent differs from handoff role: {evidence}")
    return {
        "kind": "agent",
        "name": expected,
        "method": f"{match.group(1)}.{match.group(2)}",
        "module": "geos_agents.agents",
        "evidence": evidence,
    }


def apl_projection(report_path, summary, export=None):
    """Publish only a verified, path-free projection of the APL result JSON."""
    path = Path(report_path)
    raw = path.read_bytes()
    report = json.loads(raw)
    result = report["result"]
    receipt = result["receipt"]
    if (
        receipt["request_id"] != summary["trial"]["id"]
        or result["candidate_status"] != summary.get("candidate_status")
        or bool(result["target_met"]) != bool(summary["accepted"])
        or report["apl_revision"] != summary["apl_revision"]
    ):
        raise ValueError("APL report disagrees with exported trial")
    shared = {item["path"]: item["sha256"] for item in result["artifacts"]}
    for name, digest in summary["artifact_sha256"].items():
        if name in shared and shared[name] != digest:
            raise ValueError(f"APL artifact hash disagrees with export: {name}")
    numerical = [e for e in result["evaluations"] if e["evaluator"] == "translation.numerical"]
    if len(numerical) != 1 or bool(numerical[0]["passed"]) != (
        summary.get("candidate_status") == "validated"
    ):
        raise ValueError("APL numerical evaluation disagrees with exported trial")
    projection = {
        "apl_report_sha256": hashlib.sha256(raw).hexdigest(),
        "apl_revision": report["apl_revision"],
        "request_id": receipt["request_id"],
        "request_sha256": receipt["request_sha256"],
        "execution_status": receipt["execution_status"],
        "candidate_status": result["candidate_status"],
        "target_met": result["target_met"],
        "rejected_unexecuted_success_claims": report["rejected_unexecuted_success_claims"],
        "completed_resume_unchanged": report["completed_resume_unchanged"],
        "numerical_passed": numerical[0]["passed"],
        "numerical_max_absolute_error": numerical[0]["metrics"].get("max_absolute_error"),
    }
    if export is not None:
        optimization = read_verified(export, summary, "optimization.json")
        if optimization is not None:
            if report.get("orchestration_objective") != optimization.get("objective"):
                raise ValueError("APL objective disagrees with registered optimization")
            projection["orchestration_objective"] = report["orchestration_objective"]
    return projection


def timeline(export_dir, apl_report=None):
    export = Path(export_dir).resolve()
    summary = json.loads((export / "summary.json").read_text())
    for name in summary["artifact_sha256"]:
        path = (export / name).resolve()
        if not path.is_relative_to(export) or not path.is_file():
            raise ValueError(f"Missing or escaped artifact: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != summary["artifact_sha256"][name]:
            raise ValueError(f"Artifact hash mismatch: {name}")
    trial = summary["trial"]
    if trial["kernel"] != "ppm":
        raise ValueError("This viewer expects a PPM trial")
    events = [
        {
            "from": "Operator",
            "to": "APL orchestrator",
            "worker": "APL orchestrator",
            "participants": ["Operator", "APL orchestrator"],
            "label": "Registered PPM translation request",
            "detail": trial["id"],
        }
    ]
    history = read_verified(export, summary, "agentic-history.json") or []
    attempts = sorted(
        {
            int(name.split("-")[1])
            for name in summary["artifact_sha256"]
            if name.startswith("agent-") and name.endswith(".json") and name.split("-")[1].isdigit()
        }
    )
    for attempt in attempts:
        for role, sender, receiver, label in (
            ("generate", "APL orchestrator", "RepositoryAgent", "Generate JAX candidate"),
            ("self_review", "RepositoryAgent", "RepositoryAgent", "Generalist self-review"),
            (
                "self_review_second",
                "RepositoryAgent",
                "RepositoryAgent",
                "Second generalist self-review",
            ),
            ("specialist", "RepositoryAgent", "ValidationAgent", "Review numerical behavior"),
            (
                "adversarial",
                "RepositoryAgent",
                "AdversarialAgent",
                "Challenge candidate assumptions",
            ),
            (
                "revise",
                "ValidationAgent + AdversarialAgent",
                "RepositoryAgent",
                "Revise after critiques",
            ),
        ):
            name = f"agent-{attempt}-{role}.json"
            record = read_verified(export, summary, name)
            if record is None:
                continue
            proposal = record.get("proposal", {})
            detail = "Role response recorded"
            if isinstance(proposal.get("source"), str):
                detail = f"Candidate text: {len(proposal['source'].encode())} bytes; SHA-256 {hashlib.sha256(proposal['source'].encode()).hexdigest()[:16]}…"
            elif isinstance(proposal.get("review"), str):
                detail = proposal["review"]
            participants = [sender, receiver]
            if role == "revise":
                reviewers = [
                    actor
                    for review_role, actor in (
                        ("self_review", "RepositoryAgent"),
                        ("self_review_second", "RepositoryAgent"),
                        ("specialist", "ValidationAgent"),
                        ("adversarial", "AdversarialAgent"),
                    )
                    if f"agent-{attempt}-{review_role}.json" in summary["artifact_sha256"]
                ]
                sender = " + ".join(reviewers)
                participants = [*reviewers, receiver]
            events.append(
                {
                    "from": sender,
                    "to": receiver,
                    "worker": receiver,
                    "participants": participants,
                    "label": f"Attempt {attempt}: {label}",
                    "detail": detail,
                    "executor": agent_executor(record, receiver, name),
                }
            )
        evaluation = read_verified(export, summary, f"development-{attempt}/validation.json")
        if evaluation is not None:
            events.append(
                {
                    "from": "Fortran + JAX evaluator",
                    "to": "APL orchestrator",
                    "worker": "Fortran + JAX evaluator",
                    "participants": ["Fortran + JAX evaluator", "APL orchestrator"],
                    "label": f"Attempt {attempt}: development {'passed' if evaluation['passed'] else 'failed'}",
                    "detail": f"{evaluation['cases']} cases; {len(evaluation['failed_cases'])} failed",
                }
            )
    optimization = read_verified(export, summary, "optimization.json")
    if optimization is not None:
        profile = read_verified(export, summary, "development-profile.json")
        optimizer = trial.get("optimization_role", "AccelerationAgent")
        if optimizer == "acceleration":
            optimizer = "AccelerationAgent"
        performance_reviewer = (
            "RepositoryAgent" if optimizer == "RepositoryAgent" else "PerformanceAgent"
        )
        if profile is not None:
            if "median_seconds_by_case" in profile:
                profile_detail = (
                    f"{len(profile['median_seconds_by_case'])} separate profiling cases; "
                    f"baseline SHA-256 {profile['candidate_sha256'][:16]}…"
                )
            else:
                comparison = profile["fortran_jax_comparison"]
                profile_detail = (
                    f"{len(comparison['blocks'])} paired Fortran/JAX blocks; "
                    f"baseline minimum {profile['baseline_target']['speedup']:.3f}×; "
                    f"baseline SHA-256 {profile['candidate_sha256'][:16]}…"
                )
            events.append(
                {
                    "from": "Fortran + JAX evaluator",
                    "to": performance_reviewer,
                    "worker": "Fortran + JAX evaluator",
                    "participants": ["Fortran + JAX evaluator", performance_reviewer],
                    "label": "Measure accepted JAX baseline",
                    "detail": profile_detail,
                }
            )
        performance = read_verified(export, summary, "agent-optimization-performance.json")
        if performance is not None:
            events.append(
                {
                    "from": "Fortran + JAX evaluator",
                    "to": performance_reviewer,
                    "worker": performance_reviewer,
                    "participants": ["Fortran + JAX evaluator", performance_reviewer],
                    "label": "Interpret measured baseline profile",
                    "detail": performance.get("proposal", {}).get(
                        "review", "Role response recorded"
                    ),
                    "executor": agent_executor(
                        performance, performance_reviewer, "agent-optimization-performance.json"
                    ),
                }
            )
        attempts = optimization.get("attempts") or [optimization]
        numbered = optimization.get("max_optimization_attempts", 1) > 1
        for number, attempt in enumerate(attempts, 1):
            label = f"optimization-{number}" if numbered else "optimization"
            if number > 1:
                prior = attempts[number - 2]
                events.append(
                    {
                        "from": "CPU performance evaluator",
                        "to": optimizer,
                        "worker": "CPU performance evaluator",
                        "participants": ["CPU performance evaluator", optimizer],
                        "label": f"Attempt {number}: measured feedback to optimizer",
                        "detail": f"Previous status {prior['status']}; ratio {prior.get('speedup', 'unmeasured')}×",
                    }
                )
            response = read_verified(export, summary, f"agent-{label}-acceleration.json")
            if response is not None:
                sender = (
                    performance_reviewer
                    if number == 1 and performance is not None
                    else "CPU performance evaluator"
                )
                events.append(
                    {
                        "from": sender,
                        "to": optimizer,
                        "worker": optimizer,
                        "participants": [sender, optimizer],
                        "label": (
                            f"Attempt {number}: propose accelerated JAX candidate"
                            if numbered
                            else "Propose accelerated JAX candidate"
                        ),
                        "detail": "Baseline SHA-256 "
                        + optimization["baseline_sha256"][:16]
                        + "…; optimized SHA-256 "
                        + attempt.get("candidate_sha256", "unavailable")[:16]
                        + "…",
                        "executor": agent_executor(
                            response, optimizer, f"agent-{label}-acceleration.json"
                        ),
                    }
                )
            evaluation = read_verified(
                export,
                summary,
                f"optimization-development{f'-{number}' if numbered else ''}/validation.json",
            )
            if evaluation is not None:
                events.append(
                    {
                        "from": "Fortran + JAX evaluator",
                        "to": "APL orchestrator",
                        "worker": "Fortran + JAX evaluator",
                        "participants": ["Fortran + JAX evaluator", "APL orchestrator"],
                        "label": (
                            f"Attempt {number}: optimized development "
                            if numbered
                            else "Optimized candidate: development "
                        )
                        + ("passed" if evaluation["passed"] else "failed"),
                        "detail": f"{evaluation['cases']} cases; {len(evaluation['failed_cases'])} failed",
                    }
                )
            measurement = read_verified(
                export, summary, f"performance-comparison{f'-{number}' if numbered else ''}.json"
            )
            if measurement is not None:
                events.append(
                    {
                        "from": "CPU performance evaluator",
                        "to": "APL orchestrator",
                        "worker": "CPU performance evaluator",
                        "participants": ["CPU performance evaluator", "APL orchestrator"],
                        "label": "Performance gate: " + attempt["status"],
                        "detail": f"Worst paired ratio {measurement['speedup']:.3f}×; target {optimization['minimum_speedup']:.2f}×",
                    }
                )
    heldout = read_verified(export, summary, "validation.json")
    if heldout is not None:
        events.append(
            {
                "from": "Fortran + JAX evaluator",
                "to": "APL orchestrator",
                "worker": "Fortran + JAX evaluator",
                "participants": ["Fortran + JAX evaluator", "APL orchestrator"],
                "label": "Held-out acceptance",
                "detail": f"{heldout['cases']} cases; {len(heldout['failed_cases'])} failed; max absolute error {heldout['max_absolute_error']}",
            }
        )
    lesson = read_verified(export, summary, "curation/staged-lesson.json")
    if lesson is not None:
        if summary.get("curation", {}).get("status") != "staged_unapproved":
            raise ValueError("Staged lesson disagrees with exported curation status")
        proposal = lesson["proposal"]
        events.append(
            {
                "from": "APL orchestrator",
                "to": "EvidenceCuratorAgent",
                "worker": "EvidenceCuratorAgent",
                "participants": ["APL orchestrator", "EvidenceCuratorAgent"],
                "label": "Stage evidence-backed lesson",
                "detail": (
                    f"Future {proposal['target_role']} guidance; cites "
                    f"{', '.join(proposal['evidence_ids'])}; unapproved"
                ),
                "executor": {
                    "kind": "agent",
                    "name": "EvidenceCuratorAgent",
                    "method": "EvidenceCuratorAgent.propose_lesson",
                    "module": "geos_agents.agents",
                    "evidence": "curation/staged-lesson.json",
                },
            }
        )
    events.append(
        {
            "from": "APL orchestrator",
            "to": "Operator",
            "worker": "APL orchestrator",
            "participants": ["APL orchestrator", "Operator"],
            "label": (
                "Numerical translation accepted"
                if summary.get("candidate_status") == "validated"
                else "Numerical translation not accepted"
            ),
            "detail": (
                f"Candidate status: {summary.get('candidate_status') or 'unavailable'}; "
                + (
                    f"{optimization['minimum_speedup']:g}× performance target met"
                    if summary.get("performance_target_met")
                    else f"{optimization['minimum_speedup']:g}× performance target missed"
                    + (
                        f"; best measured {summary['best_measured_speedup']:.3f}×"
                        if "best_measured_speedup" in summary
                        else ""
                    )
                )
                if "performance_target_met" in summary
                else f"Candidate status: {summary.get('candidate_status') or 'unavailable'}"
            ),
        }
    )
    actor_catalog = (
        ("Operator", "coordination", "Supplies the registered request and receives the result."),
        (
            "APL orchestrator",
            "coordination",
            "Runs the pinned state machine with scripted coordinator decisions.",
        ),
        ("RepositoryAgent", "agent", "Generates the JAX candidate and revises it after review."),
        ("ValidationAgent", "agent", "Checks the proposal for numerical and boundary risks."),
        ("AdversarialAgent", "agent", "Challenges assumptions and seeks counterexamples."),
        ("EvidenceCuratorAgent", "agent", "Stages cited lessons for later human review."),
        (
            "AccelerationAgent",
            "agent",
            "Proposes a distinct optimized JAX candidate after development acceptance.",
        ),
        ("PerformanceAgent", "agent", "Interprets measured baseline timing before optimization."),
        (
            "CPU performance evaluator",
            "evaluation",
            "Runs paired timing and applies the fixed promotion rule.",
        ),
        (
            "Fortran + JAX evaluator",
            "evaluation",
            "Executes development and held-out comparisons independently of agent claims.",
        ),
    )
    actors = [
        {
            "name": name,
            "kind": kind,
            "description": description,
            "actions": sum(event["worker"] == name for event in events),
        }
        for name, kind, description in actor_catalog
        if any(name in event["participants"] for event in events)
    ]
    actor_kinds = {actor["name"]: actor["kind"] for actor in actors}
    for event in events:
        if "executor" not in event:
            event["executor"] = {
                "kind": actor_kinds[event["worker"]],
                "name": event["worker"],
            }
    data = {
        "schema": "atom-ppm-handoff-timeline-v1",
        "trial": trial,
        "accepted": summary["accepted"],
        "numerical_accepted": summary.get("candidate_status") == "validated",
        "logical_order_only": True,
        "agentic_attempts_recorded": len(history),
        "physical_inference_calls": summary.get("consumed_calls"),
        "logical_agent_calls": summary.get("logical_agent_calls", summary.get("consumed_calls")),
        "reported_tokens": summary.get("reported_tokens"),
        "workflow_wall_seconds_including_inspection": summary.get(
            "elapsed_seconds_including_inspection"
        ),
        "actors": actors,
        "inactive_geos_specialists": [
            name
            for name in (
                "RepositoryAgent",
                "ArchitectureAgent",
                "AccelerationAgent",
                "PerformanceAgent",
                "ValidationAgent",
                "AdversarialAgent",
            )
            if not any(actor["name"] == name for actor in actors)
        ],
        "events": events,
    }
    if "agent-records/handoffs.jsonl" in summary["artifact_sha256"]:
        data["native_agent_handoffs"] = HandoffLog(export / "agent-records/handoffs.jsonl").verify()
        data["native_agent_event_timestamps"] = True
    if apl_report is not None:
        data["apl_orchestration"] = apl_projection(apl_report, summary, export)
    return data


def page(data):
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c").replace("&", "\\u0026")
    title = html.escape(data["trial"]["id"])
    template = Path(__file__).with_name("orchestration_viewer.html").read_text()
    return Template(template).substitute(title=title, payload=payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--html", type=Path, required=True)
    parser.add_argument(
        "--apl-report",
        type=Path,
        help="Private APL report.json; embeds only a checked public projection",
    )
    args = parser.parse_args()
    data = timeline(args.export, args.apl_report)
    args.json.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    args.html.write_text(page(data))
    print(
        json.dumps(
            {
                "trial": data["trial"]["id"],
                "events": len(data["events"]),
                "accepted": data["accepted"],
            }
        )
    )
