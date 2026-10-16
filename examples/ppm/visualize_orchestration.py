"""Render a hash-checked public trial export as a local, interactive handoff view.

Only role names, outcomes, counts, and hashes are embedded. Candidate source,
prompts, reviews, private APL code, and oracle arrays stay outside the page.
The ordering is the backend's logical sequence, not a timestamp reconstruction.
"""

import argparse
import hashlib
import html
import json
from pathlib import Path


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


def apl_projection(report_path, summary):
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
    if len(numerical) != 1 or bool(numerical[0]["passed"]) != bool(summary["accepted"]):
        raise ValueError("APL numerical evaluation disagrees with exported trial")
    return {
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
            "label": "Registered PPM translation request",
            "detail": trial["id"],
        }
    ]
    history = read_verified(export, summary, "agentic-history.json") or []
    attempts = sorted(
        {
            int(name.split("-")[1])
            for name in summary["artifact_sha256"]
            if name.startswith("agent-") and name.endswith(".json")
        }
    )
    for attempt in attempts:
        for role, sender, receiver, label in (
            ("generate", "APL orchestrator", "RepositoryAgent", "Generate JAX candidate"),
            ("specialist", "RepositoryAgent", "ValidationAgent", "Review numerical behavior"),
            (
                "adversarial",
                "RepositoryAgent",
                "AdversarialAgent",
                "Challenge candidate assumptions",
            ),
            ("revise", "Reviewers", "RepositoryAgent", "Revise after critiques"),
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
            events.append(
                {
                    "from": sender,
                    "to": receiver,
                    "label": f"Attempt {attempt}: {label}",
                    "detail": detail,
                }
            )
        evaluation = read_verified(export, summary, f"development-{attempt}/validation.json")
        if evaluation is not None:
            events.append(
                {
                    "from": "Fortran + JAX evaluator",
                    "to": "APL orchestrator",
                    "label": f"Attempt {attempt}: development {'passed' if evaluation['passed'] else 'failed'}",
                    "detail": f"{evaluation['cases']} cases; {len(evaluation['failed_cases'])} failed",
                }
            )
    heldout = read_verified(export, summary, "validation.json")
    if heldout is not None:
        events.append(
            {
                "from": "Held-out evaluator",
                "to": "APL orchestrator",
                "label": "Held-out acceptance",
                "detail": f"{heldout['cases']} cases; {len(heldout['failed_cases'])} failed; max absolute error {heldout['max_absolute_error']}",
            }
        )
    events.append(
        {
            "from": "APL orchestrator",
            "to": "Operator",
            "label": "Accepted" if summary["accepted"] else "Not accepted",
            "detail": f"Candidate status: {summary.get('candidate_status') or 'unavailable'}",
        }
    )
    data = {
        "schema": "atom-ppm-handoff-timeline-v1",
        "trial": trial,
        "accepted": summary["accepted"],
        "logical_order_only": True,
        "agentic_attempts_recorded": len(history),
        "physical_inference_calls": summary.get("consumed_calls"),
        "logical_agent_calls": summary.get("logical_agent_calls", summary.get("consumed_calls")),
        "reported_tokens": summary.get("reported_tokens"),
        "workflow_wall_seconds_including_inspection": summary.get(
            "elapsed_seconds_including_inspection"
        ),
        "events": events,
    }
    if apl_report is not None:
        data["apl_orchestration"] = apl_projection(apl_report, summary)
    return data


def page(data):
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c").replace("&", "\\u0026")
    title = html.escape(data["trial"]["id"])
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>ATOM PPM orchestration: {title}</title><style>
body{{font:16px/1.5 system-ui,sans-serif;margin:0;background:#eef4f5;color:#153546}}main{{max-width:1050px;margin:auto;padding:32px}}h1{{margin-bottom:4px}}.muted{{color:#526c79}}.cards{{display:flex;gap:12px;flex-wrap:wrap;margin:24px 0}}.card{{background:white;border-radius:12px;padding:16px;min-width:150px;box-shadow:0 1px 5px #cbd8dc}}.card strong{{display:block;font-size:24px}}button{{border:0;border-radius:8px;background:#155d76;color:white;padding:10px 16px;margin-right:8px;cursor:pointer}}button:disabled{{opacity:.4}}#stage{{background:white;border-radius:16px;padding:24px;min-height:155px;border:2px solid #b7ccd4}}#stage h2{{margin:4px 0 12px}}#stage p{{white-space:pre-wrap;max-height:300px;overflow:auto}}.route{{font-size:21px;font-weight:700;color:#134b65}}.arrow{{color:#af6010;padding:0 12px}}#steps{{margin-top:20px;display:grid;gap:8px}}.step{{text-align:left;background:white;color:#153546;border:1px solid #bdd0d6;width:100%;margin:0}}.step.active{{background:#d7eee9;border-color:#167d77}}.fine{{font-size:13px;color:#526c79;margin-top:20px}}
</style></head><body><main><h1>ATOM-Translate: PPM handoffs</h1><p class="muted">{title}</p><div class="cards"><div class="card">Outcome<strong id="outcome"></strong></div><div class="card">Agent calls<strong id="calls"></strong></div><div class="card">Reported tokens<strong id="tokens"></strong></div><div class="card">Workflow seconds<strong id="wall"></strong></div></div><p><button id="play">Play handoffs</button><button id="pause">Pause</button><button id="prev">Previous</button><button id="next">Next</button><span id="position"></span></p><section id="stage" aria-live="polite"></section><div id="steps"></div><p class="fine">Playback shows recorded logical order, not event timing. The total workflow time includes inspection. Model call receipts and numerical reports determine the metrics; the diagram is an evidence navigator, not proof of full GEOS model execution.</p></main><script>
const data={payload};let index=0,timer=null;const $=id=>document.getElementById(id);$('outcome').textContent=data.accepted?'Accepted':'Not accepted';$('calls').textContent=data.logical_agent_calls??'—';$('tokens').textContent=data.reported_tokens?.toLocaleString()??'—';$('wall').textContent=data.workflow_wall_seconds_including_inspection?.toFixed(1)??'—';
if(data.apl_orchestration){{const p=document.createElement('p');p.className='muted';p.textContent='APL receipt: '+data.apl_orchestration.execution_status+' · candidate: '+data.apl_orchestration.candidate_status+' · report SHA-256: '+data.apl_orchestration.apl_report_sha256.slice(0,16)+'…';document.querySelector('.cards').after(p)}}
function render(){{const e=data.events[index],stage=$('stage');stage.replaceChildren();let n=document.createElement('div');n.className='route';n.textContent=e.from+' → '+e.to;stage.append(n);n=document.createElement('h2');n.textContent=e.label;stage.append(n);n=document.createElement('p');n.textContent=e.detail;stage.append(n);$('position').textContent=`${{index+1}} / ${{data.events.length}}`;[...$('steps').children].forEach((b,i)=>b.classList.toggle('active',i===index));}}
function stop(){{if(timer)clearInterval(timer);timer=null}}$('play').onclick=()=>{{stop();timer=setInterval(()=>{{if(index===data.events.length-1){{stop();return}}index++;render()}},1100)}};$('pause').onclick=stop;$('prev').onclick=()=>{{stop();index=Math.max(0,index-1);render()}};$('next').onclick=()=>{{stop();index=Math.min(data.events.length-1,index+1);render()}};data.events.forEach((e,i)=>{{const b=document.createElement('button');b.className='step';b.textContent=`${{i+1}}. ${{e.label}}`;b.onclick=()=>{{stop();index=i;render()}};$('steps').append(b)}});render();
</script></body></html>"""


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
