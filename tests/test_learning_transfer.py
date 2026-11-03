import json

from geos_agents.models import LearningProposal
from nexus_atom_geos.evidence_learning import stage_lesson
from nexus_atom_geos.learning_transfer import CONDITIONS, TASKS, registration


def test_transfer_registration_separates_two_routines_and_freezes_blocks(tmp_path):
    evidence = {"check": {"path": "finished.json", "sha256": "f" * 64}}
    staged = stage_lesson(
        tmp_path,
        LearningProposal(
            target_role="generate",
            guidance="Trace the source's ordered updates before implementing them.",
            evidence_ids=("check",),
            rationale="A completed translation needed ordered-update review.",
            limitations="Transfer has not been tested.",
        ),
        evidence,
        origin_source_sha256="a" * 64,
        lesson_kind="strategy",
    )
    apl = tmp_path / "apl"
    apl.mkdir()
    # This test uses a local Git repo only to exercise the revision lock.
    import subprocess

    subprocess.run(["git", "init", "-q", str(apl)], check=True)
    subprocess.run(["git", "-C", str(apl), "-c", "user.name=Test", "-c", "user.email=t@t", "commit", "--allow-empty", "-qm", "init"], check=True)
    demo = tmp_path / "apl_demo.py"
    demo.write_text("# pinned dispatch\n")
    spec = registration(
        study_id="transfer-test",
        staged=staged,
        model="fixed-model",
        apl_checkout=apl,
        apl_demo=demo,
        repeats=2,
    )
    assert len(spec["trials"]) == 2 * len(TASKS) * len(CONDITIONS)
    assert spec["tasks"]["fillz"]["source_file_sha256"] == spec["tasks"]["fill_gfs"]["source_file_sha256"]
    assert spec["tasks"]["fillz"]["routine_sha256"] != spec["tasks"]["fill_gfs"]["routine_sha256"]
    assert len({trial["id"] for trial in spec["trials"]}) == len(spec["trials"])
    assert json.loads(staged.read_text())["lesson_kind"] == "strategy"
