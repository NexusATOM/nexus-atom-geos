import json

import numpy as np
import pytest
from nexus_atom_hpc.sandbox import SandboxExecutionError
from pydantic import ValidationError

from nexus_atom_geos.mechanism.model import runtime_failure
from nexus_atom_geos.mechanism.probes import TransportAction, TransportProbe


def probe(**changes):
    return (
        dict(
            precision="float32",
            pattern="discontinuous",
            order=5,
            cx=0.2,
            cy=0.15,
            mass_mode=False,
            mass_scale=1.0,
            background=0.1,
            amplitude=0.9,
            seed=1,
        )
        | changes
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"cx": float("nan")},
        {"cx": 0.45, "cy": 0.45},
        {"order": 9},
        {"seed": -1},
        {"path": "/tmp/oracle"},
    ],
)
def test_reject_out_of_domain_or_executable_probe(changes):
    with pytest.raises(ValidationError):
        TransportProbe.model_validate(probe(**changes))


def test_probe_is_bounded_periodic_and_distinct_from_final_shape():
    case = TransportProbe.model_validate(probe()).case()
    q = np.asarray(case["q"])
    assert q.shape == (12, 14)  # final physical grid is 9x7, hence input 15x13
    assert np.array_equal(q, np.pad(q[3:-3, 3:-3], 3, mode="wrap"))
    assert set(np.unique(q)) == {np.float32(0.1), np.float32(1.0)}
    assert json.dumps(case, allow_nan=False)


def test_runtime_feedback_never_masks_sandbox_setup_failure():
    exc = SandboxExecutionError(1, b"", b"sandbox-exec: profile setup failed")
    with pytest.raises(SandboxExecutionError):
        runtime_failure(exc)
    candidate = SandboxExecutionError(
        1, b"", b'File "/private/tmp/run/candidate.py", line 7\nTypeError: incompatible shapes'
    )
    result = runtime_failure(candidate)
    assert result["failure_kind"] == "candidate_runtime"
    assert result["diagnostic"] == "TypeError: incompatible shapes"
    assert "/private" not in str(result)


def test_no_agent_defined_threshold_or_success_flag():
    with pytest.raises(ValidationError):
        TransportAction.model_validate(
            dict(rationale="done", constraints=[], probes=[], source=None, passed=True)
        )


def test_agent_visible_schema_explains_correlated_constraint_and_retention():
    schema = TransportAction.model_json_schema()
    assert "abs(cx) + abs(cy) < 0.9" in schema["$defs"]["TransportProbe"]["description"]
    assert "null to explicitly retain" in schema["properties"]["source"]["description"]
    # Documentation does not weaken the scientific-domain validator.
    with pytest.raises(ValidationError):
        TransportProbe.model_validate(probe(cx=-0.45, cy=0.45))


@pytest.mark.asyncio
async def test_failed_probe_feedback_identifies_exact_request_without_oracle(tmp_path):
    from nexus_atom_translation.evidence_workflow import feedback

    from nexus_atom_geos.mechanism.model import MechanismModel

    class Fixture(MechanismModel):
        async def checked(self, directory, seconds, backend, specs, name):
            return dict(
                passed=False,
                cases=len(specs),
                failed_cases=[specs[0]["id"]],
                oracle="PRIVATE_REFERENCE_ARRAYS",
            )

    model = Fixture(
        inspection_dir=tmp_path / "inspections",
        python=tmp_path / "python",
        python_base=tmp_path,
        site_packages=tmp_path / "site-packages",
    )
    report = await model.probe_development(tmp_path, 10, None, [probe()])
    public = feedback(report)
    identity = public["failed_cases"][0]
    assert public["probe_requests"][identity] == TransportProbe.model_validate(probe()).model_dump()
    assert set(public["probe_requests"][identity]) == set(probe())
    assert "PRIVATE_REFERENCE_ARRAYS" not in str(public)
    assert "q" not in public["probe_requests"][identity]
