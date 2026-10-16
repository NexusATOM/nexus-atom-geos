"""Offline qualification of smoke checks, executable probes and final evaluation."""

import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from nexus_atom_geos.complexity.reference import verified_source
from nexus_atom_geos.mechanism.model import MechanismModel


async def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    base = Path(sys.base_prefix)
    model = MechanismModel(
        inspection_dir=args.inspection_dir,
        python=base / "Resources/Python.app/Contents/MacOS/Python",
        python_base=base,
        site_packages=args.site_packages,
    )
    probes = [
        dict(
            precision=p,
            pattern="discontinuous",
            order=5,
            cx=0.2,
            cy=0.15,
            mass_mode=m,
            mass_scale=0.7 if m else 1.0,
            background=0.1,
            amplitude=0.9,
            seed=0,
        )
        for p in ("float32", "float64")
        for m in (False, True)
    ]
    results = dict(live_model_calls=0, cases={}, probes=probes)
    backend = SimpleNamespace(output_name="candidate.py")
    for name, source in (("control", args.base), ("mutation", args.mutant)):
        directory = args.output / name
        directory.mkdir()
        code = source.read_text()
        (directory / "candidate.py").write_text(code)
        (directory / "source.f90").write_text(verified_source("fv_tp_2d"))
        smoke = await model.validate_development(directory, 120, backend)
        probe = await model.probe_development(directory, 120, backend, probes)
        final = await model.validate(directory, 120, backend)
        results["cases"][name] = dict(
            candidate_sha256=hashlib.sha256(code.encode()).hexdigest(),
            smoke=smoke,
            probes=probe,
            final=final,
        )
        print(name, smoke["passed"], probe["passed"], final["passed"], flush=True)
    assert results["cases"]["control"]["smoke"]["passed"]
    assert results["cases"]["control"]["probes"]["passed"]
    assert results["cases"]["control"]["final"]["passed"]
    assert results["cases"]["mutation"]["smoke"]["passed"]
    assert not results["cases"]["mutation"]["probes"]["passed"]
    assert not results["cases"]["mutation"]["final"]["passed"]
    (args.output / "qualification.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "mutant", "output", "inspection-dir", "site-packages"):
        parser.add_argument("--" + name, type=Path, required=True)
    asyncio.run(main(parser.parse_args()))
