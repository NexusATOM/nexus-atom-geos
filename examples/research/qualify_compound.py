"""Provider-free qualification of the four recorded compound-study mutations."""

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
    backend = SimpleNamespace(output_name="candidate.py")
    results = {}
    for name in "CDEF":
        directory = args.output / name
        directory.mkdir()
        source = args.sources / (name + ".py")
        (directory / "candidate.py").write_bytes(source.read_bytes())
        (directory / "source.f90").write_text(verified_source("fv_tp_2d"))
        smoke = await model.validate_development(directory, 120, backend)
        final = await model.validate(directory, 120, backend)
        results[name] = dict(
            sha256=hashlib.sha256(source.read_bytes()).hexdigest(), smoke=smoke, final=final
        )
        (args.output / "qualification.json").write_text(
            json.dumps(dict(live_model_calls=0, cases=results), indent=2) + "\n"
        )
        print(name, "smoke", smoke["passed"], "final", final["passed"], flush=True)
        assert smoke["passed"] and not final["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sources", "output", "inspection-dir", "site-packages"):
        parser.add_argument("--" + name, type=Path, required=True)
    asyncio.run(main(parser.parse_args()))
