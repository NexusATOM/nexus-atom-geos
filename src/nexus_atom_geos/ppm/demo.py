"""Run a local bounded FV3 PPM request, optionally through the actual APL runner."""

import argparse
import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path

from .integration import FV3PPMModel, PPMJaxBackend
from .reference import DATA, REVISION, verified_source


async def main(output, apl_checkout=None, apl_demo=None):
    from nexus_atom_translation import Source, TranslationRequest, TranslationService

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = verified_source()
    request = TranslationRequest(
        request_id="fv3-ppm-jax",
        idempotency_key="fv3-ppm-jax-v1",
        apl_run_id="offline-ppm",
        model=FV3PPMModel.name,
        backend=PPMJaxBackend.name,
        source=Source(
            path="tp_core.F90",
            sha256=hashlib.sha256(source.encode()).hexdigest(),
            revision=REVISION,
        ),
        validation_policy=FV3PPMModel.policy,
        wall_seconds=600,
    )
    if apl_checkout:
        if apl_demo is None:
            raise ValueError("Provide --apl-demo pointing to the Controller offline example")
        spec = importlib.util.spec_from_file_location("apl_demo", apl_demo)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        await module.main(
            apl_checkout,
            output,
            request=request,
            source=DATA / "tp_core.F90",
            models={FV3PPMModel.name: FV3PPMModel()},
            backends={PPMJaxBackend.name: PPMJaxBackend()},
        )
        return
    service = TranslationService(
        output / "component",
        DATA,
        models={FV3PPMModel.name: FV3PPMModel()},
        backends={PPMJaxBackend.name: PPMJaxBackend()},
    )
    try:
        receipt = service.submit(request)
        result = await service.run(receipt.job_id)
        assert await service.run(receipt.job_id) == result
        (output / "report.json").write_text(result.model_dump_json(indent=2) + "\n")
        print(
            json.dumps(
                {
                    "candidate_status": result.candidate_status,
                    "target_met": result.target_met,
                    "report": str(output / "report.json"),
                }
            )
        )
        if not result.target_met:
            raise SystemExit("Numerical qualification failed; inspect report")
    finally:
        service.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--apl-checkout", type=Path)
    parser.add_argument("--apl-demo", type=Path)
    args = parser.parse_args()
    asyncio.run(main(args.output, args.apl_checkout, args.apl_demo))
