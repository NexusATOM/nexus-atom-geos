"""Bounded subscription source-proposal pilot; generated code is never executed."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from nexus_atom_agents import AgentContext, BudgetedRuntime, CallLedger, CodexRuntime
from nexus_atom_core import Task

from nexus_atom_geos.ppm.reference import REVISION, extract, verified_source


async def main(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    ledger = CallLedger(
        root / "pilot.sqlite",
        max_calls=2,
        configuration={"model": args.model, "reasoning": "medium", "pilot": "subscription-v1"},
    )
    protected = tuple(args.protected_path) + (root,)
    runtime = BudgetedRuntime(
        CodexRuntime(args.model, timeout=300, max_calls=1, protected_paths=protected), ledger
    )
    source = verified_source()
    context = AgentContext(
        objective="Translate the supplied original FV3 xppm/yppm and pert_ppm routines to a complete JAX CPU implementation. Use only supplied source/interface, no tools. Return proposal.source with the whole Python module. Do not claim testing or success.",
        directory=root,
        max_output_tokens=16000,
        evidence={
            "source": extract(source),
            "source_revision": REVISION,
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "interface": {
                "callable": "checked_compute(q,c,spacing,*,axis,order,nested,grid_type,lim_fac)",
                "layout": "Full normalized tile. Along reconstruction axis q/spacing have n+6 entries, c/output n+1, other dimension m. Axis=0 calls xppm with q(-2:n+3,1:m), c(1:n+1,1:m). Axis=1 calls yppm with transposed layout. Match original Fortran boundaries exactly.",
                "precision": "Preserve float32 or float64 input precision. Harness enables JAX x64. Return a JAX array shaped like c.",
                "domain": "n>=6, finite q and c, absolute c<=1, finite positive spacing, orders 1..13 and -6..-1, nested true or false, grid_type 0 or 3, lim_fac=1.5. Implement all branches; do not replace with a simplified method.",
                "backend": "JAX 0.8.0 CPU. NumPy input arrays accepted. JAX computation; no host-side NumPy arithmetic implementing the kernel. Preserve LGPL provenance in comments.",
            },
            "required_output": {"source": "Complete Python module, not pseudocode or a plan"},
        },
    )
    result = await runtime.execute(
        Task(id="fv3-source-proposal-1", capability="translation.generate"), context, []
    )
    source = result.proposal.get("source")
    if not isinstance(source, str):
        raise TypeError("Missing source")
    (root / "fv3-generated-candidate.py").write_text(source)
    print(
        json.dumps(
            {
                "kind": "fv3-first-source-proposal",
                "tokens": result.usage.tokens,
                "source_bytes": len(source.encode()),
                "remaining_calls": ledger.snapshot()["remaining_calls"],
                "executed": False,
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--protected-path", required=True, action="append", type=Path)
    asyncio.run(main(parser.parse_args()))
