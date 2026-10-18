"""Pinned, cited PPM translation facts for existing GEOS reasoning roles.

This is a narrow source/harness contract, not a general Fortran parser or a
scientific acceptance policy. All facts are checked against the pinned bytes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import reference


def _line(lines: list[str], fragment: str, *, start: int = 0, end: int | None = None) -> int:
    found = [
        i + 1
        for i in range(start, len(lines) if end is None else end)
        if fragment.lower() in lines[i].lower()
    ]
    if len(found) != 1:
        raise ValueError(f"Expected one pinned PPM source anchor: {fragment}")
    return found[0]


def contract(source: str | None = None) -> dict:
    pinned = reference.verified_source()
    if source is not None and source != pinned:
        raise ValueError("PPM semantics require the pinned upstream source")
    lines = pinned.splitlines()
    source_hash = hashlib.sha256(pinned.encode()).hexdigest()
    facts = []
    for name, axis, q_shape, flux_shape in (
        ("xppm", 0, "q(isd:ied,jfirst:jlast)", "flux(is:ie+1,jfirst:jlast)"),
        ("yppm", 1, "q(ifirst:ilast,jsd:jed)", "flux(ifirst:ilast,js:je+1)"),
    ):
        first = _line(lines, f"subroutine {name}(")
        last = _line(lines, f"end subroutine {name}")
        if last <= first:
            raise ValueError("PPM routine span is invalid")
        start, end = first - 1, last
        for identifier, fragment, statement in (
            ("input_layout", q_shape, f"{name} input q has declared bounds {q_shape}"),
            ("output_layout", flux_shape, f"{name} output flux has declared bounds {flux_shape}"),
            (
                "boundary_branch",
                "grid_type",
                f"{name} has nested/grid_type-dependent boundary behavior; preserve both branches",
            ),
        ):
            if identifier == "boundary_branch":
                positions = [
                    i + 1
                    for i in range(start, end)
                    if "if (" in lines[i].lower()
                    and "nested" in lines[i].lower()
                    and "grid_type" in lines[i].lower()
                ]
                if not positions:
                    raise ValueError(f"Expected {name} boundary branches")
                line = positions[0]
            else:
                line = _line(lines, fragment, start=start, end=end)
            facts.append(
                {
                    "id": f"{name}.{identifier}",
                    "statement": statement,
                    "source": "tp_core.F90",
                    "line": line,
                }
            )
        facts.append(
            {
                "id": f"{name}.axis",
                "statement": f"{name} reconstructs axis {axis} in the normalized JAX tile interface",
                "source": "reference.py",
                "line": _line(Path(reference.__file__).read_text().splitlines(), f"call {name}("),
            }
        )
    facts.append(
        {
            "id": "float64.compiler_kind",
            "statement": "The float64 oracle compiles unkinded REAL with -fdefault-real-8 and -fdefault-double-8; constants must follow active build precision",
            "source": "reference.py",
            "line": _line(
                Path(reference.__file__).read_text().splitlines(), 'flags += ["-fdefault-real-8"'
            ),
        }
    )
    return {
        "schema": "atom-geos-ppm-semantics-v1",
        "source_sha256": source_hash,
        "reference_sha256": hashlib.sha256(Path(reference.__file__).read_bytes()).hexdigest(),
        "scope": "pinned xppm/yppm source and compiled-reference harness; expert review still required",
        "facts": facts,
    }


def for_agent(value: dict) -> str:
    """Bounded advisory text with traceable source anchors; never a pass flag."""
    if value.get("schema") != "atom-geos-ppm-semantics-v1":
        raise ValueError("Unknown PPM semantics contract")
    return "Pinned source semantics (check against cited lines):\n" + "\n".join(
        f"- [{fact['id']}] {fact['statement']} ({fact['source']}:{fact['line']})"
        for fact in value["facts"]
    )


def write(path: Path, source: str | None = None) -> Path:
    value = contract(source)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False))
    return path
