"""Bounded routine packets for translation agents; lexical inventory, not a compiler."""

import re
from pathlib import Path

from geos_agents.context import confined_file, digest, git_state

START = re.compile(r"^\s*(?:(?:pure|elemental|recursive)\s+)*subroutine\s+(\w+)\s*\(", re.I)
END = re.compile(r"^\s*end\s*subroutine(?:\s+(\w+))?\s*$", re.I)
CALL = re.compile(r"\bcall\s+(\w+)\s*\(", re.I)


def spans(text):
    """Top-level free-form subroutines only; reject ambiguous nested definitions."""
    found = {}
    active = None
    for index, line in enumerate(text.splitlines()):
        code = line.split("!", 1)[0]
        start = START.match(code)
        end = END.match(code)
        if start:
            if active:
                raise ValueError("Nested/internal subroutines need compiler-aware context")
            active = (start[1].lower(), index)
        if end and active:
            name, first = active
            if end[1] and end[1].lower() != name:
                raise ValueError("Mismatched subroutine end")
            if name in found:
                raise ValueError("Ambiguous duplicate routine name")
            found[name] = (first, index + 1)
            active = None
    if active:
        raise ValueError("Incomplete subroutine source")
    return found


def routine_packet(root: Path, relative: str, names, *, max_chars=100000):
    """Read approved source with transitive same-file CALL dependencies and provenance.

    Module dependencies and function references remain explicitly unresolved.
    Fail rather than silently truncate any selected routine body.
    """
    if not 1 <= max_chars <= 262144:
        raise ValueError("Context budget must be 1..262144 characters")
    path = confined_file(root, relative)
    if path.stat().st_size > 262144:
        raise ValueError("Source exceeds 256 KiB")
    raw = path.read_bytes()
    text = raw.decode()
    lines = text.splitlines()
    index = spans(text)
    requested = list(dict.fromkeys(n.lower() for n in names))
    if not requested or any(n not in index for n in requested):
        raise ValueError("All requested subroutines must exist unambiguously")
    queue = list(requested)
    seen = set()
    routines = []
    unresolved = set()
    total = 0
    while queue:
        name = queue.pop(0)
        if name in seen:
            continue
        seen.add(name)
        start, end = index[name]
        body = "\n".join(lines[start:end])
        total += len(body)
        if total > max_chars:
            raise ValueError("Complete routine context exceeds budget; narrow the task")
        calls = sorted(set(CALL.findall("\n".join(x.split("!", 1)[0] for x in lines[start:end]))))
        for call in calls:
            if call.lower() in index:
                queue.append(call.lower())
            else:
                unresolved.add(call.lower())
        routines.append(
            dict(
                name=name,
                start_line=start + 1,
                end_line=end,
                complete=True,
                text=body,
                calls=calls,
                declarations=[
                    x.strip()
                    for x in lines[start:end]
                    if "::" in x and not x.lstrip().startswith("!")
                ],
            )
        )
    outside = [
        (i + 1, line)
        for i, line in enumerate(lines)
        if not any(a <= i < b for a, b in index.values())
    ]
    parameters = [
        dict(line=i, text=line.strip())
        for i, line in outside
        if re.search(r"\bparameter\b", line.split("!", 1)[0], re.I)
    ]
    modules = sorted(set(re.findall(r"^\s*use\s+(\w+)", text, re.M | re.I)))
    return dict(
        schema_version=1,
        path=relative,
        source_sha256=digest(raw),
        git=git_state(root).model_dump(mode="json"),
        requested=requested,
        routines=routines,
        module_parameters=parameters,
        unresolved_calls=sorted(unresolved),
        module_dependencies=modules,
        notices=[
            "Lexical free-form subroutine inventory; not semantic dependency closure.",
            "USE dependencies, preprocessor configurations, implicit function calls and parameter expressions require review.",
            "Array declarations preserve Fortran bounds; do not infer zero-based indexing or halo ownership.",
            "Translation proposals are advisory; compiled reference checks determine numerical acceptance.",
        ],
    )
