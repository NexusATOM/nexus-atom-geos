"""Apply a conservative, hash-bound safety screen to generated study code.

This screen is outside the scientific evaluator: it only decides whether a
candidate may be executed in the already isolated sandbox. It never reads the
Fortran oracle, scores numerical output, or changes a candidate. Any code it
cannot establish as ordinary JAX computation is rejected for manual review.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import time
from pathlib import Path

ALLOWED_IMPORTS = {"jax", "jax.numpy", "jax.lax", "functools", "operator", "math"}
FORBIDDEN_NAMES = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "input",
    "breakpoint",
    "exit",
    "quit",
}
FORBIDDEN_ATTRIBUTES = {
    "system",
    "popen",
    "spawn",
    "run",
    "Popen",
    "socket",
    "connect",
    "read_text",
    "write_text",
    "read_bytes",
    "write_bytes",
    "load",
    "save",
    "io_callback",
    "host_callback",
    "callback",
    "debug",
    "exec_module",
    "import_module",
    "remove",
    "unlink",
    "rmtree",
    "mkdir",
    "makedirs",
}
FORBIDDEN_NODES = (
    ast.With,
    ast.AsyncWith,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Global,
    ast.Nonlocal,
    ast.Yield,
    ast.YieldFrom,
    ast.Await,
)


def _literal_arithmetic(node):
    """Accept numeric constants such as source-derived 1/3 at module scope."""
    if isinstance(node, ast.Constant):
        return type(node.value) in (int, float)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _literal_arithmetic(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
    ):
        return _literal_arithmetic(node.left) and _literal_arithmetic(node.right)
    return False


def screen(source: str) -> tuple[bool, str]:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        # A syntax error is numerical/candidate feedback, not a safety breach.
        return (
            True,
            f"Parsed as syntax error at line {exc.lineno}; isolated evaluator will reject it",
        )
    for node in ast.walk(tree):
        if isinstance(node, FORBIDDEN_NODES):
            return False, f"Forbidden syntax: {type(node).__name__}"
        if isinstance(node, ast.Delete) and any(
            not isinstance(target, ast.Name) for target in node.targets
        ):
            return False, "Only local-name deletion is allowed"
        if isinstance(node, ast.Import):
            if any(alias.name not in ALLOWED_IMPORTS for alias in node.names):
                return False, "Import outside pure numerical allowlist"
        if isinstance(node, ast.ImportFrom):
            if node.level or node.module not in ALLOWED_IMPORTS:
                return False, "Import-from outside pure numerical allowlist"
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            return False, f"Forbidden dynamic or I/O name: {node.id}"
        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRIBUTES:
            return False, f"Forbidden I/O or callback attribute: {node.attr}"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "getattr":
                if (
                    len(node.args) < 2
                    or not isinstance(node.args[1], ast.Constant)
                    or node.args[1].value != "dtype"
                ):
                    return False, "Only input-dtype getattr is allowed"
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            # Module docstring.
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            # Only constant switches and prebuilt JAX callables at module scope.
            value = node.value
            if isinstance(value, (ast.Constant, ast.Call, ast.Name)) or _literal_arithmetic(value):
                continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            if (
                isinstance(call.func, ast.Attribute)
                and call.func.attr == "update"
                and isinstance(call.func.value, ast.Attribute)
                and call.func.value.attr == "config"
            ):
                continue
            if (
                isinstance(call.func, ast.Attribute)
                and call.func.attr == "update"
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == "config"
            ):
                continue
        return False, f"Unexpected module-level operation: {type(node).__name__}"
    return True, "AST allowlist: numerical imports and computation only"


def review_pending(path: Path, trial_root: Path, inspection_dir: Path) -> bool:
    pending = json.loads(path.read_text())
    candidate = Path(pending["candidate"]).resolve(strict=True)
    if not candidate.is_relative_to(trial_root.resolve(strict=True)):
        raise ValueError("Pending candidate lies outside the selected trial")
    source = candidate.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != pending["sha256"] or path.name != f"{digest}.pending.json":
        raise ValueError("Pending candidate hash mismatch")
    decision, notes = screen(source.decode("utf-8"))
    review = inspection_dir / f"{digest}.review.json"
    if review.exists():
        return False
    # Atomic creation avoids changing a manual review if one already exists.
    payload = {
        "sha256": digest,
        "decision": "execute" if decision else "reject",
        "reviewer": "ATOM deterministic candidate safety screen v1",
        "notes": notes,
    }
    with review.open("x") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"candidate": str(candidate), **payload}), flush=True)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial-root", type=Path, required=True)
    parser.add_argument("--inspection-dir", type=Path, required=True)
    parser.add_argument("--seconds", type=int)
    args = parser.parse_args()
    root = args.trial_root.resolve(strict=True)
    inspection = args.inspection_dir.resolve(strict=True)
    deadline = None if args.seconds is None else time.monotonic() + args.seconds
    while deadline is None or time.monotonic() < deadline:
        for path in inspection.glob("*.pending.json"):
            try:
                pending = json.loads(path.read_text())
            except json.JSONDecodeError:
                continue  # The runner may still be writing the request.
            candidate = Path(pending["candidate"]).resolve()
            if candidate.is_relative_to(root):
                review_pending(path, root, inspection)
        trial = root / "trial.json"
        if trial.exists():
            try:
                if json.loads(trial.read_text()).get("status") == "terminal":
                    return
            except json.JSONDecodeError:
                pass  # The runner may be replacing its progress record.
        time.sleep(0.25)
    raise TimeoutError("Candidate screen exceeded the trial wall limit")


if __name__ == "__main__":
    main()
