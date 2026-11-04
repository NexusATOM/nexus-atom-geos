"""Parent-owned Fortran comparison with candidate execution in the host sandbox.

The caller freezes cases and decides whether they are development or held-out.
No model is called here and no correctness claim is accepted from a candidate.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

from nexus_atom_hpc.sandbox import SandboxExecutionError, candidate_sandbox

PACKAGES = (
    "jax",
    "jaxlib",
    "numpy",
    "scipy",
    "ml_dtypes",
    "opt_einsum",
    "filelock",
    "pygments",
    "numpy.libs",
    "scipy.libs",
    "ml_dtypes.libs",
)


def _save(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n")


def _candidate_traceback(stderr: bytes, candidate_file: Path) -> str | None:
    """Return a bounded candidate diagnostic, never a sandbox/setup failure."""
    marker = f'File "{candidate_file}"'.encode()
    if b"Traceback (most recent call last):" not in stderr or marker not in stderr:
        return None
    lines = stderr.decode(errors="replace").splitlines()
    if not lines:
        return None
    # JAX appends explanatory lines after the actual exception. The last
    # stderr line is often a generic traceback-filtering notice and cannot
    # help the next agent repair its candidate.
    for line in reversed(lines):
        diagnostic = line.strip()
        match = re.match(r"^[A-Za-z_][\w.]*(?:Error|Exception):\s*.+", diagnostic)
        if match is None:
            continue
        if diagnostic.startswith(
            ("ModuleNotFoundError:", "ImportError:", "PermissionError:",
             "OSError:", "TimeoutError:", "MemoryError:")
        ):
            return None
        return diagnostic[:500]
    return None


async def _evaluate(
    candidate: str,
    specs: list[dict],
    directory: Path,
    *,
    python: Path,
    python_base: Path,
    site_packages: Path,
    timeout=180,
    cpu_seconds=60,
    max_output_bytes=8_000_000,
    build,
    run,
    verified_source,
    compare,
    input_names,
    keyword_names,
    kernel_name,
):
    """Evaluate one frozen candidate; existing output directories are never reused.

    The output directory includes private oracle evidence. Never give it to a
    model, place it inside an allowed runtime root, or publish it as agent input.
    Current research runner has no validated hard RAM cap: see platform isolation docs.
    """
    if not specs or len({c["id"] for c in specs}) != len(specs):
        raise ValueError("Nonempty uniquely identified cases required")
    directory = directory.resolve()
    candidate_dir = directory / "candidate-input"
    candidate_dir.mkdir()
    oracle_dir = directory / "oracle"
    oracle_dir.mkdir()
    _save(directory / "cases.json", specs)
    candidate_file = candidate_dir / "candidate.py"
    candidate_file.write_text(candidate)
    _save(candidate_dir / "inputs.json", specs)
    reference = []
    binaries = {p: build(oracle_dir / p, precision=p) for p in {c["precision"] for c in specs}}
    for case in specs:
        expected = run(binaries[case["precision"]], case)
        reference.append({"id": case["id"], "values": expected.tolist()})
    oracle_file = oracle_dir / "reference.json"
    _save(oracle_file, reference)
    oracle_bytes = oracle_file.read_bytes()
    site = site_packages.resolve(strict=True)
    driver = candidate_dir / "driver.py"
    # The driver contains only the target interface, input handling and serialization.
    # Expected outputs and trusted comparator never enter this process.
    driver.write_text(f"""import sys, json, importlib.util
from pathlib import Path
sys.path.insert(0, {str(site)!r})
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
spec = importlib.util.spec_from_file_location('candidate', Path('candidate.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
rows = []
for case in json.loads(Path('inputs.json').read_text()):
 inputs = [np.asarray(case[k], dtype=case['precision']) for k in {input_names!r}]
 kwargs = {{k: case[k] for k in {keyword_names!r}}}
 value = module.checked_compute(*inputs, **kwargs)
 value.block_until_ready()
 rows.append({{'id': case['id'], 'candidate': np.asarray(value).tolist(), 'dtype': str(value.dtype)}})
print(json.dumps({{'cases': rows, 'jax': jax.__version__}}, allow_nan=False))
""")
    roots = (python_base.resolve(strict=True), *(site / n for n in PACKAGES if (site / n).is_dir()))
    sandbox = candidate_sandbox(
        python, roots, candidate_dir, import_directories=(site,), protected_paths=(oracle_dir,)
    )
    policy = sandbox.profile()
    (directory / "policy.sb").write_text(policy)
    manifest = {
        "kind": f"isolated-{kernel_name}-evaluation",
        "live_model_calls": 0,
        "source_sha256": hashlib.sha256(verified_source().encode()).hexdigest(),
        "candidate_sha256": hashlib.sha256(candidate_file.read_bytes()).hexdigest(),
        "cases_sha256": hashlib.sha256((directory / "cases.json").read_bytes()).hexdigest(),
        "driver_sha256": hashlib.sha256(driver.read_bytes()).hexdigest(),
        "oracle_sha256": hashlib.sha256(oracle_bytes).hexdigest(),
        "sandbox_backend": type(sandbox).__name__,
        "candidate_wall_seconds": timeout,
        "candidate_cpu_seconds": cpu_seconds,
        "policy_sha256": hashlib.sha256(policy.encode()).hexdigest(),
        "python": str(python.resolve()),
        "parent_python": sys.version,
        "status": "candidate_pending",
        "hard_ram_limit_verified": False,
    }
    _save(directory / "manifest.json", manifest)
    try:
        out, err = await sandbox.run(
            driver, timeout=timeout, cpu_seconds=cpu_seconds,
            max_bytes=max_output_bytes,
        )
        (directory / "candidate.stdout").write_bytes(out)
        (directory / "candidate.stderr").write_bytes(err)
        if oracle_file.read_bytes() != oracle_bytes:
            raise ValueError("Reference file changed")
        observations = json.loads(out)
        # The parent retains the oracle in memory; the subprocess never sees it.
        result = compare(observations["cases"], reference, specs)
        result["limitations"] = [s for s in result["limitations"] if "Reviewed port" not in s]
        result["limitations"] += [
            "Candidate origin must be reported separately; this function invokes no model",
            "Host-specific local research isolation; hard RAM limit not verified",
        ]
        result["candidate_jax"] = observations.get("jax")
        _save(directory / "evaluation.json", result)
        manifest["status"] = "accepted" if result["passed"] else "rejected"
        return result
    except BaseException as exc:
        if isinstance(exc, SandboxExecutionError):
            (directory / "candidate.stdout").write_bytes(exc.stdout)
            (directory / "candidate.stderr").write_bytes(exc.stderr)
            diagnostic = _candidate_traceback(exc.stderr, candidate_file)
            if diagnostic is not None:
                result = {
                    "passed": False,
                    "cases": len(specs),
                    "failed_cases": [f"candidate-execution: {diagnostic}"],
                    "failure_class": "candidate_execution",
                    "max_absolute_error": None,
                    "limitations": ["Candidate did not produce numerical outputs"],
                }
                _save(directory / "evaluation.json", result)
                manifest.update(status="rejected", error_type="candidate_execution")
                return result
        manifest.update(status="execution_failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        _save(directory / "manifest.json", manifest)


async def evaluate(candidate, specs, directory, **configuration):
    """Own a fresh directory and retain setup failures as well as candidate failures."""
    if not specs or len({c["id"] for c in specs}) != len(specs):
        raise ValueError("Nonempty uniquely identified cases required")
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    initial = {
        "status": "preparing",
        "candidate_sha256": hashlib.sha256(candidate.encode()).hexdigest(),
        "kind": f"isolated-{configuration['kernel_name']}-evaluation",
    }
    _save(directory / "manifest.json", initial)
    try:
        return await _evaluate(candidate, specs, directory, **configuration)
    except BaseException as exc:
        path = directory / "manifest.json"
        current = json.loads(path.read_text())
        if current["status"] == "preparing":
            current.update(status="setup_failed", error_type=type(exc).__name__, error=str(exc))
            _save(path, current)
        raise
