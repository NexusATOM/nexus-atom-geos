"""Two previously untested GEOS remappers for prospective lesson transfer.

Only the pinned Fortran and its profile dependencies are used as the oracle.
The public JAX interface is checked_compute(pe1, q1, pe2, *, iv, kord).
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from ..fillz.study import canonical, fingerprint
from ..kernel_evaluation import evaluate
from . import reference

TASKS = ("remap_z", "remap_2d")
TOLERANCES = {"float32": (1e-4, 1e-4), "float64": (1e-10, 1e-10)}
CANDIDATE_WALL_SECONDS = 3600
CANDIDATE_CPU_SECONDS = 1800


def routine(task: str) -> str:
    if task not in TASKS:
        raise ValueError("Unsupported remapping routine")
    match = re.search(
        rf"^ subroutine {task}\(.*?^ end subroutine {task}\s*$",
        reference.verified_source(), re.M | re.S,
    )
    if match is None:
        raise ValueError("Pinned remapping routine missing")
    return match.group(0)


def extract(task: str) -> str:
    header = reference.verified_source().split("module fv_mapz_mod", 1)[0]
    parts = [routine(task)] + [
        reference.routine(name)
        for name in ("cs_profile", "cs_limiters", "ppm_profile", "ppm_limiters")
    ]
    stub = (
        "subroutine mpp_error(code,message)\ninteger::code\ncharacter(*)::message\n"
        "error stop 'Out-of-scope mpp_error call'\nend subroutine\n"
    )
    return (
        header + f"module qualified_{task}\nimplicit none\n"
        "real, parameter :: r3=1./3., r23=2./3., r12=1./12., no_min=-1.e25\n"
        "integer, parameter :: FATAL=1\ncontains\n"
        + "\n".join(parts) + "\n" + stub + f"end module qualified_{task}\n"
    )


DRIVER = """program oracle
use qualified_TASK
implicit none
integer im,km,kn,iv,kord,i,k
real,allocatable::pe1(:,:),q1(:,:),pe2(:,:),q2(:,:)
read(*,*) im,km,kn,iv,kord
allocate(pe1(im,km+1),q1(im,km),pe2(im,kn+1),q2(im,kn))
read(*,*) pe1
read(*,*) q1
read(*,*) pe2
q2=0.
call TASK(km,pe1,q1,kn,pe2,q2,1,im,iv,kord)
do k=1,kn
do i=1,im
write(*,'(ES26.17E3)') q2(i,k)
enddo
enddo
end program
"""


def build(directory: Path, *, task: str, precision: str, compiler="gfortran") -> Path:
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "reference.F90").write_text(extract(task))
    (directory / "driver.f90").write_text(DRIVER.replace("TASK", task))
    flags = ["-O2", "-cpp", "-ffree-line-length-none", "-fcheck=all",
             "-fno-fast-math", "-ffp-contract=off"]
    if precision == "float64":
        flags += ["-fdefault-real-8", "-fdefault-double-8"]
    elif precision != "float32":
        raise ValueError("Unsupported precision")
    argv = [compiler, *flags, "reference.F90", "driver.f90", "-o", "reference"]
    result = subprocess.run(argv, cwd=directory, capture_output=True, text=True, timeout=60)
    (directory / "build.json").write_text(json.dumps({
        "argv": argv, "returncode": result.returncode,
        "stdout": result.stdout, "stderr": result.stderr,
        "source_sha256": hashlib.sha256(extract(task).encode()).hexdigest(),
    }, indent=2))
    result.check_returncode()
    return directory / "reference"


def run(binary: Path, case: dict) -> np.ndarray:
    pe1 = np.asarray(case["pe1"], dtype=case["precision"])
    q1 = np.asarray(case["q1"], dtype=case["precision"])
    pe2 = np.asarray(case["pe2"], dtype=case["precision"])
    im, km = q1.shape
    kn = pe2.shape[1] - 1
    if pe1.shape != (im, km + 1) or pe2.shape[0] != im:
        raise ValueError("Incompatible remapping shapes")
    data = f"{im} {km} {kn} {case['iv']} {case['kord']}\n"
    for array in (pe1, q1, pe2):
        data += " ".join(map(str, array.ravel(order="F"))) + "\n"
    result = subprocess.run([str(binary.resolve())], input=data, text=True,
                            capture_output=True, timeout=30, check=True)
    values = np.fromstring(result.stdout, sep=" ", dtype=case["precision"])
    if values.size != im * kn:
        raise ValueError("Fortran returned wrong output size")
    return values.reshape((im, kn), order="F")


def cases(task: str, *, heldout=False):
    if task not in TASKS:
        raise ValueError("Unsupported task")
    rng = np.random.default_rng((684271 if heldout else 714082)
                                + TASKS.index(task) * 1000)
    im, km = (4, 13) if heldout else (3, 11)
    for precision in TOLERANCES:
        for iv in (0, 1):
            for kord in (6, 9):
                for field in ("constant", "smooth", "step"):
                    for grid in ("aligned", "remapped"):
                        old = rng.uniform(0.6, 1.6, (im, km))
                        old /= old.sum(axis=1, keepdims=True)
                        pe1 = np.concatenate((np.zeros((im, 1)),
                                              np.cumsum(old, axis=1)), axis=1)
                        if grid == "aligned":
                            pe2 = pe1.copy()
                        else:
                            kn = km - 2
                            new = rng.uniform(0.6, 1.6, (im, kn))
                            new /= new.sum(axis=1, keepdims=True)
                            pe2 = np.concatenate((np.zeros((im, 1)),
                                                  np.cumsum(new, axis=1)), axis=1)
                        pe1 = 100. + 900. * pe1
                        pe2 = 100. + 900. * pe2
                        pe1[:, -1] = pe2[:, -1] = 1000.
                        if task == "remap_z":
                            pe1 = 1100. - pe1
                            pe2 = 1100. - pe2
                        levels = np.arange(km)[None, :]
                        columns = np.arange(im)[:, None]
                        if field == "constant":
                            q1 = np.full((im, km), 1.25)
                        elif field == "smooth":
                            q1 = 1. + .3 * np.sin(.7 * levels + .3 * columns)
                        else:
                            q1 = np.broadcast_to(np.where(levels < km // 2, .15, 1.8),
                                                 (im, km)).copy()
                        yield {
                            "id": f"{task}-{'heldout' if heldout else 'development'}-"
                                  f"{precision}-{iv}-{kord}-{field}-{grid}",
                            "task": task,
                            "precision": precision, "iv": iv, "kord": kord,
                            "field": field, "grid": grid,
                            "pe1": np.asarray(pe1, dtype=precision).tolist(),
                            "q1": np.asarray(q1, dtype=precision).tolist(),
                            "pe2": np.asarray(pe2, dtype=precision).tolist(),
                        }


def frozen_splits(task: str):
    return list(cases(task)), list(cases(task, heldout=True))


def compare(rows, references, specs):
    if not (len(rows) == len(references) == len(specs)):
        raise ValueError("Case count mismatch")
    numerical, physics = [], {}
    maximum = 0.
    for row, reference_row, case in zip(rows, references, specs, strict=True):
        if row["id"] != case["id"] or reference_row["id"] != case["id"]:
            raise ValueError("Case identity mismatch")
        actual = np.asarray(row["candidate"], dtype="float64")
        expected = np.asarray(reference_row["values"], dtype="float64")
        if (actual.shape != expected.shape or row["dtype"] != case["precision"]
                or not np.isfinite(actual).all() or not np.isfinite(expected).all()):
            numerical.append(case["id"])
            continue
        atol, rtol = TOLERANCES[case["precision"]]
        maximum = max(maximum, float(np.max(np.abs(actual - expected))))
        if not np.allclose(actual, expected, atol=atol, rtol=rtol):
            numerical.append(case["id"])
        failures = []
        if case["field"] == "constant" and not np.allclose(actual, 1.25, atol=atol, rtol=rtol):
            failures.append("constant field not preserved")
        if case["grid"] == "aligned" and not np.allclose(
            actual, np.asarray(case["q1"], dtype="float64"), atol=atol, rtol=rtol
        ):
            failures.append("identity grid changed the input")
        if case["task"] == "remap_z":
            source_mass = np.sum(
                np.asarray(case["q1"], dtype="float64")
                * np.diff(np.asarray(case["pe1"], dtype="float64"), axis=1), axis=1
            )
            target_mass = np.sum(
                actual * np.diff(np.asarray(case["pe2"], dtype="float64"), axis=1), axis=1
            )
            budget_tolerance = 1e-3 if case["precision"] == "float32" else 1e-8
            if np.max(np.abs(target_mass - source_mass)) > budget_tolerance:
                failures.append("height-weighted column integral changed")
        if failures:
            physics[case["id"]] = failures
    return {
        "passed": not (numerical or physics), "cases": len(specs),
        "failed_cases": sorted(set(numerical) | set(physics)),
        "numerical_failures": numerical, "physics_failures": physics,
        "max_absolute_error": maximum, "tolerances": TOLERANCES,
        "policy": "fv3-fresh-remap-v1",
        "limitations": ["Routine-level remapping; no coupled GEOS validation",
                        "iv 0/1 and reconstruction orders 6/9 only",
                        "Shared endpoints; extension and out-of-range branches excluded",
                        "Integral conservation is gated only for remap_z; the pinned remap_2d oracle does not preserve it on every tested remapped case"],
    }


class IsolatedFreshRemapModel:
    source_name = "source.f90"

    def __init__(self, task: str, *, python: Path, python_base: Path,
                 site_packages: Path):
        self.task = task
        self.name = f"geos-fv3-{task}-study"
        self.policy = f"fv3-{task}-split-v1"
        development, heldout = frozen_splits(task)
        keys = ("precision", "iv", "kord", "pe1", "q1", "pe2")
        identities = [{fingerprint({k: c[k] for k in keys}) for c in split}
                      for split in (development, heldout)]
        if identities[0] & identities[1] or any(
            len(ids) != len(split) for ids, split in zip(identities, (development, heldout))
        ):
            raise ValueError("Overlapping or duplicate remapping inputs")
        self._development, self._heldout = canonical(development), canonical(heldout)
        self.runtime = {"python": Path(python).resolve(),
                        "python_base": Path(python_base).resolve(),
                        "site_packages": Path(site_packages).resolve()}
        self.manifest = {
            "policy": self.policy, "task": task,
            "development_sha256": fingerprint(development),
            "heldout_sha256": fingerprint(heldout),
            "development_cases": len(development), "heldout_cases": len(heldout),
            "source_sha256": hashlib.sha256(extract(task).encode()).hexdigest(),
            "upstream_file_sha256": hashlib.sha256(reference.verified_source().encode()).hexdigest(),
            "routine_sha256": hashlib.sha256(routine(task).encode()).hexdigest(),
        }
        self.version = "split-v1-" + fingerprint(self.manifest)

    async def _evaluate(self, directory, seconds, backend, *, heldout):
        if (directory / self.source_name).read_text() != extract(self.task):
            raise ValueError("Pinned remapping source mismatch")
        specs = json.loads(self._heldout if heldout else self._development)
        (directory / "split-manifest.json").write_text(canonical(self.manifest))
        report = await evaluate(
            (directory / backend.output_name).read_text(), specs,
            directory / "isolated-evaluation",
            timeout=CANDIDATE_WALL_SECONDS if seconds is None else min(seconds, CANDIDATE_WALL_SECONDS),
            cpu_seconds=CANDIDATE_CPU_SECONDS,
            **self.runtime,
            build=lambda directory, *, precision: build(directory, task=self.task, precision=precision),
            run=run, verified_source=lambda: extract(self.task), compare=compare,
            input_names=("pe1", "q1", "pe2"), keyword_names=("iv", "kord"),
            kernel_name=self.task,
        )
        evidence = directory / "isolated-evaluation"
        for target, source in (("cases.json", "cases.json"),
                               ("reference.json", "oracle/reference.json"),
                               ("observations.json", "candidate.stdout")):
            (directory / target).write_bytes((evidence / source).read_bytes())
        report["split"] = "heldout" if heldout else "development"
        report["split_sha256"] = self.manifest[
            "heldout_sha256" if heldout else "development_sha256"]
        return report

    async def validate_development(self, directory, seconds, backend):
        return await self._evaluate(directory, seconds, backend, heldout=False)

    async def validate(self, directory, seconds, backend):
        return await self._evaluate(directory, seconds, backend, heldout=True)
