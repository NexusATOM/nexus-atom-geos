"""Pinned, independently compiled GEOS mappm vertical remapping reference."""

import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from . import reference


def routine() -> str:
    match = re.search(
        r"^ subroutine mappm\(.*?^ end subroutine mappm\s*$",
        reference.verified_source(), re.M | re.S,
    )
    if match is None:
        raise ValueError("Pinned mappm routine missing")
    return match.group(0)


def extract() -> str:
    header = reference.verified_source().split("module fv_mapz_mod", 1)[0]
    parts = [routine()] + [
        reference.routine(name) for name in (
            "ppm_profile", "ppm_limiters", "cs_profile", "cs_limiters",
        )
    ]
    stub = (
        "subroutine mpp_error(code,message)\ninteger::code\ncharacter(*)::message\n"
        "error stop 'Out-of-scope mpp_error call'\nend subroutine\n"
    )
    return (
        header + "module qualified_mappm\nimplicit none\n"
        "real, parameter :: r3=1./3., r23=2./3., r12=1./12.\n"
        "integer, parameter :: FATAL=1\ncontains\n"
        + "\n".join(parts) + "\n" + stub + "\nend module qualified_mappm\n"
    )


DRIVER = """program reference
use qualified_mappm
implicit none
integer im,km,kn,iv,kord,i,k
real ptop
real,allocatable::pe1(:,:),q1(:,:),pe2(:,:),q2(:,:)
read(*,*) im,km,kn,iv,kord,ptop
allocate(pe1(im,km+1),q1(im,km),pe2(im,kn+1),q2(im,kn))
read(*,*) pe1
read(*,*) q1
read(*,*) pe2
call mappm(km,pe1,q1,kn,pe2,q2,1,im,iv,kord,ptop)
do k=1,kn
do i=1,im
write(*,'(ES26.17E3)') q2(i,k)
enddo
enddo
end program
"""


def build(directory: Path, *, precision: str, compiler: str = "gfortran") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    source = extract()
    (directory / "reference.F90").write_text(source)
    (directory / "driver.f90").write_text(DRIVER)
    flags = ["-O2", "-cpp", "-ffree-line-length-none", "-fcheck=all", "-fno-fast-math", "-ffp-contract=off"]
    if precision == "float64":
        flags += ["-fdefault-real-8", "-fdefault-double-8"]
    elif precision != "float32":
        raise ValueError("Unsupported precision")
    command = [compiler, *flags, "reference.F90", "driver.f90", "-o", "reference"]
    result = subprocess.run(command, cwd=directory, capture_output=True, text=True, timeout=60)
    (directory / "build.json").write_text(json.dumps({
        "argv": command, "returncode": result.returncode,
        "stdout": result.stdout, "stderr": result.stderr,
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
    }, indent=2))
    result.check_returncode()
    return directory / "reference"


def run(executable: Path, case: dict) -> np.ndarray:
    precision = case["precision"]
    pe1 = np.asarray(case["pe1"], dtype=precision)
    q1 = np.asarray(case["q1"], dtype=precision)
    pe2 = np.asarray(case["pe2"], dtype=precision)
    if (pe1.ndim != 2 or q1.ndim != 2 or pe2.ndim != 2
            or pe1.shape[0] != q1.shape[0] or pe2.shape[0] != q1.shape[0]
            or pe1.shape[1] != q1.shape[1] + 1):
        raise ValueError("Expected pe1(im,km+1), q1(im,km), pe2(im,kn+1)")
    im, km = q1.shape
    kn = pe2.shape[1] - 1
    header = f"{im} {km} {kn} {case['iv']} {case['kord']} {case['ptop']}\n"
    data = header + " ".join(map(str, pe1.ravel(order="F"))) + "\n"
    data += " ".join(map(str, q1.ravel(order="F"))) + "\n"
    data += " ".join(map(str, pe2.ravel(order="F"))) + "\n"
    result = subprocess.run(
        [str(Path(executable).resolve())], input=data, text=True,
        capture_output=True, timeout=10, check=True,
    )
    return np.asarray([float(v) for v in result.stdout.split()], dtype=precision).reshape(
        (im, kn), order="F"
    )
