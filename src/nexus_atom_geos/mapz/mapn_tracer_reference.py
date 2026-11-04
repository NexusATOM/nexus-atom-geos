"""Independent compiled-Fortran oracle for the GEOS multi-tracer remapper.

The qualified interface fixes one latitude and exposes the in-place Fortran
slice as an ``(im, km, nq)`` input/output array. Both pinned GEOS source
files are compiled; this module contains no JAX translation.
"""

import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from ..fillz import reference as fillz_reference
from . import reference, scalar_reference


def routine() -> str:
    match = re.search(
        r"^ subroutine mapn_tracer\(.*?^ end subroutine mapn_tracer\s*$",
        reference.verified_source(), re.M | re.S,
    )
    if match is None:
        raise ValueError("Pinned mapn_tracer routine missing")
    return match.group(0)


def extract() -> str:
    mapz_source = reference.verified_source()
    fillz_source = fillz_reference.verified_source()
    mapz_header = mapz_source.split("module fv_mapz_mod", 1)[0]
    fillz_header = fillz_source.split("module fv_fill_mod", 1)[0]
    parts = [routine(), scalar_reference.routine()] + [
        reference.routine(name) for name in (
            "cs_limiters", "ppm_profile", "ppm_limiters",
        )
    ]
    stub = (
        "subroutine mpp_error(code,message)\ninteger::code\ncharacter(*)::message\n"
        "error stop 'Out-of-scope mpp_error call'\nend subroutine\n"
    )
    return (
        mapz_header + fillz_header + fillz_reference.extract(fillz_source)
        + "\nmodule qualified_mapn_tracer\n"
        "use fillz_reference, only: fillz\nimplicit none\n"
        "real, parameter :: r3=1./3., r23=2./3., r12=1./12., no_min=-1.e25\n"
        "integer, parameter :: FATAL=1\ncontains\n"
        + "\n".join(parts) + "\n" + stub + "\nend module qualified_mapn_tracer\n"
    )


DRIVER = """program reference
use qualified_mapn_tracer
implicit none
integer im,km,nq,i,k,iq
integer,allocatable::kord(:)
real q_min
logical fill
real,allocatable::pe1(:,:),pe2(:,:),q1(:,:,:,:),dp2(:,:)
read(*,*) im,km,nq,q_min,fill
allocate(pe1(im,km+1),pe2(im,km+1),q1(im,1,km,nq),dp2(im,km),kord(nq))
read(*,*) kord
read(*,*) pe1
read(*,*) pe2
read(*,*) q1
read(*,*) dp2
call mapn_tracer(nq,km,pe1,pe2,q1,dp2,kord,1,1,im,1,im,1,1,q_min,fill)
do iq=1,nq
do k=1,km
do i=1,im
write(*,'(ES26.17E3)') q1(i,1,k,iq)
enddo
enddo
enddo
end program
"""


def build(directory: Path, *, precision: str, compiler: str = "gfortran") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    source = extract()
    (directory / "reference.F90").write_text(source)
    (directory / "driver.f90").write_text(DRIVER)
    flags = [
        "-O2", "-cpp", "-ffree-line-length-none", "-fcheck=all",
        "-fno-fast-math", "-ffp-contract=off",
    ]
    if precision == "float64":
        flags += ["-fdefault-real-8", "-fdefault-double-8"]
    elif precision != "float32":
        raise ValueError("Unsupported precision")
    command = [compiler, *flags, "reference.F90", "driver.f90", "-o", "reference"]
    result = subprocess.run(
        command, cwd=directory, capture_output=True, text=True, timeout=60,
    )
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
    pe2 = np.asarray(case["pe2"], dtype=precision)
    q1 = np.asarray(case["q1"], dtype=precision)
    dp2 = np.asarray(case["dp2"], dtype=precision)
    kord = np.asarray(case["kord"], dtype="int32")
    if q1.ndim != 3 or min(q1.shape) < 1:
        raise ValueError("Expected q1(im,km,nq)")
    im, km, nq = q1.shape
    if (pe1.shape != (im, km + 1) or pe2.shape != (im, km + 1)
            or dp2.shape != (im, km) or kord.shape != (nq,)):
        raise ValueError("Incompatible remapping arrays")
    if not all(np.isfinite(x).all() for x in (pe1, pe2, q1, dp2)):
        raise ValueError("Finite remapping inputs required")
    logical = ".true." if case["fill"] else ".false."
    data = f"{im} {km} {nq} {case['q_min']} {logical}\n"
    data += " ".join(map(str, kord)) + "\n"
    for array in (pe1, pe2, q1, dp2):
        data += " ".join(map(str, array.ravel(order="F"))) + "\n"
    result = subprocess.run(
        [str(Path(executable).resolve())], input=data, text=True,
        capture_output=True, timeout=10, check=True,
    )
    return np.asarray(
        [float(value) for value in result.stdout.split()], dtype=precision,
    ).reshape((im, km, nq), order="F")
