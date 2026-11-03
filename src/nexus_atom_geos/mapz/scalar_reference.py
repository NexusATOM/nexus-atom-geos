"""Independent compiled-Fortran reference for GEOS scalar_profile transfer."""

import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from . import reference


def routine() -> str:
    source = reference.verified_source()
    match = re.search(
        r"^ subroutine scalar_profile\(.*?^ end subroutine scalar_profile\s*$",
        source, re.M | re.S,
    )
    if match is None:
        raise ValueError("Pinned scalar_profile routine missing")
    return match.group(0)


def extract() -> str:
    source = reference.verified_source()
    header = source.split("module fv_mapz_mod", 1)[0]
    stub = (
        "subroutine mpp_error(code,message)\ninteger::code\ncharacter(*)::message\n"
        "error stop 'Out-of-scope mpp_error call'\nend subroutine\n"
    )
    return (
        header + "module qualified_scalar_profile\nimplicit none\n"
        "real, parameter :: r12 = 1./12.\ninteger, parameter :: FATAL=1\ncontains\n"
        + routine() + "\n" + reference.routine("cs_limiters") + "\n"
        + stub + "\nend module qualified_scalar_profile\n"
    )


DRIVER = """program reference
use qualified_scalar_profile
implicit none
integer im,km,iv,kord,c,i,k
real qmin
real,allocatable::a4(:,:,:),delp(:,:)
read(*,*) im,km,iv,kord,qmin
allocate(a4(4,im,km),delp(im,km))
read(*,*) a4
read(*,*) delp
call scalar_profile(a4,delp,km,1,im,iv,kord,qmin)
do k=1,km
do i=1,im
do c=1,4
write(*,'(ES26.17E3)') a4(c,i,k)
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
    a4 = np.asarray(case["a4"], dtype=case["precision"])
    delp = np.asarray(case["delp"], dtype=case["precision"])
    if a4.ndim != 3 or a4.shape[0] != 4 or delp.shape != a4.shape[1:]:
        raise ValueError("Expected a4(4,im,km) and delp(im,km)")
    _, im, km = a4.shape
    data = f"{im} {km} {case['iv']} {case['kord']} {case['qmin']}\n"
    data += " ".join(map(str, a4.ravel(order="F"))) + "\n"
    data += " ".join(map(str, delp.ravel(order="F"))) + "\n"
    result = subprocess.run(
        [str(Path(executable).resolve())], input=data, text=True,
        capture_output=True, timeout=10, check=True,
    )
    return np.asarray([float(v) for v in result.stdout.split()], dtype=a4.dtype).reshape(
        a4.shape, order="F"
    )
