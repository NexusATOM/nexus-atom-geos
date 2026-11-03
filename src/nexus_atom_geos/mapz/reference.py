"""Pinned FV3 vertical PPM source and independently compiled reference."""

import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

DATA = Path(__file__).with_name("upstream")


def verified_source() -> str:
    raw = (DATA / "fv_mapz.F90").read_bytes()
    expected = json.loads((DATA / "provenance.json").read_text())["sha256"]
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Pinned fv_mapz source hash mismatch")
    return raw.decode()


def routine(name: str) -> str:
    if name not in {"ppm_profile", "ppm_limiters", "cs_profile", "cs_limiters"}:
        raise ValueError("Routine is not in the qualified reference scope")
    match = re.search(
        rf"^ subroutine {name}\(.*?^ end subroutine {name}\s*$",
        verified_source(),
        re.M | re.S,
    )
    if match is None:
        raise ValueError(f"Missing source routine: {name}")
    return match.group(0)


def extract(task: str = "ppm_profile") -> str:
    if task == "ppm_profile":
        names = ("ppm_profile", "ppm_limiters")
        stub = ""
    elif task == "cs_profile":
        names = ("cs_profile", "cs_limiters")
        # This aborts if invoked. The qualified study excludes iv=-2, whose
        # optional surface argument requires the external model error service.
        stub = "subroutine mpp_error(code,message)\ninteger::code\ncharacter(*)::message\nerror stop 'Out-of-scope mpp_error call'\nend subroutine\n"
    else:
        raise ValueError("Unknown mapz task")
    license_header = verified_source().split("module fv_mapz_mod", 1)[0]
    return (
        license_header
        + "module qualified_mapz\nimplicit none\n"
        "real, parameter :: r12 = 1./12.\ninteger, parameter :: FATAL=1\ncontains\n"
        + "\n".join(routine(name) for name in names)
        + "\n"
        + stub
        + "\nend module qualified_mapz\n"
    )


DRIVER = """program reference
use qualified_mapz
implicit none
integer im,km,iv,kord,c,i,k
real,allocatable::a4(:,:,:),delp(:,:)
read(*,*) im,km,iv,kord
allocate(a4(4,im,km),delp(im,km))
read(*,*) a4
read(*,*) delp
call TASK(a4,delp,km,1,im,iv,kord)
do k=1,km
do i=1,im
do c=1,4
write(*,'(ES26.17E3)') a4(c,i,k)
enddo
enddo
enddo
end program
"""


def build(directory: Path, *, precision: str, task: str = "ppm_profile", compiler: str = "gfortran") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "reference.F90").write_text(extract(task))
    (directory / "driver.f90").write_text(DRIVER.replace("TASK", task))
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
    }, indent=2))
    result.check_returncode()
    return directory / "reference"


def run(executable: Path, case: dict) -> np.ndarray:
    a4 = np.asarray(case["a4"], dtype=case["precision"])
    delp = np.asarray(case["delp"], dtype=case["precision"])
    if a4.ndim != 3 or a4.shape[0] != 4 or delp.shape != a4.shape[1:]:
        raise ValueError("Expected a4(4,im,km) and delp(im,km)")
    _, im, km = a4.shape
    header = f"{im} {km} {case['iv']} {case['kord']}\n"
    data = header + " ".join(map(str, a4.ravel(order="F"))) + "\n"
    data += " ".join(map(str, delp.ravel(order="F"))) + "\n"
    result = subprocess.run(
        [str(Path(executable).resolve())], input=data, text=True,
        capture_output=True, timeout=10, check=True,
    )
    return np.asarray([float(v) for v in result.stdout.split()], dtype=a4.dtype).reshape(
        a4.shape, order="F"
    )
