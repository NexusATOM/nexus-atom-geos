"""Reproducible extraction of unchanged upstream routine bodies, plus I/O driver."""

import hashlib
import json
import re
import subprocess
from pathlib import Path

DATA = Path(__file__).with_name("upstream")
REVISION = "019ce53fa646442ba026a3ebc3512709a6f04612"


def verified_source():
    data = (DATA / "tp_core.F90").read_bytes()
    manifest = json.loads((DATA / "provenance.json").read_text())
    if hashlib.sha256(data).hexdigest() != manifest["sha256"]:
        raise ValueError("Pinned upstream source hash mismatch")
    return data.decode()


def extract(source):
    original = verified_source()
    if source != original:
        raise ValueError("Only the pinned upstream source is qualified")
    constants = source[source.index(" real, parameter:: ppm_fac") : source.index("\ncontains")]
    routines = []
    for name in ("xppm", "yppm", "pert_ppm"):
        match = re.search(
            rf"^ subroutine {name}\(.*?^ end subroutine {name}\s*$", source, re.M | re.S
        )
        if not match:
            raise ValueError(f"Missing exact routine {name}")
        routines.append(match.group(0))
    return (
        "module ppm_reference\nimplicit none\n"
        + constants
        + "\ncontains\n"
        + "\n".join(routines)
        + "\nend module\n"
    )


DRIVER = """program reference
use ppm_reference
implicit none
integer :: n,m,axis,ord,grid,i,j
logical :: nested
real :: lim
real, allocatable :: q(:,:),c(:,:),d(:,:),f(:,:)
read(*,*) n,m,axis,ord,nested,grid,lim
if(axis==0) then
allocate(q(-2:n+3,1:m),d(-2:n+3,1:m),c(1:n+1,1:m),f(1:n+1,1:m))
else
allocate(q(1:m,-2:n+3),d(1:m,-2:n+3),c(1:m,1:n+1),f(1:m,1:n+1))
endif
read(*,*) q
read(*,*) c
read(*,*) d
if(axis==0) then
call xppm(f,q,c,ord,1,n,-2,n+3,1,m,1,m,n+1,n+1,d,nested,grid,lim)
else
call yppm(f,q,c,ord,1,m,1,m,1,n,-2,n+3,n+1,n+1,d,nested,grid,lim)
endif
do j=1,size(f,2)
do i=1,size(f,1)
write(*,'(ES26.17E3)') f(i,j)
enddo
enddo
end program
"""


def build(directory, source=None, compiler="gfortran", precision="float64"):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "reference.F90").write_text(
        extract(source if source is not None else verified_source())
    )
    (directory / "driver.f90").write_text(DRIVER)
    flags = [
        "-O2",
        "-cpp",
        "-ffree-line-length-none",
        "-fcheck=all",
        "-fno-fast-math",
        "-ffp-contract=off",
    ]
    if precision == "float64":
        flags += ["-fdefault-real-8", "-fdefault-double-8"]
    elif precision != "float32":
        raise ValueError("Unsupported precision")
    command = [compiler, *flags, "reference.F90", "driver.f90", "-o", "reference"]
    proc = subprocess.run(command, cwd=directory, text=True, capture_output=True, timeout=60)
    (directory / "build.json").write_text(
        json.dumps(
            {
                "argv": command,
                "returncode": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
            }
        )
    )
    proc.check_returncode()
    return directory / "reference"


def run(executable, case):
    import numpy as np

    q, c, d = (np.asarray(case[k], dtype=case["precision"]) for k in ("q", "c", "spacing"))
    axis = case["axis"]
    n = q.shape[axis] - 6
    m = q.shape[1 - axis]
    header = f"{n} {m} {axis} {case['order']} {'T' if case['nested'] else 'F'} {case['grid_type']} {case['lim_fac']}\n"
    data = header + "\n".join(" ".join(map(str, a.ravel(order="F"))) for a in (q, c, d)) + "\n"
    proc = subprocess.run(
        [str(executable.resolve())],
        input=data,
        text=True,
        capture_output=True,
        timeout=10,
        check=True,
    )
    return np.array([float(x) for x in proc.stdout.split()], dtype=q.dtype).reshape(
        c.shape, order="F"
    )
