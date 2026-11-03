"""Compile the pinned original fill2D with a qualified, no-op halo stub.

Scope: one tile, nested=true, all four tile boundaries global, one-cell
prepopulated periodic halos. The source calls mpp_update_domains after filling
qt across the entire one-cell halo; in this scope that call is a no-op.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from ..fillz.reference import DATA, verified_source


def routine() -> str:
    source = verified_source()
    match = re.search(r"^ subroutine fill2D\(.*?^ end subroutine fill2D\s*$", source, re.M | re.S)
    if match is None:
        raise ValueError("Pinned fill2D entry point missing")
    return match.group(0)


def extract() -> str:
    return (
        "module qualified_fill2d_reference\nimplicit none\n"
        "type domain2D\ninteger :: unused\nend type\ncontains\n"
        "subroutine mpp_update_domains(qt,domain,whalo,ehalo,shalo,nhalo)\n"
        "real,intent(inout):: qt(:,:,:)\n"
        "type(domain2D),intent(inout):: domain\n"
        "integer,intent(in):: whalo,ehalo,shalo,nhalo\n"
        "if (size(qt,1)<3 .or. size(qt,2)<3) error stop 'missing halo'\n"
        "end subroutine mpp_update_domains\n"
        + routine()
        + "\nend module qualified_fill2d_reference\n"
    )


DRIVER = """program reference
use qualified_fill2d_reference
implicit none
integer n,m,km,i,j,k
type(domain2D) domain
real,allocatable :: q(:,:,:),delp(:,:,:),area(:,:)
read(*,*) n,m,km
allocate(q(0:n+1,0:m+1,km),delp(0:n+1,0:m+1,km),area(0:n+1,0:m+1))
read(*,*) q
read(*,*) delp
read(*,*) area
call fill2D(1,n,1,m,1,km,q,delp,area,domain,.true.,n+1,m+1)
do k=1,km
do j=0,m+1
do i=0,n+1
write(*,'(ES26.17E3)') q(i,j,k)
enddo
enddo
enddo
end program
"""


def build(directory: Path, *, precision="float64", compiler="gfortran") -> Path:
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "reference.F90").write_text(extract())
    (directory / "driver.f90").write_text(DRIVER)
    flags = ["-O2", "-cpp", "-ffree-line-length-none", "-fcheck=all", "-fno-fast-math", "-ffp-contract=off"]
    if precision == "float64":
        flags += ["-fdefault-real-8", "-fdefault-double-8"]
    elif precision != "float32":
        raise ValueError("Unsupported precision")
    argv = [compiler, *flags, "reference.F90", "driver.f90", "-o", "reference"]
    result = subprocess.run(argv, cwd=directory, capture_output=True, text=True, timeout=60)
    (directory / "build.json").write_text(json.dumps({"argv": argv, "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}))
    result.check_returncode()
    return directory / "reference"


def run(binary: Path, case: dict) -> np.ndarray:
    q = np.asarray(case["q"], dtype=case["precision"])
    delp = np.asarray(case["delp"], dtype=case["precision"])
    area = np.asarray(case["area"], dtype=case["precision"])
    n,m,km = q.shape[0]-2,q.shape[1]-2,q.shape[2]
    records = [f"{n} {m} {km}"]
    for array in (q, delp, area):
        records.append(" ".join(str(float(x)) for x in array.ravel(order="F")))
    result = subprocess.run([str(binary)], input="\n".join(records) + "\n", text=True, capture_output=True, timeout=30)
    result.check_returncode()
    output = np.fromstring(result.stdout, sep=" ", dtype="float64")
    if output.size != q.size:
        raise ValueError("Fortran fill2D result has wrong length")
    return output.reshape(q.shape, order="F")


def provenance() -> dict:
    record = json.loads((DATA / "provenance.json").read_text())
    if hashlib.sha256(verified_source().encode()).hexdigest() != record["sha256"]:
        raise ValueError("Pinned source digest mismatch")
    return record
