"""Pinned Fortran oracles for three previously untested GEOS entry points."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from ..mapz import reference as mapz
from ..ppm import reference as ppm

TASKS = ("ppm_limiters", "steepz", "copy_corners")


def source_path(task: str) -> Path:
    if task not in TASKS:
        raise ValueError("Unknown new-transfer task")
    return (mapz.DATA / "fv_mapz.F90") if task != "copy_corners" else (
        ppm.DATA / "tp_core.F90"
    )


def verified_source(task: str) -> str:
    return mapz.verified_source() if task != "copy_corners" else ppm.verified_source()


def routine(task: str) -> str:
    match = re.search(
        rf"^ subroutine {task}\(.*?^ end subroutine {task}\s*$",
        verified_source(task), re.M | re.S,
    )
    if match is None:
        raise ValueError("Pinned GEOS routine missing")
    return match.group(0)


def extract(task: str) -> str:
    if task == "ppm_limiters":
        declarations = "real, parameter :: r12=1./12.\n"
    elif task == "copy_corners":
        declarations = (
            "integer, parameter :: ng=3\n"
            "type fv_grid_bounds_type\n"
            "integer :: is,ie,js,je,isd,ied,jsd,jed\n"
            "end type\n"
        )
    elif task == "steepz":
        declarations = ""
    else:
        raise ValueError("Unknown new-transfer task")
    return (
        "module qualified_new_transfer\nimplicit none\n"
        + declarations + "contains\n" + routine(task)
        + "\nend module qualified_new_transfer\n"
    )


DRIVERS = {
    "ppm_limiters": """program oracle
use qualified_new_transfer
implicit none
integer n,lmt,i,c
real,allocatable::dm(:),a4(:,:)
read(*,*) n,lmt
allocate(dm(n),a4(4,n))
read(*,*) dm
read(*,*) a4
call ppm_limiters(dm,a4,n,lmt)
do i=1,n
do c=1,4
write(*,'(ES26.17E3)') a4(c,i)
enddo
enddo
end program
""",
    "steepz": """program oracle
use qualified_new_transfer
implicit none
integer im,km,i,k,c
real,allocatable::a4(:,:,:),df2(:,:),dm(:,:),dq(:,:),dp(:,:),d4(:,:)
read(*,*) im,km
allocate(a4(4,im,km),df2(im,km),dm(im,km),dq(im,km),dp(im,km),d4(im,km))
read(*,*) a4
read(*,*) df2
read(*,*) dm
read(*,*) dq
read(*,*) dp
read(*,*) d4
call steepz(1,im,km,a4,df2,dm,dq,dp,d4)
do k=1,km
do i=1,im
do c=1,4
write(*,'(ES26.17E3)') a4(c,i,k)
enddo
enddo
enddo
end program
""",
    "copy_corners": """program oracle
use qualified_new_transfer
implicit none
integer n,dir,sw,se,nw,ne,i,j
real,allocatable::q(:,:)
type(fv_grid_bounds_type)::bd
read(*,*) n,dir,sw,se,nw,ne
bd=fv_grid_bounds_type(1,n,1,n,-2,n+3,-2,n+3)
allocate(q(-2:n+3,-2:n+3))
read(*,*) q
call copy_corners(q,n+1,n+1,dir,.false.,bd,sw/=0,se/=0,nw/=0,ne/=0)
do j=-2,n+3
do i=-2,n+3
write(*,'(ES26.17E3)') q(i,j)
enddo
enddo
end program
""",
}


def build(directory: Path, *, task: str, precision: str,
          compiler="gfortran") -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    source = extract(task)
    (directory / "reference.F90").write_text(source)
    (directory / "driver.f90").write_text(DRIVERS[task])
    flags = ["-O2", "-cpp", "-ffree-line-length-none", "-fcheck=all",
             "-fno-fast-math", "-ffp-contract=off"]
    if precision == "float64":
        flags += ["-fdefault-real-8", "-fdefault-double-8"]
    elif precision != "float32":
        raise ValueError("Unsupported precision")
    argv = [compiler, *flags, "reference.F90", "driver.f90", "-o", "reference"]
    result = subprocess.run(argv, cwd=directory, capture_output=True,
                            text=True, timeout=60)
    (directory / "build.json").write_text(json.dumps({
        "argv": argv, "returncode": result.returncode,
        "stdout": result.stdout, "stderr": result.stderr,
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
    }, indent=2))
    result.check_returncode()
    return directory / "reference"


def run(executable: Path, case: dict) -> np.ndarray:
    task, precision = case["task"], case["precision"]
    if task == "ppm_limiters":
        dm = np.asarray(case["dm"], dtype=precision)
        a4 = np.asarray(case["a4"], dtype=precision)
        header = f"{len(dm)} {case['lmt']}\n"
        arrays, shape = (dm, a4), a4.shape
    elif task == "steepz":
        a4 = np.asarray(case["a4"], dtype=precision)
        header = f"{a4.shape[1]} {a4.shape[2]}\n"
        arrays = tuple(np.asarray(case[name], dtype=precision) for name in
                       ("a4", "df2", "dm", "dq", "dp", "d4"))
        shape = a4.shape
    elif task == "copy_corners":
        q = np.asarray(case["q"], dtype=precision)
        n = q.shape[0] - 6
        sw, se, nw, ne = (int(value) for value in case["corners"])
        header = f"{n} {case['direction']} {sw} {se} {nw} {ne}\n"
        arrays, shape = (q,), q.shape
    else:
        raise ValueError("Unknown new-transfer task")
    data = header + "\n".join(
        " ".join(map(str, array.ravel(order="F"))) for array in arrays
    ) + "\n"
    result = subprocess.run([str(Path(executable).resolve())], input=data,
                            text=True, capture_output=True, timeout=20, check=True)
    values = np.fromstring(result.stdout, sep=" ", dtype=precision)
    if values.size != int(np.prod(shape)):
        raise ValueError("Fortran oracle returned wrong output size")
    return values.reshape(shape, order="F")
