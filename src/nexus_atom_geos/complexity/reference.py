"""Exact upstream routine extraction and qualified Fortran reference drivers."""

import json
import re
import subprocess
from pathlib import Path

import numpy as np

from ..fillz import reference as fillz
from ..ppm import reference as ppm

TASKS = ("pert_ppm", "fill_gfs", "fv_tp_2d")


def verified_source(task):
    if task not in TASKS:
        raise ValueError("Unknown task")
    return fillz.verified_source() if task == "fill_gfs" else ppm.verified_source()


def source_path(task):
    return fillz.DATA / "fv_fill.F90" if task == "fill_gfs" else ppm.DATA / "tp_core.F90"


def routine(source, name):
    match = re.search(rf"^ subroutine {name}\(.*?^ end subroutine {name}\s*$", source, re.M | re.S)
    if match is None:
        raise ValueError("Missing original routine " + name)
    return match.group(0)


TYPES = """
integer, parameter :: ng=3
type fv_grid_bounds_type
integer :: is,ie,js,je,isd,ied,jsd,jed
end type
type fv_grid_type
logical :: nested,sw_corner,se_corner,nw_corner,ne_corner
integer :: grid_type
real :: da_min
real,allocatable :: dxa(:,:),dya(:,:),area(:,:)
end type
"""
# This is an unreachable dependency in the declared no-damping scope. Fail closed.
DAMPING_GUARD = """
subroutine deln_flux(nord,is,ie,js,je,npx,npy,damp,q,fx,fy,gridstruct,bd,mass)
type(fv_grid_bounds_type),intent(in)::bd
type(fv_grid_type),intent(in)::gridstruct
integer,intent(in)::nord,is,ie,js,je,npx,npy
real,intent(in)::damp,q(bd%isd:bd%ied,bd%jsd:bd%jed)
real,intent(inout)::fx(is:ie+1,js:je),fy(is:ie,js:je+1)
real,optional,intent(in)::mass(bd%isd:bd%ied,bd%jsd:bd%jed)
error stop 'Damping is outside the qualified experiment scope'
end subroutine
"""


def extract(task):
    source = verified_source(task)
    declarations = "integer,parameter::kind_phys=kind(1.0)\n" if task == "fill_gfs" else ""
    names = [task]
    if task == "fv_tp_2d":
        declarations = (
            TYPES + source[source.index(" real, parameter:: ppm_fac") : source.index("\ncontains")]
        )
        names += ["copy_corners", "xppm", "yppm", "pert_ppm"]
    return (
        "module qualified_reference\nimplicit none\n"
        + declarations
        + "\ncontains\n"
        + "\n".join(routine(source, name) for name in names)
        + (DAMPING_GUARD if task == "fv_tp_2d" else "")
        + "\nend module\n"
    )


DRIVERS = {
    "pert_ppm": """program reference
use qualified_reference
implicit none
integer n,iv,i
real,allocatable::a0(:),al(:),ar(:)
read(*,*) n,iv
allocate(a0(n),al(n),ar(n))
read(*,*) a0
read(*,*) al
read(*,*) ar
call pert_ppm(n,a0,al,ar,iv)
do i=1,n
write(*,'(ES26.17E3)') al(i)
enddo
do i=1,n
write(*,'(ES26.17E3)') ar(i)
enddo
end program
""",
    "fill_gfs": """program reference
use qualified_reference
implicit none
integer im,km,i,k
real qmin
real,allocatable::q(:,:),pe(:,:)
read(*,*) im,km,qmin
allocate(q(im,km),pe(im,km+1))
read(*,*) q
read(*,*) pe
call fill_gfs(im,km,pe,q,qmin)
do k=1,km
do i=1,im
write(*,'(ES26.17E3)') q(i,k)
enddo
enddo
end program
""",
    "fv_tp_2d": """program reference
use qualified_reference
implicit none
integer n,m,hord,i,j,mass_mode
real cx,cy,scale
real,allocatable::q(:,:),crx(:,:),cry(:,:),xfx(:,:),yfx(:,:),rx(:,:),ry(:,:),fx(:,:),fy(:,:),mx(:,:),my(:,:)
type(fv_grid_bounds_type)::bd
type(fv_grid_type)::g
read(*,*) n,m,hord,cx,cy,mass_mode,scale
bd=fv_grid_bounds_type(1,n,1,m,-2,n+3,-2,m+3)
g%nested=.true.
g%grid_type=3
g%sw_corner=.false.
g%se_corner=.false.
g%nw_corner=.false.
g%ne_corner=.false.
g%da_min=1.
allocate(q(-2:n+3,-2:m+3),g%dxa(-2:n+3,-2:m+3),g%dya(-2:n+3,-2:m+3),g%area(-2:n+3,-2:m+3))
allocate(crx(1:n+1,-2:m+3),xfx(1:n+1,-2:m+3),cry(-2:n+3,1:m+1),yfx(-2:n+3,1:m+1))
allocate(rx(1:n,-2:m+3),ry(-2:n+3,1:m),fx(1:n+1,1:m),fy(1:n,1:m+1),mx(1:n+1,1:m),my(1:n,1:m+1))
read(*,*) q
g%dxa=1.
g%dya=1.
g%area=1.
crx=cx
cry=cy
xfx=cx
yfx=cy
rx=1.
ry=1.
mx=cx*scale
my=cy*scale
if(mass_mode==1) then
call fv_tp_2d(q,crx,cry,n+1,m+1,hord,fx,fy,xfx,yfx,g,bd,rx,ry,1.5,mfx=mx,mfy=my)
else
call fv_tp_2d(q,crx,cry,n+1,m+1,hord,fx,fy,xfx,yfx,g,bd,rx,ry,1.5)
endif
! Explicit C-order flattened flux interface.
do i=1,n+1
do j=1,m
write(*,'(ES26.17E3)') fx(i,j)
enddo
enddo
do i=1,n
do j=1,m+1
write(*,'(ES26.17E3)') fy(i,j)
enddo
enddo
end program
""",
}


def build(directory, *, task, precision="float64", compiler="gfortran"):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "reference.F90").write_text(extract(task))
    (directory / "driver.f90").write_text(DRIVERS[task])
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
            dict(argv=command, returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
        )
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    return directory / "reference"


def run(executable, case):
    task, dtype = case["task"], case["precision"]
    if task == "pert_ppm":
        arrays = [np.asarray(case[k], dtype=dtype) for k in ("a0", "al", "ar")]
        header = f"{len(arrays[0])} {case['iv']}\n"
        shape = (2, len(arrays[0]))
        order = "C"
    elif task == "fill_gfs":
        arrays = [np.asarray(case[k], dtype=dtype) for k in ("q", "pe")]
        im, km = arrays[0].shape
        header = f"{im} {km} {case['q_min']}\n"
        shape = (im, km)
        order = "F"
    else:
        arrays = [np.asarray(case["q"], dtype=dtype)]
        n, m = (s - 6 for s in arrays[0].shape)
        header = f"{n} {m} {case['order']} {case['cx']} {case['cy']} {int(case['mass_mode'])} {case['mass_scale']}\n"
        shape = ((n + 1) * m + n * (m + 1),)
        order = "C"
    data = header + "\n".join(" ".join(map(str, a.ravel(order="F"))) for a in arrays) + "\n"
    proc = subprocess.run(
        [str(Path(executable).resolve())],
        input=data,
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    )
    return np.asarray([float(v) for v in proc.stdout.split()], dtype=dtype).reshape(
        shape, order=order
    )
