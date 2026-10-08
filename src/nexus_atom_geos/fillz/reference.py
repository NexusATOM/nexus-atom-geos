"""Pinned original fillz reference, independent of any target implementation."""

import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

DATA = Path(__file__).with_name("upstream")


def verified_source():
    data = (DATA / "fv_fill.F90").read_bytes()
    if (
        hashlib.sha256(data).hexdigest()
        != json.loads((DATA / "provenance.json").read_text())["sha256"]
    ):
        raise ValueError("Pinned fillz source hash mismatch")
    return data.decode()


def extract(source):
    if source != verified_source():
        raise ValueError("Unqualified fillz source revision")
    body = re.search(r"^ subroutine fillz\(.*?^ end subroutine fillz\s*$", source, re.M | re.S)
    if body is None:
        raise ValueError("Missing original fillz routine")
    return "module fillz_reference\nimplicit none\ncontains\n" + body.group(0) + "\nend module\n"


DRIVER = """program reference
use fillz_reference
implicit none
integer im,km,nq,i,k,ic
real,allocatable::q(:,:,:),dp(:,:)
read(*,*) im,km,nq
allocate(q(im,km,nq),dp(im,km))
read(*,*) q
read(*,*) dp
call fillz(im,km,nq,q,dp)
do ic=1,nq
do k=1,km
do i=1,im
write(*,'(ES26.17E3)') q(i,k,ic)
enddo
enddo
enddo
end program
"""


def build(directory, *, precision="float64", compiler="gfortran"):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "reference.F90").write_text(extract(verified_source()))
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
    result = subprocess.run(command, cwd=directory, capture_output=True, text=True, timeout=60)
    (directory / "build.json").write_text(
        json.dumps(
            dict(
                argv=command,
                returncode=result.returncode,
                stdout=result.stdout,
                stderr=result.stderr,
            )
        )
    )
    result.check_returncode()
    return directory / "reference"


def run(executable, case):
    q = np.asarray(case["q"], dtype=case["precision"])
    dp = np.asarray(case["dp"], dtype=q.dtype)
    if q.ndim != 3 or q.shape[1] < 2 or dp.shape != q.shape[:2] or min(q.shape) < 1:
        raise ValueError("Invalid fillz input shape")
    if not np.isfinite(q).all() or not np.isfinite(dp).all() or not (dp > 0).all():
        raise ValueError("Finite inputs and positive thickness required")
    data = (
        " ".join(map(str, q.shape))
        + "\n"
        + "\n".join(" ".join(map(str, a.ravel(order="F"))) for a in (q, dp))
        + "\n"
    )
    proc = subprocess.run(
        [str(executable.resolve())],
        input=data,
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    return np.asarray([float(v) for v in proc.stdout.split()], dtype=q.dtype).reshape(
        q.shape, order="F"
    )
