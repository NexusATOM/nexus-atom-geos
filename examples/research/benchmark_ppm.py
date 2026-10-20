"""Compare resident-input PPM Fortran and JAX after numerical qualification.

Run only on operator-inspected candidates. Each JAX candidate runs in the same
macOS sandbox used by the evaluator. This experiment excludes compilation and
process launch from timed kernel samples; those costs are reported separately.
"""

import argparse
import asyncio
import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
from nexus_atom_hpc.sandbox import candidate_sandbox, native_python

from nexus_atom_geos.ppm.reference import extract, verified_source
from nexus_atom_geos.ppm.validation import _cases

FORTRAN_DRIVER = """program benchmark
use ppm_reference
use iso_fortran_env, only: int64
implicit none
integer :: n,m,axis,ord,grid,i,j,reps,r,warm
logical :: nested
real :: lim
real, allocatable :: q(:,:),c(:,:),d(:,:),f(:,:)
integer(int64) :: t0,t1,rate
read(*,*) n,m,axis,ord,nested,grid,lim,reps,warm
if(axis==0) then
 allocate(q(-2:n+3,1:m),d(-2:n+3,1:m),c(1:n+1,1:m),f(1:n+1,1:m))
else
 allocate(q(1:m,-2:n+3),d(1:m,-2:n+3),c(1:m,1:n+1),f(1:m,1:n+1))
endif
read(*,*) q
read(*,*) c
read(*,*) d
do r=1,warm
 if(axis==0) then
  call xppm(f,q,c,ord,1,n,-2,n+3,1,m,1,m,n+1,n+1,d,nested,grid,lim)
 else
  call yppm(f,q,c,ord,1,m,1,m,1,n,-2,n+3,n+1,n+1,d,nested,grid,lim)
 endif
enddo
call system_clock(t0,rate)
do r=1,reps
 if(axis==0) then
  call xppm(f,q,c,ord,1,n,-2,n+3,1,m,1,m,n+1,n+1,d,nested,grid,lim)
 else
  call yppm(f,q,c,ord,1,m,1,m,1,n,-2,n+3,n+1,n+1,d,nested,grid,lim)
 endif
enddo
call system_clock(t1)
write(*,'(ES24.16E3)') real(t1-t0,kind=8)/real(rate,kind=8)/reps
write(*,'(ES24.16E3)') sum(f)
end program
"""

JAX_DRIVER = """import importlib.util, json, statistics, sys, time
from pathlib import Path
sys.path.insert(0, SITE_PACKAGES)
import jax
import numpy as np
jax.config.update('jax_enable_x64', True)
spec = importlib.util.spec_from_file_location('candidate', Path('candidate.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
if not callable(getattr(module, 'compute', None)):
    raise ValueError('Candidate lacks the registered resident-input compute entrypoint')
rows = []
for case in json.loads(Path('cases.json').read_text()):
    values = [jax.device_put(np.asarray(case[k], dtype=case['precision'])) for k in ('q','c','spacing')]
    for value in values: value.block_until_ready()
    kwargs = {k: case[k] for k in ('axis','order','nested','grid_type','lim_fac')}
    start = time.perf_counter()
    first = module.compute(*values, **kwargs)
    first.block_until_ready()
    first_seconds = time.perf_counter()-start
    for _ in range(3): module.compute(*values, **kwargs).block_until_ready()
    samples = []
    for _ in range(10):
        start = time.perf_counter()
        result = module.compute(*values, **kwargs)
        result.block_until_ready()
        samples.append(time.perf_counter()-start)
    rows.append({'id':case['id'],'first_seconds':first_seconds,
                 'resident_seconds':samples,'checksum':float(np.asarray(result).sum())})
print(json.dumps({'jax':jax.__version__,'device':str(jax.devices()[0]),'rows':rows}, allow_nan=False))
"""


def cases():
    for n, m in ((32, 8), (64, 16)):
        for case in _cases(n, m, quick=True, seed=20261017):
            if case["nested"] and case["order"] == 9 and case["field"] == "smooth":
                yield case


def fortran_samples(directory: Path, selected: list[dict]):
    source = extract(verified_source())
    directory.mkdir()
    binaries = {}
    build_records = {}
    for precision in ("float32", "float64"):
        build = directory / precision
        build.mkdir()
        (build / "reference.F90").write_text(source)
        (build / "benchmark.f90").write_text(FORTRAN_DRIVER)
        flags = ["-O3", "-cpp", "-ffree-line-length-none", "-fno-fast-math", "-ffp-contract=off"]
        if precision == "float64":
            flags += ["-fdefault-real-8", "-fdefault-double-8"]
        command = ["gfortran", *flags, "reference.F90", "benchmark.f90", "-o", "benchmark"]
        subprocess.run(command, cwd=build, check=True, capture_output=True, text=True)
        binaries[precision] = build / "benchmark"
        build_records[precision] = command
    rows = []
    for case in selected:
        q, c, d = (np.asarray(case[key], dtype=case["precision"]) for key in ("q", "c", "spacing"))
        axis = case["axis"]
        n, m = q.shape[axis] - 6, q.shape[1 - axis]
        header = f"{n} {m} {axis} {case['order']} {'T' if case['nested'] else 'F'} {case['grid_type']} {case['lim_fac']} 1000 3\n"
        data = header + "\n".join(" ".join(map(str, a.ravel(order="F"))) for a in (q, c, d)) + "\n"
        samples, checksum = [], None
        for _ in range(10):
            run = subprocess.run(
                [str(binaries[case["precision"]])],
                input=data,
                text=True,
                capture_output=True,
                check=True,
                timeout=60,
            )
            seconds, value = map(float, run.stdout.split())
            samples.append(seconds)
            checksum = value
        rows.append({"id": case["id"], "resident_seconds": samples, "checksum": checksum})
    return rows, build_records


async def jax_samples(
    directory: Path, label: str, candidate: Path, selected: list[dict], site: Path
):
    destination = directory / label
    destination.mkdir()
    (destination / "candidate.py").write_bytes(candidate.read_bytes())
    (destination / "cases.json").write_text(json.dumps(selected, allow_nan=False))
    (destination / "driver.py").write_text(
        JAX_DRIVER.replace("SITE_PACKAGES", repr(str(site.resolve())))
    )
    base = Path(sys.base_prefix).resolve()
    interpreter = native_python()
    packages = (
        "jax",
        "jaxlib",
        "numpy",
        "scipy",
        "ml_dtypes",
        "opt_einsum",
        "pygments",
        "numpy.libs",
        "scipy.libs",
        "ml_dtypes.libs",
    )
    roots = (base, *(site / name for name in packages if (site / name).is_dir()))
    sandbox = candidate_sandbox(
        interpreter,
        roots,
        destination,
        import_directories=(site,),
        protected_paths=(directory / "fortran",),
    )
    out, err = await sandbox.run(destination / "driver.py", timeout=300, max_bytes=1_000_000)
    (destination / "stdout.json").write_bytes(out)
    (destination / "stderr.txt").write_bytes(err)
    return json.loads(out)


async def main(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    selected = list(cases())
    (output / "case-manifest.json").write_text(json.dumps(selected, allow_nan=False))
    fortran, builds = fortran_samples(output / "fortran", selected)
    jax_results = {}
    for label, candidate in (("baseline", args.baseline), ("final", args.final)):
        jax_results[label] = await jax_samples(
            output, label, candidate, selected, args.site_packages
        )
    rows = []
    for case, reference in zip(selected, fortran, strict=True):
        row = {
            "id": case["id"],
            "fortran_median_seconds": statistics.median(reference["resident_seconds"]),
            "jax": {},
        }
        for label, result in jax_results.items():
            observation = next(item for item in result["rows"] if item["id"] == case["id"])
            row["jax"][label] = {
                "first_seconds": observation["first_seconds"],
                "resident_median_seconds": statistics.median(observation["resident_seconds"]),
                "speedup_vs_fortran": statistics.median(reference["resident_seconds"])
                / statistics.median(observation["resident_seconds"]),
                "checksum_absolute_difference": abs(
                    reference["checksum"] - observation["checksum"]
                ),
            }
        rows.append(row)
    result = {
        "schema": "atom-ppm-resident-benchmark-v1",
        "source_sha256": hashlib.sha256(verified_source().encode()).hexdigest(),
        "candidate_sha256": {
            label: hashlib.sha256(candidate.read_bytes()).hexdigest()
            for label, candidate in (("baseline", args.baseline), ("final", args.final))
        },
        "compiler_commands": builds,
        "compiler_version": subprocess.check_output(
            ["gfortran", "--version"], text=True
        ).splitlines()[0],
        "timing_scope": "Fortran resident arrays and in-process routine; JAX resident device arrays, warm compute and block_until_ready; process launch and JIT first call excluded from medians",
        "cases": rows,
        "limitations": [
            "CPU-only local benchmark; not full fv_tp_2d or GEOS",
            "Checksums are diagnostic, not a replacement for held-out numerical validation",
        ],
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({"output": str(output / "summary.json"), "cases": len(rows)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--final", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    asyncio.run(main(parser.parse_args()))
