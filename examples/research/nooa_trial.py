"""Execute a registered NOOA integration pilot through the state-machine runner.

Output includes private APL source and oracle data. Do not publish the output tree.
Live candidates require explicit, hash-bound inspection records before execution.
"""

import argparse
import asyncio
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

from nexus_atom_agents import AgentResult, BudgetedRuntime, CallLedger, CodexRuntime
from nexus_atom_hpc.sandbox import check_candidate_sandbox, native_python
from nexus_atom_translation import Source, TranslationRequest
from nexus_atom_translation.agentic import AgenticTranslationBackend

from nexus_atom_geos.fillz.study import IsolatedFillzStudyModel
from nexus_atom_geos.fillz.study import frozen_splits as fillz_splits
from nexus_atom_geos.fortran_goal_study import specification as fortran_goal_specification
from nexus_atom_geos.fortran_precision_study import specification as fortran_precision_specification
from nexus_atom_geos.handoffs import digest
from nexus_atom_geos.nooa_study import specification
from nexus_atom_geos.nooa_translation import GEOSTranslationRuntime
from nexus_atom_geos.optimization_study import specification as optimization_specification
from nexus_atom_geos.ppm.reference import REVISION
from nexus_atom_geos.ppm.semantics import contract as ppm_semantics_contract
from nexus_atom_geos.ppm.semantics import for_agent as ppm_semantics_for_agent
from nexus_atom_geos.ppm.study import IsolatedPPMStudyModel, fingerprint, input_fingerprint
from nexus_atom_geos.ppm.study import frozen_splits as ppm_splits
from nexus_atom_geos.profile_study import specification as profile_specification
from nexus_atom_geos.research_study import load
from nexus_atom_geos.scale_study import specification as scale_specification

INTERFACES = {
    "ppm": "checked_compute(q,c,spacing,*,axis,order,nested,grid_type,lim_fac). NumPy inputs, JAX CPU output shaped like c. Full normalized tile: along reconstruction axis q/spacing have n+6 entries, c has n+1, other dimension m. Axis 0 is xppm with q(-2:n+3,1:m), c(1:n+1,1:m); axis 1 is yppm with transposed layout. Preserve float32/64. Implement every original branch and boundary: n>=6, |c|<=1, spacing>0, orders 1..13 and -6..-1, nested true/false, grid_type 0/3, lim_fac=1.5. JAX 0.8.0; x64 enabled by harness. No host NumPy arithmetic for the kernel. Preserve LGPL provenance.",
    "fillz": "checked_compute(q,dp). NumPy inputs, JAX CPU output shaped like q. q shape (im,km,nq), dp shape (im,km), im/nq>=1, km>=2, dp finite positive. Match original fillz with DEV_GFS_PHYS undefined, including insufficient-mass behavior and sequential vertical transfers. Preserve float32/64. JAX 0.8.0; x64 enabled by harness. No host NumPy arithmetic for the kernel. Preserve LGPL provenance.",
}


class DeliberateRejection:
    async def execute(self, task, context, capabilities):
        if task.id.endswith((".specialist", ".adversarial")):
            proposal = {"review": "Offline negative-control fixture; not model reasoning."}
        else:
            proposal = {
                "source": "import jax.numpy as jnp\ndef checked_compute(q,*args,**kw): return jnp.zeros_like(q)"
            }
        return AgentResult(
            proposal=proposal, rationale="Deliberate offline rejection", runtime="offline-reject"
        )


class InspectedModel:
    """An operator gate, not a substitute for sandbox isolation or a memory bound."""

    def __init__(self, model, inspection_dir):
        self.model, self.inspection_dir = model, inspection_dir

    def __getattr__(self, name):
        return getattr(self.model, name)

    async def validate_development(self, directory, seconds, backend):
        candidate = directory / backend.output_name
        digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
        pending = self.inspection_dir / f"{digest}.pending.json"
        pending.write_text(json.dumps({"candidate": str(candidate), "sha256": digest}))
        approval = self.inspection_dir / f"{digest}.review.json"
        # Parent TranslationService applies the overall trial deadline as well.
        deadline = time.monotonic() + min(seconds, 120)
        while not approval.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("Candidate inspection was not recorded within 120 seconds")
            await asyncio.sleep(0.5)
        record = json.loads(approval.read_text())
        if (
            record.get("sha256") != digest
            or record.get("decision") != "execute"
            or not record.get("reviewer")
            or not record.get("notes")
        ):
            raise ValueError("Explicit hash-bound reviewer/decision/notes required")
        if hashlib.sha256(candidate.read_bytes()).hexdigest() != digest:
            raise ValueError("Candidate changed after inspection")
        (directory / "inspection.json").write_text(json.dumps(record, indent=2))
        return await self.model.validate_development(directory, seconds, backend)

    async def validate(self, directory, seconds, backend):
        return await self.model.validate(directory, seconds, backend)


class ProfiledPPMModel:
    """Research-only, isolated CPU timing on inputs disjoint from both numerical splits."""

    def __init__(self, model, *, scale=False):
        import benchmark_ppm

        self.model = model
        self.scale = scale
        if scale:
            from nexus_atom_geos.ppm.scaling import cases as scale_cases

            self.cases = list(scale_cases())
        else:
            self.cases = list(benchmark_ppm.cases())
        self.max_output_bytes = 64_000_000 if scale else 8_000_000
        known = {
            input_fingerprint(case)
            for case in json.loads(model._development) + json.loads(model._heldout)
        }
        if any(input_fingerprint(case) in known for case in self.cases):
            raise ValueError("Profiling input overlaps a numerical validation split")
        self.version = model.version + "-profile-v1-" + fingerprint(self.cases)

    def __getattr__(self, name):
        return getattr(self.model, name)

    async def _numerical_check(self, directory, source, seconds):
        from nexus_atom_geos.ppm.isolated import evaluate

        report = await evaluate(
            source,
            self.cases,
            directory / "profiling-numerical-check",
            timeout=min(seconds, 300),
            max_output_bytes=self.max_output_bytes,
            **self.model.runtime,
        )
        if report.get("passed") is not True:
            raise ValueError("Candidate failed independent profiling-case numerical checks")
        return {
            "passed": True,
            "cases": len(self.cases),
            "max_absolute_error": report.get("max_absolute_error"),
        }

    async def _samples(self, directory, label, source):
        import benchmark_ppm

        directory.mkdir(parents=True, exist_ok=True)
        candidate = directory / "input-candidate.py"
        candidate.write_text(source)
        result = await benchmark_ppm.jax_samples(
            directory, label, candidate, self.cases, self.model.runtime["site_packages"]
        )
        return {row["id"]: statistics.median(row["resident_seconds"]) for row in result["rows"]}

    async def profile_development(self, directory, baseline, seconds, backend):
        directory.mkdir(parents=True, exist_ok=True)
        numerical = await self._numerical_check(directory, baseline, seconds)
        samples = await self._samples(directory, "baseline", baseline)
        return {
            "scope": "warm synchronized JAX CPU, resident inputs; no compile/transfer/Fortran timing",
            "cases_sha256": fingerprint(self.cases),
            "candidate_sha256": hashlib.sha256(baseline.encode()).hexdigest(),
            "profiling_numerical_check": numerical,
            "median_seconds_by_case": samples,
        }

    async def benchmark_development(self, directory, baseline, optimized, seconds, backend):
        directory.mkdir(parents=True, exist_ok=True)
        numerical = await self._numerical_check(directory, optimized, seconds)
        ratios = []
        resolution_ratios = {}
        for index in range(4):
            run = directory / f"pair-{index + 1:02d}"
            order = (("baseline", baseline), ("optimized", optimized))
            if index % 2:
                order = tuple(reversed(order))
            samples = {}
            for label, source in order:
                samples[label] = await self._samples(run, label, source)
            case_ratios = {
                name: samples["baseline"][name] / samples["optimized"][name]
                for name in samples["baseline"]
            }
            ratio = math.exp(statistics.mean(math.log(value) for value in case_ratios.values()))
            ratios.append(ratio)
            if self.scale:
                for resolution in ("256x64", "512x128"):
                    selected = [
                        value
                        for name, value in case_ratios.items()
                        if name.startswith(f"{resolution}-")
                    ]
                    resolution_ratios.setdefault(resolution, []).append(
                        math.exp(statistics.mean(math.log(value) for value in selected))
                    )
            (run / "summary.json").write_text(
                json.dumps(
                    {
                        "order": [label for label, _ in order],
                        "ratio": ratio,
                        "case_ratios": case_ratios,
                        "samples": samples,
                    },
                    indent=2,
                )
            )
        conservative_by_resolution = {
            resolution: min(values) for resolution, values in resolution_ratios.items()
        }
        return {
            "comparable": True,
            "speedup": min([*ratios, *conservative_by_resolution.values()]),
            "run_ratios": ratios,
            "speedup_by_resolution": conservative_by_resolution,
            "policy": "all four order-balanced run geometric means must exceed the threshold",
            "cases_sha256": fingerprint(self.cases),
            "baseline_sha256": hashlib.sha256(baseline.encode()).hexdigest(),
            "optimized_sha256": hashlib.sha256(optimized.encode()).hexdigest(),
            "optimized_profiling_numerical_check": numerical,
        }


class FortranTargetPPMModel(ProfiledPPMModel):
    """Prospective resident-input Fortran/JAX gate for a fresh translation."""

    def __init__(self, model):
        super().__init__(model, scale=True)
        self.version += "-fortran-target-v1"

    async def _fortran_jax_pairs(self, directory, candidate):
        import benchmark_ppm

        directory.mkdir(parents=True, exist_ok=False)
        blocks = []
        for index in range(4):
            run = directory / f"pair-{index + 1:02d}"
            run.mkdir()
            order = ("fortran", "jax") if index % 2 == 0 else ("jax", "fortran")
            observations = {}
            for label in order:
                if label == "fortran":
                    rows, commands = await asyncio.to_thread(
                        benchmark_ppm.fortran_samples, run / "fortran", self.cases
                    )
                    observations["fortran"] = {
                        row["id"]: statistics.median(row["resident_seconds"]) for row in rows
                    }
                else:
                    observations["jax"] = await self._samples(run, "jax", candidate)
            case_ratios = {
                case_id: observations["fortran"][case_id] / jax_seconds
                for case_id, jax_seconds in observations["jax"].items()
            }
            if set(case_ratios) != {case["id"] for case in self.cases} or any(
                not math.isfinite(ratio) or ratio <= 0 for ratio in case_ratios.values()
            ):
                raise ValueError("Fortran/JAX timing cases or ratios are invalid")
            primary = {
                case_id: ratio
                for case_id, ratio in case_ratios.items()
                if case_id.startswith("512x128-")
            }
            if len(primary) != 4:
                raise ValueError("Expected four registered 512x128 primary cases")
            block = {
                "order": order,
                "fortran_compiler_commands": commands,
                "fortran_median_seconds_by_case": observations["fortran"],
                "jax_median_seconds_by_case": observations["jax"],
                "jax_speedup_vs_fortran_by_case": case_ratios,
                "primary_minimum_speedup": min(primary.values()),
            }
            (run / "summary.json").write_text(json.dumps(block, indent=2, allow_nan=False))
            blocks.append(block)
        return {
            "comparable": True,
            "speedup": min(block["primary_minimum_speedup"] for block in blocks),
            "policy": "minimum Fortran/JAX ratio over four order-balanced blocks and all four 512x128 cases",
            "primary": "512x128 float32/float64 x/y cases",
            "secondary": "256x64 float32/float64 x/y cases, reported but not promoted on",
            "timing_scope": "same-host CPU; warm synchronized resident-input JAX and in-process compiled Fortran; compile and transfers excluded",
            "cases_sha256": fingerprint(self.cases),
            "blocks": blocks,
        }

    async def profile_development(self, directory, baseline, seconds, backend):
        directory.mkdir(parents=True, exist_ok=True)
        numerical = await self._numerical_check(directory, baseline, seconds)
        comparison = await self._fortran_jax_pairs(directory / "baseline-comparison", baseline)
        digest = hashlib.sha256(baseline.encode()).hexdigest()
        return {
            "candidate_sha256": digest,
            "profiling_numerical_check": numerical,
            "baseline_target": {
                "candidate_sha256": digest,
                "comparable": comparison["comparable"],
                "speedup": comparison["speedup"],
                "policy": comparison["policy"],
            },
            "fortran_jax_comparison": comparison,
        }

    async def benchmark_development(self, directory, baseline, optimized, seconds, backend):
        directory.mkdir(parents=True, exist_ok=True)
        numerical = await self._numerical_check(directory, optimized, seconds)
        comparison = await self._fortran_jax_pairs(directory / "candidate-comparison", optimized)
        return {
            **comparison,
            "baseline_sha256": hashlib.sha256(baseline.encode()).hexdigest(),
            "optimized_sha256": hashlib.sha256(optimized.encode()).hexdigest(),
            "optimized_profiling_numerical_check": numerical,
        }


async def main(args):
    spec = load(args.manifest)
    # Fail closed if source, evaluator, splits or supported settings drifted.
    specification_factory = (
        fortran_precision_specification
        if spec["schema"] == "atom-ppm-fresh-fortran-precision-v1"
        else fortran_goal_specification
        if spec["schema"] == "atom-ppm-fresh-fortran-goal-v1"
        else scale_specification
        if spec["schema"] == "atom-ppm-scale-study-v1"
        else profile_specification
        if spec["schema"] == "atom-ppm-profile-study-v1"
        else optimization_specification
        if spec["schema"] == "atom-ppm-optimization-study-v1"
        else specification
    )
    arguments = dict(
        study_id=spec["study_id"],
        model=spec["inference"]["requested_model"],
        reasoning="medium" if spec["inference"].get("api") else spec["inference"]["reasoning"],
    )
    if specification_factory is specification:
        arguments["repeats"] = max(t["repeat"] for t in spec["trials"])
    elif specification_factory is profile_specification:
        arguments["conditions"] = tuple(spec.get("profile_conditions", ("single", "combined")))
    elif specification_factory in {fortran_goal_specification, fortran_precision_specification}:
        arguments["apl_demo"] = args.apl_demo
        arguments["api"] = spec["inference"].get("api")
    expected = specification_factory(**arguments)
    if spec != expected:
        raise ValueError("Registration differs from the installed study implementation")
    if (
        spec.get("apl_dispatch_sha256")
        and hashlib.sha256(args.apl_demo.read_bytes()).hexdigest() != spec["apl_dispatch_sha256"]
    ):
        raise ValueError("APL dispatch source differs from frozen registration")
    trial = next((t for t in spec["trials"] if t["id"] == args.trial), None)
    if trial is None:
        raise ValueError("Trial ID is not registered")
    if spec["schema"] == "atom-ppm-scale-study-v1" and args.seed_candidate is None:
        raise ValueError("The scale continuation requires --seed-candidate")
    if (
        spec["schema"] in {"atom-ppm-fresh-fortran-goal-v1", "atom-ppm-fresh-fortran-precision-v1"}
        and args.seed_candidate is not None
    ):
        raise ValueError("Fresh translation study forbids --seed-candidate")
    if args.runtime == "nooa":
        await check_candidate_sandbox()
    output = args.output.resolve() / ("live" if args.runtime == "nooa" else "offline") / trial["id"]
    output.mkdir(parents=True, exist_ok=False)  # Never replay a started trial.
    (output / "registration.json").write_bytes(args.manifest.read_bytes())
    limits = spec["per_trial_limits"]
    ledger = CallLedger(
        output / "calls.sqlite",
        max_calls=limits["calls"],
        configuration={
            "registration_sha256": fingerprint(spec),
            "trial": trial,
            "runtime": args.runtime,
            "inference": spec["inference"],
        },
    )
    summary = {
        "trial": trial,
        "registration_sha256": fingerprint(spec),
        "candidate_runtime": args.runtime,
        "coordinator_runtime": "scripted FunctionModel through pinned APL",
        "status": "preparing",
        "accepted": False,
        "live_study_result": args.runtime == "nooa",
        "intervention": "hash-bound operator source inspection required"
        if args.runtime == "nooa"
        else "offline negative-control fixture",
    }
    physical_ledger = None
    started = time.monotonic()
    try:
        summary["environment"] = {
            "python": sys.version,
            "dependencies": {
                name: importlib.metadata.version(name)
                for name in ("jax", "numpy", "pydantic-ai", "nooa", "litellm", "pydantic")
            },
            "geos_commit": subprocess.check_output(
                ["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "HEAD"],
                text=True,
            ).strip(),
            "platform_commit": subprocess.check_output(
                ["git", "-C", str(args.apl_demo.resolve().parent), "rev-parse", "HEAD"], text=True
            ).strip(),
            "protected_paths": [str(p.resolve()) for p in args.protected_path],
            "numerical_dependencies": {
                distribution.metadata["Name"]: distribution.version
                for distribution in importlib.metadata.distributions(path=[str(args.site_packages)])
            },
        }
        installed = {
            name.lower().replace("-", "_"): version
            for name, version in summary["environment"]["numerical_dependencies"].items()
        }
        if installed != spec["numerical_dependencies"]:
            raise ValueError(
                "Numerical environment differs from the minimal registered dependency set"
            )
        name = trial["kernel"]
        base = Path(sys.base_prefix)
        options = dict(
            python=native_python(),
            python_base=base,
            site_packages=args.site_packages,
        )
        if name == "ppm":
            model = IsolatedPPMStudyModel(
                *ppm_splits(pilot=spec["ppm_scope"] == "pilot"), **options
            )
            if spec["schema"] in {
                "atom-ppm-fresh-fortran-goal-v1",
                "atom-ppm-fresh-fortran-precision-v1",
            }:
                model = FortranTargetPPMModel(model)
            elif spec["schema"] in {"atom-ppm-profile-study-v1", "atom-ppm-scale-study-v1"}:
                model = ProfiledPPMModel(model, scale=spec["schema"] == "atom-ppm-scale-study-v1")
            from nexus_atom_geos.ppm.reference import DATA

            source = DATA / "tp_core.F90"
        else:
            model = IsolatedFillzStudyModel(*fillz_splits(), **options)
            from nexus_atom_geos.fillz.reference import DATA

            source = DATA / "fv_fill.F90"
        semantics_text = ""
        if spec.get("semantic_contract_sha256"):
            if name != "ppm":
                raise ValueError("Pinned PPM semantics cannot be used for another kernel")
            semantics = ppm_semantics_contract(source.read_text())
            if digest(semantics) != spec["semantic_contract_sha256"]:
                raise ValueError("Pinned PPM semantics differ from registration")
            (output / "source-semantics.json").write_text(
                json.dumps(semantics, indent=2, allow_nan=False)
            )
            summary["semantic_contract_sha256"] = spec["semantic_contract_sha256"]
            semantics_text = "\n" + ppm_semantics_for_agent(semantics)
        if args.runtime == "nooa":
            if not args.protected_path or args.inspection_dir is None:
                raise ValueError("Live trials require protected paths and an inspection directory")
            args.inspection_dir.mkdir(parents=True, exist_ok=True)
            model = InspectedModel(model, args.inspection_dir.resolve())
            if spec["inference"].get("api"):
                from nexus_atom_agents.api import APIRuntime

                runtime = APIRuntime(**spec["inference"]["api"])
            else:
                runtime = CodexRuntime(
                    spec["inference"]["requested_model"],
                    reasoning="medium"
                    if spec["inference"].get("api")
                    else spec["inference"]["reasoning"],
                    max_calls=limits["calls"],
                    timeout=300,
                    protected_paths=tuple(args.protected_path)
                    + (
                        args.output.resolve(),
                        args.inspection_dir.resolve(),
                        args.manifest.resolve(),
                    ),
                )
        elif args.runtime == "offline-nooa":
            from nooa.unifiedllm import FakeLLMClient

            candidate = {
                "source": "import jax.numpy as jnp\ndef checked_compute(q,*args,**kw): return jnp.zeros_like(q)"
            }
            review = {"review": "Scripted negative control; no model reasoning occurred."}
            responses = []
            for _ in range(limits["candidates"]):
                responses.append(json.dumps(candidate))
                responses.extend(json.dumps(review) for _ in trial["reviewers"])
                if trial["reviewers"]:
                    responses.append(json.dumps(candidate))
            runtime = GEOSTranslationRuntime(
                FakeLLMClient.with_code_responses(responses),
                generalist_optimization=spec["schema"] == "atom-ppm-profile-study-v1"
                and trial["condition"] == "single",
            )
        else:
            runtime = DeliberateRejection()
        physical_ledger = None
        if args.runtime == "nooa":
            from nexus_atom_agents.nooa_codex import TransportNOOAClient

            if importlib.metadata.version("nooa") != spec["inference"]["nooa_version"]:
                raise ValueError("NOOA version differs from registration")
            physical_ledger = CallLedger(
                output / "inference-calls.sqlite",
                max_calls=limits["calls"],
                configuration={
                    "registration_sha256": fingerprint(spec),
                    "trial": trial,
                    "layer": "physical-inference",
                },
            )
            client = TransportNOOAClient(
                spec["inference"]["requested_model"],
                directory=output / "inference",
                transport=BudgetedRuntime(runtime, physical_ledger),
            )
            runtime = GEOSTranslationRuntime(
                client,
                generalist_optimization=spec["schema"] == "atom-ppm-profile-study-v1"
                and trial["condition"] == "single",
            )
        curation_factory = None
        if spec.get("curation", {}).get("enabled"):
            if args.runtime != "nooa":
                raise ValueError("Registered evidence curation requires the live NOOA runtime")
            from geos_agents.agents import EvidenceCuratorAgent
            from nexus_atom_geos.evidence_learning import APLEvidenceCuratorAgent

            evidence_files = {
                "optimization": "optimization.json",
                "numerical_validation": "validation.json",
                "baseline_profile": "development-profile.json",
            }
            failure_evidence_files = (
                {
                    "development_1": "development-1/validation.json",
                    "development_2": "development-2/validation.json",
                }
                if spec.get("curation", {}).get("failure_evidence_ids")
                else None
            )

            def curation_factory(state):
                return APLEvidenceCuratorAgent(
                    state,
                    EvidenceCuratorAgent(llm=client),
                    output / "lessons",
                    evidence_files,
                    failure_evidence_files=failure_evidence_files,
                    origin_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                )

        backend = AgenticTranslationBackend(
            "registered-jax-study",
            BudgetedRuntime(runtime, ledger),
            interface=INTERFACES[name]
            + semantics_text
            + (
                " Also expose compute with identical arguments as the resident-input "
                "JAX compute path, without host validation or device transfers."
                if spec["schema"]
                in {
                    "atom-ppm-optimization-study-v1",
                    "atom-ppm-profile-study-v1",
                    "atom-ppm-scale-study-v1",
                    "atom-ppm-fresh-fortran-goal-v1",
                    "atom-ppm-fresh-fortran-precision-v1",
                }
                else ""
            ),
            reviewers=tuple(trial["reviewers"]),
            max_candidates=limits["candidates"],
            optimization_objective=trial.get(
                "objective", spec.get("optimization", {}).get("objective")
            ),
            minimum_speedup=spec.get("optimization", {}).get("minimum_speedup", 1.05),
            max_optimization_attempts=spec.get("optimization", {}).get(
                "max_optimization_attempts", 1
            ),
            require_measured_profile=bool(spec.get("semantic_contract_sha256")),
            seed_candidate=args.seed_candidate.read_text()
            if spec["schema"] == "atom-ppm-scale-study-v1"
            else None,
            seed_sha256=spec["seed_candidate"]["sha256"]
            if spec["schema"] == "atom-ppm-scale-study-v1"
            else None,
        )
        request = TranslationRequest(
            request_id=trial["id"],
            idempotency_key=trial["id"],
            apl_run_id=spec["study_id"],
            model=model.name,
            backend=backend.name,
            validation_policy=model.policy,
            wall_seconds=limits["wall_seconds"],
            source=Source(
                path=source.name,
                sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                revision=REVISION,
            ),
        )
        module_spec = importlib.util.spec_from_file_location("platform_apl_trial", args.apl_demo)
        demo = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(demo)
        summary["apl_dispatch_sha256"] = hashlib.sha256(args.apl_demo.read_bytes()).hexdigest()
        summary["status"] = "running"
        (output / "trial.json").write_text(json.dumps(summary, indent=2))
        async with asyncio.timeout(limits["wall_seconds"]):
            report = await demo.main(
                args.apl_checkout,
                output,
                request=request,
                source=source,
                models={model.name: model},
                backends={backend.name: backend},
                require_validated=False,
                candidate_runtime=args.runtime,
                orchestration_objective=trial.get(
                    "objective", spec.get("optimization", {}).get("objective")
                ),
                curation_factory=curation_factory,
                geos_handoff_runtime=runtime
                if isinstance(runtime, GEOSTranslationRuntime)
                else None,
            )
        result = report["result"]
        summary.update(
            status="terminal",
            accepted=result["candidate_status"] == "validated" and result["target_met"],
            candidate_status=result["candidate_status"],
            execution_status=result["receipt"]["execution_status"],
            error=result["error"],
            apl_revision=report["apl_revision"],
            curation=report["curation"],
        )
    except BaseException as exc:
        summary.update(status="driver_failed", error_type=type(exc).__name__, error=str(exc)[:2000])
        raise
    finally:
        summary["elapsed_seconds_including_inspection"] = time.monotonic() - started
        summary["ledger"] = ledger.snapshot()
        summary["physical_inference_ledger"] = (
            physical_ledger.snapshot() if physical_ledger else None
        )
        (output / "trial.json").write_text(json.dumps(summary, indent=2))
    print(
        json.dumps({"trial": trial["id"], "accepted": summary["accepted"], "output": str(output)})
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--trial", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--apl-checkout", type=Path, required=True)
    parser.add_argument("--apl-demo", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path, required=True)
    parser.add_argument("--seed-candidate", type=Path)
    parser.add_argument(
        "--runtime", choices=["offline-reject", "offline-nooa", "nooa"], default="offline-reject"
    )
    parser.add_argument("--protected-path", type=Path, action="append", default=[])
    parser.add_argument("--inspection-dir", type=Path)
    asyncio.run(main(parser.parse_args()))
