"""REQ-REPORT-9724-PUBLICATION: serial evidence, current-code gates and cold replay."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

from carnot.reporting import logit_runtime_9724 as d
from carnot.reporting import logit_runtime_runner_9700 as baseline
from carnot.reporting import logit_runtime_runner_9712 as frozen

run, REQUIRED = d.diagnosis.run, baseline.REQUIRED
PHASES = [*frozen.PHASES, "ablation_s"]
empty_runtime = frozen.empty_runtime


def coverage(raw: Path) -> d.Json:
    """Read exact owned statement membership with zero missing or excluded statements."""
    with patch.object(d.diagnosis, "OWNED", d.OWNED):
        return dict(d.diagnosis.owned_coverage(raw))


def qualify(raw: Path) -> tuple[list[d.Json], d.Json]:
    """Run every current importer and scoped checks before historical health."""

    def checked(name: str, argv: list[str], destination: Path, **kwargs: object) -> d.Json:
        d.progress("validation_" + name + "_before")
        result = run(name, argv, destination, **kwargs)
        d.progress("validation_" + name + "_after")
        return dict(result)

    with (
        patch.object(baseline, "d", d),
        patch.object(baseline, "run", checked),
        patch.object(baseline, "coverage", coverage),
    ):
        return baseline.qualify(raw)


def ablation_reduce(gpu: d.Json, cpu: d.Json) -> list[d.Json]:
    """Reconstruct both ablation comparisons from authenticated full-vocabulary logits."""
    rows = []
    for i, unit in enumerate(gpu.get("units", [])):
        p = len(unit["prepared"]["prefix_tokens"]) - 1
        row = d.metrics(
            d.load(unit["baseline"])[p:],
            d.load(cpu["cpu_records"][i]["logits"])[p:],
            unit["prepared"]["answer_tokens"],
        )
        rows.append(dict(row, unit_index=i, unit_id=unit["unit_id"]))
    return rows


def measure(work: d.Json, raw: Path) -> d.Json:
    """Measure CPU first, four ablations, a qualified canary and the complete GPU panel."""
    began, started = time.monotonic(), time.monotonic_ns()
    receipts: list[d.Json] = []
    workers: list[d.Json] = []
    result = empty_runtime(raw, started)

    def execute(kind: str, rung: d.Json) -> d.Json:
        child = raw / (kind + "-" + rung["rung_id"])
        child.mkdir(parents=True)
        d.atomic_json(child / "work.json", work)
        d.atomic_json(child / "job.json", dict(kind=kind, rung=rung))
        env = {"CUDA_VISIBLE_DEVICES": ""} if kind == "cpu" else rung["env_vars"]
        scrub = sorted(
            set(d.ENV_KEYS) | {k for k in os.environ if k.startswith(("CUDA_", "GGML_CUDA_"))}
        )
        d.progress(kind + "_subprocess_before_" + rung["rung_id"])
        receipt = run(
            kind,
            [
                "env",
                *["--unset=" + k for k in scrub],
                *[k + "=" + v for k, v in env.items()],
                str(d.ROOT / ".venv/bin/python"),
                "-u",
                str(d.ROOT / d.CLI),
                "--worker",
                str(child),
            ],
            child / "logs",
            deadline=max(1, 3300 - (time.monotonic() - began)),
        )
        receipts.append(receipt)
        runtime = (
            json.loads((child / "runtime.json").read_bytes())
            if (child / "runtime.json").exists()
            else empty_runtime(child, started)
        )
        workers.append(runtime)
        d.progress(kind + "_subprocess_after_" + rung["rung_id"])
        return runtime

    byte_checks = d.diagnosis.verify_runtime_bytes(work)
    rung = d.ladder(work)[0]
    phase = time.monotonic()
    cpu = execute("cpu", rung)
    cpu_s = time.monotonic() - phase
    stderr_ref = receipts[-1]["stderr_reference"]
    isolation = dict(
        d.cpu_isolation(
            Path(stderr_ref["path"]).read_text(errors="replace"),
            cpu.get("env_vars", {}).get("CUDA_VISIBLE_DEVICES"),
        ),
        stderr_reference=stderr_ref,
    )
    ablations, canaries = [], []
    phase = time.monotonic()
    if cpu.get("blocker") is None and isolation["cpu_only_verified"]:
        for rung in d.ladder(work):
            gpu = execute("ablation", rung)
            ablations.append(
                dict(
                    rung,
                    cpu_reference_rows=ablation_reduce(gpu, cpu),
                    worker_reference=d.methods.ref(
                        Path(receipts[-1]["stdout_reference"]["path"]).parents[1] / "runtime.json"
                    ),
                )
            )
    ablation_s = time.monotonic() - phase
    selected = d.select_ablation(ablations)
    phase = time.monotonic()
    if selected is not None:
        order = [selected, *[r for r in d.ladder(work) if r["rung_id"] != selected["rung_id"]]]
        for rung in order:
            attempt = execute("canary", rung)
            row = attempt.get("canary", d.reduce_canary(rung, []))
            canaries.append(row)
            if row["passed"]:
                break
            if row["repeats_run"] != 20 or row["glitch_count"] == 0:
                break
    canary_s = time.monotonic() - phase
    if canaries and canaries[-1]["passed"]:
        selected = {
            k: canaries[-1][k] for k in ["rung_id", "env_vars", "cuda_device_index", "llama_kwargs"]
        }
        result = execute("qualification", selected)
        result.update(cpu_records=cpu["cpu_records"], cpu_llama_kwargs=cpu["llama_kwargs"])
        rows, summary = d.alignment(result)
        result.update(
            cpu_reference_rows=rows,
            cpu_alignment_summary=summary,
            runtime_reference=dict(
                model=work["model"],
                native_libraries=work["native_libraries"],
                protocol=work["protocol"],
                recommended_runtime_config=d.config(
                    work, selected, summary["selected_cpu_alignment_tier"]
                ),
            ),
        )
    result.update(
        ablation_rows=ablations,
        determinism_canary_rows=canaries,
        cpu_only_isolation_receipt=isolation,
        subprocess_receipts=receipts,
        cpu_worker_reference=d.methods.ref(raw / ("cpu-" + d.RUNG_IDS[0]) / "runtime.json"),
        all_current_work_receipts=[w["current_work_receipt"] for w in workers],
        gpu_telemetry=[s for w in workers for s in w.get("gpu_telemetry", [])],
        preconditions_checked=byte_checks,
    )
    result.setdefault("cpu_reference_rows", [])
    result.setdefault("cpu_alignment_summary", d.alignment({})[1])
    result.setdefault("phase_timings_s", {}).update(
        cpu_reference_s=cpu_s,
        ablation_s=ablation_s,
        determinism_canary_s=canary_s,
        model_load_s=sum(w.get("phase_timings_s", {}).get("model_load_s", 0) for w in workers),
    )
    result["runtime_ok"] = d.runtime_valid(work, result)
    d.atomic_json(raw / "runtime.json", result)
    return result


def build(
    work: d.Json,
    runtime: d.Json,
    checks: list[d.Json],
    covered: d.Json,
    health: d.Json,
    duration: float,
    timings: d.Json | None = None,
) -> d.Json:
    """Release a config only after simultaneous fresh numerics and complete owned checks."""
    phases = dict.fromkeys(PHASES, 0.0)
    phases.update(runtime.get("phase_timings_s", {}))
    phases.update(timings or {})
    canaries, summary = (
        runtime.get("determinism_canary_rows", []),
        runtime.get("cpu_alignment_summary", {}),
    )
    cfg = (
        d.config(work, canaries[-1], summary.get("selected_cpu_alignment_tier", ""))
        if canaries
        else None
    )
    selected_work = dict(work, recommended_runtime_config=cfg) if cfg else work
    with patch.object(baseline, "d", d):
        value = baseline.build(selected_work, runtime, checks, covered, health, duration, phases)
    ready = value["logit_runtime_ready_score"] == value["shard_feasible_score"] == 1
    value.update(
        experiment_id=9724,
        milestone="2026.12.822",
        work=work,
        inference_substrate="live_gpu_cuda_qwen35_padded_n256_deterministic_v822_gguf",
        inference_substrate_id="live_gpu_cuda_qwen35_padded_n256_deterministic_v822",
        runner_identity="serial_clean_cpu6_ablation4_canary20_gpu_qualification",
        honest_verdict="complete_positive_frozen_logit_runtime"
        if ready
        else "complete_null_frozen_logit_runtime",
        verdict_class="positive" if ready else "null",
        qualified_runtime_config=cfg if ready else None,
        ablation_rows=runtime.get("ablation_rows", []),
        determinism_canary_rows=canaries,
        cpu_only_isolation_receipt=runtime.get("cpu_only_isolation_receipt", {}),
        cpu_alignment_summary=summary,
        supplemental_padded_prefix_rows=runtime.get("supplemental_padded_prefix_rows", []),
        current_work_receipts=runtime.get(
            "all_current_work_receipts", value["current_work_receipts"]
        ),
    )
    counts: d.Json = {}
    for receipt in value["current_work_receipts"]:
        for k, n in receipt["invocation_counts"].items():
            counts[k] = counts.get(k, 0) + n
    counts.update(
        generated_tokens=0,
        current_llm_invocations=counts.get("model_loads_attempted", 0)
        + counts.get("forward_calls_attempted", 0),
    )
    value.update(
        model_invocation_counts=counts, current_llm_invocations=counts["current_llm_invocations"]
    )
    value["padded_prefix_rows"].extend(value["supplemental_padded_prefix_rows"])
    for key in ["rows", "per_unit_rows", "boundary_rows"]:
        value[key] = [
            {
                k: {
                    metric: observed
                    for metric, observed in v.items()
                    if metric != "top1_token_agreement_rate"
                }
                if k in ["same_prompt_comparison", "cross_prompt_comparison", "pad_invariance"]
                else v
                for k, v in row.items()
            }
            for row in value[key]
        ]
    value["field_principles"].update(
        cpu_alignment_summary="All six probability, energy-floor, pooled and frozen feature checks must pass.",
        padded_prefix_rows="33 frozen qualification prefix cutoffs plus one separately recorded alternate-pad prefix.",
        ablation_rows="Four clean GPU0 configurations compared with fresh isolated CPU arrays; stable selection.",
    )
    return value


def replay(path: Path) -> d.Json:
    """Authenticate arrays, native CPU isolation, ablations and the complete headline."""
    try:
        value = json.loads(path.read_bytes())
        runtime = d.diagnosis.authenticated(value["runtime_reference_sidecar"])
        cpu = d.diagnosis.authenticated(runtime["cpu_worker_reference"])
        for row in runtime.get("ablation_rows", []):
            gpu = d.diagnosis.authenticated(row["worker_reference"])
            if ablation_reduce(gpu, cpu) != row["cpu_reference_rows"]:
                raise ValueError("ablation_reduction_drift")
        for row in runtime.get("determinism_canary_rows", []):
            rung = {
                k: v
                for k, v in row.items()
                if k
                not in [
                    "records",
                    "repeats_run",
                    "glitch_count",
                    "max_abs_logit_error",
                    "first_nonzero_pos",
                    "passed",
                ]
            }
            if d.reduce_canary(rung, row["records"]) != row:
                raise ValueError("canary_reduction_drift")
        if frozen.reconstruct_extra(runtime) != runtime.get("supplemental_padded_prefix_rows", []):
            raise ValueError("supplemental_prefix_drift")
        isolation = runtime.get("cpu_only_isolation_receipt", {})
        if isolation:
            ref = isolation["stderr_reference"]
            if d.sha256_file(Path(ref["path"])) != ref["sha256"]:
                raise ValueError("cpu_stderr_drift")
            if (
                dict(
                    d.cpu_isolation(
                        Path(ref["path"]).read_text(errors="replace"),
                        isolation["cuda_visible_devices"],
                    ),
                    stderr_reference=ref,
                )
                != isolation
            ):
                raise ValueError("cpu_isolation_drift")
        rows, summary = d.alignment(runtime)
        if rows != runtime.get("cpu_reference_rows", []) or summary != runtime.get(
            "cpu_alignment_summary", {}
        ):
            raise ValueError("cpu_alignment_drift")
        with (
            patch.object(baseline.prior, "d", d),
            patch.object(baseline.prior, "build", build),
            patch.object(baseline.prior, "coverage", coverage),
        ):
            return dict(baseline.prior.replay(path))
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None) -> int:
    """Measure once, run owned gates, record bounded health and atomically publish."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261202")
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--output", type=Path, default=d.ROOT / "results" / (d.NAME + ".json"))
    args = parser.parse_args(argv)
    if args.replay:
        result = replay(args.replay)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    if args.date != "20261202":
        return 1
    if args.worker:
        from carnot.inference.logit_runtime_9724 import worker

        result = worker(
            json.loads((args.worker / "work.json").read_bytes()),
            json.loads((args.worker / "job.json").read_bytes()),
            args.worker,
        )
        return int(result["blocker"] is not None)
    started = time.monotonic_ns()
    raw = args.output.parent / "raw" / d.NAME / "invocations" / str(time.time_ns())
    raw.mkdir(parents=True, mode=0o700)
    began = time.monotonic()
    d.progress("authority_inspection_before")
    work = d.inspect(d.ROOT)
    timings = dict(authority_inspection_s=time.monotonic() - began)
    d.progress("authority_inspection_after")
    d.atomic_json(raw / "work.json", work)
    runtime = (
        measure(work, raw)
        if work["checks"] and all(c["passed"] for c in work["checks"])
        else empty_runtime(raw, started)
    )
    d.atomic_json(raw / "runtime.json", runtime)
    runtime["reference"] = d.methods.ref(raw / "runtime.json")
    d.progress("gating_checks_before")
    began = time.monotonic()
    checks, covered = qualify(raw)
    health: d.Json = dict(
        ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
    )
    candidate = raw / "cold_candidate.json"
    d.atomic_json(
        candidate,
        build(work, runtime, checks, covered, health, (time.monotonic_ns() - started) / 1e9),
    )
    py = str(d.ROOT / ".venv/bin/python")
    d.progress("validation_cold_replay_before")
    checks.append(
        run(
            "cold_replay",
            [py, "-u", str(d.ROOT / d.CLI), "--replay", str(candidate)],
            raw / "validation",
            deadline=300,
        )
    )
    d.progress("validation_cold_replay_after")
    timings["gating_checks_s"] = time.monotonic() - began
    d.progress("gating_checks_after_health_before")
    began = time.monotonic()
    health_receipts = []
    historical = sorted(
        str(p.relative_to(d.ROOT))
        for p in (d.ROOT / "tests/python").glob("test_logit_runtime_*.py")
        if str(p.relative_to(d.ROOT)) != d.TEST
    )
    for name, tests in [
        ("older_runtime_health", historical),
        ("repository_health", ["tests/python"]),
    ]:
        d.progress("health_" + name + "_before")
        health_receipts.append(
            run(
                name,
                [str(d.ROOT / ".venv/bin/pytest"), *tests, "-q"],
                raw / "health",
                deadline=max(1, 300 - (time.monotonic() - began)),
            )
        )
        d.progress("health_" + name + "_after")
    health.update(
        ran=[r["argv"] for r in health_receipts],
        passed=[r["name"] for r in health_receipts if r["passed"]],
        failed=[r["name"] for r in health_receipts if not r["passed"]],
        timeouts=[r["name"] for r in health_receipts if r["timed_out"]],
        wall_time_s=time.monotonic() - began,
        receipts=health_receipts,
        failure_details=[
            line
            for r in health_receipts
            for ref in ["stdout_reference", "stderr_reference"]
            for line in Path(r[ref]["path"]).read_text(errors="replace").splitlines()
            if line.startswith(("FAILED ", "ERROR ", "E "))
        ],
    )
    timings["health_run_s"] = time.monotonic() - began
    d.progress("health_after_publication_before")
    value = build(
        work, runtime, checks, covered, health, (time.monotonic_ns() - started) / 1e9, timings
    )
    with patch.object(d.diagnosis, "replay", replay):
        published = d.diagnosis.publish(args.output, value, raw)
    print(json.dumps(published), flush=True)
    return 0
