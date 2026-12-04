"""REQ-REPORT-9712-PUBLICATION: serial subprocess evidence and current-code gates."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

from carnot.reporting import logit_runtime_9712 as d
from carnot.reporting import logit_runtime_runner_9700 as prior
from carnot.reporting.current_work_receipt import build_current_work_receipt

run = d.diagnosis.run
REQUIRED = prior.REQUIRED
PHASES = [
    "authority_inspection_s",
    "determinism_canary_s",
    "model_load_s",
    "gpu_pilot_and_controls_s",
    "vram_envelope_s",
    "shard_budget_s",
    "cpu_reference_s",
    "gating_checks_s",
    "health_run_s",
    "publication_s",
]


def coverage(raw: Path) -> d.Json:
    """Read all owned statements with zero exclusions from actual coverage data."""
    with patch.object(d.diagnosis, "OWNED", d.OWNED):
        return d.diagnosis.owned_coverage(raw)


def qualify(raw: Path) -> tuple[list[d.Json], d.Json]:
    """Include every direct importer before running historical health."""
    with (
        patch.object(prior, "d", d),
        patch.object(prior, "run", run),
        patch.object(prior, "coverage", coverage),
    ):
        return prior.qualify(raw)


def empty_runtime(raw: Path, started: int) -> d.Json:
    """An absent child result remains an honest precondition refusal."""
    events = (
        json.loads((raw / "events.json").read_bytes())["events"]
        if (raw / "events.json").exists()
        else []
    )
    for event in list(events):
        if event["state"] == "attempted" and not any(
            e["call_id"] == event["call_id"] and e["state"] != "attempted" for e in events
        ):
            events.append(dict(event, state="cancelled", monotonic_ns=time.monotonic_ns()))
    loaded = any(e["operation"] == "model_load" and e["state"] == "completed" for e in events)
    return dict(
        blocker="precondition_or_worker_failure",
        current_work_receipt=build_current_work_receipt(
            run_id=events[0]["run_id"] if events else raw.name,
            owner_pid=events[0]["owner_pid"] if events else os.getpid(),
            events=events,
            inference_substrate="interrupted_worker" if loaded else "precondition_refusal",
            inference_substrate_details={},
            inference_substrate_class="model_load_no_generation" if loaded else "blocked_no_run",
            execution_venue="host",
            started_monotonic_ns=started,
            ended_monotonic_ns=time.monotonic_ns(),
        ),
    )


def measure(work: d.Json, raw: Path) -> d.Json:
    """Stop the ladder at its first exact rung and serialize GPU exit before CPU import."""
    began = time.monotonic()
    started = time.monotonic_ns()
    receipts: list[d.Json] = []
    workers: list[d.Json] = []
    canaries: list[d.Json] = []
    result = empty_runtime(raw, started)

    def execute(kind: str, rung: d.Json, **extra: object) -> d.Json:
        child = raw / (kind + "-" + rung["rung_id"])
        child.mkdir(parents=True)
        d.atomic_json(child / "work.json", work)
        d.atomic_json(child / "job.json", dict(kind=kind, rung=rung, **extra))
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
        workers.append(deepcopy(runtime))
        d.progress(kind + "_subprocess_after_" + rung["rung_id"])
        return runtime

    byte_checks = d.diagnosis.verify_runtime_bytes(work)
    d.progress("determinism_canary_before")
    for rung in d.ladder(work):
        runtime = execute("canary", rung)
        row = runtime.get("canary", d.reduce_canary(rung, []))
        canaries.append(row)
        if d.select(canaries) is not None or row["repeats_run"] != 20 or row["glitch_count"] == 0:
            break
    canary_s = time.monotonic() - began
    selected = d.select(canaries)
    d.progress("determinism_canary_after")
    if selected is not None:
        result = execute("qualification", selected)
        result["selected_config"] = selected
        result["runtime_reference"] = dict(
            model=work["model"],
            native_libraries=work["native_libraries"],
            protocol=work["protocol"],
            recommended_runtime_config=d.config(work, selected),
        )
        if result.get("blocker") is None:
            cpu_began = time.monotonic()
            cpu = execute("cpu", selected, units=result["units"])
            result.update(
                {
                    k: cpu[k]
                    for k in ["cpu_records", "cpu_llama_kwargs", "cpu_reference_rows"]
                    if k in cpu
                }
            )
            stderr_ref = receipts[-1]["stderr_reference"]
            isolation = d.cpu_isolation(
                Path(stderr_ref["path"]).read_text(errors="replace"),
                cpu.get("env_vars", {}).get("CUDA_VISIBLE_DEVICES"),
            )
            result["cpu_only_isolation_receipt"] = dict(isolation, stderr_reference=stderr_ref)
            result.setdefault("phase_timings_s", {})["cpu_reference_s"] = (
                time.monotonic() - cpu_began
            )
    elif workers:
        result = workers[-1]
        result["blocker"] = "no_deterministic_rung"
    result.update(
        determinism_canary_rows=canaries, worker_references=[], subprocess_receipts=receipts
    )
    for i, runtime in enumerate(workers):
        path = raw / f"worker-{i}.json"
        d.atomic_json(path, runtime)
        result["worker_references"].append(d.methods.ref(path))
    result["current_work_receipt"] = next(
        (
            w["current_work_receipt"]
            for w in reversed(workers)
            if w["current_work_receipt"]["invocation_counts"].get("model_loads_completed", 0)
        ),
        result["current_work_receipt"],
    )
    result["all_current_work_receipts"] = [w["current_work_receipt"] for w in workers]
    result["gpu_telemetry"] = [s for w in workers for s in w.get("gpu_telemetry", [])]
    result.setdefault("phase_timings_s", {})["determinism_canary_s"] = canary_s
    result["phase_timings_s"]["model_load_s"] = sum(
        w.get("phase_timings_s", {}).get("model_load_s", 0) for w in workers
    )
    result["preconditions_checked"] = byte_checks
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
    """A live failure stays null; only fully checked exact controls release a config."""
    phases = dict.fromkeys(PHASES, 0.0)
    phases.update(runtime.get("phase_timings_s", {}))
    phases.update(timings or {})
    rung = d.select(runtime.get("determinism_canary_rows", []))
    selected_work = dict(work, recommended_runtime_config=d.config(work, rung)) if rung else work
    with patch.object(prior, "d", d):
        value = prior.build(selected_work, runtime, checks, covered, health, duration, phases)
    ready = value["logit_runtime_ready_score"] == 1
    value.update(
        experiment_id=9712,
        milestone="2026.12.821",
        work=work,
        runner_identity="serial_clean_canary_gpu_qualification_isolated_cpu",
        determinism_canary_rows=runtime.get("determinism_canary_rows", []),
        cpu_only_isolation_receipt=runtime.get("cpu_only_isolation_receipt", {}),
        current_work_receipts=runtime.get(
            "all_current_work_receipts", value["current_work_receipts"]
        ),
    )
    counts: d.Json = {}
    for receipt in value["current_work_receipts"]:
        for key, count in receipt["invocation_counts"].items():
            counts[key] = counts.get(key, 0) + count
    counts.update(
        generated_tokens=0,
        current_llm_invocations=counts.get("model_loads_attempted", 0)
        + counts.get("forward_calls_attempted", 0),
    )
    value.update(
        model_invocation_counts=counts, current_llm_invocations=counts["current_llm_invocations"]
    )
    value["padded_prefix_rows"].extend(runtime.get("supplemental_padded_prefix_rows", []))
    if ready:
        value["qualified_runtime_config"]["cpu_only_verified"] = True
    return value


def replay(path: Path) -> d.Json:
    """Cold reconstruction authenticates canary arrays, CPU stderr and all V820 controls."""
    try:
        from carnot.inference.logit_runtime_9700 import reduce_cpu

        value = json.loads(path.read_bytes())
        runtime = d.diagnosis.authenticated(value["runtime_reference_sidecar"])
        for row in runtime.get("determinism_canary_rows", []):
            rung = {k: row[k] for k in ["rung_id", "env_vars", "cuda_device_index", "llama_kwargs"]}
            if d.reduce_canary(rung, row["records"]) != row:
                raise ValueError("canary_reduction_drift")
        if reconstruct_extra(runtime) != runtime.get("supplemental_padded_prefix_rows", []):
            raise ValueError("supplemental_prefix_drift")
        isolation = runtime.get("cpu_only_isolation_receipt")
        if isolation:
            ref = isolation["stderr_reference"]
            if d.sha256_file(Path(ref["path"])) != ref["sha256"]:
                raise ValueError("cpu_stderr_drift")
            fresh = dict(
                d.cpu_isolation(
                    Path(ref["path"]).read_text(errors="replace"), isolation["cuda_visible_devices"]
                ),
                stderr_reference=ref,
            )
            if fresh != isolation:
                raise ValueError("cpu_isolation_drift")
        if reduce_cpu(value["work"], runtime) != runtime.get("cpu_reference_rows", []):
            raise ValueError("cpu_reduction_drift")
        with (
            patch.object(prior.prior, "d", d),
            patch.object(prior.prior, "build", build),
            patch.object(prior.prior, "coverage", coverage),
        ):
            return prior.prior.replay(path)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None) -> int:
    """Measure once, gate owned code, record bounded health, and atomically publish."""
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
        from carnot.inference.logit_runtime_9712 import worker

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
    checks.append(
        run(
            "cold_replay",
            [py, "-u", str(d.ROOT / d.CLI), "--replay", str(candidate)],
            raw / "validation",
            deadline=300,
        )
    )
    timings["gating_checks_s"] = time.monotonic() - began
    d.progress("gating_checks_after_health_before")
    began = time.monotonic()
    health_receipt = run(
        "repository_health",
        [str(d.ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
        raw / "health",
        deadline=300,
    )
    health.update(
        ran=[health_receipt["argv"]],
        passed=[health_receipt["name"]] if health_receipt["passed"] else [],
        failed=[] if health_receipt["passed"] else [health_receipt["name"]],
        timeouts=[health_receipt["name"]] if health_receipt["timed_out"] else [],
        wall_time_s=time.monotonic() - began,
        receipts=[health_receipt],
        failure_details=[
            line
            for line in Path(health_receipt["stdout_reference"]["path"])
            .read_text(errors="replace")
            .splitlines()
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


def reconstruct_extra(runtime: d.Json) -> list[d.Json]:
    """Authenticate the extra prefix intersection independently of its cached comparison."""
    return [
        dict(
            {
                k: r[k]
                for k in ["unit_id", "cutoff", "control", "pad_token_id", "baseline", "short"]
            },
            **d.prior.exact(d.load(r["baseline"])[:1], d.load(r["short"])),
        )
        for r in runtime.get("supplemental_padded_prefix_rows", [])
    ]
