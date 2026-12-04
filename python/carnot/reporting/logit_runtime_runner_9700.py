"""REQ-REPORT-9700-PUBLICATION: current code gates, bounded historical health.

The historical orchestration helpers are parameterized in memory, leaving every
shared source file unchanged. Numerical claims are reconstructed before publish.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

from carnot.reporting import logit_runtime_9700 as d
from carnot.reporting import logit_runtime_runner_9689 as prior
from carnot.reporting.current_work_receipt import build_current_work_receipt

run = d.diagnosis.run
REQUIRED = prior.REQUIRED
PRIOR_BUILD = prior.build
PHASES = [
    "authority_inspection_s",
    "model_load_s",
    "gpu_pilot_and_controls_s",
    "cpu_reference_s",
    "vram_envelope_s",
    "shard_budget_s",
    "gating_checks_s",
    "health_run_s",
    "publication_s",
]


def coverage(raw: Path) -> d.Json:
    """Read actual statement membership with no exclusions or rounded pass marks."""
    with patch.object(d.diagnosis, "OWNED", d.OWNED):
        return d.diagnosis.owned_coverage(raw)


def qualify(raw: Path) -> tuple[list[d.Json], d.Json]:
    """Run only owned files and all direct test importers before historical health."""
    with (
        patch.object(prior, "d", d),
        patch.object(prior, "run", run),
        patch.object(prior, "coverage", coverage),
    ):
        return prior.qualify(raw)


def build(
    work: d.Json,
    runtime: d.Json,
    checks: list[d.Json],
    covered: d.Json,
    health: d.Json,
    duration: float,
    timings: d.Json | None = None,
) -> d.Json:
    """Release a config only when every fresh padded control and current check passes."""
    phases = dict.fromkeys(PHASES, 0.0)
    phases.update(runtime.get("phase_timings_s", {}))
    phases.update(timings or {})
    with patch.object(prior, "d", d), patch.object(prior, "REQUIRED", REQUIRED):
        value = PRIOR_BUILD(work, runtime, checks, covered, health, duration, phases)
    ready = bool(value["logit_runtime_ready_score"] and value["shard_feasible_score"])
    loaded = value["inference_substrate_class"] == "model_load_no_generation"
    rows = [*runtime.get("rows", []), *runtime.get("boundary_rows", [])]
    value.update(
        experiment_id=9700,
        milestone="2026.12.820",
        run_date="20261202",
        concurrent_model_count=1,
        runner_identity="single_gpu0_leased_then_cpu_serial",
        pre_existing_importers=work.get("pre_existing_importers", []),
        pre_existing_importer_count=len(work.get("pre_existing_importers", [])),
        gpu_telemetry=runtime.get("gpu_telemetry", []),
        honest_verdict="complete_positive_frozen_logit_runtime"
        if ready
        else "complete_null_frozen_logit_runtime"
        if loaded
        else "blocked_precondition_failed",
        pad_invariance_rows=[
            dict(unit_id=r["unit_id"], **r["pad_invariance"]) for r in rows if "pad_invariance" in r
        ],
        padded_prefix_rows=[
            dict(unit_id=r["unit_id"], **c) for r in rows for c in r.get("padded_prefix_rows", [])
        ],
        cpu_reference_rows=runtime.get("cpu_reference_rows", []),
        qualified_runtime_config=dict(
            work["recommended_runtime_config"],
            pad_token_id=runtime["pad_token_id"],
            alt_pad_token_id=runtime["alt_pad_token_id"],
            cpu_reference_alignment=runtime["cpu_reference_rows"],
        )
        if ready
        else None,
    )
    value["field_principles"].update(
        phase_timings_s="Monotonic elapsed phase durations, measured without timing gates.",
        pad_invariance_rows="Exact comparison of retained full-vocabulary logits.",
        cpu_reference_rows="Fresh CPU padded256 is gating; historical unpadded CPU is diagnostic.",
    )
    return value


def replay(path: Path) -> d.Json:
    """Authenticate and reconstruct fresh CPU reductions before the common replay."""
    try:
        from carnot.inference.logit_runtime_9700 import reduce_cpu

        value = json.loads(path.read_bytes())
        runtime = d.diagnosis.authenticated(value["runtime_reference_sidecar"])
        if reduce_cpu(value["work"], runtime) != runtime.get("cpu_reference_rows", []):
            raise ValueError("cpu_reduction_drift")
        with (
            patch.object(prior, "d", d),
            patch.object(prior, "build", build),
            patch.object(prior, "coverage", coverage),
        ):
            return prior.replay(path)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None) -> int:
    """Run once, record bounded health, then atomically publish verified evidence."""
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
        from carnot.inference.logit_runtime_9700 import worker

        result = worker(json.loads((args.worker / "work.json").read_bytes()), args.worker)
        return int(result["blocker"] is not None)
    started = time.monotonic_ns()
    raw = args.output.parent / "raw" / d.NAME / "invocations" / str(time.time_ns())
    raw.mkdir(parents=True, mode=0o700)
    began = time.monotonic()
    work = d.inspect(d.ROOT)
    timings = dict(authority_inspection_s=time.monotonic() - began)
    d.atomic_json(raw / "work.json", work)
    py = str(d.ROOT / ".venv/bin/python")
    if work["checks"] and all(c["passed"] for c in work["checks"]):
        config = work["recommended_runtime_config"]
        run(
            "measurement",
            [
                "env",
                *["--unset=" + k for k in d.diagnosis.ENV_KEYS],
                *[k + "=" + v for k, v in config["env_vars"].items()],
                py,
                "-u",
                str(d.ROOT / d.CLI),
                "--worker",
                str(raw),
            ],
            raw / "measurement",
            deadline=3300,
        )
    if not (raw / "runtime.json").exists():
        events = (
            json.loads((raw / "events.json").read_bytes())["events"]
            if (raw / "events.json").exists()
            else []
        )
        loaded = any(e["operation"] == "model_load" and e["state"] == "completed" for e in events)
        receipt = build_current_work_receipt(
            run_id=raw.name,
            owner_pid=events[0]["owner_pid"] if events else os.getpid(),
            events=events,
            inference_substrate="preflight_or_process_refusal",
            inference_substrate_details={},
            inference_substrate_class="model_load_no_generation" if loaded else "blocked_no_run",
            execution_venue="host_gpu0",
            started_monotonic_ns=started,
            ended_monotonic_ns=time.monotonic_ns(),
        )
        d.atomic_json(
            raw / "runtime.json",
            dict(blocker="upstream_or_worker_failure", current_work_receipt=receipt),
        )
    runtime = json.loads((raw / "runtime.json").read_bytes())
    runtime["reference"] = d.methods.ref(raw / "runtime.json")
    d.progress("measurement_after_validation_before")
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
    checks.append(
        run(
            "cold_replay",
            [py, "-u", str(d.ROOT / d.CLI), "--replay", str(candidate)],
            raw / "validation",
            deadline=300,
        )
    )
    timings["gating_checks_s"] = time.monotonic() - began
    began = time.monotonic()
    receipts = []
    for name, tests in [
        (
            "historical_health",
            [
                "tests/python/test_logit_runtime_9637.py",
                "tests/python/test_logit_runtime_9689.py",
                "tests/python/test_qwen35_single_pass_parity_9687.py",
                "tests/python/test_logit_methods_9126.py",
            ],
        ),
        ("repository_health", ["tests/python"]),
    ]:
        receipts.append(
            run(
                name,
                [str(d.ROOT / ".venv/bin/pytest"), *tests, "-q"],
                raw / "health",
                deadline=max(1, 300 - (time.monotonic() - began)),
            )
        )
    health.update(
        ran=[r["argv"] for r in receipts],
        passed=[r["name"] for r in receipts if r["passed"]],
        failed=[r["name"] for r in receipts if not r["passed"]],
        timeouts=[r["name"] for r in receipts if r["timed_out"]],
        wall_time_s=time.monotonic() - began,
        receipts=receipts,
        failure_details=[
            line
            for r in receipts
            for line in Path(r["stdout_reference"]["path"]).read_text(errors="replace").splitlines()
            if line.startswith(("FAILED ", "ERROR ", "E "))
        ],
    )
    timings["health_run_s"] = time.monotonic() - began
    value = build(
        work, runtime, checks, covered, health, (time.monotonic_ns() - started) / 1e9, timings
    )
    with patch.object(d.diagnosis, "replay", replay):
        published = d.diagnosis.publish(args.output, value, raw)
    print(json.dumps(published), flush=True)
    return 0
