"""REQ-REPORT-9689-PUBLICATION: current checks qualify; historical health reports."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

from carnot.reporting import logit_runtime_9689 as d
from carnot.reporting import logit_runtime_runner_9637 as legacy
from carnot.reporting.current_work_receipt import build_current_work_receipt

run = d.diagnosis.run
REQUIRED = [
    "owned_tests",
    "ruff_check",
    "ruff_format",
    "mypy",
    "spec_coverage",
    "owned_coverage",
    "cold_replay",
]


def coverage(raw: Path) -> d.Json:
    """Use SQLite statement membership with zero exclusions, rather than rounded totals."""
    with patch.object(d.diagnosis, "OWNED", d.OWNED):
        return d.diagnosis.owned_coverage(raw)


def qualify(raw: Path) -> tuple[list[d.Json], d.Json]:
    """Discover direct importers and finish owned checks before any historical health."""
    names = [Path(p).stem for p in d.OWNED]
    tests = sorted(
        {
            d.TEST,
            *(
                str(p.relative_to(d.ROOT))
                for p in (d.ROOT / "tests/python").rglob("test_*.py")
                if any(n in p.read_text() for n in names)
            ),
        }
    )
    py = str(d.ROOT / ".venv/bin/python")
    config = raw / "coverage.ini"
    config.write_text(
        "[run]\nparallel = true\npatch = subprocess\ninclude =\n"
        + "".join("    " + str(d.ROOT / p) + "\n" for p in d.OWNED)
        + "[report]\nexclude_lines =\n"
    )
    prefix = [
        "env",
        "--unset=COVERAGE_PROCESS_START",
        "--unset=PYTEST_ADDOPTS",
        "COVERAGE_FILE=" + str(raw / ".coverage"),
    ]
    commands = [
        (
            "owned_tests",
            [
                *prefix,
                py,
                "-m",
                "coverage",
                "run",
                "--rcfile=" + str(config),
                "-m",
                "pytest",
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                *tests,
            ],
        ),
        ("ruff_check", [py, "-m", "ruff", "check", *d.OWNED, *tests]),
        ("ruff_format", [py, "-m", "ruff", "format", "--check", *d.OWNED, *tests]),
        ("mypy", [py, "-m", "mypy", "--strict", "--follow-imports=silent", *d.OWNED]),
        ("spec_coverage", [py, "scripts/check_spec_coverage.py", *tests]),
    ]
    checks = [run(name, argv, raw / "validation", deadline=300) for name, argv in commands]
    run(
        "coverage_combine",
        [*prefix, py, "-m", "coverage", "combine", "--rcfile=" + str(config)],
        raw / "validation",
    )
    checks.append(
        run(
            "owned_coverage",
            [
                *prefix,
                py,
                "-m",
                "coverage",
                "json",
                "--rcfile=" + str(config),
                "--fail-under=100",
                "-o",
                str(raw / "coverage.json"),
            ],
            raw / "validation",
        )
    )
    return checks, coverage(raw)


def build(
    work: d.Json,
    runtime: d.Json,
    checks: list[d.Json],
    covered: d.Json,
    health: d.Json,
    duration: float,
    timings: d.Json | None = None,
) -> d.Json:
    """Preserve generic schema while deriving this milestone's verdict from current work."""
    runtime = dict(runtime, runtime_ok=d.runtime_valid(work, runtime))
    covered = dict(
        covered, complete=covered.get("complete") is True and covered.get("percent") == 100.0
    )
    with patch.object(legacy, "d", d), patch.object(legacy, "REQUIRED", REQUIRED):
        value = legacy.build(work, runtime, checks, covered, health, duration)
    loaded = (
        runtime["current_work_receipt"]["invocation_counts"].get("model_loads_completed", 0) > 0
    )
    ready = bool(
        value["logit_runtime_ready_score"]
        and value["shard_feasible_score"]
        and covered.get("percent") == 100.0
    )
    value.update(
        experiment_id=9689,
        milestone="2026.12.819",
        logit_runtime_ready_score=int(ready),
        shard_feasible_score=int(ready),
        honest_verdict="complete_positive_frozen_logit_runtime"
        if ready
        else "complete_null_frozen_logit_runtime"
        if loaded
        else "complete_blocked_frozen_logit_runtime",
        verdict_class="positive" if ready else "null" if loaded else "blocked",
        qualified_runtime_config=dict(
            work["recommended_runtime_config"],
            parity_bounds=work["recommended_runtime_config"]["verified_parity_bounds"],
        )
        if ready
        else None,
        boundary_rows=runtime.get("boundary_rows", []),
        vram_envelope_summary={
            k: v
            for k, v in runtime.get("envelope", {}).items()
            if k not in ["statistics", "reduction_token_ids"]
        },
        phase_timings_s=timings or dict(publication_s=0.0),
        preconditions_checked=[*work["checks"], *runtime.get("preconditions_checked", [])],
        model_invocation_status="completed"
        if loaded
        else "attempted"
        if value["current_llm_invocations"]
        else "not_invoked",
    )
    value["gate_check_summary"].extend(
        [
            dict(check="owned_validation", passed=value["required_checks_passed"]),
            dict(check="qualified_runtime", passed=ready),
        ]
    )
    return value


def replay(path: Path) -> d.Json:
    """Reconstruct raw numerics and the entire headline before exposing a candidate."""
    try:
        value = json.loads(path.read_bytes())
        work = value["work"]
        if d.inspect(d.ROOT) != work:
            raise ValueError("authority_or_code_drift")
        runtime = d.diagnosis.authenticated(value["runtime_reference_sidecar"])
        runtime["reference"] = value["runtime_reference_sidecar"]
        rows = d.reduce_units(runtime.get("units", []))
        if rows[:6] != runtime.get("rows", []) or rows[6:] != runtime.get("boundary_rows", []):
            raise ValueError("numeric_reduction_drift")
        if runtime.get("envelope"):
            envelope = runtime["envelope"]
            if (
                d.diagnosis.statistics(
                    d.load(envelope["logits"])[256:], envelope["reduction_token_ids"]
                )
                != envelope["statistics"]
            ):
                raise ValueError("envelope_reduction_drift")
            lengths = d.diagnosis.authenticated(runtime["length_reference"])
            if d.budgets(lengths, runtime["cost"]) != runtime["shard_budget_rows"]:
                raise ValueError("budget_drift")
        for receipt in value["validation_receipts"]:
            for key in ["stdout_reference", "stderr_reference"]:
                r = receipt[key]
                if d.sha256_file(Path(r["path"])) != r["sha256"]:
                    raise ValueError("validation_log_drift")
        if (
            coverage(Path(value["owned_statement_coverage"]["raw"]))
            != value["owned_statement_coverage"]
        ):
            raise ValueError("coverage_drift")
        if (
            build(
                work,
                runtime,
                value["validation_receipts"],
                value["owned_statement_coverage"],
                value["health_run"],
                value["duration_s"],
                value["phase_timings_s"],
            )
            != value
        ):
            raise ValueError("headline_drift")
        return dict(passed=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None) -> int:
    """Run once, record bounded health, then atomically publish verified evidence."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261201")
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--output", type=Path, default=d.ROOT / "results" / (d.NAME + ".json"))
    args = parser.parse_args(argv)
    if args.replay:
        result = replay(args.replay)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    if args.date != "20261201":
        return 1
    if args.worker:
        from carnot.inference.logit_runtime_9689 import worker

        result = worker(json.loads((args.worker / "work.json").read_bytes()), args.worker)
        return int(result["blocker"] is not None)
    started = time.monotonic_ns()
    raw = args.output.parent / "raw" / d.NAME / "invocations" / str(time.time_ns())
    raw.mkdir(parents=True, mode=0o700)
    work = d.inspect(d.ROOT)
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
    began = time.monotonic()
    receipts = []
    for name, tests in [
        (
            "historical_health",
            [
                "tests/python/test_logit_runtime_9637.py",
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
    value = build(work, runtime, checks, covered, health, (time.monotonic_ns() - started) / 1e9)
    with patch.object(d.diagnosis, "replay", replay):
        published = d.diagnosis.publish(args.output, value, raw)
    print(json.dumps(published), flush=True)
    return 0
