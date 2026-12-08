"""REQ-REPORT-9981-PUBLICATION: bound native work and retain cold-replay evidence.

A candidate is reduced before verification; the final artifact records every
check and keeps the historical health run separate from scientific gates.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from typing import Any

import coverage
from datetime import UTC, datetime

from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file

from carnot.reporting import pad1024_runtime_9981 as d
from carnot.testing.code_importers import code_importers


def command(name: str, argv: list[str], raw: Path, timeout: float) -> d.Json:
    """Heartbeat while children run and kill their process group at the safety cap."""
    raw.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    d.progress(name + "_subprocess_before")
    out, err = raw / (name + ".stdout"), raw / (name + ".stderr")
    timed_out = False
    with out.open("w") as stdout, err.open("w") as stderr:
        proc = subprocess.Popen(
            argv,
            cwd="/tmp" if name == "cold_replay" else d.ROOT,
            stdout=stdout,
            stderr=stderr,
            text=True,
            start_new_session=True,
        )
        while True:
            remaining = timeout - (time.monotonic() - began)
            if remaining <= 0:
                timed_out = True
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                break
            try:
                proc.wait(timeout=min(30.0, remaining))
                break
            except subprocess.TimeoutExpired:
                d.progress(name + "_subprocess_heartbeat")
    d.progress(name + "_subprocess_after")
    verifier: d.Json = {}
    if name == "adversarial":
        try:
            report = json.loads(out.read_text())
            reports = report["reports"]
            for row in reports:
                for severity in ["warning", "critical"]:
                    row[severity + "_count"] = sum(
                        f.get("severity") == severity for f in row["flags"]
                    )
            verifier = dict(
                verifier_report=report,
                verifier_passed=bool(reports)
                and all(d.verifier_check(row, timed_out, proc.returncode) for row in reports),
            )
        except (OSError, ValueError, KeyError, TypeError):
            verifier = dict(verifier_passed=False)
    return dict(
        name=name,
        argv=argv,
        passed=verifier.get("verifier_passed", proc.returncode == 0 and not timed_out),
        **verifier,
        exit_code=proc.returncode,
        timed_out=timed_out,
        wall_time_s=time.monotonic() - began,
        stdout_reference=d.ref(out),
        stderr_reference=d.ref(err),
    )


def measure(work: d.Json, raw: Path, budget: float = 3300.0) -> d.Json:
    """Measure one complete rung before deciding whether default needs stress work."""
    began = time.monotonic()
    result: d.Json = dict(runs=[], errors=[], selected_rung_id=None)

    def execute(job: d.Json, rung: str) -> bool:
        remaining = budget - (time.monotonic() - began)
        if remaining <= 0:
            result["errors"] = ["measurement_deadline"]
            return False
        job = dict(job, rung_id=rung)
        child = raw / f"{len(result['runs'])}-{job['kind']}"
        child.mkdir(parents=True, exist_ok=True)
        current = d.rung_work(work, rung)
        atomic_json(child / "work.json", current)
        atomic_json(child / "job.json", job)
        keys = sorted(
            {"CUBLAS_WORKSPACE_CONFIG"}
            | {k for k in os.environ if k.startswith(("CUDA_", "GGML_CUDA_"))}
        )
        env = (
            {"CUDA_VISIBLE_DEVICES": ""} if job["kind"] == "cpu" else current["config"]["env_vars"]
        )
        argv = [
            "env",
            *["--unset=" + k for k in keys],
            *[k + "=" + v for k, v in env.items()],
            str(d.ROOT / ".venv/bin/python"),
            "-u",
            str(d.ROOT / d.CLI),
            "--worker",
            str(child),
        ]
        receipt = command("worker", argv, child, remaining)
        path = child / "runtime.json"
        run = (
            json.loads(path.read_bytes())
            if path.exists()
            else dict(job=job, error="subprocess_failed_or_timed_out", records=[])
        )
        if not receipt["passed"]:
            run["error"] = run.get("error") or "subprocess_failed_or_timed_out"
        run["subprocess_receipt"] = receipt
        if job["kind"] == "cpu":
            run["cpu_isolation"] = dict(
                d.isolation(
                    run, Path(receipt["stderr_reference"]["path"]).read_text(errors="replace")
                ),
                stderr_reference=receipt["stderr_reference"],
            )
        atomic_json(child / "measured.json", run)
        result["runs"].append(run)
        atomic_json(raw / "runtime.json", result)
        return True

    def full(rung: str) -> None:
        d.progress(rung + "_full_before")
        jobs = [dict(kind="gpu", process=i) for i in range(3)] + [
            dict(kind="fresh", unit_index=i, mode=mode) for i in range(6) for mode in d.MODES
        ]
        for job in jobs:
            if not execute(job, rung):
                break
        d.progress(rung + "_full_after")

    full(d.RUNG_IDS[0])
    if not execute(dict(kind="cpu"), d.RUNG_IDS[0]):
        return result
    first = d.reduce(work, d.rung_runs(result, d.RUNG_IDS[0]))
    if d.fallback_needed(first):
        full(d.RUNG_IDS[1])
    result["selected_rung_id"] = d.select_rung(
        [d.reduce(work, d.rung_runs(result, rung)) for rung in d.RUNG_IDS]
    )
    return result


def owned_coverage(raw: Path) -> d.Json:
    """Count owned executable statements, refusing exclusions and absent execution."""
    cov = coverage.Coverage(data_file=str(raw / "coverage"), config_file=False)
    cov.combine()
    cov.save()
    cov.load()
    rows: list[d.Json] = []
    for path in d.OWNED:
        _, statements, excluded, missing_lines, _ = cov.analysis2(str(d.ROOT / path))
        rows.append(
            dict(
                path=path,
                statements=len(statements),
                missing=len(missing_lines),
                excluded=len(excluded),
                missing_lines=missing_lines,
            )
        )
    total, missing = sum(v["statements"] for v in rows), sum(v["missing"] for v in rows)
    return dict(
        percent_covered=100.0 * (total - missing) / total if total else 0.0,
        missing=missing,
        excluded=sum(v["excluded"] for v in rows),
        files=d.OWNED,
        per_file=rows,
        data_reference=d.ref(raw / "coverage"),
    )


def qualify(raw: Path) -> tuple[list[d.Json], d.Json]:
    py = str(d.ROOT / ".venv/bin/python")
    files = [*d.OWNED, d.TEST]
    importers = code_importers(d.ROOT, d.OWNED, d.TEST)
    consumers = [p for p in importers if p.startswith("tests/")]
    checks = [
        command(
            "owned_pytest",
            [
                "env",
                "COVERAGE_FILE=" + str(raw / "coverage"),
                py,
                "-m",
                "coverage",
                "run",
                "--rcfile=/dev/null",
                "--parallel-mode",
                "--include=" + ",".join(d.OWNED),
                "-m",
                "pytest",
                "-n",
                "0",
                "-o",
                "addopts=",
                "--no-cov",
                d.TEST,
                *consumers,
                "-q",
            ],
            raw / "validation",
            300,
        )
    ]
    checks.append(
        dict(
            name="zero_importers",
            passed=checks[0]["passed"] and len(consumers) == len(importers),
            importers=importers,
            method="python_AST",
        )
    )
    for name, argv in [
        ("ruff", [str(d.ROOT / ".venv/bin/ruff"), "check", *files]),
        ("format", [str(d.ROOT / ".venv/bin/ruff"), "format", "--check", *files]),
        (
            "mypy",
            [
                str(d.ROOT / ".venv/bin/mypy"),
                "--config-file=/dev/null",
                "--strict",
                "--follow-imports=silent",
                "--ignore-missing-imports",
                *d.OWNED,
            ],
        ),
        ("spec", [py, "scripts/check_spec_coverage.py", d.TEST]),
    ]:
        checks.append(command(name, argv, raw / "validation", 180))
    return checks, owned_coverage(raw)


def replay(path: Path) -> d.Json:
    """Rehash all evidence and recompute reductions, not just the aggregate checksum."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        if canonical_hash(value) != checksum:
            raise ValueError("artifact_checksum_mismatch")
        runtime = d.authenticated(value["runtime_reference_sidecar"])
        seen: dict[str, str] = {}

        def verify(node: Any) -> None:
            if isinstance(node, dict):
                if "path" in node and "sha256" in node:
                    observed = seen.get(node["path"]) or sha256_file(Path(node["path"]))
                    if observed != node["sha256"]:
                        raise ValueError("evidence_hash_mismatch")
                    seen[node["path"]] = observed
                for child in node.values():
                    verify(child)
            elif isinstance(node, list):
                for child in node:
                    verify(child)

        verify(value)
        verify(runtime)
        rebuilt = d.build(
            value["work"],
            runtime,
            value["gate_check_summary"],
            value["owned_statement_coverage"],
            value["health_run"],
            value["duration_s"],
            value["phase_timings_s"],
        )
        if rebuilt != {k: v for k, v in value.items() if k != "runtime_reference_sidecar"}:
            raise ValueError("artifact_reduction_drift")
        return dict(passed=True, authenticated_file_count=len(seen))
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def publish(path: Path, raw: Path, value: d.Json) -> None:
    value.pop("reproducibility_checksum", None)
    value["runtime_reference_sidecar"] = d.ref(raw / "runtime.json")
    value["reproducibility_checksum"] = canonical_hash(value)
    if len(json.dumps(value).encode()) >= 10_000_000:
        raise ValueError("primary_too_large")
    atomic_json(path, value)


def health_run(raw: Path) -> d.Json:
    """Run the requested full suite once with its own non-gating 180-second cap."""
    receipt = command(
        "repository_health",
        [str(d.ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
        raw / "health",
        180,
    )
    failures = [
        line
        for key in ["stdout_reference", "stderr_reference"]
        for line in Path(receipt[key]["path"]).read_text(errors="replace").splitlines()
        if line.startswith(("FAILED ", "ERROR ", "E "))
    ]
    return dict(
        ran=[receipt["argv"]],
        passed=[receipt["name"]] if receipt["passed"] else [],
        failed=[] if receipt["passed"] else [receipt["name"]],
        timeouts=[receipt["name"]] if receipt["timed_out"] else [],
        wall_time_s=receipt["wall_time_s"],
        affects_gate=False,
        failure_details=failures,
        receipts=[receipt],
    )


def retained_runtime(work: d.Json, path: Path) -> d.Json:
    """Authenticate completed current-task native work before rerunning score validation."""
    runtime: d.Json = d.authenticated(d.ref(path))
    for run in runtime["runs"]:
        if run.get("target_model") != work["model"]:
            raise ValueError("retained_model_drift")
        cpu = run["job"]["kind"] == "cpu"
        config = d.rung_work(work, run["job"].get("rung_id", d.RUNG_IDS[0]))["config"]
        kwargs = dict(config["llama_kwargs"])
        if cpu:
            kwargs.update(n_gpu_layers=0, flash_attn=False)
        if run.get("llama_kwargs") != kwargs or run.get("env_vars") != (
            {"CUDA_VISIBLE_DEVICES": ""} if cpu else config["env_vars"]
        ):
            raise ValueError("retained_config_drift")
    original = path.parent / "0-gpu/work.json"
    clock = path.parent / "phase_clock.jsonl"
    worker_path = d.ROOT / d.OWNED[1]
    if original.exists():
        pins = {
            Path(r["path"]).name: r["sha256"]
            for r in d.authenticated(d.ref(original))["code_references"]
        }
        if pins.get(worker_path.name) != sha256_file(worker_path):
            raise ValueError("retained_worker_drift")
    runtime["retained_measurement"] = dict(
        runtime_reference=d.ref(path),
        original_work_reference=d.ref(original) if original.exists() else None,
        original_phase_clock_reference=d.ref(clock) if clock.exists() else None,
        unchanged_worker_reference=d.ref(worker_path),
        inference_repeated=False,
        timing_scope="Original native-work clocks retained; verification restart has its own runner-entry clock",
    )
    return runtime


def phase(timings: d.Json, name: str, began: float, raw: Path) -> None:
    """Append a nonoverlapping runner-entry span; an existing phase cannot be replaced."""
    if name in timings:
        raise ValueError("duplicate_phase")
    start = list(timings.values())[-1]["end_s"] if timings else 0.0
    end = time.monotonic() - began
    span = dict(start_s=start, end_s=end, duration_s=end - start)
    with (raw / "phase_clock.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(phase=name, **span)) + "\n")
        stream.flush()
    timings[name] = span
    d.progress(name + "_after")


def main(argv: list[str] | None = None, entry_clock: float | None = None) -> int:
    began = entry_clock if entry_clock is not None else time.monotonic()
    d.progress("runner_entry_startup")
    started_utc = datetime.now(UTC).isoformat()
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261208")
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--reuse-runtime", type=Path)
    parser.add_argument("--output", type=Path, default=d.ROOT / "results" / (d.NAME + ".json"))
    args = parser.parse_args(argv)
    if args.replay:
        result = replay(args.replay)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    if args.date != "20261208":
        return 1
    if args.worker:
        from carnot.reporting.pad1024_runtime_worker_9981 import worker

        result = worker(
            json.loads((args.worker / "work.json").read_bytes()),
            json.loads((args.worker / "job.json").read_bytes()),
            args.worker,
        )
        return int(result["error"] is not None)
    raw = args.output.parent / "raw" / d.NAME / "invocations" / str(time.time_ns())
    raw.mkdir(parents=True, mode=0o700)
    timings: d.Json = {}
    d.progress("authority_before")
    work = d.source(d.ROOT)
    work["code_references"] = [d.ref(d.ROOT / path) for path in [*d.OWNED, d.TEST]]
    work["task_timestamps"] = dict(started_utc=started_utc)
    phase(timings, "input_load", began, raw)
    d.progress("measurement_before")
    if args.reuse_runtime:
        runtime = retained_runtime(work, args.reuse_runtime)
        work["retained_measurement"] = runtime["retained_measurement"]
    else:
        runtime = measure(work, raw, max(0.0, 3300.0 - (time.monotonic() - began)))
    atomic_json(raw / "runtime.json", runtime)
    phase(timings, "measurement", began, raw)
    d.progress("owned_gates_before")
    checks, covered = qualify(raw)
    phase(timings, "owned_gates", began, raw)
    health: d.Json = dict(
        ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
    )
    candidate = raw / "candidate.json"
    publish(
        candidate,
        raw,
        d.build(work, runtime, checks, covered, health, time.monotonic() - began, timings),
    )
    py = str(d.ROOT / ".venv/bin/python")
    checks.append(
        command(
            "cold_replay",
            [py, "-u", str(d.ROOT / d.CLI), "--replay", str(candidate)],
            raw / "validation",
            300,
        )
    )
    for name, script_args in [
        ("adversarial", ["scripts/adversarial_verify.py", str(candidate), "--json"]),
        ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]:
        checks.append(command(name, [py, *script_args], raw / "validation", 180))
    phase(timings, "artifact_gates", began, raw)
    d.progress("health_before")
    health = health_run(raw)
    phase(timings, "health", began, raw)
    d.progress("publication_before")
    value = d.build(work, runtime, checks, covered, health, 0.0, timings)
    work["task_timestamps"]["ended_utc"] = datetime.now(UTC).isoformat()
    work["task_timestamps"]["wall_time_s"] = time.monotonic() - began
    phase(timings, "publication", began, raw)
    work["task_clock_reference"] = d.ref(raw / "phase_clock.jsonl")
    value.update(
        duration_s=time.monotonic() - began,
        task_timestamps=work["task_timestamps"],
        task_clock_reference=work["task_clock_reference"],
    )
    publish(args.output, raw, value)
    d.progress("artifact_write_after")
    print(
        json.dumps(
            dict(
                path=str(args.output),
                honest_verdict=value["honest_verdict"],
                pad1024_runtime_ready_score=value["pad1024_runtime_ready_score"],
                dual_pass_isolation_ready_score=value["dual_pass_isolation_ready_score"],
            )
        ),
        flush=True,
    )
    return 0
