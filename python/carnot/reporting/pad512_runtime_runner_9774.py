"""REQ-REPORT-9774-PUBLICATION: bound native work and retain cold-replay evidence.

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

from carnot.reporting import pad512_runtime_9774 as d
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
                proc.wait(timeout=min(60.0, remaining))
                break
            except subprocess.TimeoutExpired:
                d.progress(name + "_subprocess_heartbeat")
    d.progress(name + "_subprocess_after")
    return dict(
        name=name,
        argv=argv,
        passed=proc.returncode == 0 and not timed_out,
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
        d.atomic_json(child / "work.json", current)
        d.atomic_json(child / "job.json", job)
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
        d.atomic_json(child / "measured.json", run)
        result["runs"].append(run)
        d.atomic_json(raw / "runtime.json", result)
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
    else:
        d.progress(d.RUNG_IDS[1] + "_diagnostic_before")
        execute(dict(kind="comparison", process=0), d.RUNG_IDS[1])
        d.progress(d.RUNG_IDS[1] + "_diagnostic_after")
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
    rows = []
    for path in d.OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(d.ROOT / path))
        rows.append(
            dict(
                path=path,
                statements=len(statements),
                missing=len(missing),
                excluded=len(excluded),
                missing_lines=missing,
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
                "-q",
            ],
            raw / "validation",
            300,
        )
    ]
    importers = code_importers(d.ROOT, d.OWNED, d.TEST)
    checks.append(
        dict(name="zero_importers", passed=not importers, importers=importers, method="python_AST")
    )
    for name, argv in [
        ("ruff", [str(d.ROOT / ".venv/bin/ruff"), "check", *files]),
        ("format", [str(d.ROOT / ".venv/bin/ruff"), "format", "--check", *files]),
        ("mypy", [str(d.ROOT / ".venv/bin/mypy"), "--strict", "--follow-imports=silent", *d.OWNED]),
        ("spec", [py, "scripts/check_spec_coverage.py", d.TEST]),
    ]:
        checks.append(command(name, argv, raw / "validation", 180))
    return checks, owned_coverage(raw)


def replay(path: Path) -> d.Json:
    """Rehash all evidence and recompute reductions, not just the aggregate checksum."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        if d.canonical_hash(value) != checksum:
            raise ValueError("artifact_checksum_mismatch")
        runtime = d.authenticated(value["runtime_reference_sidecar"])
        seen: dict[str, str] = {}

        def verify(node: Any) -> None:
            if isinstance(node, dict):
                if "path" in node and "sha256" in node:
                    observed = seen.get(node["path"]) or d.sha256_file(Path(node["path"]))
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
    value["reproducibility_checksum"] = d.canonical_hash(value)
    if len(json.dumps(value).encode()) >= 10_000_000:
        raise ValueError("primary_too_large")
    d.atomic_json(path, value)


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261204")
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--output", type=Path, default=d.ROOT / "results" / (d.NAME + ".json"))
    args = parser.parse_args(argv)
    if args.replay:
        result = replay(args.replay)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    if args.date != "20261204":
        return 1
    if args.worker:
        from carnot.reporting.pad512_runtime_worker_9774 import worker

        result = worker(
            json.loads((args.worker / "work.json").read_bytes()),
            json.loads((args.worker / "job.json").read_bytes()),
            args.worker,
        )
        return int(result["error"] is not None)
    began = time.monotonic()
    raw = args.output.parent / "raw" / d.NAME / "invocations" / str(time.time_ns())
    raw.mkdir(parents=True, mode=0o700)
    d.progress("authority_before")
    work = d.source(d.ROOT)
    work["code_references"] = [d.ref(d.ROOT / path) for path in [*d.OWNED, d.TEST]]
    setup_s = time.monotonic() - began
    d.progress("authority_after_gating_before")
    phase = time.monotonic()
    checks, covered = qualify(raw)
    gate_duration = time.monotonic() - phase
    d.progress("gating_after_measurement_before")
    runtime = measure(work, raw, 3300.0)
    d.atomic_json(raw / "runtime.json", runtime)
    timings = {
        key: sum(run.get("phase_timings_s", {}).get(key, 0.0) for run in runtime["runs"])
        for key in ["queue_s", "model_load_s", "inference_s"]
    }
    timings.update(setup_s=setup_s, validation_s=gate_duration, artifact_write_s=0.0)
    d.progress("measurement_after_validation_before")
    phase = time.monotonic()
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
            180,
        )
    )
    for name, script_args in [
        ("adversarial", ["scripts/adversarial_verify.py", str(candidate), "--json"]),
        ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]:
        checks.append(command(name, [py, *script_args], raw / "validation", 180))
    timings["validation_s"] += time.monotonic() - phase
    d.progress("validation_after_health_before")
    health = health_run(raw)
    d.progress("health_after_artifact_write_before")
    phase = time.monotonic()
    value = d.build(work, runtime, checks, covered, health, time.monotonic() - began, timings)
    publish(candidate, raw, value)
    timings["artifact_write_s"] = time.monotonic() - phase
    value["phase_timings_s"] = dict(timings)
    value["duration_s"] = time.monotonic() - began
    publish(args.output, raw, value)
    d.progress("artifact_write_after")
    print(
        json.dumps(
            dict(
                path=str(args.output),
                honest_verdict=value["honest_verdict"],
                pad512_runtime_ready_score=value["pad512_runtime_ready_score"],
                dual_pass_isolation_ready_score=value["dual_pass_isolation_ready_score"],
            )
        ),
        flush=True,
    )
    return 0
