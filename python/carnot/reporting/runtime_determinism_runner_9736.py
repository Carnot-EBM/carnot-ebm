"""REQ-REPORT-9736-PUBLICATION: bounded measurement, owned gates and honest artifacts."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import selectors
import signal
import subprocess
import time
from typing import Any

import coverage

from carnot.reporting import runtime_determinism_9736 as d

REQUIRED = d.REQUIRED


def command(name: str, argv: list[str], raw: Path, timeout: float) -> d.Json:
    """Retain real command receipts and kill the whole child group on safety timeout."""
    raw.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    d.progress(name + "_subprocess_before")
    out, err = raw / (name + ".stdout"), raw / (name + ".stderr")
    timed_out = False
    with out.open("w") as stdout, err.open("w") as stderr:
        proc = subprocess.Popen(
            argv,
            cwd=d.ROOT,
            stdout=subprocess.PIPE,
            stderr=stderr,
            text=True,
            start_new_session=True,
        )
        assert proc.stdout is not None
        selector = selectors.DefaultSelector()
        selector.register(proc.stdout, selectors.EVENT_READ)
        heartbeat = began
        while selector.get_map():
            now = time.monotonic()
            if now - began >= timeout:
                timed_out = True
                os.killpg(proc.pid, signal.SIGKILL)
                break
            if now - heartbeat >= 60:
                d.progress(name + "_subprocess_heartbeat")
                heartbeat = now
            for key, _ in selector.select(min(1, max(0.001, timeout - (now - began)))):
                line = key.fileobj.readline()
                if line:
                    stdout.write(line)
                    stdout.flush()
                    if line.startswith("[exp9736]") and "_forward_" not in line:
                        print(line.rstrip(), flush=True)
                else:
                    selector.unregister(key.fileobj)
        proc.wait()
        proc.stdout.close()
        selector.close()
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


def isolation(runtime: d.Json, receipt: d.Json) -> d.Json:
    text = Path(receipt["stderr_reference"]["path"]).read_text(errors="replace")
    backends = [
        int(v) for v in re.findall(r"(?:n_backends|backend_ptrs.size\(\))\s*=\s*(\d+)", text)
    ]
    offloads = re.findall(r"offloaded (\d+)/(\d+) layers", text)
    buffers = len(re.findall(r"CUDA\d* compute buffer", text))
    return dict(
        cpu_only_verified=runtime.get("env_vars") == {"CUDA_VISIBLE_DEVICES": ""}
        and runtime.get("llama_kwargs", {}).get("n_gpu_layers") == 0
        and backends == [1]
        and not offloads
        and buffers == 0,
        backend_counts=backends,
        offloaded_layers=offloads,
        cuda_compute_buffer_occurrences=buffers,
        stderr_reference=receipt["stderr_reference"],
    )


def measure(work: d.Json, raw: Path) -> d.Json:
    """Measure every rung before choosing a winner, with CPU and GPU models serial."""
    began = time.monotonic()
    result: d.Json = dict(
        stress_canary_rows=[],
        cpu_reference_rows=[],
        cpu_isolation=[],
        current_work_receipts=[],
        gpu_telemetry=[],
        phase_timings_s={},
        errors=[],
    )

    def execute(kind: str, rung: d.Json, pad: int) -> d.Json:
        child = raw / f"{kind}-{rung['rung_id']}-{pad}"
        child.mkdir(parents=True, exist_ok=True)
        d.atomic_json(child / "work.json", work)
        d.atomic_json(child / "job.json", dict(kind=kind, rung=rung, pad_length=pad))
        keys = sorted(
            {"CUBLAS_WORKSPACE_CONFIG"}
            | {k for k in os.environ if k.startswith(("CUDA_", "GGML_CUDA_"))}
        )
        env = dict(CUDA_VISIBLE_DEVICES="") if kind == "cpu" else rung["env_vars"]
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
        receipt = command(kind, argv, child, max(0.01, 3300 - (time.monotonic() - began)))
        path = child / "runtime.json"
        runtime = (
            json.loads(path.read_bytes())
            if path.exists()
            else dict(error="subprocess_failed_or_timed_out", records=[])
        )
        runtime["subprocess_receipt"] = receipt
        result["phase_timings_s"][child.name] = receipt["wall_time_s"]
        result["current_work_receipts"].extend(
            [runtime["current_work_receipt"]] if "current_work_receipt" in runtime else []
        )
        result["gpu_telemetry"].extend(runtime.get("gpu_telemetry", []))
        if runtime.get("error"):
            result["errors"].append(dict(phase=child.name, error=runtime["error"]))
        d.atomic_json(child / "measured.json", runtime)
        return runtime

    ladder = d.ladder(work)
    cpu = execute("cpu", ladder[0], 256)
    result["cpu_isolation"].append(isolation(cpu, cpu["subprocess_receipt"]))
    for rung in ladder:
        attempt = execute("stress", rung, 256)
        row = dict(rung, **{k: v for k, v in attempt.get("canary", {}).items() if k not in rung})
        row.update(
            error=attempt.get("error"),
            gpu_telemetry=attempt.get("gpu_telemetry", []),
            worker_reference=d.ref(raw / f"stress-{rung['rung_id']}-256" / "measured.json"),
        )
        for key, default in dict(
            repeats_run=0, glitch_count=0, glitch_indices=[], max_abs_logit_error=None
        ).items():
            row.setdefault(key, default)
        row["cpu_reference_rows"] = (
            d.summarize(attempt["records"][:2], cpu["records"][:2], work, 2)[0]
            if len(attempt["records"]) >= 2 and len(cpu["records"]) >= 2
            else []
        )
        result["stress_canary_rows"].append(row)
        d.atomic_json(raw / "partial.json", result)
    selected = d.select(result["stress_canary_rows"])
    if selected is not None:
        chosen = {
            k: selected[k] for k in ["rung_id", "env_vars", "llama_kwargs", "cuda_device_index"]
        }
        result["selected"] = chosen
        q = execute("qualification", chosen, 256)
        result["qualification"] = q
        if len(q["records"]) >= 6 and len(cpu["records"]) == 6:
            result["cpu_reference_rows"], result["cpu_alignment_summary"] = d.summarize(
                q["records"][:6], cpu["records"], work, 6
            )
        pad = execute("pad1024", chosen, 1024)
        result["pad1024"] = pad
        cpu1024 = execute("cpu", chosen, 1024)
        result["cpu_isolation"].append(isolation(cpu1024, cpu1024["subprocess_receipt"]))
        if len(pad["records"]) >= 2 and len(cpu1024["records"]) == 2:
            result["pad1024_cpu_rows"], result["pad1024_cpu_summary"] = d.summarize(
                pad["records"][:2], cpu1024["records"], work, 2
            )
    result["phase_timings_s"]["measurement_total_s"] = time.monotonic() - began
    return result


def owned_coverage(raw: Path) -> d.Json:
    """Count actual executed statement membership; no exclusion can inflate the score."""
    cov = coverage.Coverage(data_file=str(raw / "coverage"), config_file=False)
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
    total, missing = sum(r["statements"] for r in rows), sum(r["missing"] for r in rows)
    return dict(
        percent_covered=100.0 * (total - missing) / total if total else 0.0,
        missing=missing,
        excluded=sum(r["excluded"] for r in rows),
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
    importers = [
        str(p.relative_to(d.ROOT))
        for parent in ["python", "tests", "scripts"]
        for p in (d.ROOT / parent).rglob("*.py")
        if str(p.relative_to(d.ROOT)) not in files
        and any(Path(f).stem in p.read_text(errors="replace") for f in d.OWNED)
    ]
    checks.append(dict(name="zero_importers", passed=not importers, importers=importers))
    for name, argv in [
        ("ruff", [str(d.ROOT / ".venv/bin/ruff"), "check", *files]),
        ("format", [str(d.ROOT / ".venv/bin/ruff"), "format", "--check", *files]),
        ("mypy", [str(d.ROOT / ".venv/bin/mypy"), "--strict", "--follow-imports=silent", *d.OWNED]),
        ("spec", [py, "scripts/check_spec_coverage.py", d.TEST]),
    ]:
        checks.append(command(name, argv, raw / "validation", 180))
    return checks, owned_coverage(raw)


def replay(path: Path) -> d.Json:
    """Rebuild reported decisions and authenticate all referenced raw evidence."""
    try:
        value = json.loads(path.read_bytes())
        digest = value.pop("reproducibility_checksum")
        if d.canonical_hash(value) != digest:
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
    value["runtime_reference_sidecar"] = d.ref(raw / "runtime.json")
    value["reproducibility_checksum"] = d.canonical_hash(value)
    d.atomic_json(path, value)


def health_run(raw: Path) -> d.Json:
    began = time.monotonic()
    historical = sorted(
        str(p.relative_to(d.ROOT))
        for p in (d.ROOT / "tests/python").glob("test_logit_runtime_*.py")
    )
    receipts = []
    for name, tests in [
        ("older_runtime_health", historical),
        ("repository_health", ["tests/python"]),
    ]:
        receipts.append(
            command(
                name,
                [str(d.ROOT / ".venv/bin/pytest"), *tests, "-q"],
                raw / "health",
                max(0.01, 300 - (time.monotonic() - began)),
            )
        )
    failures = [
        line
        for rec in receipts
        for key in ["stdout_reference", "stderr_reference"]
        for line in Path(rec[key]["path"]).read_text(errors="replace").splitlines()
        if line.startswith(("FAILED ", "ERROR ", "E "))
    ]
    return dict(
        ran=[r["argv"] for r in receipts],
        passed=[r["name"] for r in receipts if r["passed"]],
        failed=[r["name"] for r in receipts if not r["passed"]],
        timeouts=[r["name"] for r in receipts if r["timed_out"]],
        wall_time_s=time.monotonic() - began,
        affects_gate=False,
        failure_details=failures,
        receipts=receipts,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261203")
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--output", type=Path, default=d.ROOT / "results" / (d.NAME + ".json"))
    args = parser.parse_args(argv)
    if args.replay:
        result = replay(args.replay)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    if args.date != "20261203":
        return 1
    if args.worker:
        from carnot.reporting.runtime_determinism_worker_9736 import worker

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
    timings = dict(authority_s=time.monotonic() - began)
    d.progress("authority_after_measurement_before")
    runtime = measure(work, raw)
    d.atomic_json(raw / "runtime.json", runtime)
    d.progress("measurement_after_gating_before")
    phase = time.monotonic()
    checks, covered = qualify(raw)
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
    timings["gating_s"] = time.monotonic() - phase
    d.progress("gating_after_health_before")
    health = health_run(raw)
    timings["health_s"] = health["wall_time_s"]
    d.progress("health_after_publication_before")
    value = d.build(work, runtime, checks, covered, health, time.monotonic() - began, timings)
    publish(args.output, raw, value)
    for name, script_args in [
        ("adversarial", ["scripts/adversarial_verify.py", str(args.output), "--json"]),
        ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(args.output)]),
    ]:
        receipt = command(name, [py, *script_args], raw / "publication", 180)
        checks.append(receipt)
    value = d.build(work, runtime, checks, covered, health, time.monotonic() - began, timings)
    publish(args.output, raw, value)
    d.progress("publication_after")
    print(
        json.dumps(
            dict(
                path=str(args.output),
                honest_verdict=value["honest_verdict"],
                runtime_determinism_ready_score=value["runtime_determinism_ready_score"],
                pad1024_ready_score=value["pad1024_ready_score"],
            )
        ),
        flush=True,
    )
    return 0
