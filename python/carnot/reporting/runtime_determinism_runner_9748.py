"""REQ-REPORT-9748-PUBLICATION: bound live work and publish authenticated reductions.

Owned checks decide qualification. The repository suite runs once, after those
checks, with a separate time limit and no influence on the experiment verdict.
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

from carnot.reporting import runtime_determinism_9748 as d


def command(name: str, argv: list[str], raw: Path, timeout: float) -> d.Json:
    """Keep command output and kill the process group if a safety deadline expires."""
    raw.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    d.progress(name + "_subprocess_before")
    out, err = raw / (name + ".stdout"), raw / (name + ".stderr")
    timed_out = False
    with out.open("w") as stdout, err.open("w") as stderr:
        proc = subprocess.Popen(
            argv, cwd=d.ROOT, stdout=stdout, stderr=stderr, text=True, start_new_session=True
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
    """Run serial ablations, conditional consensus and both padding qualifications."""
    began = time.monotonic()
    result: d.Json = dict(
        stress_canary_rows=[],
        consensus_canary_rows=[],
        cpu_isolation=[],
        current_work_receipts=[],
        gpu_telemetry=[],
        phase_timings_s={},
        errors=[],
        cross_process_rows=[],
        worker_references=[],
    )

    def execute(
        kind: str,
        rung: d.Json,
        pad: int,
        tag: str = "",
        mode: str = "single_pass",
        canonical: str = "",
    ) -> d.Json:
        remaining = budget - (time.monotonic() - began)
        if remaining <= 0:
            result["errors"].append(dict(phase=kind, error="measurement_deadline"))
            return dict(error="measurement_deadline", records=[])
        child = raw / f"{kind}-{rung['rung_id']}-{pad}{tag}"
        child.mkdir(parents=True, exist_ok=True)
        d.atomic_json(child / "work.json", work)
        d.atomic_json(
            child / "job.json",
            dict(
                kind=kind,
                rung=rung,
                pad_length=pad,
                execution_mode=mode,
                canonical_sha256=canonical,
            ),
        )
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
        receipt = command(kind, argv, child, remaining)
        path = child / "runtime.json"
        runtime = (
            json.loads(path.read_bytes())
            if path.exists()
            else dict(error="subprocess_failed_or_timed_out", records=[])
        )
        runtime["subprocess_receipt"] = receipt
        if not receipt["passed"]:
            runtime["error"] = runtime.get("error") or "subprocess_failed_or_timed_out"
        result["phase_timings_s"][child.name] = receipt["wall_time_s"]
        if "current_work_receipt" in runtime:
            result["current_work_receipts"].append(runtime["current_work_receipt"])
        result["gpu_telemetry"].extend(runtime.get("gpu_telemetry", []))
        if runtime.get("error"):
            result["errors"].append(dict(phase=child.name, error=runtime["error"]))
        if kind == "cpu":
            isolated = d.isolation(
                runtime, Path(receipt["stderr_reference"]["path"]).read_text(errors="replace")
            )
            result["cpu_isolation"].append(
                dict(isolated, stderr_reference=receipt["stderr_reference"])
            )
        d.atomic_json(child / "measured.json", runtime)
        result["worker_references"].append(d.ref(child / "measured.json"))
        return runtime

    def align(gpu: d.Json, cpu: d.Json, count: int) -> tuple[list[d.Json], d.Json]:
        if len(gpu.get("records", [])) < count or len(cpu.get("records", [])) < count:
            return [], dict(passed=False)
        return d.summarize(gpu["records"], cpu["records"], work, count)

    rungs = d.ladder(work)
    d.progress("stage_A_cpu_reference_before")
    cpu = execute("cpu", rungs[0], 256)
    d.progress("stage_A_ablation_before")
    chosen: d.Json | None = None
    mode = "single_pass"
    for rung in rungs:
        attempt = execute("stress", rung, 256)
        cpu_rows, summary = align(attempt, cpu, 2)
        row = dict(
            rung,
            **attempt.get("canary", {}),
            error=attempt.get("error"),
            cpu_reference_rows=cpu_rows,
            cpu_alignment_passed=summary["passed"],
        )
        result["stress_canary_rows"].append(row)
        d.atomic_json(raw / "partial.json", result)
        if d.canary_clean(row, 200) and summary["passed"]:
            chosen = rung
            break
    if (
        chosen is None
        and len(result["stress_canary_rows"]) == 3
        and all(row.get("glitch_count", 0) > 0 for row in result["stress_canary_rows"])
    ):
        eligible = [
            row
            for row in result["stress_canary_rows"]
            if len(row["cpu_reference_rows"]) == 2
            and all(
                r["correlations"][k]["pearson"] is not None
                for r in row["cpu_reference_rows"]
                for k in d.STATS
            )
        ]
        if eligible:
            best = max(
                eligible,
                key=lambda row: (
                    min(
                        r["correlations"][k]["pearson"]
                        for r in row["cpu_reference_rows"]
                        for k in d.STATS
                    ),
                    row["rung_id"] == rungs[0]["rung_id"],
                ),
            )
            chosen = next(rung for rung in rungs if rung["rung_id"] == best["rung_id"])
            mode = "consensus_3of7"
            d.progress("stage_B_consensus_before")
            attempt = execute(
                "consensus", chosen, 256, mode=mode, canonical=best["canonical_sha256"]
            )
            result["consensus_canary_rows"] = [attempt.get("canary", {})]
            result["consensus_telemetry"] = attempt.get("consensus_telemetry", {})
            d.progress("stage_B_consensus_after")
    result["execution_mode"] = mode
    if chosen is not None:
        result["selected"] = chosen
        d.progress("stage_C_pad256_before")
        q = execute("qualification", chosen, 256, mode=mode)
        result["qualification"] = q
        result["cpu_reference_rows"], result["cpu_alignment_summary"] = align(q, cpu, 6)
        for process in range(3):
            cross = execute("cross", chosen, 256, tag=f"-{process}", mode=mode)
            for g in cross.get("records", []):
                candidates = q.get("records", []) if g["unit_index"] != 7 else []
                if g["unit_index"] == 7:
                    canary = next(
                        row
                        for row in result["stress_canary_rows"]
                        if row["rung_id"] == chosen["rung_id"]
                    )
                    reference = canary["canonical_vector"]
                else:
                    matches = [c for c in candidates if c["unit_index"] == g["unit_index"]]
                    if not matches:
                        continue
                    reference = matches[0]["logits"]
                result["cross_process_rows"].append(
                    dict(
                        process_index=process,
                        unit_index=g["unit_index"],
                        **d.exact(d.authenticated(reference), d.authenticated(g["logits"])),
                    )
                )
        d.progress("stage_C_pad256_after_pad1024_before")
        pad = execute("pad1024", chosen, 1024, mode=mode)
        result["pad1024"] = pad
        cpu1024 = execute("cpu", chosen, 1024)
        result["pad1024_cpu_rows"], result["pad1024_cpu_summary"] = align(pad, cpu1024, 2)
        if mode == "consensus_3of7":
            calls = [
                c
                for p in raw.glob("*/consensus-calls.json")
                for c in json.loads(p.read_bytes())["calls"]
            ]
            result["all_consensus_telemetry"] = d.consensus_summary(calls)
        d.progress("stage_C_pad1024_after")
    result["phase_timings_s"]["measurement_total_s"] = time.monotonic() - began
    return result


def owned_coverage(raw: Path) -> d.Json:
    """Count executed statements from coverage data without accepting exclusions."""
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
    """Authenticate all evidence and recompute scores before accepting a frozen result."""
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
                    fresh = node["path"] not in seen
                    seen[node["path"]] = observed
                    current = Path(value["runtime_reference_sidecar"]["path"]).parent
                    if (
                        fresh
                        and str(node["path"]).endswith(".json")
                        and Path(node["path"]).is_relative_to(current)
                    ):
                        verify(json.loads(Path(node["path"]).read_bytes()))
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
    """Run the full repository suite once; record failures without changing a gate."""
    receipt = command(
        "repository_health",
        [str(d.ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
        raw / "health",
        300,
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
        from carnot.reporting.runtime_determinism_worker_9748 import worker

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
    runtime = measure(work, raw, max(0.0, 3300 - (time.monotonic() - began)))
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
    for name, script_args in [
        ("adversarial", ["scripts/adversarial_verify.py", str(candidate), "--json"]),
        ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]:
        checks.append(command(name, [py, *script_args], raw / "validation", 180))
    timings["gating_s"] = time.monotonic() - phase
    d.progress("gating_after_health_before")
    health = health_run(raw)
    timings["health_s"] = health["wall_time_s"]
    d.progress("health_after_publication_before")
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
