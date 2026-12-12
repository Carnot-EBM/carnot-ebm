"""Reconcile V853 while keeping owned readiness separate from upstream science."""

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time
from typing import Any

from coverage import Coverage

from carnot.reporting.v836_capstone import atomic_json, checksum, guard, read, ref
from carnot.reporting.v842_capstone_evidence import authenticate_tree
from carnot.reporting.v853_capstone_evidence import (
    CLI,
    CONFIG,
    CONTINUATION,
    MILESTONE,
    NAME,
    OWNED,
    POLICY,
    ROOT,
    TEST,
    inspect,
    progress,
)
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
PHASES = (
    "launch",
    "input_load",
    "compute",
    "owned_gates",
    "artifact_gates",
    "health_run",
    "publication",
)
REQUIRED = (
    "owned_tests",
    "ast_importer_check",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "owned_coverage",
    "cold_replay",
    "adversarial",
    "strict_rows",
)


def run(name: str, argv: list[str], logs: Path, *, deadline: float = 600) -> Json:
    """Retain child output and kill its process group when a safety limit expires."""
    progress(name + "_before")
    logs.mkdir(parents=True, exist_ok=True)
    start, timed_out = time.monotonic(), False
    out, err = logs / (name + ".stdout"), logs / (name + ".stderr")
    with out.open("w") as stdout, err.open("w") as stderr:
        child = subprocess.Popen(
            argv, cwd=ROOT, stdout=stdout, stderr=stderr, start_new_session=True
        )
        while child.poll() is None:
            remaining = deadline - (time.monotonic() - start)
            if remaining <= 0:
                timed_out = True
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                break
            try:
                child.wait(timeout=min(30, remaining))
            except subprocess.TimeoutExpired:
                progress(name + "_heartbeat")
    result = dict(
        name=name,
        argv=argv,
        exit_code=child.returncode,
        passed=child.returncode == 0 and not timed_out,
        timed_out=timed_out,
        wall_time_s=time.monotonic() - start,
        stdout_reference=ref(out),
        stderr_reference=ref(err),
    )
    progress(name + "_after")
    return result


def verifier_check(result: Json) -> Json:
    """Admit clean and information reports only when their severity counts agree."""
    try:
        report = read(result["stdout_reference"])
        reports = report["reports"]
        result["passed"] = bool(
            not result["timed_out"]
            and result["exit_code"] in (0, 1)
            and len(reports) >= 1
            and all(
                bool(row.get("loaded"))
                and int(row.get("max_severity", 99)) <= 0
                and row.get("warning_count", 0) == 0
                and row.get("critical_count", 0) == 0
                and all(flag.get("severity") == "info" for flag in row.get("flags", []))
                for row in reports
            )
            and report.get("warning_count", 0) == 0
            and report.get("critical_count", 0) == 0
        )
        result["verifier_report"] = report
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        result["passed"] = False
    result["verifier_validated"] = result["passed"]
    return result


def coverage_result(raw: Path) -> Json:
    """Measure every owned statement without exclusions or silent missing files."""
    tracer = Coverage(data_file=str(raw / ".coverage"), config_file=False)
    tracer.set_option("report:exclude_lines", [])
    tracer.load()
    files: list[Json] = []
    for name in OWNED:
        _, statements, excluded, missing, _ = tracer.analysis2(str(ROOT / name))
        files.append(
            dict(path=name, statements=len(statements), missing=missing, excluded=excluded)
        )
    count = sum(r["statements"] for r in files)
    return dict(
        percent=100 * (count - sum(len(r["missing"]) for r in files)) / max(1, count),
        complete=bool(
            count and all(r["statements"] and not r["missing"] and not r["excluded"] for r in files)
        ),
        files=files,
        data_reference=ref(raw / ".coverage"),
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Gate owned paths and AST-discovered importing tests before any health checks."""
    raw.mkdir(parents=True, exist_ok=True)
    progress("ast_importer_check_before")
    found = code_importers(ROOT, OWNED, TEST)
    progress("ast_importer_check_after")
    tests = [TEST, *[p for p in found if p.startswith("tests/")]]
    python = str(ROOT / ".venv/bin/python")
    config = raw / "coverage.ini"
    config.write_text(
        "[run]\ninclude =\n    "
        + "\n    ".join(str(ROOT / p) for p in OWNED)
        + "\n[report]\nexclude_lines =\n"
    )
    commands = [
        (
            "owned_tests",
            [
                "env",
                "-u",
                "COVERAGE_PROCESS_START",
                "-u",
                "COVERAGE_CORE",
                "-u",
                "PYTEST_ADDOPTS",
                "COVERAGE_FILE=" + str(raw / ".coverage"),
                python,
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
        ("ruff", [python, "-m", "ruff", "check", *OWNED, *tests]),
        ("format", [python, "-m", "ruff", "format", "--check", *OWNED, *tests]),
        (
            "mypy",
            [
                python,
                "-m",
                "mypy",
                "--config-file=/dev/null",
                "--strict",
                "--follow-imports=silent",
                "--ignore-missing-imports",
                *OWNED,
            ],
        ),
        ("spec_coverage", [python, "scripts/check_spec_coverage.py", *tests]),
    ]
    checks = [run(name, argv, raw) for name, argv in commands]
    checks.insert(
        1,
        dict(name="ast_importer_check", passed=True, exit_code=0, timed_out=False, importers=found),
    )
    progress("owned_coverage_before")
    coverage = coverage_result(raw)
    checks.append(
        dict(
            name="owned_coverage",
            passed=coverage["complete"] and coverage["percent"] == 100.0,
            exit_code=int(not coverage["complete"]),
            timed_out=False,
        )
    )
    progress("owned_coverage_after")
    return checks, coverage


def build(
    work: Json, checks: list[Json], coverage: Json, health: Json, publication: Json, runtime: Json
) -> Json:
    """Separate owned code readiness from unconditional reconciliation and measured science."""
    covered = (
        coverage.get("complete") is True
        and coverage.get("percent") == 100.0
        and [r["path"] for r in coverage.get("files", [])] == OWNED
        and all(
            r["statements"] > 0 and not r["missing"] and not r["excluded"]
            for r in coverage["files"]
        )
    )
    passed = bool(
        covered
        and [r["name"] for r in checks] == list(REQUIRED)
        and all(
            r.get("passed") is True
            and not r.get("timed_out")
            and not r.get("not_run")
            and (
                r.get("exit_code") == 0
                or (r["name"] == "adversarial" and r.get("verifier_validated") is True)
            )
            for r in checks
        )
    )
    blockers = [r for r in work["outcomes"] if r["disposition"] not in ("passed", "null")]
    blocked = bool(blockers or work["identity_issues"] or work["authentication_issues"])
    verdict = "blocked" if blocked else "positive" if passed else "disqualified"
    honest = (
        "blocked_v853_upstream_reconciliation"
        if blocked
        else f"complete_{verdict}_v853_reconciliation"
    )
    rows = [
        *work["outcomes"],
        dict(
            work["self_identity_row"],
            verdict_class=verdict,
            honest_verdict=honest,
            disposition="passed" if verdict == "positive" else verdict,
        ),
    ]
    gates = {
        f"g{i}": publication.get("gates", {}).get(f"G{i}", {}).get("pass") is True
        for i in range(1, 5)
    }
    value = dict(
        runtime,
        experiment_id=10142,
        task_id="exp10142-capstone",
        milestone=MILESTONE,
        gate_policy=POLICY,
        random_seed=10142,
        target_model="not_applicable_no_model_load",
        MODEL_SPECS=[],
        inference_substrate_class="no_model_load",
        inference_substrate="no_model_load_v853_capstone",
        generated_tokens=0,
        verifier_is_oracle=False,
        task_classification="synthesis_only",
        verdict_class=verdict,
        honest_verdict=honest,
        reconciliation_ready_score=int(passed),
        claim_scope="Administrative reconciliation only. No scientific success is inferred.",
        health_run=dict(health, affects_gate=False),
        gate_check_summary=dict(
            gate_policy=POLICY,
            checks=checks,
            upstream_blockers=blockers,
            authentication_issues=work["authentication_issues"],
            upstream_affects_owned_readiness=False,
        ),
        owned_statement_coverage=coverage,
        publication_gate_snapshot=publication,
        **gates,
        paper_ready=all(gates.values()),
        unmet_gates=[k.upper() for k, v in gates.items() if not v],
        identity_issues=work["identity_issues"],
        authentication_issues=work["authentication_issues"],
        historical_lineage_count=work["historical_lineage_count"],
        preserved_v852_anchors=work["preserved_v852_anchors"],
        outcome_rows=rows,
        rows=rows,
        per_unit_rows=rows,
        work_reference=work["work_reference"],
        compact_table_references=work["sidecars"],
        code_references={p: ref(ROOT / p) for p in [*OWNED, TEST]},
        continuation_decisions={
            k: dict(
                target_milestone="2026.12.854",
                reopen_conditions=[v],
                retry_honest_null_as_win=False,
                preserve_source_nulls_limitations_and_claim_boundaries=True,
                preserved_outcomes_reference=work["work_reference"],
                gate_policy=POLICY,
            )
            for k, v in CONTINUATION.items()
        },
        flagged_adversarial=False,
        **work["summaries"],
    )
    value["reproducibility_checksum"] = checksum(value)
    guard(value)
    return value


def replay(path: Path) -> Json:
    """Rebuild claims from sealed producers so rehashing an invented claim still fails."""
    value = json.loads(path.read_bytes())
    if value.get("reproducibility_checksum") != checksum(value):
        raise ValueError("checksum_drift")
    authenticate_tree(value)
    saved = read(value["work_reference"])
    authenticate_tree(read(saved["sidecars"]["sources"]))
    work = inspect(Path(saved["config_reference"]["path"]), Path(saved["raw"]))
    runtime = {
        k: value[k]
        for k in (
            "run_date",
            "duration_s",
            "phase_timings_s",
            "runner_identity",
            "task_timestamps",
            "task_clock_reference",
        )
    }
    expected = build(
        work,
        value["gate_check_summary"]["checks"],
        value["owned_statement_coverage"],
        value["health_run"],
        value["publication_gate_snapshot"],
        runtime,
    )
    if value != expected:
        raise ValueError("reduction_drift")
    progress("replay_passed")
    return dict(replay_passed=True, reproducibility_checksum=value["reproducibility_checksum"])


def finish_phase(name: str, boundaries: list[float], timings: Json) -> None:
    """Measure adjacent spans once; elapsed time establishes no scientific or code readiness."""
    end = time.monotonic()
    timings[name] = end - boundaries[-1]
    boundaries.append(end)
    progress(name + "_after")


def main(
    argv: list[str] | None = None,
    *,
    runner_start: float | None = None,
    runner_wall_start: float | None = None,
    runner_timings: Json | None = None,
) -> int:
    """Run owned checks, retain bounded health receipts, and publish every outcome slot."""
    timings = dict.fromkeys(PHASES, 0.0) if runner_timings is None else runner_timings
    start = time.monotonic() if runner_start is None else runner_start
    wall_start = time.time() if runner_wall_start is None else runner_wall_start
    progress("launch_before")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261212")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--replay", "--cold-replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        replay(args.replay)
        return 0
    if args.date != "20261212":
        raise ValueError("run_date")
    output = args.output.absolute()
    raw = output.parent / "raw" / NAME / str(time.time_ns())
    raw.mkdir(parents=True)
    boundaries = [start]
    finish_phase("launch", boundaries, timings)
    progress("input_load_before")
    work = inspect(ROOT / CONFIG, raw)
    finish_phase("input_load", boundaries, timings)
    progress("compute_before")
    python = str(ROOT / ".venv/bin/python")
    receipt = run(
        "publication_gates", [python, "scripts/publication_gate.py", "--json"], raw, deadline=300
    )
    publication = read(receipt["stdout_reference"]) if receipt["passed"] else {}
    publication["measurement_receipt"] = receipt
    finish_phase("compute", boundaries, timings)
    assert time.monotonic() - start <= 3300, "measurement_safety_timeout"
    runtime = dict(
        run_date=args.date,
        duration_s=0.0,
        phase_timings_s=timings,
        runner_identity=dict(
            hostname=platform.node(),
            pid=os.getpid(),
            executable=sys.executable,
            python_version=platform.python_version(),
            platform=platform.platform(),
        ),
        task_timestamps={},
        task_clock_reference=None,
    )
    progress("owned_gates_before")
    checks, coverage = qualify(raw / "validation")
    finish_phase("owned_gates", boundaries, timings)
    progress("artifact_gates_before")
    runtime["duration_s"] = time.monotonic() - start
    candidate = raw / "candidate.json"
    atomic_json(candidate, build(work, checks, coverage, {}, publication, runtime))
    commands = [
        (
            "cold_replay",
            [
                "env",
                "-u",
                "PYTHONPATH",
                "-C",
                "/tmp",
                python,
                "-u",
                str(ROOT / CLI),
                "--replay",
                str(candidate),
            ],
        ),
        ("adversarial", [python, "scripts/adversarial_verify.py", str(candidate), "--json"]),
        (
            "strict_rows",
            [python, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
        ),
    ]
    for name, command in commands:
        result = run(name, command, raw)
        checks.append(verifier_check(result) if name == "adversarial" else result)
    atomic_json(candidate, build(work, checks, coverage, {}, publication, runtime))
    final = []
    for name, command in commands:
        result = run(name, command, raw / "final_schema")
        final.append(verifier_check(result) if name == "adversarial" else result)
    checks[-3:] = final
    finish_phase("artifact_gates", boundaries, timings)
    progress("health_run_before")
    health_start = time.monotonic()
    ran = [
        run(
            "historical_e2e",
            [
                python,
                "-m",
                "pytest",
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                "tests/python/test_v851_capstone_10116.py",
                "tests/python/test_hard_exit_learning_qualification_8206.py",
                "tests/python/test_restricted_decision_audit_8210.py",
            ],
            raw / "health",
            deadline=60,
        ),
        run(
            "repository_health",
            [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
            raw / "health",
            deadline=120,
        ),
    ]
    health = dict(
        ran=ran,
        failed=[r for r in ran if not r["passed"]],
        timeouts=[r for r in ran if r["timed_out"]],
        failure_detail_references=[
            dict(stdout=r["stdout_reference"], stderr=r.get("stderr_reference"))
            for r in ran
            if not r["passed"]
        ],
        hard_time_limit_s=180,
        wall_time_s=time.monotonic() - health_start,
        affects_gate=False,
    )
    finish_phase("health_run", boundaries, timings)
    progress("publication_before")
    assert time.monotonic() - start <= 4500, "verification_safety_timeout"
    finish_phase("publication", boundaries, timings)
    clock = dict(
        started_at_utc=datetime.fromtimestamp(wall_start, UTC).isoformat(),
        ended_at_utc=datetime.now(UTC).isoformat(),
        wall_time_s=boundaries[-1] - start,
    )
    atomic_json(raw / "task_clock.json", clock)
    runtime.update(
        duration_s=boundaries[-1] - start,
        task_timestamps=clock,
        task_clock_reference=ref(raw / "task_clock.json"),
    )
    value = build(work, checks, coverage, health, publication, runtime)
    assert time.monotonic() - start <= 4800, "publication_safety_timeout"
    atomic_json(output, value)
    progress(
        f"published verdict={value['verdict_class']} ready={value['reconciliation_ready_score']} coverage={coverage['percent']} bytes={output.stat().st_size}"
    )
    return int(value["reconciliation_ready_score"] != 1)
