"""REQ-V852-CONTRACT-3: qualify current code before bounded repository health."""

import argparse
from collections.abc import Callable
from datetime import datetime, UTC
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

from coverage import Coverage

from carnot.reporting import v852_contract_evidence as e
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash
from carnot.reporting.primary_publication import validate_primary
from carnot.reporting.v830_contract import run
from carnot.testing.code_importers import code_importers
from carnot.reporting.v830_contract_evidence import authenticated, read, ref

Json = dict[str, Any]
REQUIRED = (
    "owned_tests",
    "ast_importers",
    "ruff_check",
    "ruff_format",
    "mypy",
    "spec_coverage",
    "owned_coverage",
    "cold_replay",
    "adversarial",
    "strict_rows",
)


PHASES = (
    "launch",
    "input_load",
    "compute",
    "owned_gates",
    "cold_replay",
    "artifact_gates",
    "health_run",
    "publication",
)


def compact_guard(value: Json) -> None:
    """Limit primary bytes so cold readers can load the artifact safely."""
    if len((json.dumps(value, indent=2, sort_keys=True) + "\n").encode()) >= 10_000_000:
        raise ValueError("primary_size")


def publish_primary(output: Path, value: Json, validator: Callable[[Path], Json]) -> Json:
    """Preserve each task path because historical experiment numbers can repeat."""
    output = output.absolute()
    validate_primary(value, output)
    raw = output.parent / "raw" / output.stem
    raw.mkdir(parents=True, exist_ok=True)
    with (raw / "publication.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.exists() and read(ref(output)).get("task_id") != value["task_id"]:
            raise ValueError("conflicting_identity")
        candidate = raw / "terminal_candidate.json"
        atomic_json(candidate, value)
        digest = ref(candidate)["sha256"]
        report = validator(candidate)
        if report.get("passed") is not True:
            raise ValueError("candidate_rejected")
        if ref(candidate)["sha256"] != digest:
            raise ValueError("candidate_changed")
        sidecar = raw / "validators" / (digest.split(":")[1] + ".json")
        atomic_json(sidecar, dict(primary_path=str(output), primary_sha256=digest, report=report))
        temporary = output.with_name("." + output.name + ".checked")
        with temporary.open("wb") as stream:
            stream.write(candidate.read_bytes())
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(output)
        return dict(primary_path=str(output), primary_sha256=digest, sidecar_path=str(sidecar))


def verifier_check(result: Json) -> Json:
    """Accept clean and info-only reports; reject warnings, crashes and missing evidence."""
    try:
        report = read(result["stdout_reference"])
        reports = report["reports"]

        result["passed"] = (
            not result["timed_out"]
            and result["exit_code"] in (0, 1)
            and len(reports) >= 1
            and all(
                bool(row.get("loaded"))
                and int(row.get("max_severity", 99)) <= 0
                and row.get(
                    "warning_count",
                    sum(f.get("severity") == "warning" for f in row.get("flags", [])),
                )
                == 0
                and row.get(
                    "critical_count",
                    sum(f.get("severity") == "critical" for f in row.get("flags", [])),
                )
                == 0
                and all(flag.get("severity") == "info" for flag in row.get("flags", []))
                for row in reports
            )
        )
        result["verifier_report"] = report
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        result["passed"] = False
    return result


def append_phase(path: Path, phase: str, start: float, end: float) -> None:
    """Append each adjacent span once so later stages cannot rewrite the launch clock."""
    prior = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    if (
        len(prior) >= len(PHASES)
        or phase != PHASES[len(prior)]
        or not all(math.isfinite(value) for value in (start, end))
        or end < start
        or (prior and prior[-1]["end_s"] != start)
    ):
        raise ValueError("phase_log")
    with path.open("a") as stream:
        row = dict(phase=phase, start_s=start, end_s=end, random_seed=10117)
        row["reproducibility_checksum"] = canonical_hash(row)
        stream.write(json.dumps(row) + "\n")
        stream.flush()


def phase_timings(boundaries: list[float]) -> Json:
    """Subtract adjacent monotonic readings so phases never overlap."""
    if (
        len(boundaries) != len(PHASES) + 1
        or not all(math.isfinite(value) for value in boundaries)
        or any(right < left for left, right in zip(boundaries, boundaries[1:]))
    ):
        raise ValueError("phase_boundaries")
    return dict(zip(PHASES, (right - left for left, right in zip(boundaries, boundaries[1:]))))


def importers(root: Path) -> list[str]:
    """Executable AST imports determine all consumers that current checks must cover."""
    return sorted([e.TEST, *code_importers(root, e.OWNED, e.TEST)])


def coverage_result(raw: Path) -> Json:
    """Read SQLite execution lines so a supplied percentage cannot invent coverage."""
    tracer = Coverage(data_file=str(raw / ".coverage"), config_file=False)
    tracer.set_option("report:exclude_lines", [])
    tracer.load()
    files: list[Json] = []
    for name in e.OWNED:
        _, statements, excluded, missing, _ = tracer.analysis2(str(e.ROOT / name))
        files.append(
            dict(path=name, statements=len(statements), missing=missing, excluded=excluded)
        )
    count = sum(r["statements"] for r in files)
    return dict(
        raw=str(raw.absolute()),
        files=files,
        percent=100 * (count - sum(len(r["missing"]) for r in files)) / max(1, count),
        complete=bool(
            count and all(r["statements"] and not r["missing"] and not r["excluded"] for r in files)
        ),
        data_reference=ref(raw / ".coverage"),
        importer_tests=importers(e.ROOT),
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Run every owned check and direct importing test before historical health work."""
    raw.mkdir(parents=True, exist_ok=True)
    config = raw / "coverage.ini"
    config.write_text(
        "[run]\ninclude =\n    "
        + "\n    ".join(str(e.ROOT / p) for p in e.OWNED)
        + "\n[report]\nexclude_lines =\n"
    )
    python = str(e.ROOT / ".venv/bin/python")
    tests = importers(e.ROOT)
    scoped = [*e.OWNED, *tests]
    env = [
        "env",
        "--unset=COVERAGE_PROCESS_START",
        "--unset=COVERAGE_CORE",
        "--unset=PYTEST_ADDOPTS",
        "COVERAGE_FILE=" + str(raw / ".coverage"),
    ]
    commands = [
        (
            "owned_tests",
            [
                *env,
                python,
                "-m",
                "coverage",
                "run",
                "--rcfile=" + str(config),
                "-m",
                "pytest",
                "-n",
                "0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                *tests,
            ],
        ),
        (
            "ast_importers",
            [
                python,
                "-c",
                "from carnot.reporting.v852_contract import importers; from carnot.reporting import v852_contract_evidence as e; print(importers(e.ROOT), flush=True); assert e.TEST in importers(e.ROOT)",
            ],
        ),
        ("ruff_check", [python, "-m", "ruff", "check", *scoped]),
        ("ruff_format", [python, "-m", "ruff", "format", "--check", *scoped]),
        (
            "mypy",
            [
                python,
                "-m",
                "mypy",
                "--config-file=/dev/null",
                "--ignore-missing-imports",
                "--strict",
                "--follow-imports=silent",
                *e.OWNED,
            ],
        ),
        ("spec_coverage", [python, "scripts/check_spec_coverage.py", *tests]),
        (
            "owned_coverage",
            [
                *env,
                python,
                "-m",
                "coverage",
                "json",
                "--rcfile=" + str(config),
                "--fail-under=100",
                "-o",
                str(raw / "coverage.json"),
            ],
        ),
    ]
    checks = []
    for name, argv in commands:
        e.progress(name + "_before")
        checks.append(run(name, argv, raw / "validation"))
        e.progress(name + "_after")
    return checks, coverage_result(raw)


def build(
    work: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    date: str,
    duration: float,
    timings: Json,
    profile: Json | None = None,
    task_clock_reference: Json | None = None,
) -> Json:
    """Only measured current-code gates qualify scores; health and elapsed time are metadata."""
    files = coverage.get("files", [])
    covered = (
        coverage.get("percent") == 100.0
        and coverage.get("complete") is True
        and [r["path"] for r in files] == e.OWNED
        and coverage.get("importer_tests") == importers(Path(work["inspection_root"]))
        and all(r["statements"] > 0 and not r["missing"] and not r["excluded"] for r in files)
    )
    passed = (
        bool(work["checks"])
        and all(r["passed"] for r in work["checks"])
        and [r["name"] for r in checks] == list(REQUIRED)
        and all(r.get("passed") is True for r in checks)
        and covered
    )
    rows = [*work["checks"], *[dict(name=r["name"], passed=r["passed"]) for r in checks]]
    value = dict(
        experiment_id=10117,
        task_id="exp10117-contract",
        milestone="2026.12.852",
        run_date=date,
        duration_s=duration,
        gate_policy=e.POLICY,
        inference_substrate="no_model_load_v852_contract",
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        target_model="not_applicable_no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        random_seed=10117,
        honest_verdict="complete_" + ("positive" if passed else "disqualified") + "_v852_contract",
        verdict_class="positive" if passed else "disqualified",
        contract_ready_score=int(passed),
        **{k: int(bool(passed) and bool(v)) for k, v in work["authority_scores"].items()},
        historical_contract_inputs_unmodified=work["historical_contract_inputs_unmodified"],
        **work["retained_references"],
        retained_assets=work["retained_assets"],
        rows=rows,
        per_unit_rows=[
            dict(
                task_id=t["id"],
                experiment_id=int(t["id"].split("-", 1)[0][3:]),
                deliverable=t["deliverable"],
                contract_checked=bool(passed),
                scientific_execution_claimed=False,
            )
            for t in work["tasks"]
        ],
        owned_statement_coverage=coverage,
        gate_check_summary=dict(
            required=list(REQUIRED),
            checked=len(checks),
            passed=sum(r["passed"] for r in checks),
            complete=bool(passed),
        ),
        preconditions_checked=work["checks"],
        sample_size_budget=dict(tasks=14, historical_generations=72, retained_assets=22),
        current_work_receipts=checks,
        gating_checks=checks,
        health_run=dict(health, affects_gate=False),
        methodology="SHA256 authority authentication, byte-exact queue parity, direct retained assets and deterministic cold reduction; no model inference.",
        runner_identity=dict(executable=sys.executable, runner="v852_read_only_contract_cpu"),
        task_clock_reference=task_clock_reference,
        task_timestamps=read(task_clock_reference) if task_clock_reference else {},
        phase_timings_s=timings,
        phase_timing_log_reference=(
            ref(Path(read(task_clock_reference)["phase_log_path"]))
            if task_clock_reference
            else None
        ),
        phase_timing_basis="runner-entry monotonic clock; append-only adjacent disjoint phase log; final checked promotion excluded; measurement only",
        cached_manifest_profile=profile or {},
        compact_table_references=work["compact_table_references"],
        full_task_objects=work["tasks"],
        diagnostic_only=work["diagnostic_only"],
        diagnostic_v850_references=work["diagnostic_v850_references"],
        sealed_nineteen_audit_references=work["sealed_nineteen_audit_references"],
        label_access_count=0,
        flagged_adversarial=False,
    )
    value["reproducibility_checksum"] = canonical_hash(
        dict(work=work, checks=checks, coverage=coverage)
    )
    compact_guard(value)
    return value


def replay(path: Path) -> Json:
    """Reauthenticate every retained operand and recompute claims in a fresh process."""
    try:
        value = json.loads(path.read_bytes())
        compact_guard(value)
        work = read(value["work_reference"])
        for pin in [*work["sources"], *work["compact_table_references"]]:
            e.authenticate_operand(pin)
        fresh = e.inspect(Path(work["inspection_root"]), Path(work["inspection_raw"]))
        if fresh != work:
            return dict(passed=False, error="inspection_drift")
        measured = coverage_result(Path(value["owned_statement_coverage"]["raw"]))
        for receipt in value["gating_checks"]:
            authenticated(receipt["stdout_reference"])
            authenticated(receipt["stderr_reference"])
        rebuilt = build(
            work,
            value["gating_checks"],
            measured,
            value["health_run"],
            value["run_date"],
            value["duration_s"],
            value["phase_timings_s"],
            value["cached_manifest_profile"],
            value["task_clock_reference"],
        )
        rebuilt["work_reference"] = value["work_reference"]
        return dict(passed=rebuilt == value)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def health_run(raw: Path, budget: float = 120) -> Json:
    """Bound historical E2E and the full suite after gates without changing any score."""
    budget = min(budget, 300)
    started = time.monotonic()
    python = str(e.ROOT / ".venv/bin/python")
    clean = [
        "env",
        "--unset=COVERAGE_FILE",
        "--unset=COVERAGE_PROCESS_START",
        "--unset=COVERAGE_CORE",
        "--unset=PYTEST_ADDOPTS",
    ]
    plans = [
        (
            "historical_e2e",
            [
                *clean,
                python,
                "-m",
                "pytest",
                "-n",
                "0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
                "tests/python/test_restricted_decision_audit_8210.py",
                "tests/python/test_v832_contract_9848.py",
                "tests/python/test_v851_contract_10103.py",
                "tests/python/test_v815_contract_9633.py",
                "tests/python/test_v816_contract_9647.py",
                "tests/python/test_v815_capstone_9646.py",
                "tests/python/test_v816_capstone_9659.py",
                "tests/python/test_v825_contract_9760.py",
                "tests/python/test_v825_capstone_9772.py",
            ],
        ),
        ("repository_suite", [*clean, str(e.ROOT / ".venv/bin/pytest"), "tests/python", "-q"]),
    ]
    receipts = []
    for name, argv in plans:
        e.progress(name + "_before")
        receipts.append(
            run(
                name,
                argv,
                raw / "health",
                deadline=max(
                    1,
                    (budget - (time.monotonic() - started))
                    / (2 if name == "historical_e2e" else 1),
                ),
            )
        )
        e.progress(name + "_after")
    return dict(
        affects_gate=False,
        ran=[r["name"] for r in receipts],
        passed=[r["name"] for r in receipts if r["passed"]],
        failed=[r["name"] for r in receipts if not r["passed"] and not r["timed_out"]],
        timeouts=[r["name"] for r in receipts if r["timed_out"]],
        wall_time_s=time.monotonic() - started,
        cap_s=budget,
        receipts=receipts,
    )


def main(argv: list[str] | None = None, *, entry_clock: tuple[float, str] | None = None) -> int:
    """Keep gate receipts separate from health so older failures cannot change readiness."""
    timings: Json = dict.fromkeys(PHASES, 0.0)
    started = time.monotonic() if entry_clock is None else entry_clock[0]
    started_at = datetime.now(UTC).isoformat() if entry_clock is None else entry_clock[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261212")
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        result = replay(args.replay)
        print(json.dumps(result), flush=True)
        return 0 if result["passed"] else 1
    if args.date != "20261212":
        e.progress("invalid_date")
        return 1
    raw = e.ROOT / "results/raw" / e.NAME / "invocations" / str(time.time_ns())
    clock_path = raw / "task_clock.json"
    phase_path = raw / "phase_timings.jsonl"
    clock = dict(
        started_at_utc=started_at,
        monotonic_start_s=started,
        phase_log_path=str(phase_path),
        random_seed=10117,
        reproducibility_checksum=canonical_hash(dict(started_at=started_at, random_seed=10117)),
    )
    atomic_json(clock_path, clock)
    boundaries = [started]

    def boundary(phase: str) -> None:
        end = time.monotonic()
        append_phase(phase_path, phase, boundaries[-1], end)
        boundaries.append(end)
        e.progress(phase + "_after")

    e.progress("launch_before")
    boundary("launch")
    e.progress("input_load_before")
    work = e.inspect(e.ROOT, raw)
    boundary("input_load")
    e.progress("compute_before")
    profile = e.profile_manifest(work["sources"][0])
    boundary("compute")
    e.progress("owned_gates_before")
    checks, coverage = qualify(raw)
    atomic_json(raw / "work.json", work)
    work_ref = ref(raw / "work.json")
    boundary("owned_gates")
    # Pending spans have zero duration until their actual end boundary is appended.
    timings = phase_timings(boundaries + [boundaries[-1]] * (len(PHASES) + 1 - len(boundaries)))
    candidate = raw / "cold_candidate.json"
    python = str(e.ROOT / ".venv/bin/python")
    cli = str(e.ROOT / e.CLI)
    cold = ["env", "--unset=PYTHONPATH", "--chdir=/tmp", python, cli, "--replay"]

    def candidate_value(health: Json) -> Json:
        value = build(
            work,
            checks,
            coverage,
            health,
            args.date,
            sum(timings.values()),
            timings,
            profile,
            ref(clock_path),
        )
        value["work_reference"] = work_ref
        return value

    def terminal(path: Path, logs: Path, names: tuple[str, ...] = REQUIRED[-3:]) -> list[Json]:
        receipts = []
        commands = {
            "cold_replay": [*cold, str(path)],
            "adversarial": [
                python,
                str(e.ROOT / "scripts/adversarial_verify.py"),
                str(path),
                "--json",
            ],
            "strict_rows": [
                python,
                str(e.ROOT / "scripts/verdict_row_consistency_lint.py"),
                "--strict",
                str(path),
            ],
        }
        for name in names:
            e.progress(name + "_before")
            receipt = run(name, commands[name], logs)
            receipts.append(verifier_check(receipt) if name == "adversarial" else receipt)
            e.progress(name + "_after")
        return receipts

    e.progress("cold_replay_before")
    atomic_json(candidate, candidate_value({}))
    checks.extend(terminal(candidate, raw / "validation", ("cold_replay",)))
    boundary("cold_replay")
    e.progress("artifact_gates_before")
    checks.extend(terminal(candidate, raw / "validation", ("adversarial", "strict_rows")))
    boundary("artifact_gates")
    e.progress("health_run_before")
    health = health_run(raw)
    boundary("health_run")
    timings = phase_timings(boundaries + [boundaries[-1]])
    atomic_json(candidate, candidate_value(health))

    def validate(path: Path) -> Json:
        receipts = terminal(path, raw / "publication" / str(time.time_ns()))
        return dict(passed=all(r["passed"] for r in receipts), receipts=receipts)

    e.progress("publication_before")
    if not validate(candidate)["passed"]:
        e.progress("publication_validation_failed")
        return 1
    boundary("publication")
    timings = phase_timings(boundaries)
    clock.update(ended_at_utc=datetime.now(UTC).isoformat(), wall_time_s=boundaries[-1] - started)
    atomic_json(clock_path, clock)
    value = candidate_value(health)
    published = publish_primary(e.ROOT / "results" / (e.NAME + ".json"), value, validate)
    e.progress("publication_promoted")
    print(
        json.dumps(
            dict(
                published,
                contract_ready_score=value["contract_ready_score"],
                owned_statement_coverage=coverage["percent"],
                health_run=health.get("ran"),
            )
        ),
        flush=True,
    )
    return 0 if value["contract_ready_score"] else 1
