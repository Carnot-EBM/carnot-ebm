"""REQ-V855-CONTRACT-3: qualify owned code before bounded historical health."""

import argparse
from datetime import UTC, datetime
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

from coverage import Coverage

from carnot.reporting import v855_contract_evidence as e
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash
from carnot.reporting.v830_contract import run
from carnot.reporting.v830_contract_evidence import authenticated, read, ref
from carnot.reporting.v852_contract import compact_guard, publish_primary, verifier_check
from carnot.testing.code_importers import code_importers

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
PHASES = ("launch", "input_load", "owned_gates", "artifact_gates", "health_run", "publication")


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
                "from carnot.reporting.v855_contract import importers; from carnot.reporting import v855_contract_evidence as e; print(importers(e.ROOT), flush=True); assert e.TEST in importers(e.ROOT)",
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
        checks.append(run(name, argv, raw / "validation", deadline=300))
        e.progress(name + "_after")
    return checks, coverage_result(raw)


def build(
    work: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    date: str,
    timings: Json,
    clock: Json,
) -> Json:
    """Reduce current checks without using historical health or elapsed time."""
    duration = float(sum(timings.values()))
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("duration_s")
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
    value = dict(
        experiment_id=10155,
        task_id="exp10155-contract",
        milestone="2026.12.855",
        run_date=date,
        gate_policy=e.POLICY,
        honest_verdict="complete_" + ("positive" if passed else "disqualified") + "_v855_contract",
        verdict_class="positive" if passed else "disqualified",
        random_seed=10155,
        inference_substrate="no_model_load_v855_contract",
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        target_model="not_applicable_no_model_load",
        verifier_is_oracle=False,
        generated_tokens=0,
        duration_s=duration,
        phase_timings_s=timings,
        task_clock_reference=clock,
        task_timestamps=read(clock) if clock else {},
        runner_identity=dict(executable=sys.executable, runner="v855_contract_cpu"),
        contract_ready_score=int(passed),
        **{k: int(bool(passed) and bool(v)) for k, v in work["authority_scores"].items()},
        historical_contract_inputs_unmodified=work["historical_contract_inputs_unmodified"],
        **work["retained_references"],
        retained_assets=work["retained_assets"],
        sealed_twenty_audit_references=work["sealed_twenty_audit_references"],
        full_task_objects=work["tasks"],
        rows=[dict(name=r["name"], passed=r["passed"]) for r in [*work["checks"], *checks]],
        per_unit_rows=[
            dict(
                task_id=t["id"],
                experiment_id=int(t["id"].split("-", 1)[0][3:]),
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
        gating_checks=checks,
        health_run=dict(health, affects_gate=False),
        compact_table_references=work["compact_table_references"],
        diagnostic_only=work["diagnostic_only"],
        blocked_only=work["blocked_only"],
        label_access_count=0,
        methodology="Authenticate SHA256 inputs. Check exact contract bytes and retained assets. Run owned gates and cold replay.",
    )
    value["reproducibility_checksum"] = canonical_hash(
        dict(work=work, checks=checks, coverage=coverage)
    )
    compact_guard(value)
    return value


def replay(path: Path) -> Json:
    """Reauthenticate each operand and rebuild the exact claims in a fresh process."""
    try:
        value = json.loads(path.read_bytes())
        compact_guard(value)
        work = read(value["work_reference"])
        for pin in [*work["sources"], *work["compact_table_references"]]:
            e.authenticate_operand(pin)
        if e.inspect(Path(work["inspection_root"]), Path(work["inspection_raw"])) != work:
            return dict(passed=False, error="inspection_drift")
        coverage = coverage_result(Path(work["inspection_raw"]))
        for receipt in value["gating_checks"]:
            authenticated(receipt["stdout_reference"])
            authenticated(receipt["stderr_reference"])
        rebuilt = build(
            work,
            value["gating_checks"],
            coverage,
            value["health_run"],
            value["run_date"],
            value["phase_timings_s"],
            value["task_clock_reference"],
        )
        rebuilt["work_reference"] = value["work_reference"]
        return dict(passed=rebuilt == value)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def health_run(raw: Path, budget: float = 120) -> Json:
    """Run historical E2E and the full suite once within the health budget."""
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
                "tests/python/test_v854_contract_10143.py",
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
        cap_s=budget,
        wall_time_s=time.monotonic() - started,
        receipts=receipts,
    )


def main(
    argv: list[str] | None = None,
    *,
    entry_clock: tuple[float, str] | None = None,
    phase_timings: Json | None = None,
) -> int:
    """Run current gates, bounded health, and checked publication in order."""
    timings: Json = phase_timings if phase_timings is not None else dict.fromkeys(PHASES, 0.0)
    started, started_at = entry_clock or (time.monotonic(), datetime.now(UTC).isoformat())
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
    clock = dict(started_at_utc=started_at, monotonic_start_s=started, random_seed=10155)
    clock["reproducibility_checksum"] = canonical_hash(clock)
    atomic_json(clock_path, clock)
    previous = started

    def boundary(phase: str) -> None:
        nonlocal previous
        current = time.monotonic()
        if current - started >= 3300:
            raise TimeoutError("measurement_budget")
        timings[phase] = current - previous
        previous = current
        e.progress(phase + "_after")

    e.progress("launch_before")
    boundary("launch")
    e.progress("input_load_before")
    work = e.inspect(e.ROOT, raw)
    atomic_json(raw / "work.json", work)
    boundary("input_load")
    e.progress("owned_gates_before")
    checks, coverage = qualify(raw)
    boundary("owned_gates")
    candidate = raw / "candidate.json"
    python = str(e.ROOT / ".venv/bin/python")

    def candidate_value(health: Json) -> Json:
        value = build(work, checks, coverage, health, args.date, dict(timings), ref(clock_path))
        value["work_reference"] = ref(raw / "work.json")
        return value

    def terminal(path: Path, logs: Path) -> Json:
        commands = [
            (
                "cold_replay",
                [
                    "env",
                    "--unset=PYTHONPATH",
                    "--chdir=/tmp",
                    python,
                    str(e.ROOT / e.CLI),
                    "--replay",
                    str(path),
                ],
            ),
            (
                "adversarial",
                [python, str(e.ROOT / "scripts/adversarial_verify.py"), str(path), "--json"],
            ),
            (
                "strict_rows",
                [
                    python,
                    str(e.ROOT / "scripts/verdict_row_consistency_lint.py"),
                    "--strict",
                    str(path),
                ],
            ),
        ]
        receipts = []
        for name, command in commands:
            e.progress(name + "_before")
            receipt = run(name, command, logs, deadline=120)
            receipts.append(verifier_check(receipt) if name == "adversarial" else receipt)
            e.progress(name + "_after")
        return dict(passed=all(r["passed"] for r in receipts), receipts=receipts)

    e.progress("artifact_gates_before")
    atomic_json(candidate, candidate_value({}))
    checks.extend(terminal(candidate, raw / "validation")["receipts"])
    boundary("artifact_gates")
    e.progress("health_run_before")
    health = health_run(raw)
    boundary("health_run")
    e.progress("publication_before")
    clock.update(ended_at_utc=datetime.now(UTC).isoformat())
    atomic_json(clock_path, clock)
    boundary("publication")
    value = candidate_value(health)
    published = publish_primary(
        e.ROOT / "results" / (e.NAME + ".json"),
        value,
        lambda path: terminal(path, raw / "publication" / str(time.time_ns())),
    )
    e.progress("publication_after")
    print(
        json.dumps(
            dict(
                published,
                contract_ready_score=value["contract_ready_score"],
                owned_statement_coverage=coverage["percent"],
            )
        ),
        flush=True,
    )
    return 0 if value["contract_ready_score"] else 1
