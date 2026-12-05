"""REQ-REPORT-9822-GATES/PUBLICATION: separate current qualification from repository health."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

from coverage import Coverage

from carnot.reporting import v830_contract_evidence as e
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash
from carnot.reporting.primary_publication import publish_primary
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
REQUIRED = (
    "owned_tests",
    "zero_preexisting_importers",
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
    "authority_inspection_s",
    "gating_checks_s",
    "cold_replay_s",
    "health_run_s",
    "publication_s",
)


def phase_timings(boundaries: list[float]) -> Json:
    """Measure phases from ordered monotonic boundaries, without performance gates."""
    if (
        len(boundaries) != len(PHASES) + 1
        or not all(math.isfinite(value) for value in boundaries)
        or any(right < left for left, right in zip(boundaries, boundaries[1:]))
    ):
        raise ValueError("phase_boundaries")
    return dict(zip(PHASES, (right - boundaries[0] for right in boundaries[1:])))


def compact_guard(value: Json) -> None:
    """Check encoded bytes before publication so consumers never allocate oversized primaries."""
    if len((json.dumps(value, indent=2, sort_keys=True) + "\n").encode()) >= e.MAX_BYTES:
        raise ValueError("primary_size")


def importers(root: Path) -> list[str]:
    """Discover direct consumers instead of relying on a hand-maintained test list."""
    return sorted([e.TEST, *code_importers(root, e.OWNED, e.TEST)])


def run(name: str, argv: list[str], logs: Path, *, deadline: float = 600) -> Json:
    """Reuse V812's supervised runner and retain the exact command and stream hashes."""
    from carnot.reporting import v812_contract as old

    e.progress(name + "_before")
    receipt = dict(old.legacy.lifecycle.child(name, argv, logs, deadline=deadline, heartbeat=30))
    receipt["stdout_reference"] = e.ref(Path(receipt["stdout_path"]))
    receipt["stderr_reference"] = e.ref(Path(receipt["stderr_path"]))
    e.progress(name + "_after")
    return receipt


def coverage_result(raw: Path) -> Json:
    """Derive statement membership from SQLite; JSON percentages cannot invent execution."""
    tracer = Coverage(data_file=str(raw / ".coverage"), config_file=False)
    tracer.set_option("report:exclude_lines", [])
    tracer.load()
    rows: list[Json] = []
    for name in e.OWNED:
        _, statements, excluded, missing, _ = tracer.analysis2(str(e.ROOT / name))
        rows.append(dict(path=name, statements=len(statements), missing=missing, excluded=excluded))
    count = sum(r["statements"] for r in rows)
    missing_count = sum(len(r["missing"]) for r in rows)
    return dict(
        raw=str(raw.absolute()),
        files=rows,
        percent=100 * (count - missing_count) / max(1, count),
        complete=bool(
            count and all(r["statements"] and not r["missing"] and not r["excluded"] for r in rows)
        ),
        data_reference=e.ref(raw / ".coverage"),
        importer_tests=importers(e.ROOT),
        preexisting_importer_count=len([p for p in importers(e.ROOT) if p != e.TEST]),
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Complete current-code checks before scheduling any older repository health tests."""
    raw.mkdir(parents=True, exist_ok=True)
    config = raw / "coverage.ini"
    config.write_text(
        "[run]\ninclude =\n    "
        + "\n    ".join(str(e.ROOT / p) for p in e.OWNED)
        + "\n[report]\nexclude_lines =\n"
    )
    strict = raw / "mypy.ini"
    strict.write_text("[mypy]\nstrict = True\nignore_missing_imports = True\n")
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
            "zero_preexisting_importers",
            [
                python,
                "-c",
                "from carnot.reporting.v830_contract import importers; from carnot.reporting import v830_contract_evidence as e; tests=importers(e.ROOT); print(tests, flush=True); assert tests == [e.TEST]",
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
                "--config-file=" + str(strict),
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
                "-o",
                str(raw / "coverage.json"),
            ],
        ),
    ]
    checks = [run(name, argv, raw / "validation") for name, argv in commands]
    checks[1]["passed"] = checks[1]["passed"] and tests == [e.TEST]
    return checks, coverage_result(raw)


def build(
    work: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    date: str,
    duration: float,
    timings: Json | None = None,
) -> Json:
    """Only observed current checks qualify the contract; historical zeros remain historical."""
    files = coverage.get("files", [])
    covered = (
        coverage.get("percent") == 100.0
        and coverage.get("complete") is True
        and coverage.get("preexisting_importer_count", 0) == 0
        and [r["path"] for r in files] == e.OWNED
        and all(r["statements"] > 0 and not r["missing"] and not r["excluded"] for r in files)
    )
    passed = (
        len(checks) == len(REQUIRED)
        and [r["name"] for r in checks] == list(REQUIRED)
        and all(r.get("passed") is True for r in checks)
        and covered
        and bool(work["checks"])
        and all(r["passed"] for r in work["checks"])
    )
    rows = [*work["checks"], *[dict(name=r["name"], passed=r["passed"]) for r in checks]]
    value = dict(
        experiment_id=9822,
        milestone="2026.12.830",
        task_id="exp9822-contract",
        run_date=date,
        duration_s=duration,
        phase_timings_s=dict(timings if timings is not None else dict.fromkeys(PHASES, 0.0)),
        task_classification="synthesis_only",
        runner_identity="v830_read_only_contract_cpu",
        random_seed=830822,
        MODEL_SPECS=[],
        target_model="not_applicable_no_model_load",
        inference_substrate="cpu_v830_contract_qualification",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=e.POLICY,
        honest_verdict="complete_" + ("positive" if passed else "disqualified") + "_v830_contract",
        verdict_class="positive" if passed else "disqualified",
        contract_ready_score=int(passed),
        **{
            key: int(bool(passed) and bool(score))
            for key, score in work["authority_scores"].items()
        },
        health_run=dict(health, affects_gate=False),
        gating_checks=checks,
        owned_statement_coverage=coverage,
        rows=rows,
        per_unit_rows=rows,
        gate_check_summary=dict(
            required=list(REQUIRED),
            checked=len(checks),
            passed=sum(r["passed"] for r in checks),
            complete=bool(passed),
        ),
        preconditions_checked=work["checks"],
        sample_size_budget=dict(tasks=13, historical_generations=50),
        field_principles=dict(
            readiness="current_milestone_only",
            timing="measurement_only",
            historical_scores="immutable",
        ),
        current_work_receipts=[
            dict(
                name=r["name"],
                passed=r["passed"],
                stdout_reference=r.get("stdout_reference"),
                stderr_reference=r.get("stderr_reference"),
            )
            for r in checks
        ],
        compact_table_references=work["compact_table_references"],
        preserved_v817=work["preserved_v817"],
        preserved_v818=work["preserved_v818"],
        preserved_v819=work["preserved_v819"],
        preserved_v820=work["preserved_v820"],
        preserved_v821=work["preserved_v821"],
        preserved_v822=work["preserved_v822"],
        preserved_v823=work["preserved_v823"],
        preserved_v824=work["preserved_v824"],
        preserved_v825=work["preserved_v825"],
        preserved_v826=work["preserved_v826"],
        preserved_v827=work["preserved_v827"],
        preserved_v828=work["preserved_v828"],
        preserved_v829=work["preserved_v829"],
        historical_contract_inputs_unmodified=work["historical_contract_inputs_unmodified"],
        **work["retained_references"],
        full_task_objects=work["tasks"],
        flagged_adversarial=False,
        methodology_note="Deterministic authority and execution-contract qualification; no scientific or model-performance claim.",
    )
    value["reproducibility_checksum"] = canonical_hash(
        dict(work=work, checks=checks, coverage=coverage)
    )
    compact_guard(value)
    return value


def replay(path: Path) -> Json:
    """Reauthenticate every retained operand and recompute the complete deterministic reduction."""
    try:
        value = json.loads(path.read_bytes())
        compact_guard(value)
        work = e.read(value["work_reference"])
        for reference in [*work["sources"], *work["compact_table_references"]]:
            e.authenticated(reference)
        fresh = e.inspect(Path(work["inspection_root"]), Path(work["inspection_raw"]))
        if fresh != work:
            return dict(passed=False, error="inspection_drift")
        coverage = value["owned_statement_coverage"]
        measured = coverage_result(Path(coverage.get("raw", ".")))
        for receipt in value["gating_checks"]:
            e.authenticated(receipt["stdout_reference"])
            e.authenticated(receipt["stderr_reference"])
        rebuilt = build(
            work,
            value["gating_checks"],
            measured,
            value["health_run"],
            value["run_date"],
            value["duration_s"],
            value["phase_timings_s"],
        )
        rebuilt["work_reference"] = value["work_reference"]
        return dict(passed=rebuilt == value)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def health_plan() -> list[tuple[str, list[str]]]:
    """Discover every older generation and retain nonhistorical direct-consumer shards."""
    from carnot.reporting import v812_contract as old

    plan = [
        (
            f"historical_v{generation}",
            sorted(
                str(p.relative_to(e.ROOT))
                for p in (e.ROOT / "tests/python").glob(f"test_v{generation}_*.py")
            ),
        )
        for generation in range(780, 830)
    ]
    historical = {p for _, paths in plan for p in paths}
    plan.extend((name, [p for p in paths if p not in historical]) for name, paths in old.SHARDS)
    return [(name, paths) for name, paths in plan if paths]


def health_run(raw: Path, budget: float = 600) -> Json:
    """Older shards share one safety budget and never contribute a readiness operand."""
    started = time.monotonic()
    budget = min(600, budget)
    older_deadline = started + min(300, budget * 0.5)
    clean = [
        "env",
        "--unset=COVERAGE_FILE",
        "--unset=COVERAGE_RCFILE",
        "--unset=COVERAGE_CORE",
        "--unset=COVERAGE_PROCESS_START",
        "--unset=PYTEST_ADDOPTS",
    ]
    pytest = str(e.ROOT / ".venv/bin/pytest")
    plan = health_plan()

    def shard(item: tuple[str, list[str]]) -> Json:
        name, tests = item
        remaining = older_deadline - time.monotonic()
        if remaining <= 0:
            return dict(name=name, not_run=True)
        return run(
            name,
            [*clean, pytest, "-n", "0", "-o", "addopts=", "--no-cov", "-q", *tests],
            raw / "health",
            deadline=min(30, remaining),
        )

    e.progress("health_run_before")
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(shard, plan))
    remaining = budget - (time.monotonic() - started) - 2
    repository = "repository_suite"
    if remaining > 0:
        results.append(
            run(
                repository,
                [
                    *clean,
                    pytest,
                    "tests/python",
                    "-q",
                    "-n",
                    "4",
                    "-o",
                    "addopts=",
                    "--no-cov",
                ],
                raw / "health",
                deadline=remaining,
            )
        )
    else:
        results.append(dict(name=repository, not_run=True))
    e.progress("health_run_after")
    ran = [r for r in results if not r.get("not_run")]
    return dict(
        planned=[*[name for name, _ in plan], repository],
        ran=[r["name"] for r in ran],
        passed=[r["name"] for r in ran if r["passed"]],
        failed=[r["name"] for r in ran if not r["passed"] and not r.get("timed_out")],
        timeouts=[r["name"] for r in ran if r.get("timed_out")],
        not_run=[r["name"] for r in results if r.get("not_run")],
        planned_tests=dict(plan),
        receipts=ran,
        wall_time_s=time.monotonic() - started,
        cap_s=budget,
        affects_gate=False,
    )


def main(argv: list[str] | None = None) -> int:
    """Publish only after current qualification, cold replay and bounded health evidence exist."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261205")
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        result = replay(args.replay)
        print(json.dumps(result), flush=True)
        return 0 if result["passed"] else 1
    if args.date != "20261205":
        e.progress("invalid_date")
        return 1
    started = time.monotonic()
    raw = e.ROOT / "results/raw" / e.NAME / "invocations" / str(time.time_ns())
    boundaries = [started]
    e.progress("authority_inspection_before")
    work = e.inspect(e.ROOT, raw)
    boundaries.append(time.monotonic())
    e.progress("gating_checks_before")
    checks, coverage = qualify(raw)
    boundaries.append(time.monotonic())
    e.progress("cold_replay_phase_before")
    work_path = raw / "work.json"
    atomic_json(work_path, work)
    work_ref = e.ref(work_path)
    candidate = raw / "cold_candidate.json"
    provisional = build(work, checks, coverage, {}, args.date, time.monotonic() - started)
    provisional["work_reference"] = work_ref
    atomic_json(candidate, provisional)
    python = str(e.ROOT / ".venv/bin/python")
    cli = str(e.ROOT / e.CLI)
    checks.append(
        run(
            "cold_replay",
            ["env", "--unset=PYTHONPATH", python, cli, "--replay", str(candidate)],
            raw / "validation",
        )
    )
    e.progress("gating_complete")
    terminal = [
        verifier_check(
            run(
                "adversarial",
                [python, str(e.ROOT / "scripts/adversarial_verify.py"), str(candidate), "--json"],
                raw / "validation",
            )
        ),
        run(
            "strict_rows",
            [
                python,
                str(e.ROOT / "scripts/verdict_row_consistency_lint.py"),
                "--strict",
                str(candidate),
            ],
            raw / "validation",
        ),
    ]
    checks.extend(terminal)
    boundaries.append(time.monotonic())
    health = health_run(raw)
    boundaries.append(time.monotonic())
    e.progress("publication_before")
    value = build(work, checks, coverage, health, args.date, time.monotonic() - started)
    value["work_reference"] = work_ref
    compact_guard(value)

    def validate(path: Path) -> Json:
        receipts = [
            run(
                "final_cold_replay",
                ["env", "--unset=PYTHONPATH", python, cli, "--replay", str(path)],
                raw / "publication",
            ),
            verifier_check(
                run(
                    "adversarial",
                    [python, str(e.ROOT / "scripts/adversarial_verify.py"), str(path), "--json"],
                    raw / "publication",
                )
            ),
            run(
                "strict_rows",
                [
                    python,
                    str(e.ROOT / "scripts/verdict_row_consistency_lint.py"),
                    "--strict",
                    str(path),
                ],
                raw / "publication",
            ),
        ]
        return dict(passed=all(r["passed"] for r in receipts), receipts=receipts)

    atomic_json(candidate, value)
    if not validate(candidate)["passed"]:
        e.progress("publication_validation_failed")
        return 1
    boundaries.append(time.monotonic())
    value = build(
        work,
        checks,
        coverage,
        health,
        args.date,
        boundaries[-1] - started,
        phase_timings(boundaries),
    )
    value["work_reference"] = work_ref
    compact_guard(value)
    published = publish_primary(e.ROOT / "results" / (e.NAME + ".json"), value, validate)
    e.progress("publication_after")
    print(json.dumps(published), flush=True)
    return 0 if value["contract_ready_score"] else 1


def verifier_check(result: Json) -> Json:
    """Information-only findings do not invalidate a contract; unreadable reports fail closed."""
    try:
        report = json.loads(Path(result["stdout_reference"]["path"]).read_bytes())
        reports = report["reports"]
        for row in reports:
            if not row["flags"] and row["max_severity"] == -1:
                # The verifier uses -1 for an empty finding list; retain that raw sentinel.
                row["raw_max_severity"] = -1
                row["max_severity"] = 0
        result["passed"] = (
            bool(reports)
            and not result["timed_out"]
            and all(
                row["loaded"]
                and row["max_severity"] == 0
                and all(flag["severity"] == "info" for flag in row["flags"])
                for row in reports
            )
        )
        result["verifier_report"] = report
    except (OSError, ValueError, KeyError, TypeError):
        result["passed"] = False
    return result
