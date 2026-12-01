"""REQ-REPORT-9635: qualify frozen Phase 2 execution using current-code evidence."""

import argparse
import json
from pathlib import Path
import re
import time
from typing import Any

from coverage import Coverage

from carnot.reporting import v815_contract as c
from carnot.reporting import v815_contract_evidence as e
from carnot.reporting import v815_union_remediation as u
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash
from carnot.reporting.primary_publication import publish_primary

Json = dict[str, Any]
ROOT = e.ROOT
POLICY = "current_milestone_only_v1"
NAME = "experiment_9635_v815_forward_qualification"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v815_forward_qualification_9635.py"
OWNED = ["python/carnot/reporting/v815_forward_qualification.py", CLI]
PHASE_ONE = [*e.OWNED, *u.OWNED, *OWNED]
REQUIRED = (
    "collect_tests",
    "owned_tests",
    "e2e_018_021",
    "ruff_check",
    "ruff_format",
    "mypy",
    "spec_coverage",
    "owned_coverage",
    "cold_replay",
)
INPUTS = [
    (
        "results/experiment_9633_v815_contract.json",
        "sha256:b1936b76116f1246305798b2d715a9d57f80c397f441c8b67448d50608c9fa76",
        "contract_ready_score",
    ),
    (
        "results/experiment_9634_v815_union_remediation.json",
        "sha256:e134a41d24844b6f57646f70403ab2cc8189026749feb1af5ae4641b2b905af8",
        "union_remediation_ready_score",
    ),
]
run = c.run


def progress(phase: str) -> None:
    """Flushed boundaries keep supervision visible while child checks are buffered."""
    print(f"[exp9635] phase={phase}", flush=True)


def importers(root: Path) -> list[str]:
    """Include every Phase 1 direct test consumer, so reused seams remain qualified."""
    pattern = re.compile(r"\b(?:" + "|".join(Path(p).stem for p in PHASE_ONE) + r")\b")
    return sorted(
        {
            TEST,
            *(
                str(p.relative_to(root))
                for p in (root / "tests/python").rglob("test_*.py")
                if pattern.search(p.read_text())
            ),
        }
    )


def authenticate(root: Path) -> tuple[list[Json], list[Json]]:
    """Pinned complete primaries and strict score types prevent substituted authority."""
    checks, refs = [], []
    for name, digest, field in INPUTS:
        reference = dict(path=str(root / name), sha256=digest)
        value = e.read(reference)
        refs.append(reference)
        checks.extend(
            [
                e.check(field, 1, value.get(field)),
                e.check(name + ":gate_policy", POLICY, value.get("gate_policy")),
            ]
        )
    return checks, refs


def inspect(root: Path) -> Json:
    """Freeze source, code, test scope and lane operands for later cold recomputation."""
    progress("inspection_before")
    checks, sources = authenticate(root)
    work = dict(
        sources=sources,
        checks=checks,
        plan=u.make_plan(root),
        code_references=[e.ref(root / p) for p in [*PHASE_ONE, *importers(root)]],
    )
    progress("inspection_after")
    return work


def node_completion(collected: Path, events: Path) -> Json:
    """Require one start and successful setup, call and teardown for every collected node."""
    nodes = [line.strip() for line in collected.read_text().splitlines() if "::" in line]
    rows = [json.loads(line) for line in events.read_text().splitlines()] if events.exists() else []
    units = []
    for node in nodes:
        phases = [r for r in rows if r["nodeid"] == node]
        passed = (
            sum(r["when"] == "start" for r in phases) == 1
            and all(
                sum(r["when"] == phase and r["outcome"] == "passed" for r in phases) == 1
                for phase in ("setup", "call", "teardown")
            )
            and not any(r["outcome"] in ("failed", "skipped") for r in phases)
        )
        units.append(dict(nodeid=node, passed=passed))
    return dict(
        rows=units,
        events=rows,
        complete=bool(nodes)
        and len(nodes) == len(set(nodes))
        and all(r["passed"] for r in units)
        and all(r["nodeid"] in nodes for r in rows),
    )


def coverage_result(raw: Path) -> Json:
    """Use raw executed statements with exclusions disabled; rounded totals cannot qualify."""
    tracer = Coverage(data_file=str(raw / ".coverage"), config_file=False)
    tracer.set_option("report:exclude_lines", [])
    tracer.load()
    files = []
    for path in OWNED:
        _, statements, excluded, missing, _ = tracer.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), missing=missing, excluded=excluded)
        )
    count = sum(r["statements"] for r in files)
    missing_count = sum(len(r["missing"]) for r in files)
    return dict(
        raw=str(raw.absolute()),
        files=files,
        percent=100 * (count - missing_count) / max(1, count),
        complete=bool(
            count and all(r["statements"] and not r["missing"] and not r["excluded"] for r in files)
        ),
        data_reference=e.ref(raw / ".coverage"),
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Finish all current-code checks before running any historical health work."""
    progress("gating_before")
    raw.mkdir(parents=True, exist_ok=True)
    config = raw / "coverage.ini"
    config.write_text(
        "[run]\ninclude =\n    "
        + "\n    ".join(str(ROOT / p) for p in OWNED)
        + "\n[report]\nexclude_lines =\n"
    )
    python = str(ROOT / ".venv/bin/python")
    tests = importers(ROOT)
    scope = [*PHASE_ONE, *tests]
    events = raw / "owned_events.jsonl"
    base = ["-n0", "-o", "addopts=", "--no-cov", "-q"]
    env = [*u.clean_prefix(), "COVERAGE_FILE=" + str(raw / ".coverage")]
    commands = [
        (
            "collect_tests",
            [*u.clean_prefix(), python, "-m", "pytest", *base, "--collect-only", *tests],
        ),
        (
            "owned_tests",
            [
                *env,
                "CARNOT_9125_NODE_LOG=" + str(events),
                python,
                "-m",
                "coverage",
                "run",
                "--rcfile=" + str(config),
                "-m",
                "pytest",
                *base,
                "-p",
                "carnot.reporting.receipt_qualification_9125",
                *tests,
            ],
        ),
        (
            "e2e_018_021",
            u.pytest_command([TEST + "::test_private_e2e_018_021"], raw / "e2e_events.jsonl"),
        ),
        ("ruff_check", [python, "-m", "ruff", "check", *scope]),
        ("ruff_format", [python, "-m", "ruff", "format", "--check", *scope]),
        ("mypy", [python, "-m", "mypy", "--strict", "--follow-imports=silent", *PHASE_ONE]),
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
    checks = [run(name, argv, raw / "validation") for name, argv in commands]
    nodes = node_completion(Path(checks[0]["stdout_reference"]["path"]), events)
    checks[1]["passed"] = checks[1]["passed"] and nodes["complete"]
    checks[1]["node_reference"] = e.table(raw, "node_completion", nodes)
    progress("current_checks_after")
    return checks, coverage_result(raw)


def health_run(raw: Path, plan: list[Json]) -> Json:
    """Retain exact three-lane telemetry in a hashed sidecar, independent of readiness."""
    progress("health_before")
    health = u.health_run(raw, budget=900, plan=plan)
    result = {k: v for k, v in health.items() if k not in ("receipts", "failures")}
    result["telemetry_reference"] = e.table(raw, "health_telemetry", health)
    progress("health_after")
    return result


def build(
    work: Json, checks: list[Json], coverage: Json, health: Json, date: str, duration: float
) -> Json:
    """Only complete current checks and newly owned coverage determine readiness."""
    files = coverage.get("files", [])
    covered = (
        coverage.get("percent") == 100.0
        and coverage.get("complete") is True
        and [r["path"] for r in files] == OWNED
        and all(r["statements"] > 0 and not r["missing"] and not r["excluded"] for r in files)
    )
    passed = bool(
        [r["name"] for r in checks] == list(REQUIRED)
        and all(
            r.get("passed") is True
            and r.get("exit_code") == 0
            and not r.get("not_run")
            and not r.get("timed_out")
            for r in checks
        )
        and covered
        and work["checks"]
        and all(r["passed"] for r in work["checks"])
    )
    rows = [
        *work["checks"],
        *[dict(name=r["name"], passed=r["passed"]) for r in checks],
        dict(name="owned_statement_coverage", passed=covered),
    ]
    value = dict(
        experiment_id=9635,
        milestone="2026.12.815",
        task_id="exp9635-forward-qualification",
        run_date=date,
        duration_s=duration,
        random_seed=815635,
        MODEL_SPECS=[],
        inference_substrate="cpu_deterministic_validation_union",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=POLICY,
        forward_validation_ready_score=int(passed),
        honest_verdict="complete_"
        + ("positive" if passed else "disqualified")
        + "_v815_forward_qualification",
        verdict_class="positive" if passed else "disqualified",
        health_run=dict(health, affects_gate=False),
        gating_checks=checks,
        owned_statement_coverage=coverage,
        rows=rows,
        per_unit_rows=rows,
        preconditions_checked=work["checks"],
        current_work_receipts=checks,
        gate_check_summary=dict(
            required=list(REQUIRED),
            checked=len(checks),
            passed=sum(r["passed"] for r in checks),
            complete=passed,
        ),
        sample_size_budget=dict(
            health_cap_s=900, model_invocations=0, phase_one_modules=len(PHASE_ONE)
        ),
        field_principles=dict(
            readiness="current_milestone_only",
            timing="measurement_only",
            coverage="owned_statements_zero_missing_zero_excluded",
        ),
        source_references=work["sources"],
        flagged_adversarial=False,
        methodology_note="Deterministic forward-execution qualification; no model or scientific performance claim.",
    )
    value["reproducibility_checksum"] = canonical_hash(
        dict(work=work, checks=checks, coverage=coverage)
    )
    c.compact_guard(value)
    return value


def replay(path: Path) -> Json:
    """Authenticate inputs and telemetry, then reconstruct the complete readiness reduction."""
    progress("replay_before")
    try:
        value = json.loads(path.read_bytes())
        c.compact_guard(value)
        work = e.read(value["work_reference"])
        for reference in [*work["sources"], *work["code_references"]]:
            e.authenticated(reference)
        if inspect(ROOT) != work:
            return dict(passed=False, error="inspection_drift")
        health = value["health_run"]
        telemetry = e.read(health["telemetry_reference"]) if "telemetry_reference" in health else {}
        if "telemetry_reference" in health and health != dict(
            {k: v for k, v in telemetry.items() if k not in ("receipts", "failures")},
            telemetry_reference=health["telemetry_reference"],
        ):
            return dict(passed=False, error="health_summary_drift")
        for receipt in [*value["gating_checks"], *telemetry.get("receipts", [])]:
            for key in (
                "stdout_reference",
                "stderr_reference",
                "event_reference",
                "node_reference",
            ):
                if key in receipt:
                    e.authenticated(receipt[key])
        coverage = value["owned_statement_coverage"]
        measured = coverage_result(Path(coverage.get("raw", path.parent)))
        rebuilt = build(
            work, value["gating_checks"], measured, health, value["run_date"], value["duration_s"]
        )
        rebuilt["work_reference"] = value["work_reference"]
        progress("replay_after")
        return dict(passed=rebuilt == value)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None) -> int:
    """Publish measured current qualification after cold replay and bounded repository health."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261201")
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        result = replay(args.replay)
        print(json.dumps(result), flush=True)
        return 0 if result["passed"] else 1
    if args.date != "20261201":
        progress("invalid_date")
        return 1
    progress("execution_before")
    started = time.monotonic()
    raw = ROOT / "results/raw" / NAME / "invocations" / str(time.time_ns())
    work = inspect(ROOT)
    checks, coverage = qualify(raw)
    atomic_json(raw / "work.json", work)
    work_ref = e.ref(raw / "work.json")
    candidate = raw / "cold_candidate.json"
    provisional = build(work, checks, coverage, {}, args.date, time.monotonic() - started)
    provisional["work_reference"] = work_ref
    atomic_json(candidate, provisional)
    python = str(ROOT / ".venv/bin/python")
    cold = [*u.clean_prefix(), python, str(ROOT / CLI), "--replay"]
    checks.append(run("cold_replay", [*cold, str(candidate)], raw / "validation"))
    progress("gating_complete")
    health = health_run(raw, work["plan"])
    value = build(work, checks, coverage, health, args.date, time.monotonic() - started)
    value["work_reference"] = work_ref

    def validate(path: Path) -> Json:
        receipts = [
            run("final_cold_replay", [*cold, str(path)], raw / "publication"),
            run(
                "adversarial",
                [python, str(ROOT / "scripts/adversarial_verify.py"), str(path), "--json"],
                raw / "publication",
            ),
            run(
                "strict_rows",
                [
                    python,
                    str(ROOT / "scripts/verdict_row_consistency_lint.py"),
                    "--strict",
                    str(path),
                ],
                raw / "publication",
            ),
        ]
        return dict(passed=all(r["passed"] for r in receipts), receipts=receipts)

    progress("publication_before")
    published = publish_primary(ROOT / "results" / (NAME + ".json"), value, validate)
    print(json.dumps(published), flush=True)
    progress("publication_after")
    return 0 if value["forward_validation_ready_score"] else 1
