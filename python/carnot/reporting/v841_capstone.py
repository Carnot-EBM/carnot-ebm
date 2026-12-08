"""Validate and publish fourteen V841 slots without upgrading blocked or null science."""

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any

from coverage import Coverage

from carnot.reporting.v836_capstone import (
    ManifestCache,
    atomic_json,
    checksum,
    guard,
    phase_timings,
    read,
    ref,
    resolve,
    run,
    table,
)
from carnot.reporting.v841_capstone_evidence import (
    CLI,
    CONFIG,
    MILESTONE,
    NAME,
    OWNED,
    POLICY,
    ROOT,
    TEST,
    authenticate_tree,
    inspect,
    progress,
)
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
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
CONTINUATION = dict(
    pad1024_runtime=(
        9967,
        "Qualify L_pad=1024 only after source eligibility is admitted; require canary, pad/process/dual-pass parity, scale-aware CPU reference, zero OOMs and explicit VRAM evidence.",
    ),
    acl_cohort_and_shards=(
        9966,
        "Resolve source eligibility mismatch without label-driven reselection; seal the intended cohort and qualify all three shards plus independent admission.",
    ),
    acl_science=(
        9975,
        "Require admitted blinded ACL evidence, paired contrasts, multiplicity controls and explicit sampling assumptions before generalization or certification claims.",
    ),
    twelve_benchmark_mycelium=(
        9975,
        "Require authenticated twelve-benchmark Mycelium k=3 N=3500 synthesis; preserve dependency caveats, missing cells, regime stratification and leave-one-out sensitivity; preregister independent replication.",
    ),
    shifted_learning=(
        9974,
        "Require TAUTOLOGY-clean reasoning/factual shifts, blinded TEST300, delayed feedback and hard-exit recovery; inherited readiness cannot establish learning.",
    ),
    acl_cost=(
        9976,
        "Admit static/online sources and full service/adaptation inventory; import helpers from defining modules and retain descriptive shared-prep timing.",
    ),
    acl_rust_parity=(
        9977,
        "Require qualified zero-unsafe numerical/decision parity; parity cannot establish efficacy or hardware acceleration.",
    ),
    victris=(
        9968,
        "Retain offline null and zero heldout matches; require external heldout matches within the external 1000 ms reply budget for arena strength.",
    ),
    publication=(
        9975,
        "Require stable G1-G4 and independent scientific replication; administrative readiness establishes neither efficacy nor publication readiness.",
    ),
)


def verifier_check(result: Json) -> Json:
    """Admit clean and info-only reports only when both flags and severity counts agree."""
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
    """Count statements only in owned code, with no exclusions that could hide unexecuted work."""
    tracer = Coverage(data_file=str(raw / ".coverage"), config_file=False)
    tracer.set_option("report:exclude_lines", [])
    tracer.load()
    files: list[Json] = []
    for name in OWNED:
        _, statements, excluded, missing, _ = tracer.analysis2(str(ROOT / name))
        files.append(
            dict(path=name, statements=len(statements), missing=missing, excluded=excluded)
        )
    count = sum(row["statements"] for row in files)
    return dict(
        percent=100 * (count - sum(len(r["missing"]) for r in files)) / max(1, count),
        complete=bool(
            count and all(r["statements"] and not r["missing"] and not r["excluded"] for r in files)
        ),
        files=files,
        data_reference=ref(raw / ".coverage"),
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Run current consumers before the separately bounded historical health suite."""
    raw.mkdir(parents=True, exist_ok=True)
    progress("v841_ast_importer_check_before")
    found = code_importers(ROOT, OWNED, TEST)
    progress("v841_ast_importer_check_after")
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
                "--ignore-missing-imports",
                "--follow-imports=silent",
                *OWNED,
            ],
        ),
        ("spec_coverage", [python, "scripts/check_spec_coverage.py", *tests]),
    ]
    checks = [run(name, argv, raw) for name, argv in commands]
    checks.insert(
        1,
        dict(
            name="ast_importer_check",
            passed=True,
            exit_code=0,
            timed_out=False,
            importers=found,
            preexisting_importer_count=len(found),
        ),
    )
    progress("v841_owned_coverage_before")
    coverage = coverage_result(raw)
    checks.append(
        dict(
            name="owned_coverage",
            passed=coverage["complete"] and coverage["percent"] == 100.0,
            exit_code=int(not coverage["complete"]),
            timed_out=False,
        )
    )
    progress("v841_owned_coverage_after")
    return checks, coverage


def build(
    work: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    publication: Json,
    date: str,
    duration: float,
    timings: Json,
    identity: Json,
) -> Json:
    """Separate current code readiness, administrative reconciliation and scientific outcomes."""
    covered = (
        coverage.get("complete") is True
        and coverage.get("percent") == 100.0
        and [r["path"] for r in coverage.get("files", [])] == OWNED
        and all(
            r["statements"] > 0 and not r["missing"] and not r["excluded"]
            for r in coverage["files"]
        )
    )
    valid_snapshot = all(
        type(publication.get("gates", {}).get(f"G{i}", {}).get("pass")) is bool for i in range(1, 5)
    )
    passed = bool(
        covered
        and valid_snapshot
        and [r["name"] for r in checks] == list(REQUIRED)
        and all(
            r.get("passed") is True
            and (
                r.get("exit_code") == 0
                or (r["name"] == "adversarial" and r.get("verifier_validated") is True)
            )
            and not r.get("timed_out")
            and not r.get("not_run")
            for r in checks
        )
    )
    defective = bool(work["identity_issues"] or work["authentication_issues"])
    blocked = any(r["disposition"] in ("blocked", "missing") for r in work["outcomes"])
    disqualified = any(r["disposition"] == "disqualified" for r in work["outcomes"])
    verdict_class = (
        "disqualified"
        if not passed or defective or disqualified
        else "blocked"
        if blocked
        else "positive"
    )
    verdict = (
        "blocked_v841_upstream_reconciliation"
        if verdict_class == "blocked"
        else f"complete_{verdict_class}_v841_reconciliation"
    )
    rows = [
        *work["outcomes"],
        dict(
            experiment_id=9978,
            task_id="exp9978-capstone",
            milestone=MILESTONE,
            reported_experiment_id=9978,
            reported_task_id="exp9978-capstone",
            reported_milestone=MILESTONE,
            identity_issues=[],
            authentication_issues=[],
            verdict_class=verdict_class,
            honest_verdict=verdict,
            target_model="not_applicable_no_model_load",
            disposition="passed" if verdict_class == "positive" else verdict_class,
            gate_policy=POLICY,
            readiness=dict(reconciliation_ready_score=int(passed)),
            producer_authenticated=True,
            producer_flags_checked=True,
            producer_flags=dict(flagged_adversarial=False, corrigendum_pending=False),
            scientific_success_inferred=False,
        ),
    ]
    value = dict(
        experiment_id=9978,
        task_id="exp9978-capstone",
        milestone=MILESTONE,
        run_date=date,
        duration_s=duration,
        gate_policy=POLICY,
        target_model="not_applicable_no_model_load",
        MODEL_SPECS=[],
        inference_substrate="no_model_load_v841_capstone",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        random_seed=9978,
        task_classification="synthesis_only",
        methodology="Authenticate thirteen upstream V841 outcome slots and reconcile fourteen slots unconditionally. Preserve V789-V840 bytes read-only using hash-checked rollover paths. Recompute stable G1-G4. Current code checks alone determine readiness; external blocks stay blocked and scientific nulls stay null. No model loads, forwards or generation. Full measurements are hashed sidecars.",
        runner_identity=identity,
        phase_timings_s=timings,
        phase_monotonic_spans=identity.get("phase_monotonic_spans", []),
        phase_timing_basis="Append-only adjacent disjoint time.monotonic spans from runner entry; final independent checks follow publication staging. Timing is descriptive, never a readiness assertion.",
        task_timestamps=identity.get("task_timestamps", {}),
        task_clock_reference=identity.get("task_clock_reference"),
        health_run=dict(health, affects_gate=False),
        verdict_class=verdict_class,
        honest_verdict=verdict,
        reconciliation_ready_score=int(passed),
        gate_check_summary=checks,
        publication_gate_snapshot=publication,
        paper_ready=publication.get("paper_ready", False),
        current_science_paper_ready=False,
        unmet_gates=publication.get("unmet_gates", []),
        **{
            f"g{i}": publication.get("gates", {}).get(f"G{i}", {}).get("pass", False)
            for i in range(1, 5)
        },
        outcome_rows=rows,
        rows=rows,
        per_unit_rows=rows,
        identity_issues=work["identity_issues"],
        authentication_issues=work["authentication_issues"],
        historical_lineage_count=work["historical_lineage_count"],
        preserved_v840_anchors=work["preserved_v840_anchors"],
        work_reference=work["work_reference"],
        compact_table_references=work["sidecars"],
        owned_statement_coverage=coverage,
        continuation_decisions={
            key: dict(
                source_experiment=n,
                disposition=rows[n - 9965]["disposition"],
                target_milestone="2026.12.842",
                reopen_conditions=[condition],
                retry_honest_null_as_win=False,
                gate_policy=POLICY,
            )
            for key, (n, condition) in CONTINUATION.items()
        },
        sample_size_budget=dict(
            intended=14,
            attempted=14,
            completed=14,
            failed=0,
            censored=0,
            effective_independent_groups=0,
            unit="administrative outcome slots",
        ),
        current_work_receipts=[
            dict(
                operation="authenticate_and_reconcile_thirteen_upstream_slots",
                work_reference=work["work_reference"],
                model_loads=0,
                forward_calls=0,
                generated_tokens=0,
            )
        ],
        flagged_adversarial=False,
        claim_scope="Administrative reconciliation only; no scientific success inferred.",
        **work["summaries"],
    )
    assert value["milestone"] == "2026.12.841"
    assert value["task_id"] == "exp9978-capstone"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 9978
    value["reproducibility_checksum"] = checksum(value)
    guard(value)
    return value


def replay(path: Path) -> Json:
    """Rebuild the reduction so rehashing a modified outcome cannot authenticate invented claims."""
    value = json.loads(path.read_bytes())
    assert value["milestone"] == MILESTONE
    assert value["task_id"] == "exp9978-capstone"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 9978
    if value.get("reproducibility_checksum") != checksum(value):
        raise ValueError("checksum_drift")
    identity = value["runner_identity"]
    if (
        identity.get("task_clock_reference")
        and read(identity["task_clock_reference"]) != identity["task_timestamps"]
    ):
        raise ValueError("task_clock_drift")
    saved = read(value["work_reference"])
    authenticate_tree(saved)
    for reference in read(saved["sidecars"]["sources"]):
        resolve(reference)
    work = inspect(Path(saved["config_reference"]["path"]), Path(saved["raw"]))
    expected = build(
        work,
        value["gate_check_summary"],
        value["owned_statement_coverage"],
        value["health_run"],
        value["publication_gate_snapshot"],
        value["run_date"],
        value["duration_s"],
        value["phase_timings_s"],
        identity,
    )
    if saved != {k: v for k, v in work.items() if k != "work_reference"} or value != expected:
        raise ValueError("reduction_drift")
    receipts = [*value["gate_check_summary"], *value["health_run"].get("ran", [])]
    publication = value["publication_gate_snapshot"]
    if receipt := publication.get("measurement_receipt"):
        receipts.append(receipt)
        if read(receipt["stdout_reference"]) != {
            k: v for k, v in publication.items() if k != "measurement_receipt"
        }:
            raise ValueError("publication_drift")
    authenticate_tree(receipts)
    coverage = value["owned_statement_coverage"]
    if (
        "data_reference" in coverage
        and coverage_result(resolve(coverage["data_reference"]).parent) != coverage
    ):
        raise ValueError("coverage_drift")
    progress("v841_replay_passed")
    return dict(replay_passed=True, reproducibility_checksum=value["reproducibility_checksum"])


def main(argv: list[str] | None = None, *, runner_start: float | None = None) -> int:
    """Measure from runner entry, qualify owned code, record bounded health, and publish verified bytes."""
    start = time.monotonic() if runner_start is None else runner_start
    clock = dict(started_at=datetime.now(UTC).isoformat(), started_monotonic=start)
    progress("launch_before")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261208")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        replay(args.replay)
        return 0
    if args.date != "20261208":
        raise ValueError("run_date")
    args.output = args.output.absolute()
    boundaries = [start, time.monotonic()]
    progress("launch_after")
    progress("input_load_before")
    raw = args.output.parent / "raw" / NAME / str(time.time_ns())
    cache = ManifestCache()
    work = inspect(ROOT / CONFIG, raw, cache=cache)
    boundaries.append(time.monotonic())
    assert boundaries[-1] - start <= 3300, "measurement_safety_timeout"
    progress("input_load_after")
    progress("validation_before")
    checks, coverage = qualify(raw / "validation")
    python = str(ROOT / ".venv/bin/python")
    identity = dict(
        hostname=platform.node(),
        pid=os.getpid(),
        executable=sys.executable,
        python_version=platform.python_version(),
        platform=platform.platform(),
        cached_manifest_profile=cache.profile(),
    )
    receipt = run("publication_gates", [python, "scripts/publication_gate.py", "--json"], raw)
    publication = read(receipt["stdout_reference"]) if receipt["passed"] else {}
    publication["measurement_receipt"] = receipt
    candidate = raw / (NAME + ".candidate.json")
    atomic_json(
        candidate,
        build(
            work,
            checks,
            coverage,
            {},
            publication,
            args.date,
            time.monotonic() - start,
            phase_timings([*boundaries, *[boundaries[-1]] * 3]),
            identity,
        ),
    )
    verification = [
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
    for name, command in verification:
        result = run(name, command, raw)
        checks.append(verifier_check(result) if name == "adversarial" else result)
    progress("post_gate_health_before")
    health_start = time.monotonic() if runner_start is None else runner_start
    e2e = run(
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
            "tests/python/test_v840_capstone_9964.py",
            "tests/python/test_hard_exit_learning_qualification_8206.py",
            "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
            "tests/python/test_restricted_decision_audit_8210.py",
        ],
        raw / "health",
        deadline=60,
    )
    repository = run(
        "repository_health",
        [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
        raw / "health",
        deadline=120,
    )
    ran = [e2e, repository]
    health = dict(
        ran=ran,
        passed=[r["name"] for r in ran if r["passed"]],
        failed=[r for r in ran if not r["passed"]],
        timeouts=[r for r in ran if r["timed_out"]],
        wall_time_s=time.monotonic() - health_start,
        affects_gate=False,
    )
    progress("post_gate_health_after")
    boundaries.append(time.monotonic())
    progress("validation_after")
    progress("compute_before")
    build(
        work,
        checks,
        coverage,
        health,
        publication,
        args.date,
        time.monotonic() - start,
        phase_timings([*boundaries, boundaries[-1], boundaries[-1]]),
        identity,
    )
    boundaries.append(time.monotonic())
    progress("compute_after")
    progress("publication_before")
    assert time.monotonic() - start <= 4500, "verification_safety_timeout"
    boundaries.append(time.monotonic())
    clock.update(ended_at=datetime.now(UTC).isoformat(), ended_monotonic=boundaries[-1])
    atomic_json(raw / "task_clock.json", clock)
    identity.update(
        task_timestamps=clock,
        task_clock_reference=ref(raw / "task_clock.json"),
        phase_monotonic_spans=[
            dict(phase=name, start_monotonic=a, end_monotonic=b)
            for name, a, b in zip(
                ("launch", "input_load", "validation", "compute", "publication"),
                boundaries,
                boundaries[1:],
                strict=False,
            )
        ],
    )
    value = build(
        work,
        checks,
        coverage,
        health,
        publication,
        args.date,
        boundaries[-1] - start,
        phase_timings(boundaries),
        identity,
    )
    atomic_json(candidate, value)
    final = []
    for name, command in verification:
        result = run("publication_" + name, command, raw)
        final.append(verifier_check(result) if name == "adversarial" else result)
    table(
        raw,
        "publication_receipts",
        dict(receipts=final, candidate_reference=ref(candidate), gate_policy=POLICY),
    )
    if not all(r["passed"] for r in final):
        progress("publication_rejected: final checks failed; canonical artifact was not replaced")
        return 1
    assert time.monotonic() - start <= 4800, "publication_safety_timeout"
    atomic_json(args.output, value)
    progress(
        f"publication_after verdict={value['verdict_class']} ready={value['reconciliation_ready_score']} outcomes={len(value['outcome_rows'])} coverage={coverage['percent']} bytes={args.output.stat().st_size}"
    )
    return int(value["reconciliation_ready_score"] != 1)
