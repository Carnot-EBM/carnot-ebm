"""Qualify and publish the unconditional thirteen-outcome V840 administrative reconciliation."""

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
from carnot.reporting.v840_capstone_evidence import (
    CLI,
    CONFIG,
    MILESTONE,
    NAME,
    OWNED,
    POLICY,
    ROOT,
    TEST,
    TASK_IDS as TASK_IDS,
    authenticate_tree as authenticate_tree,
    inspect as inspect,
    outcome as outcome,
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
CONTINUATION = {
    "eleven_benchmark_regimes": (
        9963,
        "Retain all eleven benchmarks, dependency caveats, missing cells and leave-one-out sensitivity; preregister independent replication before any efficacy claim.",
    ),
    "mmlupro_science": (
        9960,
        "Retain V840 null audit; require admitted, qualified MMLU-Pro evidence and independent preregistered replication; absent audit operands are unknown, not zero or a win.",
    ),
    "cross_domain_transfer": (
        9960,
        "Preserve Exp9963 eleven-benchmark descriptive synthesis, including V838 NLI-FEVER and V833 PRMBench; qualify paired expert-domain contrasts with multiplicity correction and explicit sampling assumptions.",
    ),
    "mmlupro_cohort_and_shards": (
        9952,
        "Retain V839 sealed 900-item roster and V840 qualified Exp9954-9956 shards; no label-driven reselection or inherited readiness.",
    ),
    "shifted_learning": (
        9959,
        "Require admitted TAUTOLOGY-clean reasoning-versus-factual shifts, blinded TEST300 and delayed-feedback recovery before claiming learning.",
    ),
    "native_cost_shared_prep": (
        9961,
        "Require qualified static/online inputs and service/adaptation inventory; unified adversarial admission accepts clean and info-only reports; warnings and criticals fail closed. Shared-prep timing remains descriptive.",
    ),
    "pure_rust_parity": (
        9962,
        "Require admitted inputs and zero-unsafe numerical/decision parity; parity cannot establish efficacy or hardware acceleration.",
    ),
    "victris_v41": (
        9953,
        "Retain offline monotone multi-alpha/corrupted-feedback OCP qualification and zero heldout matches; require external heldout matches within the external 1000 ms reply budget for arena strength.",
    ),
    "publication": (
        9960,
        "Require stable G1-G4 and independently replicated scientific evidence; never substitute an administrative readiness score.",
    ),
}


def verifier_check(result: Json) -> Json:
    """Accept the clean negative sentinel while retaining the verifier's exact report."""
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
                and all(flag.get("severity") == "info" for flag in row.get("flags", []))
                for row in reports
            )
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
    progress("v840_ast_importer_check_before")
    found = code_importers(ROOT, OWNED, TEST)
    progress("v840_ast_importer_check_after")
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
    progress("v840_owned_coverage_before")
    coverage = coverage_result(raw)
    checks.append(
        dict(
            name="owned_coverage",
            passed=coverage["complete"] and coverage["percent"] == 100.0,
            exit_code=int(not coverage["complete"]),
            timed_out=False,
        )
    )
    progress("v840_owned_coverage_after")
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
    """Administrative completion depends on current checks; external scientific nulls stay null."""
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
    ready = passed and not defective
    verdict_class = "positive" if ready else "disqualified"
    verdict = f"complete_{verdict_class}_v840_reconciliation"
    rows = [
        *work["outcomes"],
        dict(
            experiment_id=9964,
            task_id="exp9964-capstone",
            milestone=MILESTONE,
            reported_experiment_id=9964,
            reported_task_id="exp9964-capstone",
            reported_milestone=MILESTONE,
            identity_issues=[],
            reference=None,
            verdict_class=verdict_class,
            honest_verdict=verdict,
            disposition="passed" if ready else verdict_class,
            gate_policy=POLICY,
            readiness=dict(reconciliation_ready_score=int(ready)),
            producer_flags_checked=True,
            producer_flags=dict(
                flagged_adversarial=False,
                flagged_adversarial_provenance=None,
                corrigendum_pending=False,
            ),
            reported_gate_policy=POLICY,
            scientific_success_inferred=False,
        ),
    ]
    value = dict(
        experiment_id=9964,
        task_id="exp9964-capstone",
        milestone=MILESTONE,
        run_date=date,
        duration_s=duration,
        gate_policy=POLICY,
        inference_substrate="no_model_load_v840_capstone",
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        target_model="not_applicable_no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        random_seed=9964,
        task_classification="synthesis_only",
        methodology="Authenticate twelve V840 artifacts and reconcile all thirteen slots unconditionally. Retain V789-V839 bytes read-only using rollover-safe preserved paths. Recompute stable G1-G4; separate owned-code gates from external publication boundaries and historical health. No model loads, forwards or generation. Preserve scientific nulls, blocked producers and certification assumptions. Full tables live in authenticated sidecars.",
        runner_identity=identity,
        task_timestamps=identity.get("task_timestamps", {}),
        task_clock_reference=identity.get("task_clock_reference"),
        phase_timings_s=timings,
        phase_monotonic_spans=identity.get("phase_monotonic_spans", []),
        phase_timing_basis="Append-only adjacent disjoint time.monotonic spans from runner entry: launch, input_load, validation including bounded health, compute and publication staging. Final independent verification and atomic canonical replace follow the sampled interval; their subprocess receipts record wall time. Timing never gates.",
        cached_manifest_profile=identity.get("cached_manifest_profile", {}),
        health_run=dict(health, affects_gate=False),
        honest_verdict=verdict,
        verdict_class=verdict_class,
        reconciliation_ready_score=int(ready),
        publication_gate_snapshot=publication,
        unmet_gates=publication.get("unmet_gates", []),
        current_science_paper_ready=False,
        paper_ready=publication.get("paper_ready", False),
        **{
            f"g{i}": publication.get("gates", {}).get(f"G{i}", {}).get("pass", False)
            for i in range(1, 5)
        },
        outcome_rows=rows,
        rows=rows,
        per_unit_rows=rows,
        identity_issues=work["identity_issues"],
        authentication_issues=work["authentication_issues"],
        gate_check_summary=checks,
        owned_statement_coverage=coverage,
        work_reference=work["work_reference"],
        compact_table_references=work["sidecars"],
        historical_lineage_count=work["historical_lineage_count"],
        **{
            k: work[k]
            for k in (
                "preserved_v839_reference",
                "preserved_v839_design_reference",
                "preserved_v839_queue_reference",
            )
        },
        continuation_decisions={
            key: dict(
                source_experiment=n,
                disposition=rows[n - 9952]["disposition"],
                target_milestone="2026.12.841",
                reopen_conditions=[condition],
                retry_honest_null_as_win=False,
                gate_policy=POLICY,
            )
            for key, (n, condition) in CONTINUATION.items()
        },
        preconditions_checked=dict(
            authenticated_inputs=not defective,
            historical_python_imported=False,
            inference_required=False,
            gate_scope="current_owned_code_only",
            missing_upstream_slots=[
                r["experiment_id"] for r in rows if r["disposition"] == "missing"
            ],
        ),
        sample_size_budget=dict(
            intended=13,
            attempted=13,
            completed=13,
            failed=0,
            censored=0,
            effective_independent_groups=0,
            unit="administrative outcome slots",
        ),
        current_work_receipts=[
            dict(
                operation="authenticate_and_reconcile_twelve_upstream_slots",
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
    assert value["milestone"] == "2026.12.840"
    assert value["task_id"] == "exp9964-capstone"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 9964
    value["reproducibility_checksum"] = checksum(value)
    guard(value)
    return value


def replay(path: Path) -> Json:
    """Rebuild the reduction so rehashing a modified outcome cannot authenticate invented claims."""
    value = json.loads(path.read_bytes())
    assert value["milestone"] == MILESTONE
    assert value["task_id"] == "exp9964-capstone"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 9964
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
    progress("v840_replay_passed")
    return dict(replay_passed=True, reproducibility_checksum=value["reproducibility_checksum"])


def main(argv: list[str] | None = None) -> int:
    """Measure from runner entry, qualify owned code, record bounded health, and publish verified bytes."""
    start = time.monotonic()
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
    health_start = time.monotonic()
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
            "tests/python/test_v839_capstone_9951.py",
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
