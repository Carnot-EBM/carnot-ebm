#!/usr/bin/env python3
"""Seal and qualify the V846 scientific synthesis cohort without model inference."""

from __future__ import annotations

import time

ENTRY = time.monotonic()
ENTRY_UTC = time.time()
print("[exp10034] runner_entry startup monotonic_clock_initialized=true", flush=True)

import argparse
from datetime import datetime, UTC
import json
import os
import platform
from pathlib import Path
import re
import sys
from typing import Any

from coverage import Coverage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from carnot.reporting import codeagent_cohort_authority_10034 as c
from carnot.reporting.codeagent_cohort_authority_10034 import SOURCES
from carnot.reporting.halueval_general_cohort_9763 import MODEL, ROOT, reference, write_json
from carnot.reporting.validation_diagnostics_9181 import run
from carnot.testing.code_importers import code_importers
from experiment_9817_v829_halueval_qa_cohort_authority import publish

Json = dict[str, Any]
NAME = "experiment_10034_v846_codeagent_cohort_authority"
OWNED = [
    "python/carnot/reporting/codeagent_cohort_authority_10034.py",
    f"scripts/experiments/{NAME}.py",
]
TEST = "tests/python/test_v846_codeagent_cohort_authority_10034.py"
PY = str(ROOT / ".venv/bin/python")
BASE_REQUIRED = (
    "owned_tests",
    "ast_importer_check",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "owned_statement_coverage",
)


def assert_identity(artifact: Json) -> None:
    """Reject copied task identities before replacing the canonical deliverable."""
    assert artifact["milestone"] == "2026.12.846"
    assert artifact["task_id"] == "exp10034-codeagent-cohort-authority"
    assert type(artifact["experiment_id"]) is int and artifact["experiment_id"] == 10034
    assert type(artifact["random_seed"]) is int and artifact["random_seed"] == 10034
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", artifact["reproducibility_checksum"])


def check(name: str, argv: list[str], raw: Path, seconds: float = 180) -> Json:
    """Retain process receipts and enforce a safety deadline with heartbeat output."""
    c.progress(name + " before")
    result = run(name, argv, raw, time.monotonic() + seconds)
    receipt = c.stamp(
        dict(c.identity(), **{k: v for k, v in result.items() if k != "receipt_reference"})
    )
    result = c.stamp(
        dict(
            receipt,
            receipt_reference=write_json(
                Path(result["receipt_reference"]["path"]), receipt, immutable=False
            ),
        )
    )
    c.progress(name + " after")
    return result


def owned_coverage(raw: Path) -> Json:
    """Count all new production statements, including the executable entry point."""
    cov = Coverage(data_file=str(raw / "coverage"), config_file=False)
    cov.load()
    rows: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        rows.append(dict(path=path, statements=len(statements), excluded=excluded, missing=missing))
    total = sum(r["statements"] for r in rows)
    missing_count = sum(len(r["missing"]) for r in rows)
    return dict(
        percent_covered=100.0 * (total - missing_count) / max(1, total),
        missing=missing_count,
        excluded=sum(len(r["excluded"]) for r in rows),
        per_file=rows,
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Run only owned code and AST-discovered importing tests as readiness gates."""
    c.progress("ast_importer_check before")
    consumers = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *[p for p in consumers if p.startswith("tests/")]})
    c.progress("ast_importer_check after")
    checks = [
        check(
            "owned_tests",
            [
                "env",
                "COVERAGE_FILE=" + str(raw / "coverage"),
                PY,
                "-m",
                "coverage",
                "run",
                "--rcfile=/dev/null",
                "--include=" + ",".join(str(ROOT / p) for p in OWNED),
                "-m",
                "pytest",
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                *tests,
                "-q",
            ],
            raw,
            300,
        )
    ]
    checks.append(
        dict(
            name="ast_importer_check",
            passed=bool(tests) and checks[0]["passed"],
            importers=consumers,
            executed_tests=tests,
        )
    )
    for name, argv in [
        ("ruff", [str(ROOT / ".venv/bin/ruff"), "check", *OWNED, TEST]),
        ("format", [str(ROOT / ".venv/bin/ruff"), "format", "--check", *OWNED, TEST]),
        (
            "mypy",
            [
                str(ROOT / ".venv/bin/mypy"),
                "--config-file=/dev/null",
                "--strict",
                "--follow-imports=silent",
                "--ignore-missing-imports",
                *OWNED,
            ],
        ),
        ("spec_coverage", [PY, "scripts/check_spec_coverage.py", TEST]),
    ]:
        checks.append(check(name, argv, raw))
    c.progress("owned_statement_coverage before")
    measured = owned_coverage(raw)
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=measured["percent_covered"] == 100.0 and measured["excluded"] == 0,
            observed=measured,
        )
    )
    c.progress("owned_statement_coverage after")
    return checks, measured


def verifier_check(receipt: Json) -> Json:
    """Use the same severity predicate for clean, informational and failed reports."""
    loaded, severity, warnings, criticals, flags = False, 2, 0, 0, []
    try:
        reports = json.loads(Path(receipt["stdout_path"]).read_text())["reports"]
        loaded = bool(reports) and all(r["loaded"] is True for r in reports)
        severity = max((r["max_severity"] for r in reports), default=2)
        if any(type(r["max_severity"]) is not int for r in reports):
            raise ValueError("verifier severity must be an integer")
        flags = [flag for report in reports for flag in report["flags"]]
        warnings = sum(f.get("severity") in ("warn", "warning") for f in flags) + sum(
            r.get("warning_count", 0) for r in reports
        )
        criticals = sum(f.get("severity") == "critical" for f in flags) + sum(
            r.get("critical_count", 0) for r in reports
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        loaded = False
    passed = (
        not receipt["timed_out"]
        and loaded
        and severity <= 0
        and warnings == 0
        and criticals == 0
        and all(f.get("severity") == "info" for f in flags)
        and receipt["exit_code"] in (0, 1)
    )
    return dict(
        receipt,
        name="verifier_check",
        passed=passed,
        loaded=loaded,
        max_severity=severity,
        warning_count=warnings,
        critical_count=criticals,
    )


def health_run(raw: Path) -> Json:
    """Run historical checks after gates; retain every observed failure and timeout."""
    began = time.monotonic()
    runs = [
        check(
            "historical_e2e",
            [
                PY,
                "-m",
                "pytest",
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
                "tests/python/test_restricted_decision_audit_8210.py",
            ],
            raw,
            60,
        )
    ]
    runs.append(
        check(
            "repository_health",
            [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
            raw,
            max(0.001, 300 - (time.monotonic() - began)),
        )
    )
    return dict(
        ran=runs,
        passed=[r["name"] for r in runs if r["passed"]],
        failed=[r["name"] for r in runs if not r["passed"] and not r["timed_out"]],
        timeouts=[r["name"] for r in runs if r["timed_out"]],
        observed_test_failures=re.findall(
            r"(?:FAILED|ERROR) ([^\n]+)",
            "\n".join(Path(r["stdout_path"]).read_text() for r in runs),
        ),
        wall_time_s=time.monotonic() - began,
        hard_time_limit_s=300,
        affects_gate=False,
    )


def main(argv: list[str] | None = None) -> int:
    """Qualify the sealed authority, report bounded health, then publish once."""
    began, started_at = ENTRY, datetime.fromtimestamp(ENTRY_UTC, UTC).isoformat()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261210")
    parser.add_argument(
        "--raw", type=Path, default=ROOT / f"results/raw/{NAME}/invocations" / str(time.time_ns())
    )
    parser.add_argument("--output", type=Path, default=ROOT / f"results/{NAME}.json")
    parser.add_argument("--replay-work", type=Path)
    args = parser.parse_args(argv)
    if args.replay_work:
        c.verify_work(json.loads(args.replay_work.read_text()))
        return 0
    if args.date != "20261210":
        parser.error("date must be 20261210")
    args.raw.mkdir(parents=True, exist_ok=True)
    phases: Json = {}
    boundary = began

    def finish(name: str) -> None:
        nonlocal boundary
        end = time.monotonic()
        phases[name] = dict(start_s=boundary - began, end_s=end - began, duration_s=end - boundary)
        with (args.raw / "phase_timings.jsonl").open("a") as stream:
            stream.write(json.dumps(c.stamp(dict(c.identity(), phase=name, **phases[name]))) + "\n")
            stream.flush()
        boundary = end
        c.progress(name + " span recorded")

    finish("launch")
    c.progress("input_load before source_authentication before")
    source_references = {k: reference(p) for k, p in SOURCES.items()}
    c.progress("source_authentication after")
    finish("input_load")
    c.progress("authority before")
    work = c.build(ROOT, args.raw, SOURCES, MODEL)
    assert work["source_references"] == source_references
    work_ref = write_json(args.raw / "work.json", work)
    assert time.monotonic() - began < 3300, "measurement safety deadline exceeded"
    finish("compute")
    checks, measured = qualify(args.raw / "gates")
    finish("owned_gates")
    replay = (
        'import os,runpy; os.chdir("/tmp"); runpy.run_path('
        + repr(str(ROOT / OWNED[1]))
        + ',run_name="__main__")'
    )
    cold = check(
        "outside_checkout_cold_replay",
        [PY, "-I", "-c", replay, "--replay-work", work_ref["path"]],
        args.raw / "gates",
        600,
    )
    checks.append(cold)
    finish("cold_replay")
    checks.append(
        dict(
            name="cohort_admission",
            passed=work["item_count"] == work["unique_context_count"] == 510
            and c.MIN_OFFICIAL <= work["official_test_eligible_count"] <= c.MAX_OFFICIAL
            and work["official_test_rows_admitted"] == work["official_test_eligible_count"]
            and work["split_class_counts"]
            == {role: dict(faith=count // 2, hallu=count // 2) for role, count in c.ROLES.items()}
            and work["prior_exposure_overlap_count"] == 0
            and work["roles_sealed_before_label_access"]
            and work["evaluator_vault_unopened"]
            and work["max_total_tokens"] <= 1024,
        )
    )
    artifact = dict(
        work,
        run_date="2026-12-10",
        random_seed=c.SEED,
        generated_tokens=0,
        task_classification="synthesis_only",
        scientific_efficacy_measured=False,
        methodology="Authenticated lettucedetect-code-agent test-00000 and train-00002; exact dual-pass <=1024 vocabulary-only Qwen tokenization, zero forwards and generation. Candidate-bounded12-word prose/code exclusion across ALL retained V823-V845 rosters, Exp9738..10020; exclude cross-source passages and duplicate normalized contexts. Range-checked40..90 all-eligible official holdout and algebraic255/class feasibility. Seed10034 deterministic balanced TRAIN180/CAL150/TEST180, three170-item shards. Public role seal precedes private span/label evaluator creation; retained vault never decoded. Fifth lettucedetect subcorpus registered; L_pad1024 k=3 and span localization k=4. No detector efficacy measured; pretraining and undocumented exposure unknown.",
        forward_passes=0,
        runner_identity=dict(
            executable=sys.executable,
            runner="v846_codeagent_cohort_cpu",
            source_paths=OWNED,
            pid=os.getpid(),
            hostname=platform.node(),
            python=sys.version,
        ),
        work_reference=work_ref,
        outside_checkout_cold_replay=cold,
        owned_statement_coverage=measured,
        gate_check_summary=checks,
        phase_timing_basis="Append-only disjoint monotonic spans initialized at runner entry; final publication span ends before canonical serialization",
        phase_timings_s=phases,
        task_clock_reference=dict(
            clock="time.monotonic", origin_s=ENTRY, utc_origin=started_at, utc_clock="time.time"
        ),
        task_timestamps=dict(
            started_at_utc=started_at,
            ended_at_utc=datetime.now(UTC).isoformat(),
            wall_time_s=time.monotonic() - began,
        ),
        health_run=dict(ran=[], failed=[], timeouts=[], affects_gate=False),
    )
    required = {*BASE_REQUIRED, "outside_checkout_cold_replay", "cohort_admission"}

    def verdict() -> bool:
        ready = (
            required <= {r["name"] for r in checks}
            and bool(checks)
            and all(r["passed"] for r in checks)
        )
        artifact.update(
            codeagent_cohort_authority_ready_score=int(ready),
            verdict_class="positive" if ready else "disqualified",
            honest_verdict="complete_positive_v846_codeagent_cohort_authority"
            if ready
            else "complete_disqualified_v846_codeagent_cohort_authority",
            duration_s=time.monotonic() - began,
        )
        return ready

    verdict()
    assert_identity(artifact)
    candidate = args.raw / "candidate.json"
    publish(candidate, artifact)
    checks.append(
        verifier_check(
            check(
                "adversarial_verify",
                [PY, "scripts/adversarial_verify.py", "--json", str(candidate)],
                args.raw / "artifact_gates",
            )
        )
    )
    checks.append(
        check(
            "row_lint",
            [PY, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
            args.raw / "artifact_gates",
        )
    )
    required.update(("verifier_check", "row_lint"))
    ready = verdict()
    assert time.monotonic() - began < 4500, "verification safety deadline exceeded"
    finish("artifact_gates")
    c.progress("gates complete health_run before")
    artifact["health_run"] = health_run(args.raw / "health")
    finish("health_run")
    c.progress("health_run after publication before")
    assert time.monotonic() - began < 4800, "publication safety deadline exceeded"
    artifact.update(
        duration_s=boundary - began,
        task_timestamps=dict(
            started_at_utc=started_at,
            ended_at_utc=datetime.now(UTC).isoformat(),
            wall_time_s=boundary - began,
            monotonic_start_s=began,
            monotonic_end_s=boundary,
        ),
    )
    finish("publication")
    artifact["task_timestamps"]["ended_at_utc"] = datetime.now(UTC).isoformat()
    artifact["duration_s"] = boundary - began
    artifact["task_timestamps"]["wall_time_s"] = boundary - began
    artifact["task_timestamps"]["monotonic_end_s"] = boundary
    assert_identity(artifact)
    publish(args.output, artifact)
    c.progress(
        f"FINAL published={args.output} ready={int(ready)} items={work['item_count']} coverage={measured['percent_covered']}"
    )
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
