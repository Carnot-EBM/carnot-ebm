#!/usr/bin/env python3
"""Seal and qualify the V851 RAGTruth QA cohort without model inference."""

from __future__ import annotations

import time

ENTRY, ENTRY_UTC = time.monotonic(), time.time()
ENTRY_PHASES: dict[str, dict[str, float]] = {}
print(f"[exp10104] phase=runner_entry timestamp={ENTRY_UTC:.6f}", flush=True)

import argparse
from datetime import datetime, UTC
import json
import os
from pathlib import Path
import platform
import re
import sys
from typing import Any

from coverage.control import Coverage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from carnot.reporting import ragtruth_qa_cohort_authority_10104 as c
from carnot.reporting.halueval_general_cohort_9763 import MODEL, ROOT, write_json
from carnot.reporting.validation_diagnostics_9181 import run
from carnot.testing.code_importers import code_importers
from experiment_9817_v829_halueval_qa_cohort_authority import publish

Json = dict[str, Any]
NAME = "experiment_10104_v851_ragtruth_qa_cohort_authority"
OWNED = [
    "python/carnot/reporting/ragtruth_qa_cohort_authority_10104.py",
    f"scripts/experiments/{NAME}.py",
]
TEST = "tests/python/test_v851_ragtruth_qa_cohort_authority_10104.py"
PY = str(ROOT / ".venv/bin/python")
BASE_REQUIRED = {
    "owned_tests",
    "ast_importer_check",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "owned_statement_coverage",
}


def assert_identity(artifact: Json) -> None:
    """Reject copied task identities and noninteger seeds before publication."""
    assert artifact["milestone"] == "2026.12.851"
    assert artifact["task_id"] == "exp10104-ragtruth-qa-cohort-authority"
    assert type(artifact["experiment_id"]) is int and artifact["experiment_id"] == 10104
    assert type(artifact["random_seed"]) is int and artifact["random_seed"] == 10104
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", artifact["reproducibility_checksum"])


def check(name: str, argv: list[str], raw: Path, seconds: float = 180) -> Json:
    """Keep process receipts and use the shared process deadline and heartbeat."""
    c.progress(name + "_before")
    result = run(
        name,
        argv,
        raw,
        time.monotonic() + max(0.001, min(seconds, 3300 - (time.monotonic() - ENTRY))),
    )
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
    c.progress(name + "_after")
    return result


def owned_coverage(raw: Path) -> Json:
    """Count every new production statement, including the executable entry point."""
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
    """Gate owned files and tests that directly import them, found through the AST."""
    c.progress("ast_importer_check_before")
    consumers = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *[p for p in consumers if p.startswith("tests/")]})
    c.progress("ast_importer_check_after")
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
    measured = owned_coverage(raw)
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=measured["percent_covered"] == 100.0 and measured["excluded"] == 0,
            observed=measured,
        )
    )
    c.progress("owned_gates_after")
    return checks, measured


def verifier_check(receipt: Json) -> Json:
    """Accept clean or informational reports; reject warnings, criticals and invalid JSON."""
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
        and severity in (-1, 0)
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
    """Run historical E2E checks and the full suite after gates, within 300 seconds."""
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
                "tests/python/test_v850_ragtruth_summary_cohort_authority_10090.py",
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
    logs = "\n".join(Path(r[k]).read_text() for r in runs for k in ("stdout_path", "stderr_path"))
    return dict(
        ran=runs,
        passed=[r["name"] for r in runs if r["passed"]],
        failed=[r["name"] for r in runs if not r["passed"] and not r["timed_out"]],
        timeouts=[r["name"] for r in runs if r["timed_out"]],
        observed_test_failures=re.findall(r"(?:FAILED|ERROR) ([^\n]+)", logs),
        wall_time_s=time.monotonic() - began,
        hard_time_limit_s=300,
        affects_gate=False,
    )


def main(argv: list[str] | None = None) -> int:
    """Build source evidence, run owned gates, record health, and publish once."""
    began = time.monotonic()
    started_at = datetime.now(UTC).isoformat()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261211")
    parser.add_argument(
        "--raw", type=Path, default=ROOT / f"results/raw/{NAME}/invocations" / str(time.time_ns())
    )
    parser.add_argument("--output", type=Path, default=ROOT / f"results/{NAME}.json")
    parser.add_argument("--replay-work", type=Path)
    args = parser.parse_args(argv)
    if args.replay_work:
        c.verify_work(json.loads(args.replay_work.read_text()))
        return 0
    if args.date != "20261211":
        parser.error("date must be 20261211")
    args.raw.mkdir(parents=True, exist_ok=True)
    phases: Json = ENTRY_PHASES.copy()
    boundary = began

    def finish(name: str) -> None:
        nonlocal boundary
        end = time.monotonic()
        phases[name] = dict(start_s=boundary - began, end_s=end - began, duration_s=end - boundary)
        with (args.raw / "phase_timings.jsonl").open("a") as stream:
            stream.write(json.dumps(c.stamp(dict(c.identity(), phase=name, **phases[name]))) + "\n")
            stream.flush()
        boundary = end
        c.progress(name + "_span_recorded")

    c.progress("authority_before")
    work = c.build(ROOT, args.raw, c.SOURCES, MODEL)
    work_ref = write_json(args.raw / "work.json", work)
    finish("cohort_sealing")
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
            passed=(
                work["total_item_count"] == work["unique_source_count"] == 600
                and work["role_counts"] == c.ROLES
                and work["official_test_admitted_count"] == 10
                and 5
                <= work["official_test_admitted_count"]
                == work["eligible_split_counts"]["test"]
                <= 25
                and work["role_class_counts"]
                == {role: dict(faith=n // 2, hallu=n // 2) for role, n in c.ROLES.items()}
                and work["prior_exposure_overlap_count"] == 0
                and work["prior_rosters_checked"] >= 53
                and work["roles_sealed_before_label_access"]
                and work["evaluator_vault_unopened"]
                and work["max_token_length"] <= 1024
            ),
        )
    )
    artifact = dict(
        work,
        run_date="2026-12-11",
        generated_tokens=0,
        forward_passes=0,
        task_classification="synthesis_only",
        retrieval_coverage_reference="https://arxiv.org/abs/2610.22615",
        scientific_efficacy_measured=False,
        methodology=(
            "Authenticate both RAGTruth sources and the frozen Qwen vocabulary. Run no inference. "
            "Admit good QA responses with exact human spans and severity tags. "
            "Format question and passages. Compute label-free lexical word recall against passages. "
            "These proxies follow the retrieval coverage concern in arXiv:2610.22615. "
            "Scan all retained rosters for 33 authorities with exact twelve-word shingles. "
            "Pair classes by closest answer token length. Use seed 10104 for unique-source balanced roles. "
            "Admit all range-checked official sources into TEST180. Publish TRAIN240 and CAL180 annotations. "
            "Seal public roles before exclusive TEST vault creation. Replay without vault reads. "
            "Measure no detector efficacy. Pretraining and unrecorded exposure remain unknown."
        ),
        runner_identity=dict(
            executable=sys.executable,
            runner="v851_ragtruth_qa_cpu",
            source_paths=OWNED,
            pid=os.getpid(),
            hostname=platform.node(),
            python=sys.version,
        ),
        work_reference=work_ref,
        outside_checkout_cold_replay=cold,
        owned_statement_coverage=measured,
        gate_check_summary=checks,
        phase_timings_s=phases,
        task_clock_reference=dict(
            clock="time.monotonic",
            origin_s=began,
            utc_origin=started_at,
            utc_clock="datetime.now(UTC)",
            runner_entry_monotonic_s=ENTRY,
            runner_entry_unix_s=ENTRY_UTC,
        ),
        task_timestamps=dict(
            started_at_utc=started_at,
            ended_at_utc=datetime.now(UTC).isoformat(),
            wall_time_s=time.monotonic() - began,
        ),
        health_run=dict(ran=[], failed=[], timeouts=[], affects_gate=False),
    )
    required = BASE_REQUIRED | {"outside_checkout_cold_replay", "cohort_admission"}

    def verdict() -> bool:
        ready = (
            required <= {r["name"] for r in checks}
            and bool(checks)
            and all(r["passed"] for r in checks)
        )
        artifact.update(
            ragtruth_qa_cohort_authority_ready_score=int(ready),
            verdict_class="positive" if ready else "disqualified",
            honest_verdict="complete_positive_v851_ragtruth_qa_cohort_authority"
            if ready
            else "complete_disqualified_v851_ragtruth_qa_cohort_authority",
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
    finish("artifact_gates")
    c.progress("gates_complete_health_run_before")
    artifact["health_run"] = health_run(args.raw / "health")
    finish("health_run")
    c.progress("health_run_after_publication_before")
    finish("publication")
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
    assert_identity(artifact)
    publish(args.output, artifact)
    c.progress(
        f"FINAL_published_{args.output}_ready_{int(ready)}_items_{work['total_item_count']}_coverage_{measured['percent_covered']}"
    )
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
