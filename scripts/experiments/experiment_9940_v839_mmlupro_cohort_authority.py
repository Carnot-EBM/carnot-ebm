#!/usr/bin/env python3
"""Qualify V839 MMLU-Pro cohort custody, record bounded repository health, then publish."""

from __future__ import annotations

import argparse
from datetime import datetime, UTC
import json
from pathlib import Path
import re
from typing import Any
import sys
import time

import coverage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from carnot.reporting import mmlupro_cohort_authority_9940 as c
from carnot.reporting import halueval_general_cohort_9763 as g
from carnot.testing.code_importers import code_importers
from experiment_9817_v829_halueval_qa_cohort_authority import command, publish

ROOT, PY = c.ROOT, str(c.ROOT / ".venv/bin/python")
OWNED = [
    "python/carnot/reporting/mmlupro_cohort_authority_9940.py",
    "scripts/experiments/experiment_9940_v839_mmlupro_cohort_authority.py",
]
TEST = "tests/python/test_v839_mmlupro_cohort_authority_9940.py"
BASE_REQUIRED = (
    "owned_tests",
    "ast_importer_check",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "owned_statement_coverage",
)


def assert_identity(artifact: c.Json) -> None:
    """A copied prior identity must fail before it can replace the canonical deliverable."""
    assert artifact["milestone"] == "2026.12.839"
    assert artifact["task_id"] == "exp9940-mmlupro-cohort-authority"
    assert type(artifact["experiment_id"]) is int and artifact["experiment_id"] == 9940


def owned_coverage(raw: Path) -> c.Json:
    """Count both new production files and reject excluded statements, including entry points."""
    cov = coverage.Coverage(data_file=str(raw / "coverage"), config_file=False)
    cov.load()
    rows: list[c.Json] = []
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
        data_reference=g.reference(raw / "coverage"),
    )


def qualify(raw: Path) -> tuple[list[c.Json], c.Json]:
    """Run owned and every discovered importer test before lint, types and spec coverage."""
    c.progress("ast_importer_check before")
    consumers = code_importers(ROOT, OWNED, TEST)
    c.progress("ast_importer_check after")
    c.progress("owned_pytest before")
    tests = sorted({TEST, *[p for p in consumers if p.startswith("tests/")]})
    checks = [
        command(
            "owned_tests",
            [
                "env",
                "COVERAGE_FILE=" + str(raw / "coverage"),
                PY,
                "-m",
                "coverage",
                "run",
                "--rcfile=/dev/null",
                "--include=" + ",".join(OWNED),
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
    c.progress("owned_pytest after")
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
        c.progress(name + " before")
        checks.append(command(name, argv, raw, 180))
        c.progress(name + " after")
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


def verifier_check(check: c.Json) -> c.Json:
    """Require a successful verifier process, zero flagged artifacts and no severity."""
    try:
        report = json.loads(Path(check["stdout"]["path"]).read_text())
        reports = report["reports"]
        passed = (
            check["returncode"] == 0
            and not check["timed_out"]
            and report["flagged_count"] == 0
            and bool(reports)
            and all(r["max_severity"] <= 0 for r in reports)
        )
    except (ValueError, KeyError, TypeError):
        passed, reports = False, []
    return check | dict(
        name="verifier_check",
        passed=passed,
        max_severity=max((r["max_severity"] for r in reports), default=1),
    )


def health_run(raw: Path) -> c.Json:
    """Bound historical E2E and full pytest after gates; health cannot affect readiness."""
    began = time.monotonic()
    older = command(
        "older_e2e",
        [
            PY,
            "-m",
            "pytest",
            "-n0",
            "-o",
            "addopts=",
            "--no-cov",
            "-q",
            "tests/python/test_v838_nlifever_cohort_authority_9927.py",
            "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
            "tests/python/test_restricted_decision_audit_8210.py",
        ],
        raw,
        60,
    )
    full = command(
        "health",
        [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
        raw,
        max(0.001, 180 - (time.monotonic() - began)),
    )
    runs = [older, full]
    return dict(
        ran=runs,
        passed=[r["name"] for r in runs if r["passed"]],
        failed=[r["name"] for r in runs if not r["passed"] and not r["timed_out"]],
        timeouts=[r["name"] for r in runs if r["timed_out"]],
        wall_time_s=time.monotonic() - began,
        affects_gate=False,
        observed_test_failures=re.findall(
            r"(?:FAILED|ERROR) ([^\n]+)",
            "\n".join(Path(r["stdout"]["path"]).read_text() for r in runs),
        ),
    )


def main(argv: list[str] | None = None) -> int:
    """Initialize the run clock at entry, qualify the cohort and atomically publish."""
    began, started_at = time.monotonic(), datetime.now(UTC).isoformat()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261207")
    parser.add_argument(
        "--raw",
        type=Path,
        default=ROOT
        / "results/raw/experiment_9940_v839_mmlupro_cohort_authority/invocations"
        / str(time.time_ns()),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/experiment_9940_v839_mmlupro_cohort_authority.json",
    )
    parser.add_argument("--replay-work", type=Path)
    args = parser.parse_args(argv)
    if args.replay_work:
        c.verify_work(json.loads(args.replay_work.read_text()))
        return 0
    if args.date != "20261207":
        parser.error("date must be 20261207")
    g.write_json(args.raw / "task_start.json", dict(started_at=started_at, monotonic_start_s=began))
    phases: c.Json = {}
    boundary = began

    def finish(name: str) -> None:
        nonlocal boundary
        end = time.monotonic()
        phases[name] = dict(start_s=boundary - began, end_s=end - began, duration_s=end - boundary)
        with (args.raw / "phase_timings.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(phase=name, **phases[name])) + "\n")
            stream.flush()
        boundary = end
        c.progress(name + " span recorded")

    c.progress("authority before")
    work = c.build(ROOT, args.raw, c.SOURCE, c.MODEL)
    work_ref = g.write_json(args.raw / "work.json", work)
    if time.monotonic() - began >= 3300:
        raise RuntimeError("measurement safety deadline exceeded")
    finish("measurement")
    c.progress("authority after owned_gates before")
    checks, measured = qualify(args.raw / "gates")
    finish("owned_gates")
    replay = (
        'import os,runpy; os.chdir("/tmp"); runpy.run_path('
        + repr(str(ROOT / OWNED[1]))
        + ',run_name="__main__")'
    )
    c.progress("outside_checkout_cold_replay before")
    cold = command(
        "outside_checkout_cold_replay",
        [PY, "-I", "-c", replay, "--replay-work", work_ref["path"]],
        args.raw / "gates",
        600,
    )
    checks.append(cold)
    c.progress("outside_checkout_cold_replay after")
    finish("cold_replay")
    checks.append(
        dict(
            name="cohort_admission",
            passed=work["item_count"] == work["unique_question_count"] == 900
            and work["prior_exposure_overlap_count"] == 0
            and work["public_roster_contains_no_labels"]
            and work["max_total_tokens"] <= 500,
        )
    )
    artifact = dict(
        work,
        experiment_id=9940,
        task_id="exp9940-mmlupro-cohort-authority",
        milestone="2026.12.839",
        run_date="2026-12-07",
        duration_s=time.monotonic() - began,
        random_seed=c.SEED,
        MODEL_SPECS=[],
        generated_tokens=0,
        verifier_is_oracle=False,
        inference_substrate="no_model_load_v839_mmlupro_cohort",
        inference_substrate_class="no_model_load",
        task_classification="synthesis_only",
        runner_identity=dict(
            executable=sys.executable,
            runner="v839_mmlupro_cohort_cpu",
            source_references=[g.reference(ROOT / p) for p in OWNED],
        ),
        methodology="Authenticated cached TIGER-Lab/MMLU-Pro test parquet and upstream V839 contract. "
        "Eight non-executable expert domains only; exact closest-length incorrect option with original-index tie break. "
        "Both answers pass literal conditional and unconditional prompts <=500 vocabulary-only Qwen3.8-27B tokens "
        "with identical answer slices >=5 tokens. All retained V823-V838 public roster copies checked for 12-word "
        "shingle exposure; pretraining exposure unknown. Seed9940 hashes freeze disjoint unique question pools. "
        "Adjacent question/gold-length covariate pairs receive hash-assigned labels; exact 50/50 balance in every "
        "role/domain. All-row and per-role length AUROCs in [.45,.55]; no shortcut-driven resampling. "
        "Public label-free role commitments precede evaluator materialization. Trusted source sampler reads annotations; "
        "consumers do not. Outside-checkout replay reconstructs expected private vault digest without opening labels. "
        "Cohort custody only: zero inference, no model efficacy or expert verification certificate is claimed.",
        owned_statement_coverage=measured,
        gate_check_summary=checks,
        work_reference=work_ref,
        outside_checkout_cold_replay=cold,
        cold_replay_summary=dict(
            passed=cold["passed"], cwd="/tmp", isolated_python=True, vault_opened=False
        ),
        phase_timings_s=phases,
        phase_timing_basis="Append-only disjoint monotonic spans initialized at runner entry; no disk mtime; endpoint precedes atomic serialization",
        health_run=dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
        ),
    )
    assert_identity(artifact)
    required = {*BASE_REQUIRED, "outside_checkout_cold_replay", "cohort_admission"}
    for terminal in (False, True):
        ready = (
            required <= {v["name"] for v in checks}
            and bool(checks)
            and all(v["passed"] for v in checks)
        )
        artifact.update(
            mmlupro_cohort_authority_ready_score=int(ready),
            honest_verdict="complete_positive_v839_mmlupro_cohort_authority"
            if ready
            else "complete_disqualified_v839_mmlupro_cohort_authority",
            verdict_class="positive" if ready else "disqualified",
            duration_s=time.monotonic() - began,
        )
        if time.monotonic() - began >= 4500:
            raise RuntimeError("verification safety deadline exceeded")
        if terminal:
            c.progress("artifact_gates after health_run before")
            artifact["health_run"] = health_run(args.raw / "health")
            finish("health_run")
            c.progress("health_run after publication before")
            if time.monotonic() - began >= 4800:
                raise RuntimeError("publication safety deadline exceeded")
            finish("publication")
            artifact["duration_s"] = boundary - began
            artifact["task_timestamps"] = dict(
                started_at=started_at,
                ended_at=datetime.now(UTC).isoformat(),
                monotonic_start_s=began,
                monotonic_end_s=boundary,
            )
            artifact["task_clock_reference"] = g.write_json(
                args.raw / "task_clock.json",
                dict(artifact["task_timestamps"], phase_timings_s=phases),
            )
            assert_identity(artifact)
            publish(args.output, artifact)
        else:
            candidate = args.raw / "terminal_candidate.json"
            publish(candidate, artifact)
            c.progress("adversarial_verify before")
            checks.append(
                verifier_check(
                    command(
                        "adversarial",
                        [PY, "scripts/adversarial_verify.py", "--json", str(candidate)],
                        args.raw / "terminal",
                        180,
                    )
                )
            )
            c.progress("adversarial_verify after verdict_row_consistency before")
            checks.append(
                command(
                    "row_lint",
                    [PY, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
                    args.raw / "terminal",
                    180,
                )
            )
            c.progress("verdict_row_consistency after")
            required.update(("verifier_check", "row_lint"))
            finish("artifact_gates")
    c.progress(
        f"FINAL published={args.output} ready={int(ready)} items={work['item_count']} coverage={measured['percent_covered']}"
    )
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
