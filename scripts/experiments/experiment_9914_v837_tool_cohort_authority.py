#!/usr/bin/env python3
"""Qualify V837 tool-output cohort custody, record bounded repository health, then publish."""

from __future__ import annotations

import argparse
from datetime import datetime, UTC
import json
from pathlib import Path
import re
import sys
import time

import coverage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from carnot.reporting import tool_cohort_authority_9914 as c
from carnot.reporting import halueval_general_cohort_9763 as g
from carnot.testing.code_importers import code_importers
from experiment_9817_v829_halueval_qa_cohort_authority import command, publish, verifier_check

ROOT, PY = c.ROOT, str(c.ROOT / ".venv/bin/python")
OWNED = [
    "python/carnot/reporting/tool_cohort_authority_9914.py",
    "scripts/experiments/experiment_9914_v837_tool_cohort_authority.py",
]
TEST = "tests/python/test_v837_tool_cohort_authority_9914.py"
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
    assert artifact["milestone"] == "2026.12.837"
    assert artifact["task_id"] == "exp9914-tool-cohort-authority"
    assert type(artifact["experiment_id"]) is int and artifact["experiment_id"] == 9914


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


def health_run(raw: Path) -> c.Json:
    """Report historical cohorts, applicable CLI E2E checks and full pytest independently."""
    began = time.monotonic()
    older = command(
        "older_cohorts",
        [
            PY,
            "-m",
            "pytest",
            "-n0",
            "-o",
            "addopts=",
            "--no-cov",
            "-q",
            "tests/python/test_v835_summ_cohort_authority_9888.py",
            "tests/python/test_fever_gold_cohort_authority_9830.py",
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
        passed=[v["name"] for v in runs if v["passed"]],
        failed=[v["name"] for v in runs if not v["passed"] and not v["timed_out"]],
        timeouts=[v["name"] for v in runs if v["timed_out"]],
        wall_time_s=time.monotonic() - began,
        affects_gate=False,
        observed_test_failures=re.findall(
            r"(?:FAILED|ERROR) ([^\n]+)",
            "\n".join(Path(v["stdout"]["path"]).read_text() for v in runs),
        ),
    )


def main(argv: list[str] | None = None) -> int:
    """Keep all gates ahead of canonical publication and record a durable task clock."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261207")
    parser.add_argument(
        "--raw",
        type=Path,
        default=ROOT
        / "results/raw/experiment_9914_v837_tool_cohort_authority/invocations"
        / str(time.time_ns()),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/experiment_9914_v837_tool_cohort_authority.json",
    )
    parser.add_argument("--replay-work", type=Path)
    args = parser.parse_args(argv)
    if args.replay_work:
        c.verify_work(json.loads(args.replay_work.read_text()))
        return 0
    if args.date != "20261207":
        parser.error("date must be 20261207")
    began, started_at = time.monotonic(), datetime.now(UTC).isoformat()
    g.write_json(args.raw / "task_start.json", dict(started_at=started_at, monotonic_start_s=began))
    phases: c.Json = {}
    boundary = began

    def finish(name: str) -> None:
        nonlocal boundary
        end = time.monotonic()
        phases[name] = dict(start_s=boundary - began, end_s=end - began, duration_s=end - boundary)
        boundary = end

    c.progress("authority before")
    work = c.build(ROOT, args.raw, c.SOURCES, c.MODEL)
    work_ref = g.write_json(args.raw / "work.json", work)
    if time.monotonic() - began >= 3300:
        raise RuntimeError("measurement safety deadline exceeded")
    finish("measurement")
    c.progress("authority after owned_gates before")
    checks, measured = qualify(args.raw / "gates")
    finish("owned_gates")
    c.progress("owned_gates after outside_checkout_cold_replay before")
    replay = (
        'import os,runpy; os.chdir("/tmp"); runpy.run_path('
        + repr(str(ROOT / OWNED[1]))
        + ',run_name="__main__")'
    )
    cold = command(
        "outside_checkout_cold_replay",
        [PY, "-I", "-c", replay, "--replay-work", work_ref["path"]],
        args.raw / "gates",
        900,
    )
    checks.append(cold)
    finish("cold_replay")
    c.progress("outside_checkout_cold_replay after")
    checks.append(
        dict(
            name="cohort_admission",
            passed=work["item_count"] == work["unique_context_count"] == 900
            and work["train_count"] == 360
            and work["cal_count"] == 240
            and work["test_count"] == 300
            and work["eligible_train_count"] >= 900
            and work["max_total_tokens"] <= 512
            and work["exposure_overlap_count"] == 0
            and work["unique_instance_id_count"] == 900
            and work["roles_sealed_before_label_access"]
            and work["public_roster_contains_no_labels_or_taxonomy"]
            and work["vault_preserves_taxonomy_and_spans"],
        )
    )
    artifact = dict(
        work,
        experiment_id=9914,
        task_id="exp9914-tool-cohort-authority",
        milestone="2026.12.837",
        run_date="2026-12-07",
        duration_s=time.monotonic() - began,
        random_seed=c.SEED,
        MODEL_SPECS=[],
        generated_tokens=0,
        verifier_is_oracle=False,
        inference_substrate="no_model_load_v837_tool_cohort_authority",
        inference_substrate_class="no_model_load",
        task_classification="synthesis_only",
        runner_identity=dict(executable=sys.executable, runner="v837_tool_cohort_cpu"),
        reproducibility_checksum=g.hash_value(
            [
                work[k]["sha256"]
                for k in (
                    "public_roster_reference",
                    "protocol_reference",
                    "evaluator_labels_reference",
                )
            ]
        ),
        methodology="Authenticated local tool-output parquet; unique SWE instances and normalized contexts; both literal prompts <=512 Qwen3.8-27B vocabulary-only tokens, no inference. Candidate-bounded 12-word exposure scan across all evaluated V823-V836 public rosters. Trusted source annotations validate Unicode spans and preserve category/subcategory/tool_type in the private vault. Label-independent length tertiles, balanced roles, fresh 9914 hash rank. Immutable roles and preregistered protocol precede evaluator materialization. Outside-checkout cold replay rebuilds expected vault digests without reopening labels. Cohort custody only; no efficacy or certificate claim.",
        current_work_receipts=[
            dict(
                operation="embedded_tokenizer_metadata_read",
                scope="current",
                state="completed",
                model_reference=work["model_reference"],
                kwargs=dict(vocab_only=True, n_gpu_layers=0, verbose=False),
                generated_tokens=0,
                inference_invoked=False,
                inference_weights_loaded=False,
            )
        ],
        owned_statement_coverage=measured,
        gate_check_summary=checks,
        work_reference=work_ref,
        outside_checkout_cold_replay=cold,
        phase_timings_s=phases,
        phase_timing_basis="Disjoint monotonic runner spans, UTC endpoints; wall time is measurement only; endpoint precedes final atomic serialization",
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
            tool_cohort_authority_ready_score=int(ready),
            honest_verdict="complete_positive_v837_tool_cohort_authority"
            if ready
            else "complete_disqualified_v837_tool_cohort_authority",
            verdict_class="positive" if ready else "disqualified",
            duration_s=time.monotonic() - began,
        )
        if terminal:
            c.progress("artifact_gates after health_run before")
            artifact["health_run"] = health_run(args.raw / "health")
            finish("health_run")
            c.progress("health_run after publication before")
            finish("publication")
            ended_at = datetime.now(UTC).isoformat()
            artifact["duration_s"] = boundary - began
            artifact["task_timestamps"] = dict(
                started_at=started_at,
                ended_at=ended_at,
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
