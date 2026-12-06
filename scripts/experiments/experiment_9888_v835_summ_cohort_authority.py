#!/usr/bin/env python3
"""Qualify the V835 HaluEval summarization authority, report bounded health, then publish."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time

from datetime import datetime, timezone, UTC

import coverage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from carnot.reporting import summ_cohort_authority_9888 as c
from carnot.reporting import fever_gold_cohort_authority_9830 as f
from carnot.reporting import halueval_general_cohort_9763 as g
from carnot.testing.code_importers import code_importers
from experiment_9817_v829_halueval_qa_cohort_authority import command, publish, verifier_check

ROOT = c.ROOT
PY = str(ROOT / ".venv/bin/python")
OWNED = [
    "python/carnot/reporting/summ_cohort_authority_9888.py",
    "scripts/experiments/experiment_9888_v835_summ_cohort_authority.py",
]
TEST = "tests/python/test_v835_summ_cohort_authority_9888.py"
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
    """Reject stale copied milestone identity before any artifact publication."""
    assert artifact["milestone"] == "2026.12.835"
    assert artifact["task_id"] == "exp9888-summ-cohort-authority"
    assert type(artifact["experiment_id"]) is int and artifact["experiment_id"] == 9888


def owned_coverage(raw: Path) -> c.Json:
    """Measure only the two owned production files, allowing no excluded lines."""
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
    """Run owned and discovered importer tests before lint, types, and spec checks."""
    c.progress("ast_importer_check_before")
    consumers = code_importers(ROOT, OWNED, TEST)
    c.progress("ast_importer_check_after")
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
        checks.append(command(name, argv, raw, 180))
    measured = owned_coverage(raw)
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=measured["percent_covered"] == 100.0 and measured["excluded"] == 0,
            observed=measured,
        )
    )
    return checks, measured


def health_run(raw: Path) -> c.Json:
    """Run applicable cohort fixtures and the full requested suite once, bounded."""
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
            "tests/python/test_fever_gold_cohort_authority_9830.py",
            "tests/python/test_prmbench_cohort_authority_9862.py",
            "tests/python/test_halueval_qa_cohort_9817.py",
            "tests/python/test_halueval_dialogue_cohort_9794.py",
            "tests/python/test_ragtruth_cohort_9738.py",
            "tests/python/test_ragtruth_cohort_v824_9750.py",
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
    """Publish only after owned gates and an in-invocation isolated cold replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261206")
    parser.add_argument(
        "--raw",
        type=Path,
        default=ROOT
        / "results/raw/experiment_9888_v835_summ_cohort_authority/invocations"
        / str(time.time_ns()),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/experiment_9888_v835_summ_cohort_authority.json",
    )
    parser.add_argument("--replay-work", type=Path)
    args = parser.parse_args(argv)
    if args.replay_work:
        c.verify_work(json.loads(args.replay_work.read_text()))
        return 0
    if args.date != "20261206":
        parser.error("date must be 20261206")
    began = time.monotonic()
    started_at = datetime.now(UTC).isoformat()
    g.write_json(args.raw / "task_start.json", dict(started_at=started_at, monotonic=began))
    phases: c.Json = {}
    boundary = began

    def finish(name: str) -> None:
        nonlocal boundary
        end = time.monotonic()
        phases[name] = dict(start_s=boundary - began, end_s=end - began, duration_s=end - boundary)
        boundary = end

    c.progress("authority_before")
    work = c.build(ROOT, args.raw, c.SOURCE, c.MODEL)
    work_ref = g.write_json(args.raw / "work.json", work)
    finish("authority")
    c.progress("authority_after owned_gates_before")
    checks, measured = qualify(args.raw / "gates")
    finish("owned_gates")
    c.progress("owned_gates_after outside_checkout_cold_replay_before")
    replay = (
        'import os,runpy; os.chdir("/tmp"); runpy.run_path('
        + repr(str(ROOT / OWNED[1]))
        + ',run_name="__main__")'
    )
    cold = command(
        "outside_checkout_cold_replay",
        [PY, "-I", "-c", replay, "--replay-work", work_ref["path"]],
        args.raw / "gates",
        300,
    )
    checks.append(cold)
    assert cold["returncode"] == 0 and cold["passed"], "outside-checkout cold replay failed"
    finish("cold_replay")
    c.progress("outside_checkout_cold_replay_after")
    checks.append(
        dict(
            name="cohort_admission",
            passed=work["item_count"] == work["unique_document_count"] == 900
            and work["max_total_tokens"] <= 512
            and work["prose_shingle_overlap_count"] == 0
            and work["roles_sealed_before_label_access"]
            and work["evaluator_labels_unopened"],
        )
    )
    artifact = dict(
        work,
        experiment_id=9888,
        task_id="exp9888-summ-cohort-authority",
        milestone="2026.12.835",
        run_date="2026-12-06",
        duration_s=time.monotonic() - began,
        task_started_at=started_at,
        reproducibility_checksum=g.hash_value(
            [
                work[k]["sha256"]
                for k in ("public_roster_reference", "protocol_reference", "inventory_reference")
            ]
        ),
        random_seed=c.SEED,
        MODEL_SPECS=[],
        generated_tokens=0,
        verifier_is_oracle=False,
        inference_substrate="no_model_load_v835_summ_cohort_authority",
        inference_substrate_class="no_model_load",
        task_classification="synthesis_only",
        runner_identity=f.runner_identity(),
        methodology="Strictly offline pinned HaluEval summarization Arrow; unique normalized documents. Authenticated Qwen3.8-27B GGUF vocabulary-only tokenizer; both candidate summaries fit both exact prompts <=512 with explicit identical answer spans. Twelve-word prose-body exclusion against all ten prior public cohorts. Fresh rank selects 300 per paired-summary-length tertile, interleaved into TRAIN450/CAL150/TEST300 and balanced 300-item shards. Candidate-free roles and primary-first protocol sealed before balanced binary candidate assignment; exclusive hashed evaluator vault never reopened. No inference, executable faithfulness oracle, scientific efficacy or present certificate.",
        owned_statement_coverage=measured,
        gate_check_summary=checks,
        work_reference=work_ref,
        outside_checkout_cold_replay=cold,
        phase_timings_s=phases,
        phase_timing_basis="Disjoint monotonic runner intervals; wall time is measurement only",
        preconditions_checked=dict(
            source=work["source_reference"],
            model=work["model_reference"],
            public_seal=work["seal_reference"],
        ),
        sample_size_budget=dict(
            independent_queries=900,
            TRAIN=450,
            CAL=150,
            TEST=300,
            shards=[300, 300, 300],
            correct=450,
            error=450,
        ),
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
        health_run=dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
        ),
    )
    assert_identity(artifact)
    required = {*BASE_REQUIRED, "outside_checkout_cold_replay", "cohort_admission"}
    for terminal in (False, True):
        ready = required <= {v["name"] for v in checks} and all(v["passed"] for v in checks)
        artifact.update(
            summ_cohort_authority_ready_score=int(ready),
            honest_verdict="complete_positive_v835_summ_cohort_authority"
            if ready
            else "complete_disqualified_v835_summ_cohort_authority",
            verdict_class="positive" if ready else "disqualified",
            duration_s=time.monotonic() - began,
        )
        if terminal:
            c.progress("artifact_gates_after health_before")
            artifact["health_run"] = health_run(args.raw / "health")
            finish("health_and_publication")
            artifact["duration_s"] = time.monotonic() - began
            artifact["task_ended_at"] = datetime.now(UTC).isoformat()
            assert_identity(artifact)
            publish(args.output, artifact)
        else:
            candidate = args.raw / "terminal_candidate.json"
            publish(candidate, artifact)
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
            checks.append(
                command(
                    "row_lint",
                    [PY, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
                    args.raw / "terminal",
                    180,
                )
            )
            required.update(("verifier_check", "row_lint"))
    c.progress(f"published {args.output} ready={ready}")
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
