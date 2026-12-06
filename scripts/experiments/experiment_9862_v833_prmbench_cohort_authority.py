#!/usr/bin/env python3
"""Qualify V833 PRMBench authority, then report bounded non-gating repository health."""

from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import re
import sys
import time

import coverage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from carnot.reporting import prmbench_cohort_authority_9862 as c
from carnot.reporting import fever_gold_cohort_authority_9830 as f
from carnot.reporting import halueval_general_cohort_9763 as g
from experiment_9817_v829_halueval_qa_cohort_authority import command, publish, verifier_check

ROOT = c.ROOT
PY = str(ROOT / ".venv/bin/python")
OWNED = [
    "python/carnot/reporting/prmbench_cohort_authority_9862.py",
    "scripts/experiments/experiment_9862_v833_prmbench_cohort_authority.py",
]
TEST = "tests/python/test_prmbench_cohort_authority_9862.py"
BASE_REQUIRED = (
    "owned_tests",
    "ast_importer_check",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "owned_statement_coverage",
)


def importers(root: Path) -> list[str]:
    """Inspect Python imports, including literal dynamic imports, without filename rules."""
    stems = {Path(p).stem for p in OWNED}
    consumers = set()
    for base in ("python", "scripts", "tests"):
        for directory, dirs, names in os.walk(root / base):
            dirs[:] = [d for d in dirs if d not in {".venv", "__pycache__"}]
            for name in names:
                path = Path(directory) / name
                relative = str(path.relative_to(root))
                if path.suffix != ".py" or relative in [*OWNED, TEST]:
                    continue
                source = path.read_text(errors="replace")
                if not any(stem in source for stem in stems):
                    continue
                try:
                    tree = ast.parse(source)
                except SyntaxError:
                    consumers.add(relative)
                    continue
                for node in ast.walk(tree):
                    imports = []
                    if isinstance(node, (ast.Import, ast.ImportFrom)):
                        imports = [alias.name for alias in node.names]
                        if isinstance(node, ast.ImportFrom):
                            imports.append(node.module or "")
                    elif isinstance(node, ast.Call) and (
                        isinstance(node.func, ast.Name)
                        and node.func.id == "__import__"
                        or isinstance(node.func, ast.Attribute)
                        and node.func.attr == "import_module"
                    ):
                        imports = [
                            arg.value
                            for arg in node.args
                            if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                        ]
                    if any(value.split(".")[-1] in stems for value in imports):
                        consumers.add(relative)
    return sorted(consumers)


def owned_coverage(raw: Path) -> c.Json:
    """Only owned production statements count, with zero excluded lines allowed."""
    cov = coverage.Coverage(data_file=str(raw / "coverage"), config_file=False)
    cov.load()
    rows: list[c.Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        rows.append(dict(path=path, statements=len(statements), excluded=excluded, missing=missing))
    total = sum(row["statements"] for row in rows)
    missing_total = sum(len(row["missing"]) for row in rows)
    return dict(
        percent_covered=100.0 * (total - missing_total) / total if total else 0.0,
        missing=missing_total,
        excluded=sum(len(row["excluded"]) for row in rows),
        per_file=rows,
        data_reference=g.reference(raw / "coverage"),
    )


def qualify(raw: Path) -> tuple[list[c.Json], c.Json]:
    """Execute owned and AST importer tests before lint, types and spec checks."""
    c.progress("ast_importer_check_before")
    consumers = importers(ROOT)
    c.progress("ast_importer_check_after")
    tests = sorted({TEST, *[path for path in consumers if path.startswith("tests/")]})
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
    c.progress("owned_statement_coverage_before")
    measured = owned_coverage(raw)
    c.progress("owned_statement_coverage_after")
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=measured["percent_covered"] == 100.0 and measured["excluded"] == 0,
            observed=measured,
        )
    )
    return checks, measured


def health_run(raw: Path) -> c.Json:
    """Run historical E2E fixtures and the requested full suite once within 180 seconds."""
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
    """Build and verify authority before publishing a positive or disqualified receipt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261206")
    parser.add_argument(
        "--raw",
        type=Path,
        default=ROOT
        / "results/raw/experiment_9862_v833_prmbench_cohort_authority/invocations"
        / str(time.time_ns()),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/experiment_9862_v833_prmbench_cohort_authority.json",
    )
    parser.add_argument("--verify-seal", type=Path)
    parser.add_argument("--replay-work", type=Path)
    args = parser.parse_args(argv)
    if args.verify_seal:
        c.verify_seal(g.reference(args.verify_seal))
        return 0
    if args.replay_work:
        c.verify_work(json.loads(args.replay_work.read_text()))
        return 0
    if args.date != "20261206":
        parser.error("date must be 20261206")
    began = time.monotonic()
    phases: c.Json = {}
    boundary = began

    def finish_phase(name: str) -> None:
        nonlocal boundary
        end = time.monotonic()
        phases[name] = dict(start_s=boundary - began, end_s=end - began, duration_s=end - boundary)
        boundary = end

    c.progress("contract_authentication_before")
    contract_ref = c.authenticate_contract(ROOT)
    c.progress("contract_authentication_after")
    finish_phase("launch")
    c.progress("authority_before")
    work_path = args.raw / "work.json"
    work = c.build(ROOT, args.raw, c.SOURCE, c.MODEL)
    build_end = time.monotonic()
    offset = work["phase_clock_origin_monotonic"] - began
    phases["launch"]["end_s"] = offset + work["phase_timings_s"]["launch"]["end_s"]
    phases["launch"]["duration_s"] = phases["launch"]["end_s"]
    for name, interval in work["phase_timings_s"].items():
        if name != "launch":
            phases[name] = dict(
                start_s=offset + interval["start_s"],
                end_s=offset + interval["end_s"],
                duration_s=interval["duration_s"],
            )
    boundary = build_end
    work_ref = g.write_json(work_path, work)
    c.progress("owned_gates_before")
    checks, measured = qualify(args.raw / "gates")
    finish_phase("validation")
    c.progress("owned_gates_after outside_checkout_cold_replay_before")
    replay = (
        'import os,runpy; os.chdir("/tmp"); runpy.run_path('
        + repr(str(ROOT / OWNED[1]))
        + ',run_name="__main__")'
    )
    checks.append(
        command(
            "outside_checkout_cold_replay",
            [PY, "-I", "-c", replay, "--replay-work", work_ref["path"]],
            args.raw / "gates",
            300,
        )
    )
    assert checks[-1]["returncode"] == 0, "outside-checkout cold replay failed"
    finish_phase("cold_replay")
    c.progress("outside_checkout_cold_replay_after")
    checks.append(
        dict(
            name="cohort_admission",
            passed=work["admission_complete"],
            eligible_candidate_count=work["eligible_candidate_count"],
            required=600,
        )
    )
    artifact = dict(
        work,
        experiment_id=9862,
        task_id="exp9862-prmbench-cohort-authority",
        milestone="2026.12.832",
        run_date="2026-12-06",
        duration_s=time.monotonic() - began,
        random_seed=c.SEED,
        MODEL_SPECS=[],
        generated_tokens=0,
        verifier_is_oracle=False,
        inference_substrate="no_model_load_v833_prmbench_authority",
        inference_substrate_class="no_model_load",
        task_classification="synthesis_only",
        gate_policy=c.GATE_POLICY,
        runner_identity=f.runner_identity(),
        methodology="Pinned local PRMBench JSONL, first differing error step after unchanged prefix. Both correct and error arms pass exact GGUF metadata-only tokenization <=512 before question deduplication and hash ranking. First600 questions alternate correct/error arms; TRAIN300/CAL100/TEST200 and three balanced200 shards. Public roles and both statistical plans sealed before evaluator labels are derived. Vault exclusively written and never reopened. No inference weights, forward passes, generations, detector efficacy or present certificate.",
        owned_statement_coverage=measured,
        gate_check_summary=checks,
        work_reference=work_ref,
        phase_timings_s=phases,
        phase_timing_basis="Disjoint monotonic start_s/end_s/duration_s intervals from runner entry; elapsed time is measurement only",
        preconditions_checked=dict(
            contract=contract_ref,
            source=work["source_reference"],
            model=work["model_reference"],
            public_seal=work["seal_reference"],
        ),
        sample_size_budget=dict(
            independent_queries=600,
            TRAIN=300,
            CAL=100,
            TEST=200,
            shards=[200, 200, 200],
            correct=300,
            error=300,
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
    required = {*BASE_REQUIRED, "outside_checkout_cold_replay", "cohort_admission"}
    for terminal in (False, True):
        ready = required <= {v["name"] for v in checks} and all(v["passed"] for v in checks)
        artifact.update(
            prmbench_cohort_authority_ready_score=int(ready),
            honest_verdict="complete_positive_v833_prmbench_cohort_authority"
            if ready
            else "complete_disqualified_v833_prmbench_cohort_authority",
            verdict_class="positive" if ready else "disqualified",
            duration_s=time.monotonic() - began,
        )
        if terminal:
            c.progress("artifact_gates_after health_before")
            artifact["health_run"] = health_run(args.raw / "health")
            finish_phase("publication")
            artifact["duration_s"] = time.monotonic() - began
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
