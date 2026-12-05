#!/usr/bin/env python3
"""Qualify only Exp9830 code, then report bounded repository health separately."""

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
from carnot.reporting import fever_gold_cohort_authority_9830 as c
from carnot.reporting import halueval_general_cohort_9763 as g

from experiment_9817_v829_halueval_qa_cohort_authority import command, publish, verifier_check

ROOT = c.ROOT
PY = str(ROOT / ".venv/bin/python")
OWNED = [
    "python/carnot/reporting/fever_gold_cohort_authority_9830.py",
    "scripts/experiments/experiment_9830_v830_fever_gold_cohort_authority.py",
]
TEST = "tests/python/test_fever_gold_cohort_authority_9830.py"


def importers(root: Path) -> list[str]:
    """AST inspection finds static and literal dynamic imports, not path mentions."""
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
    """Only new production statements count, and no excluded statement is allowed."""
    cov = coverage.Coverage(data_file=str(raw / "coverage"), config_file=False)
    cov.load()
    rows: list[c.Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        rows.append(dict(path=path, statements=len(statements), excluded=excluded, missing=missing))
    total = sum(row["statements"] for row in rows)
    absent = sum(len(row["missing"]) for row in rows)
    return dict(
        percent_covered=100.0 * (total - absent) / total if total else 0.0,
        missing=absent,
        excluded=sum(len(row["excluded"]) for row in rows),
        per_file=rows,
        data_reference=g.reference(raw / "coverage"),
    )


def qualify(raw: Path) -> tuple[list[c.Json], c.Json]:
    """Every existing test importer executes alongside owned fixture tests."""
    consumers = importers(ROOT)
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
            name="ast_zero_preexisting_importers",
            passed=not consumers,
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
    """A single 600-second budget bounds historical checks without gating readiness."""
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
            "tests/python/test_halueval_qa_cohort_9817.py",
            "tests/python/test_halueval_dialogue_cohort_9794.py",
            "tests/python/test_halueval_dialogue_cohort_9804.py",
            "tests/python/test_ragtruth_cohort_9738.py",
            "tests/python/test_ragtruth_cohort_v824_9750.py",
        ],
        raw,
        120,
    )
    full = command(
        "health",
        [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
        raw,
        max(0.001, 600 - (time.monotonic() - began)),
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
    """Build, cold replay, qualify and publish without letting health alter the verdict."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261205")
    parser.add_argument(
        "--raw",
        type=Path,
        default=ROOT / "results/raw/experiment_9830_v830_fever_gold_cohort_authority",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/experiment_9830_v830_fever_gold_cohort_authority.json",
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
    if args.date != "20261205":
        parser.error("date must be 20261205")
    began = time.monotonic()
    c.progress("owned_gates_before")
    checks, measured = qualify(args.raw / "gates")
    build_offset = time.monotonic() - began
    c.progress("owned_gates_after authority_before")
    work_path = args.raw / "work.json"
    work = (
        json.loads(work_path.read_text())
        if work_path.exists()
        else c.build(ROOT, args.raw, c.SOURCE, c.MODEL)
    )
    work_ref = g.write_json(work_path, work)
    checks.append(
        command(
            "cold_replay",
            [PY, OWNED[1], "--replay-work", work_ref["path"]],
            args.raw / "gates",
            300,
        )
    )
    phases = {
        k: build_offset + v
        for k, v in work["phase_timings_s"].items()
        if k not in {"exposure_scan_files_checked", "exposure_scan_wall_time_s"}
    }
    phases.update(
        {
            k: work["phase_timings_s"][k]
            for k in ("exposure_scan_files_checked", "exposure_scan_wall_time_s")
        }
    )
    phases["owned_gates"] = time.monotonic() - began
    artifact = dict(
        work,
        experiment_id=9830,
        milestone="2026.12.830",
        task_id="exp9830-fever-gold-cohort-authority",
        run_date="2026-12-05",
        duration_s=time.monotonic() - began,
        random_seed=c.SEED,
        MODEL_SPECS=[],
        task_classification="synthesis_only",
        inference_substrate="cpu_fever_gold_cohort_authority_v830",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=c.GATE_POLICY,
        runner_identity=c.runner_identity(),
        phase_timing_basis="Cumulative monotonic boundaries; exposure_scan_files_checked and exposure_scan_wall_time_s are separate count/duration observations, never gates",
        owned_statement_coverage=measured,
        gate_check_summary=checks,
        work_reference=work_ref,
        preconditions_checked=dict(
            source=work["source_reference"],
            model=work["model_reference"],
            public_seal=work["seal_reference"],
        ),
        sample_size_budget=dict(
            independent_queries=900, TRAIN=450, CAL=150, TEST=300, shards=[300, 300, 300]
        ),
        current_work_receipts=[
            dict(
                operation="embedded_tokenizer_metadata_read",
                state="completed",
                scope="current",
                model_reference=work["model_reference"],
                kwargs=dict(vocab_only=True, n_gpu_layers=0, verbose=False),
                generated_tokens=0,
            )
        ],
        health_run=dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
        ),
        methodology="Authenticated FEVER test Arrow; source strata only for balance. CPU GGUF tokenizer metadata only; no inference weights or forward pass. Exact dual templates, L_pad512. Binary labels 0=SUPPORTS,1=REFUTES derived after authenticated public seal; evaluator vault exclusively written and never reopened or hashed afterward. No detector efficacy measured.",
        phase_timings_s=phases,
    )
    required = {
        "owned_tests",
        "ast_zero_preexisting_importers",
        "ruff",
        "format",
        "mypy",
        "spec_coverage",
        "owned_statement_coverage",
        "cold_replay",
    }
    for terminal in (False, True):
        ready = required <= {v["name"] for v in checks} and all(v["passed"] for v in checks)
        artifact.update(
            fever_cohort_authority_ready_score=int(ready),
            honest_verdict="complete_positive_v830_fever_gold_cohort_authority"
            if ready
            else "complete_null_v830_fever_gold_cohort_authority",
            verdict_class="positive" if ready else "null",
            duration_s=time.monotonic() - began,
        )
        if terminal:
            c.progress("artifact_gates_after health_before")
            artifact["health_run"] = health_run(args.raw / "health")
            phases["health_run"] = time.monotonic() - began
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
            phases["artifact_gates"] = time.monotonic() - began
    c.progress(f"published {args.output} ready={ready}")
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
