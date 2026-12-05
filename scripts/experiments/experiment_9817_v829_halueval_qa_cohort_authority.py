#!/usr/bin/env python3
"""Run owned validation separately from historical health before atomic publication."""

from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
import time

import coverage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting import halueval_qa_cohort_9817 as c
from carnot.reporting import halueval_general_cohort_9763 as g

ROOT = c.ROOT
PY = str(ROOT / ".venv/bin/python")
OWNED = [
    "python/carnot/reporting/halueval_qa_cohort_9817.py",
    "scripts/experiments/experiment_9817_v829_halueval_qa_cohort_authority.py",
]
TEST = "tests/python/test_halueval_qa_cohort_9817.py"


def command(name: str, argv: list[str], raw: Path, timeout: float) -> c.Json:
    """Retain logs and kill child groups at a safety deadline, with progress heartbeats."""
    raw.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    c.progress(name + "_subprocess_before")
    out, err = raw / (name + ".stdout"), raw / (name + ".stderr")
    timed_out = False
    with out.open("w") as stdout, err.open("w") as stderr:
        proc = subprocess.Popen(
            argv, cwd=ROOT, stdout=stdout, stderr=stderr, start_new_session=True
        )
        while True:
            try:
                proc.wait(timeout=min(60, max(0.001, timeout - (time.monotonic() - start))))
                break
            except subprocess.TimeoutExpired:
                c.progress(name + "_subprocess_heartbeat")
                if time.monotonic() - start >= timeout:
                    timed_out = True
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                    break
    c.progress(name + "_subprocess_after")
    return dict(
        name=name,
        argv=argv,
        returncode=proc.returncode,
        timed_out=timed_out,
        passed=proc.returncode == 0 and not timed_out,
        wall_time_s=time.monotonic() - start,
        stdout=g.reference(out),
        stderr=g.reference(err),
    )


def importers(root: Path) -> list[str]:
    """AST inspection distinguishes imports from harmless artifact-path mentions."""
    consumers = []
    stems = {Path(p).stem for p in OWNED}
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
                    consumers.append(relative)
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
                        consumers.append(relative)
                        break
    return sorted(set(consumers))


def owned_coverage(raw: Path) -> c.Json:
    """Count only new production statements, with zero exclusions permitted."""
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
    """Readiness fails if an owned check is absent, unrun or unsuccessful."""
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
                TEST,
                "-q",
            ],
            raw,
            300,
        )
    ]
    consumers = importers(ROOT)
    checks.append(
        dict(name="ast_zero_preexisting_importers", passed=not consumers, importers=consumers)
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


def publish(path: Path, value: c.Json) -> None:
    """Primary artifacts are small, complete and bound to their semantic checksum."""
    value["reproducibility_checksum"] = g.hash_value(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    if len(json.dumps(value).encode()) >= 10_000_000:
        raise ValueError("primary artifact exceeds 10 MB")
    g.write_json(path, value, immutable=False)


def verifier_check(check: c.Json) -> c.Json:
    """Read severity from the JSON report so informational flags remain admissible."""
    reports: list[c.Json] = []
    severity = -1
    warnings = criticals = 0
    try:
        reports = json.loads(Path(check["stdout"]["path"]).read_text())["reports"]
        severity = max([0, *[report["max_severity"] for report in reports]])
        flags = [flag for report in reports for flag in report.get("flags", [])]
        warnings = sum(flag.get("severity") == "warn" for flag in flags)
        criticals = sum(flag.get("severity") == "critical" for flag in flags)
        passed = (
            not check["timed_out"]
            and check["returncode"] in (0, 1)
            and len(reports) == 1
            and severity == 0
            and all(
                report.get("max_severity") in (-1, 0)
                and all(flag.get("severity") == "info" for flag in report.get("flags", []))
                for report in reports
            )
        )
    except (ValueError, KeyError, TypeError):
        passed = False
    return dict(
        check,
        name="verifier_check",
        passed=passed,
        reports=reports,
        max_severity=severity,
        warning_count=warnings,
        critical_count=criticals,
    )


def main(argv: list[str] | None = None) -> int:
    """Build the real authority, qualify it, then report bounded historical health."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261205")
    parser.add_argument(
        "--raw",
        type=Path,
        default=ROOT / "results/raw/experiment_9817_v829_halueval_qa_cohort_authority",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/experiment_9817_v829_halueval_qa_cohort_authority.json",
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
    checks, measured = qualify(args.raw / "gates")
    build_offset = time.monotonic() - began
    work_path = args.raw / "work.json"
    work = (
        json.loads(work_path.read_text())
        if work_path.exists()
        else c.build(ROOT, args.raw, c.SOURCE, c.MODEL)
    )
    work_ref = g.write_json(args.raw / "work.json", work)
    checks.append(
        command(
            "cold_replay",
            [PY, OWNED[1], "--replay-work", work_ref["path"]],
            args.raw / "gates",
            1800,
        )
    )
    checks.append(
        dict(
            name="dialogue_authority_pin",
            passed=g.reference(c.DIALOGUE)["sha256"] == c.DIALOGUE_SHA256,
        )
    )
    phases = {key: build_offset + value for key, value in work["phase_timings_s"].items()}
    phases["owned_gates"] = time.monotonic() - began
    artifact = dict(
        work,
        experiment_id=9817,
        milestone="2026.12.829",
        task_id="exp9817-halueval-qa-cohort-authority",
        run_date="2026-12-05",
        duration_s=time.monotonic() - began,
        random_seed=c.SEED,
        MODEL_SPECS=[],
        target_model=dict(
            reference=work["model_reference"],
            role="gguf_tokenizer_metadata_only",
            inference_invoked=False,
            inference_weights_loaded=False,
        ),
        task_classification="synthesis_only",
        inference_substrate="cpu_halueval_qa_cohort_authority_v829",
        inference_substrate_class="no_model_load",
        requested_inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy="current_milestone_only_v1",
        runner_identity=dict(
            pid=os.getpid(), hostname=platform.node(), python=sys.version, executable=sys.executable
        ),
        phase_timing_basis="cumulative monotonic elapsed seconds since authority/runner start; no latency gates",
        health_run=dict(
            ran=[],
            passed=[],
            failed=[],
            timeouts=[],
            wall_time_s=0.0,
            affects_gate=False,
            observed_test_failures=[],
        ),
        owned_statement_coverage=measured,
        gate_check_summary=checks,
        work_reference=work_ref,
        preconditions_checked=dict(
            dialogue_authority=dict(
                expected_sha256=c.DIALOGUE_SHA256, observed=g.reference(c.DIALOGUE)
            ),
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
        methodology="Authenticated HaluEval/qa text. CPU GGUF vocabulary metadata read; no inference weights loaded and exact dual-template tokenization. No forward pass or generation. Public roles sealed before evaluator label derivation; evaluator vault never opened; no detector efficacy measured.",
    )
    artifact["phase_timings_s"] = phases
    for terminal in (False, True):
        ready = bool(checks) and all(check["passed"] for check in checks)
        artifact.update(
            qa_cohort_authority_ready_score=int(ready),
            honest_verdict="complete_positive_v829_halueval_qa_cohort_authority"
            if ready
            else "complete_null_v829_halueval_qa_cohort_authority",
            verdict_class="positive" if ready else "null",
            duration_s=time.monotonic() - began,
        )
        if terminal:
            c.progress("owned_gates_complete health_before")
            older = command(
                "cohort_health",
                [
                    PY,
                    "-m",
                    "pytest",
                    "-n0",
                    "-o",
                    "addopts=",
                    "--no-cov",
                    "-q",
                    "tests/python/test_halueval_general_cohort_9763.py",
                    "tests/python/test_halueval_dialogue_cohort_9794.py",
                    "tests/python/test_halueval_dialogue_cohort_9804.py",
                    "tests/python/test_ragtruth_cohort_9738.py",
                    "tests/python/test_ragtruth_cohort_v824_9750.py",
                ],
                args.raw / "health",
                120,
            )
            health = command(
                "health",
                [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
                args.raw / "health",
                max(0.001, 600 - older["wall_time_s"]),
            )
            artifact["health_run"] = dict(
                ran=[older, health],
                passed=[
                    name
                    for name, check in [("older_cohorts", older), ("repository_python", health)]
                    if check["passed"]
                ],
                failed=[
                    name
                    for name, check in [("older_cohorts", older), ("repository_python", health)]
                    if not check["passed"] and not check["timed_out"]
                ],
                timeouts=[
                    name
                    for name, check in [("older_cohorts", older), ("repository_python", health)]
                    if check["timed_out"]
                ],
                wall_time_s=older["wall_time_s"] + health["wall_time_s"],
                affects_gate=False,
                observed_test_failures=re.findall(
                    r"(?:FAILED|ERROR) ([^\n]+)",
                    Path(older["stdout"]["path"]).read_text()
                    + "\n"
                    + Path(health["stdout"]["path"]).read_text(),
                ),
            )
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
            phases["artifact_gates"] = time.monotonic() - began
    c.progress(f"published {args.output} ready={ready}")
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
