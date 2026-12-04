"""REQ-REPORT-9738-GATES: owned validation and bounded repository health receipts."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
from pathlib import Path
import signal
import subprocess
import time
from typing import Any

import coverage

from carnot.reporting import ragtruth_cohort_v823 as c

OWNED = [
    "python/carnot/reporting/ragtruth_cohort_v823.py",
    "python/carnot/reporting/ragtruth_cohort_runner_v823.py",
    "scripts/experiments/experiment_9738_v823_ragtruth_cohort_authority.py",
]
TEST = "tests/python/test_ragtruth_cohort_9738.py"
PY = str(c.ROOT / ".venv/bin/python")


def command(name: str, argv: list[str], raw: Path, timeout: float) -> c.Json:
    """Keep exact logs and kill the process group at a safety timeout, with heartbeats."""
    raw.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    c.progress(name + "_subprocess_before")
    out, err = raw / (name + ".stdout"), raw / (name + ".stderr")
    timed_out = False
    with out.open("w") as stdout, err.open("w") as stderr:
        proc = subprocess.Popen(
            argv, cwd=c.ROOT, stdout=stdout, stderr=stderr, start_new_session=True
        )
        while True:
            try:
                proc.wait(timeout=min(60, max(0, timeout - (time.monotonic() - began))))
                break
            except subprocess.TimeoutExpired:
                c.progress(name + "_subprocess_heartbeat")
                if time.monotonic() - began >= timeout:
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
        wall_time_s=time.monotonic() - began,
        stdout=c.reference(out),
        stderr=c.reference(err),
    )


def importers() -> list[str]:
    """Inspect code imports; historical artifact paths do not create code consumers."""
    stems = {Path(f).stem for f in OWNED}
    consumers = []
    for base in ("python", "tests", "scripts"):
        for path in (c.ROOT / base).rglob("*.py"):
            relative = str(path.relative_to(c.ROOT))
            if relative in [*OWNED, TEST]:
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
                if isinstance(node, ast.Import | ast.ImportFrom):
                    names = [alias.name for alias in node.names]
                    if isinstance(node, ast.ImportFrom):
                        names.append(node.module or "")
                elif (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name | ast.Attribute)
                    and (node.func.id if isinstance(node.func, ast.Name) else node.func.attr)
                    in ("__import__", "import_module")
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    names = [node.args[0].value]
                else:
                    continue
                if any(name.rsplit(".", 1)[-1] in stems for name in names):
                    consumers.append(relative)
                    break
    return sorted(consumers)


def owned_coverage(raw: Path) -> c.Json:
    """Count only newly owned executable statements, with no excluded lines."""
    cov = coverage.Coverage(data_file=str(raw / "coverage"), config_file=False)
    cov.load()
    rows = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(c.ROOT / path))
        rows.append(dict(path=path, statements=len(statements), missing=missing, excluded=excluded))
    total = sum(r["statements"] for r in rows)
    missing = sum(len(r["missing"]) for r in rows)
    return dict(
        percent_covered=100.0 * (total - missing) / total if total else 0.0,
        missing=missing,
        excluded=sum(len(r["excluded"]) for r in rows),
        per_file=rows,
        data_reference=c.reference(raw / "coverage"),
    )


def qualify(raw: Path) -> tuple[list[c.Json], c.Json]:
    """Missing, failed or empty current checks cannot qualify a readiness score."""
    files = [*OWNED, TEST]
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
            raw / "validation",
            300,
        )
    ]
    consumers = importers()
    checks.append(
        dict(name="zero_preexisting_importers", passed=not consumers, importers=consumers)
    )
    for name, argv in [
        ("ruff", [str(c.ROOT / ".venv/bin/ruff"), "check", *files]),
        ("format", [str(c.ROOT / ".venv/bin/ruff"), "format", "--check", *files]),
        ("mypy", [str(c.ROOT / ".venv/bin/mypy"), "--strict", "--follow-imports=silent", *OWNED]),
        ("spec_coverage", [PY, "scripts/check_spec_coverage.py", TEST]),
    ]:
        checks.append(command(name, argv, raw / "validation", 180))
    measured = owned_coverage(raw)
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=measured["percent_covered"] == 100.0 and measured["excluded"] == 0,
            observed=measured,
        )
    )
    return checks, measured


def cold(path: Path) -> bool:
    """Replay public selection from sealed operands; a recomputed outer hash is insufficient."""
    try:
        value = json.loads(path.read_text())
        if "work_reference" in value:
            digest = value.pop("reproducibility_checksum")
            ref = value["work_reference"]
            if c.reference(Path(ref["path"])) != ref:
                return False
            work = json.loads(Path(ref["path"]).read_text())
            return (
                c.hash_value(value) == digest
                and c.replay(work)
                and value["question_count"] == work["question_count"]
                and value["cohort_authority_ready_score"]
                == int(work["cohort_ok"] and all(x["passed"] for x in value["gate_check_summary"]))
            )
        return c.replay(value)
    except (OSError, ValueError, KeyError):
        return False


def main(argv: list[str] | None = None) -> int:
    """Keep CLI fixtures private; only the explicit default command publishes authority."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261203")
    parser.add_argument("--root", type=Path, default=c.ROOT)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=c.ROOT / "results/experiment_9738_v823_ragtruth_cohort_authority.json",
    )
    parser.add_argument("--cold-replay", type=Path)
    args = parser.parse_args(argv)
    if args.cold_replay:
        passed = cold(args.cold_replay)
        c.progress("cold_replay_passed" if passed else "cold_replay_failed")
        return 0 if passed else 1
    if args.date != "20261203":
        parser.error("date must be 20261203")
    began = time.monotonic()
    raw = args.raw or c.ROOT / "results/raw/experiment_9738_v823_ragtruth_cohort_authority"
    model = args.model or next(
        (Path.home() / ".cache/huggingface/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots").glob(
            "*/Qwen3.8-27B-Q4_K_M.gguf"
        )
    )
    c.progress("authority_before")
    work = c.build(args.root, raw, model)
    c.seal_file(raw / "work.json", work)
    c.progress("owned_gates_before")
    start = time.monotonic()
    checks, measured = qualify(raw)
    checks.append(
        command(
            "cold_replay",
            [PY, str(c.ROOT / OWNED[2]), "--cold-replay", str(raw / "work.json")],
            raw / "validation",
            180,
        )
    )
    gating_s = time.monotonic() - start
    c.progress("owned_gates_after")
    health = command(
        "health_run", [str(c.ROOT / ".venv/bin/pytest"), "tests/python", "-q"], raw / "health", 180
    )
    ready = int(work["cohort_ok"] and all(x["passed"] for x in checks))
    artifact: c.Json = dict(
        experiment_id=9738,
        milestone="2026.12.823",
        task_id="exp9738-ragtruth-cohort-authority",
        run_date=args.date,
        task_classification="synthesis_only",
        random_seed=9738,
        MODEL_SPECS=c.MODEL_SPECS,
        inference_substrate="cpu_gguf_tokenizer_vocab_only_v823",
        inference_substrate_class="model_load_no_generation",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy="current_milestone_only_v1",
        honest_verdict="complete_positive_v823_ragtruth_cohort"
        if ready
        else "complete_null_v823_ragtruth_cohort",
        verdict_class="positive" if ready else "null",
        cohort_authority_ready_score=ready,
        independent_cohort_verified=work["independent_cohort_verified"],
        health_run=dict(
            ran=[health],
            passed=[health["name"]] if health["passed"] else [],
            failed=[] if health["passed"] or health["timed_out"] else [health["name"]],
            timeouts=[health["name"]] if health["timed_out"] else [],
            wall_time_s=health["wall_time_s"],
            observed_test_failures=re.findall(
                r"(?:FAILED|ERROR) ([^\n]+)",
                Path(health.get("stdout", {}).get("path", os.devnull)).read_text(),
            ),
            affects_gate=False,
        ),
        gate_check_summary=checks,
        owned_statement_coverage=measured,
        work_reference=c.reference(raw / "work.json"),
        intended_question_count=300,
        intended_response_count=900,
        observed_candidate_count=work["eligible_count"],
        rejection_counts=work["rejection_counts"],
        null_reasons=[] if ready else ["required independent300 cohort or current gates failed"],
        code_references=[c.reference(c.ROOT / p) for p in [*OWNED, TEST]],
        current_work_receipts=[
            dict(
                operation="model_load",
                state="completed",
                scope="current",
                model_reference=work["model_reference"],
                kwargs=dict(vocab_only=True, n_gpu_layers=0),
                generated_tokens=0,
            )
        ],
        preconditions_checked=dict(
            pinned_corpus_hashes=work["inputs"], public_seal=work["seal_reference"]
        ),
        methodology="Embedded llama.cpp CPU vocabulary load; literal complete text tokenization; no forward or generation. Prospective authority only; no measured verifier benefit.",
        phase_timings_s=dict(
            **work["phase_timings_s"], gating_checks_s=gating_s, health_run_s=health["wall_time_s"]
        ),
    )
    for key in (
        "question_count",
        "response_count",
        "max_total_tokens",
        "excluded_source_count",
        "public_roster_reference",
        "shard_a_roster_reference",
        "shard_b_roster_reference",
        "evaluator_label_reference",
        "preregistered_protocol",
        "rows",
        "per_unit_rows",
    ):
        artifact[key] = (
            [
                {k: v for k, v in row.items() if k not in ("question", "answer_text")}
                for row in work[key]
            ]
            if key in ("rows", "per_unit_rows")
            else work[key]
        )
    artifact["duration_s"] = time.monotonic() - began
    artifact["reproducibility_checksum"] = c.hash_value(artifact)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(artifact, sort_keys=True, indent=2) + "\n"
    assert len(blob.encode()) < 10_000_000, "primary artifact exceeds10MB"
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(blob)
    temporary.replace(args.output)
    for name, script, flags in [
        ("adversarial", "scripts/adversarial_verify.py", []),
        ("row_lint", "scripts/verdict_row_consistency_lint.py", ["--strict"]),
    ]:
        command(name, [PY, script, *flags, str(args.output)], raw / "terminal", 180)
    c.progress(f"published {args.output} ready={ready}")
    return 0
