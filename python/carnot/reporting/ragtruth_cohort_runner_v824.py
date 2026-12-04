"""REQ-REPORT-9750-PROTOCOL: own the gates and isolate bounded repository health."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

import coverage

from carnot.reporting import ragtruth_cohort_v824 as c

OWNED = [
    "python/carnot/reporting/ragtruth_cohort_v824.py",
    "python/carnot/reporting/ragtruth_cohort_runner_v824.py",
    "scripts/experiments/experiment_9750_v824_ragtruth_cohort_authority.py",
]
TEST = "tests/python/test_ragtruth_cohort_v824_9750.py"
PY = str(c.ROOT / ".venv/bin/python")


def command(name: str, argv: list[str], raw: Path, timeout: float) -> c.Json:
    """Preserve exact logs and terminate subprocess groups at a process safety deadline."""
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
    """Find existing consumers so a changed module cannot hide required importer checks."""
    return sorted(
        str(p.relative_to(c.ROOT))
        for base in ("python", "tests", "scripts")
        for p in (c.ROOT / base).rglob("*.py")
        if str(p.relative_to(c.ROOT)) not in [*OWNED, TEST]
        and any(Path(f).stem in p.read_text(errors="replace") for f in OWNED)
    )


def owned_coverage(raw: Path) -> c.Json:
    """Count every new production statement without subtracting exclusions or historical code."""
    cov = coverage.Coverage(data_file=str(raw / "coverage"), config_file=False)
    cov.load()
    rows: list[c.Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(c.ROOT / path))
        rows.append(dict(path=path, statements=len(statements), missing=missing, excluded=excluded))
    total = sum(r["statements"] for r in rows)
    missing_total = sum(len(r["missing"]) for r in rows)
    return dict(
        percent_covered=100.0 * (total - missing_total) / total if total else 0.0,
        missing=missing_total,
        excluded=sum(len(r["excluded"]) for r in rows),
        per_file=rows,
        data_reference=c.reference(raw / "coverage"),
    )


def qualify(raw: Path) -> tuple[list[c.Json], c.Json]:
    """Missing, empty and failed current checks fail closed; historical health stays separate."""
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
        (
            "mypy",
            [
                str(c.ROOT / ".venv/bin/mypy"),
                "--config-file=/dev/null",
                "--strict",
                "--follow-imports=silent",
                "--ignore-missing-imports",
                *OWNED,
            ],
        ),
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


def publish(path: Path, artifact: c.Json) -> None:
    """Replace only the complete primary artifact so readers cannot see partial JSON."""
    artifact["reproducibility_checksum"] = c.hash_value(
        {k: v for k, v in artifact.items() if k != "reproducibility_checksum"}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(artifact, sort_keys=True, indent=2) + "\n"
    assert len(blob.encode()) < 10_000_000, "primary artifact exceeds 10 MB"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        stream.write(blob)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    """Execute prospective authority once, then publish owned-gated readiness and health."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261203")
    parser.add_argument("--root", type=Path, default=c.ROOT)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=c.ROOT / "results/experiment_9750_v824_ragtruth_cohort_authority.json",
    )
    parser.add_argument("--verify-seal", type=Path)
    args = parser.parse_args(argv)
    if args.verify_seal:
        c.verify_seal(c.reference(args.verify_seal))
        return 0
    if args.date != "20261203":
        parser.error("date must be 20261203")
    began = time.monotonic()
    raw = args.raw or c.ROOT / "results/raw/experiment_9750_v824_ragtruth_cohort_authority"
    model = args.model or next(
        (Path.home() / ".cache/huggingface/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots").glob(
            "*/Qwen3.8-27B-Q4_K_M.gguf"
        )
    )
    c.progress("authority_before")
    work = c.build(args.root, raw, model)
    work_ref = c.seal_file(raw / "work.json", work)
    c.progress("authority_after owned_gates_before")
    checks, measured = qualify(raw)
    checks.append(
        command(
            "public_seal_replay",
            [PY, OWNED[2], "--verify-seal", work["seal_reference"]["path"]],
            raw / "validation",
            180,
        )
    )
    phases = dict(work["phase_timings_s"], owned_gates_complete=time.monotonic() - began)
    c.progress("owned_gates_after health_run_before")
    health = command(
        "health_run", [str(c.ROOT / ".venv/bin/pytest"), "tests/python", "-q"], raw / "health", 180
    )
    phases["health_run_complete"] = time.monotonic() - began
    c.progress("health_run_after")
    ready = int(work["cohort_ok"] and bool(checks) and all(x["passed"] for x in checks))
    artifact: c.Json = dict(
        experiment_id=9750,
        milestone="2026.12.824",
        task_id="exp9750-ragtruth-cohort-authority",
        run_date=args.date,
        task_classification="synthesis_only",
        random_seed=9750,
        MODEL_SPECS=c.MODEL_SPECS,
        inference_substrate="cpu_gguf_tokenizer_vocab_only_v824",
        inference_substrate_class="model_load_no_generation",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy="current_milestone_only_v1",
        honest_verdict="complete_positive_v824_ragtruth_cohort"
        if ready
        else "complete_null_v824_ragtruth_cohort",
        verdict_class="positive" if ready else "null",
        cohort_authority_ready_score=ready,
        health_run=dict(
            ran=[health],
            passed=[health["name"]] if health["passed"] else [],
            failed=[] if health["passed"] or health["timed_out"] else [health["name"]],
            timeouts=[health["name"]] if health["timed_out"] else [],
            wall_time_s=health["wall_time_s"],
            observed_test_failures=re.findall(
                r"(?:FAILED|ERROR) ([^\n]+)", Path(health["stdout"]["path"]).read_text()
            ),
            affects_gate=False,
        ),
        gate_check_summary=checks,
        owned_statement_coverage=measured,
        work_reference=work_ref,
        phase_timings_s=phases,
        phase_timing_basis="cumulative monotonic seconds since runner start; elapsed time never gates readiness",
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
        methodology="Embedded llama.cpp CPU vocabulary-only load; literal prompt plus two newlines plus response tokenization. No forward pass or generation. Blind multi-task cohort authority only; no measured verifier benefit.",
    )
    for key in (
        "independent_cohort_verified",
        "question_count",
        "response_count",
        "task_type_counts",
        "eligible_candidate_count",
        "eligible_task_type_counts",
        "max_total_tokens",
        "excluded_source_count",
        "exposure_file_count",
        "source_id_overlap_count",
        "prose_shingle_overlap_count",
        "public_roster_reference",
        "shard_a_roster_reference",
        "shard_b_roster_reference",
        "shard_c_roster_reference",
        "evaluator_label_reference",
        "inventory_reference",
        "seal_reference",
        "preregistered_protocol",
        "rejection_counts",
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
    candidate = raw / "terminal_candidate.json"
    publish(candidate, artifact)
    for name, script, flags in [
        ("adversarial", "scripts/adversarial_verify.py", []),
        ("row_lint", "scripts/verdict_row_consistency_lint.py", ["--strict"]),
    ]:
        checks.append(command(name, [PY, script, *flags, str(candidate)], raw / "terminal", 180))
    ready = int(work["cohort_ok"] and bool(checks) and all(x["passed"] for x in checks))
    artifact.update(
        cohort_authority_ready_score=ready,
        honest_verdict="complete_positive_v824_ragtruth_cohort"
        if ready
        else "complete_null_v824_ragtruth_cohort",
        verdict_class="positive" if ready else "null",
        null_reasons=[] if ready else ["independent300 cohort or current owned checks failed"],
        duration_s=time.monotonic() - began,
    )
    phases["artifact_qa_complete"] = artifact["duration_s"]
    publish(args.output, artifact)
    c.progress(f"published {args.output} ready={ready}")
    return 0
