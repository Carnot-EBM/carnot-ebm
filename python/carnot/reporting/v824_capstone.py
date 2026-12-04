"""REQ-REPORT-9759-GATES/PUBLICATION: qualify current code before bounded health."""

import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

from coverage import Coverage

from carnot.testing.code_importers import code_importers

from carnot.reporting import v824_capstone_evidence as e
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash

Json = dict[str, Any]
REQUIRED = (
    "owned_tests",
    "zero_preexisting_importers",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "owned_coverage",
    "cold_replay",
    "adversarial",
    "strict_rows",
)
PHASES = (
    "authority_inspection_s",
    "gating_checks_s",
    "cold_replay_s",
    "health_run_s",
    "publication_s",
)


def phase_timings(boundaries: list[float]) -> Json:
    """Report cumulative monotonic boundaries without a performance gate."""
    if (
        len(boundaries) != len(PHASES) + 1
        or not all(math.isfinite(v) for v in boundaries)
        or any(b < a for a, b in zip(boundaries, boundaries[1:]))
    ):
        raise ValueError("phase_boundaries")
    return dict(zip(PHASES, (b - boundaries[0] for b in boundaries[1:]), strict=True))


def compact_guard(value: Json) -> None:
    """Reject a primary at or above the byte limit before writing it."""
    if len((json.dumps(value, indent=2, sort_keys=True) + "\n").encode()) >= e.MAX_BYTES:
        raise ValueError("primary_size")


def importers(root: Path) -> list[str]:
    """Discover every direct test consumer of the new modules and command."""
    return sorted([e.TEST, *code_importers(root, e.OWNED, e.TEST)])


def run(name: str, argv: list[str], logs: Path, *, deadline: float = 600) -> Json:
    """Keep exact child logs, periodic heartbeats, and process-group safety timeouts."""
    e.progress(name + "_before")
    logs.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    out, err = logs / (name + ".stdout"), logs / (name + ".stderr")
    timed_out = False
    with out.open("w") as stdout, err.open("w") as stderr:
        child = subprocess.Popen(
            argv, cwd=e.ROOT, stdout=stdout, stderr=stderr, start_new_session=True
        )
        while child.poll() is None:
            remaining = deadline - (time.monotonic() - start)
            if remaining <= 0:
                timed_out = True
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                break
            try:
                child.wait(timeout=min(60, remaining))
            except subprocess.TimeoutExpired:
                e.progress(name + "_heartbeat")
    result = dict(
        name=name,
        argv=argv,
        exit_code=child.returncode,
        passed=child.returncode == 0 and not timed_out,
        timed_out=timed_out,
        wall_time_s=time.monotonic() - start,
        stdout_reference=e.ref(out),
        stderr_reference=e.ref(err),
    )
    e.progress(name + "_after")
    return result


def coverage_result(raw: Path) -> Json:
    """Derive owned membership from actual Coverage.py statement and SQLite data."""
    tracer = Coverage(data_file=str(raw / ".coverage"), config_file=False)
    tracer.set_option("report:exclude_lines", [])
    tracer.load()
    files = []
    for name in e.OWNED:
        _, statements, excluded, missing, _ = tracer.analysis2(str(e.ROOT / name))
        files.append(
            dict(path=name, statements=len(statements), missing=missing, excluded=excluded)
        )
    count = sum(row["statements"] for row in files)
    return dict(
        percent=100 * (count - sum(len(r["missing"]) for r in files)) / max(1, count),
        complete=bool(
            count and all(r["statements"] and not r["missing"] and not r["excluded"] for r in files)
        ),
        files=files,
        data_reference=e.ref(raw / ".coverage"),
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Run scoped current checks before cold replay and any repository health work."""
    raw.mkdir(parents=True, exist_ok=True)
    tests = importers(e.ROOT)
    python = str(e.ROOT / ".venv/bin/python")
    config = raw / "coverage.ini"
    config.write_text(
        "[run]\ninclude =\n    "
        + "\n    ".join(str(e.ROOT / p) for p in e.OWNED)
        + "\n[report]\nexclude_lines =\n"
    )
    commands = [
        (
            "owned_tests",
            [
                "env",
                "-u",
                "COVERAGE_PROCESS_START",
                "-u",
                "COVERAGE_CORE",
                "-u",
                "PYTEST_ADDOPTS",
                "COVERAGE_FILE=" + str(raw / ".coverage"),
                python,
                "-m",
                "coverage",
                "run",
                "--rcfile=" + str(config),
                "-m",
                "pytest",
                "-n",
                "0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                *tests,
            ],
        ),
        ("ruff", [python, "-m", "ruff", "check", *e.OWNED, *tests]),
        ("format", [python, "-m", "ruff", "format", "--check", *e.OWNED, *tests]),
        ("mypy", [python, "-m", "mypy", "--strict", "--follow-imports=silent", *e.OWNED]),
        ("spec_coverage", [python, "scripts/check_spec_coverage.py", *tests]),
    ]
    checks = [run(name, argv, raw) for name, argv in commands]
    checks.insert(
        1,
        dict(
            name="zero_preexisting_importers",
            passed=tests == [e.TEST],
            exit_code=int(tests != [e.TEST]),
            timed_out=False,
            importer_tests=tests,
            preexisting_importer_count=len(tests) - 1,
        ),
    )
    coverage = coverage_result(raw)
    checks.append(
        dict(
            name="owned_coverage",
            passed=coverage["complete"] and coverage["percent"] == 100.0,
            exit_code=int(not coverage["complete"]),
            timed_out=False,
        )
    )
    return checks, coverage


def health_run(raw: Path) -> Json:
    """Run the requested repository suite once within a non-gating 180-second budget."""
    receipt = run(
        "repository_health",
        [str(e.ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
        raw,
        deadline=180,
    )
    return dict(
        ran=[receipt],
        passed=[receipt["name"]] if receipt["passed"] else [],
        failed=[] if receipt["passed"] else [receipt],
        timeouts=[receipt] if receipt["timed_out"] else [],
        wall_time_s=receipt["wall_time_s"],
        affects_gate=False,
    )


def build(
    work: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    publication: Json,
    date: str,
    duration: float,
    timings: Json,
) -> Json:
    """Administrative readiness uses only executed current checks, independent of science."""
    covered = (
        coverage.get("complete") is True
        and coverage.get("percent") == 100.0
        and [r["path"] for r in coverage.get("files", [])] == e.OWNED
        and all(
            r["statements"] > 0 and not r["missing"] and not r["excluded"]
            for r in coverage.get("files", [])
        )
    )
    passed = bool(
        covered
        and [r["name"] for r in checks] == list(REQUIRED)
        and all(
            r.get("passed") is True
            and r.get("exit_code") == 0
            and not r.get("timed_out")
            and not r.get("not_run")
            for r in checks
        )
    )
    verdict = (
        "complete_positive_v824_reconciliation"
        if passed
        else "complete_disqualified_v824_reconciliation"
    )
    rows = [
        *work["outcomes"],
        dict(
            experiment_id=9759,
            task_id="exp9759-capstone",
            primary_status="self_slot",
            honest_verdict=verdict,
            verdict_class="positive" if passed else "disqualified",
            gate_policy=e.POLICY,
            readiness=dict(reconciliation_ready_score=int(passed)),
            scientific_success_inferred=False,
        ),
    ]
    value = dict(
        experiment_id=9759,
        milestone="2026.12.824",
        task_id="exp9759-capstone",
        run_date=date,
        duration_s=duration,
        phase_timings_s=timings,
        phase_timing_scope="cumulative seconds from ordered monotonic boundaries; timing is measurement only",
        task_classification="synthesis_only",
        random_seed=work["seed"],
        MODEL_SPECS=[],
        inference_substrate="cpu_deterministic_capstone_v824",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=e.POLICY,
        honest_verdict=verdict,
        verdict_class="positive" if passed else "disqualified",
        reconciliation_ready_score=int(passed),
        required_checks_passed=passed,
        health_run=dict(health, affects_gate=False),
        publication_gates=publication,
        current_science_paper_ready=False,
        outcome_rows=rows,
        rows=rows,
        per_unit_rows=rows,
        gate_check_summary=checks,
        owned_statement_coverage=coverage,
        current_work_receipts=[
            dict(
                operation="authenticate_and_reconcile_twelve_upstream_outcomes",
                work_reference=work["work_reference"],
                model_loads=0,
                forward_calls=0,
                generated_tokens=0,
            )
        ],
        work_reference=work["work_reference"],
        compact_table_references=work["compact_table_references"],
        historical_lineage_count=work["historical_lineage_count"],
        preserved_v823_reference=work["prior_reference"],
        source_references=work["compact_table_references"]["sources"],
        claim_scope="Complete administrative reconciliation; upstream scientific nulls and offline/hardware boundaries remain unchanged.",
        flagged_adversarial=False,
        sample_size_budget=dict(
            intended=13,
            attempted=13,
            completed=13,
            failed=0,
            censored=0,
            effective_independent_groups=0,
        ),
        continuation_decisions=[
            dict(branch=b, disposition=d, next_reopen_condition=condition)
            for b, d, condition in [
                (
                    "runtime",
                    "qualified_finite_canaries",
                    "Preserve single_pass flash-attention configuration; requalify any runtime change with exact canaries and CPU alignment.",
                ),
                (
                    "ragtruth",
                    "null",
                    "V825 must pre-register a new unexposed cohort and controls; TEST100 is now exposed, and GAP-ORACLE-DISTINCT remains open.",
                ),
                (
                    "lowdim_learning",
                    "null",
                    "Keep exact E2E-020 recovery; require prospective lowdim benefit beyond frozen/donor controls and CAL50 guard acceptance.",
                ),
                (
                    "victris_v25",
                    "offline_only",
                    "Install authenticated simulator and run held-out matches within 1000 ms; synthetic 25-generation Elo establishes no arena strength.",
                ),
                (
                    "complete_cost",
                    "blocked",
                    "Keep Exp9733 unchanged; 0.0 cross-process drift does not repair original-head mismatch. Require complete service qualification before speedup claims.",
                ),
            ]
        ],
        **work["summaries"],
    )
    value["reproducibility_checksum"] = canonical_hash(value)
    compact_guard(value)
    return value


def replay(path: Path) -> Json:
    """Rebuild authenticated claims so recomputing a tampered JSON checksum is insufficient."""
    value = json.loads(path.read_bytes())
    saved = e.read(value["work_reference"])
    work = e.inspect(Path(saved["inspection_root"]), Path(saved["raw"]))
    expected = build(
        work,
        value["gate_check_summary"],
        value["owned_statement_coverage"],
        value["health_run"],
        value["publication_gates"],
        value["run_date"],
        value["duration_s"],
        value["phase_timings_s"],
    )
    if saved != {k: v for k, v in work.items() if k != "work_reference"} or value != expected:
        raise ValueError("reduction_drift")
    for receipt in value["gate_check_summary"]:
        for key in ["stdout_reference", "stderr_reference"]:
            if key in receipt:
                e.resolve(receipt[key], [])
    for reference in work["compact_table_references"].values():
        e.resolve(reference, [])
    e.progress("replay_passed")
    return dict(replay_passed=True, reproducibility_checksum=value["reproducibility_checksum"])


def main(argv: list[str] | None = None) -> int:
    """Publish one compact reconciliation after all current checks and bounded health."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261203")
    parser.add_argument("--output", type=Path, default=e.ROOT / "results" / (e.NAME + ".json"))
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        replay(args.replay)
        return 0
    if args.date != "20261203":
        raise ValueError("run_date")
    boundaries = [time.monotonic()]
    raw = args.output.parent / "raw" / e.NAME / "invocations" / str(time.time_ns())
    raw.mkdir(parents=True, exist_ok=True)
    work = e.inspect(e.ROOT, raw)
    boundaries.append(time.monotonic())
    checks, coverage = qualify(raw / "validation")
    boundaries.append(time.monotonic())
    python = str(e.ROOT / ".venv/bin/python")
    publication_receipt = run(
        "historical_publication_gates", [python, "scripts/publication_gate.py", "--json"], raw
    )
    if not publication_receipt["passed"]:
        raise ValueError("publication_gate_unrun")
    publication = json.loads(Path(publication_receipt["stdout_reference"]["path"]).read_bytes())
    publication.pop("note", None)
    publication["measurement_receipt"] = publication_receipt
    candidate = raw / (e.NAME + ".candidate.json")
    atomic_json(
        candidate,
        build(
            work, checks, coverage, {}, publication, args.date, time.monotonic() - boundaries[0], {}
        ),
    )
    checks.append(
        run(
            "cold_replay",
            [
                "env",
                "-u",
                "PYTHONPATH",
                "-C",
                "/tmp",
                python,
                "-u",
                str(e.ROOT / e.CLI),
                "--replay",
                str(candidate.absolute()),
            ],
            raw,
        )
    )
    boundaries.append(time.monotonic())
    checks.extend(
        [
            run(
                "adversarial",
                [python, "scripts/adversarial_verify.py", str(candidate), "--json"],
                raw,
            ),
            run(
                "strict_rows",
                [python, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
                raw,
            ),
        ]
    )
    health = health_run(raw / "health")
    boundaries.append(time.monotonic())
    e.progress("publication_before")
    boundaries.append(time.monotonic())
    value = build(
        work,
        checks,
        coverage,
        health,
        publication,
        args.date,
        boundaries[-1] - boundaries[0],
        phase_timings(boundaries),
    )
    atomic_json(args.output, value)
    final = [
        run(
            "publication_adversarial",
            [python, "scripts/adversarial_verify.py", str(args.output.absolute()), "--json"],
            raw,
        ),
        run(
            "publication_strict_rows",
            [
                python,
                "scripts/verdict_row_consistency_lint.py",
                "--strict",
                str(args.output.absolute()),
            ],
            raw,
        ),
        run(
            "final_cold_replay",
            [
                "env",
                "-u",
                "PYTHONPATH",
                "-C",
                "/tmp",
                python,
                "-u",
                str(e.ROOT / e.CLI),
                "--replay",
                str(args.output.absolute()),
            ],
            raw,
        ),
    ]
    atomic_json(raw / "publication_receipts.json", dict(gate_policy=e.POLICY, receipts=final))
    e.progress("publication_after")
    return int(not value["required_checks_passed"] or not all(r["passed"] for r in final))
