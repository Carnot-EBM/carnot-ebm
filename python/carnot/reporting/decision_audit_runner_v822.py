"""REQ-REPORT-9732-V822: qualify cached reductions and publish one local artifact.

Owned checks establish readiness. Older suites are bounded health observations;
their failures never change the frozen scientific decisions or readiness scores.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

from coverage import Coverage

from carnot.reporting import decision_audit_v822 as d
from carnot.reporting.current_work_receipt import atomic_json, build_current_work_receipt
from carnot.reporting.primary_publication import publish_primary
from carnot.reporting.qwen35_single_pass_parity_9687 import run

REQUIRED = {"owned_tests", "ruff_check", "ruff_format", "mypy", "spec_coverage", "owned_coverage"}


def qualify(raw: Path) -> tuple[list[d.Json], d.Json]:
    """Trace unit and real CLI subprocess statements with no coverage exclusions."""
    raw.mkdir(parents=True, exist_ok=True)
    tests = sorted(
        {
            d.TEST,
            *(
                str(p.relative_to(d.ROOT))
                for p in (d.ROOT / "tests/python").rglob("test_*.py")
                if any(Path(name).stem in p.read_text() for name in d.OWNED)
            ),
        }
    )
    cfg = raw / "coverage.ini"
    cfg.write_text(
        "[run]\nparallel = true\npatch = subprocess\ninclude =\n"
        + "".join("    " + str(d.ROOT / p) + "\n" for p in d.OWNED)
        + "[report]\nexclude_lines =\n"
    )
    py = str(d.ROOT / ".venv/bin/python")
    commands = [
        (
            "owned_tests",
            [
                "env",
                "--unset=PYTEST_ADDOPTS",
                "COVERAGE_FILE=" + str(raw / ".coverage"),
                py,
                "-m",
                "coverage",
                "run",
                "--rcfile=" + str(cfg),
                "-m",
                "pytest",
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                *tests,
            ],
        ),
        ("ruff_check", [py, "-m", "ruff", "check", *d.OWNED, *tests]),
        ("ruff_format", [py, "-m", "ruff", "format", "--check", *d.OWNED, *tests]),
        ("mypy", [py, "-m", "mypy", "--strict", "--follow-imports=silent", *d.OWNED]),
        ("spec_coverage", [py, "scripts/check_spec_coverage.py", *tests]),
    ]
    receipts = [run(name, argv, raw / "logs", deadline=240) for name, argv in commands]
    cov = Coverage(data_file=str(raw / ".coverage"), config_file=str(cfg))
    cov.combine(data_paths=[str(raw)], strict=False, keep=True)
    cov.save()
    percent = cov.json_report(outfile=str(raw / "coverage.json"))
    files = []
    for path in d.OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(d.ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), excluded=excluded, missing=missing)
        )
    coverage = dict(
        complete=all(r["statements"] and not r["missing"] and not r["excluded"] for r in files),
        percent=percent,
        files=files,
        report_reference=d.ref(raw / "coverage.json"),
        data_reference=d.ref(raw / ".coverage"),
    )
    receipts.append(
        dict(
            name="owned_coverage",
            exit_code=0 if coverage["complete"] else 1,
            coverage_reference=d.ref(raw / "coverage.json"),
        )
    )
    return receipts, coverage


def validation_ok(receipts: list[d.Json], coverage: d.Json) -> bool:
    """Require executed commands, exact log bytes and a complete statement report."""
    if (
        {r["name"] for r in receipts} != REQUIRED
        or any(r["exit_code"] != 0 for r in receipts)
        or not coverage.get("complete")
    ):
        return False
    try:
        for r in receipts:
            if r["name"] != "owned_coverage":
                for stream in ["stdout", "stderr"]:
                    if d.ref(Path(r[stream + "_path"]))["sha256"] != r[stream + "_sha256"]:
                        return False
        bound = all(
            d.ref(Path(coverage[k]["path"]))["sha256"] == coverage[k]["sha256"]
            for k in ["report_reference", "data_reference"]
        )
        tracer = Coverage(data_file=coverage["data_reference"]["path"], config_file=False)
        tracer.set_option("report:exclude_lines", [])
        tracer.load()
        measured = []
        for path in d.OWNED:
            _, statements, excluded, missing, _ = tracer.analysis2(str(d.ROOT / path))
            measured.append(
                dict(path=path, statements=len(statements), excluded=excluded, missing=missing)
            )
        return (
            bound
            and measured == coverage["files"]
            and all(r["statements"] and not r["missing"] and not r["excluded"] for r in measured)
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def health(raw: Path) -> d.Json:
    """Record historical CLI checks and one bounded full-suite attempt after gates."""
    py = str(d.ROOT / ".venv/bin/python")
    commands = [
        (
            "E2E-018_021",
            [
                py,
                "-m",
                "pytest",
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
                "tests/python/test_restricted_decision_audit_8210.py",
            ],
            180,
        ),
        ("repository_python", [str(d.ROOT / ".venv/bin/pytest"), "tests/python", "-q"], 90),
    ]
    receipts = [run(name, argv, raw / "health", deadline=limit) for name, argv, limit in commands]
    return dict(
        ran=receipts,
        passed=[r["name"] for r in receipts if r["exit_code"] == 0],
        failed=[r for r in receipts if r["exit_code"] != 0],
        timeouts=[r["name"] for r in receipts if r["timed_out"]],
        wall_time_s=sum(r["duration_s"] for r in receipts),
        affects_gate=False,
    )


def build(
    work: d.Json,
    audit: d.Json,
    receipts: list[d.Json],
    coverage: d.Json,
    health_run: d.Json,
    raw: Path,
    started: int,
    timings: d.Json,
) -> d.Json:
    """Separate completed null science, absent inputs and failed owned validation."""
    checked = validation_ok(receipts, coverage)
    current_checks = [
        d.check(Path(r.get("stdout_path", str(raw))), "exit_code:" + r["name"], 0, r["exit_code"])
        for r in receipts
    ]
    current_checks.append(d.check(raw, "current_owned_validation", True, checked))
    branches = {}
    dependencies = {
        "static": ["admission", "static"],
        "learning": ["admission", "learning"],
        "CES": ["admission", "static"],
        "ambiguity": ["admission", "static", "ambiguity"],
        "selective-deferral": ["admission", "learning", "deferral"],
        "spline-support": ["admission", "static", "deferral"],
        "conformal": ["admission", "static", "conformal"],
        "CA-OCRC": ["admission", "learning", "conformal"],
        "partial-verification": ["admission", "learning", "conformal"],
        "stability-plasticity": ["admission", "learning"],
        "rare-error-bound": ["admission", "learning", "conformal"],
    }
    for name, deps in dependencies.items():
        available = all(work["branches"][dep]["available"] for dep in deps)
        branches[name] = dict(
            verdict_class="null" if available and checked else "blocked",
            gate_check_summary=[c for dep in deps for c in work["branches"][dep]["checks"]]
            + current_checks,
        )
    complete = checked and all(work["branches"][k]["available"] for k in work["branches"])
    signal = bool(audit["energy_increment_score"] or audit["learning_signal_score"])
    verdict = "positive" if complete and signal else "null" if complete else "blocked"
    atomic_json(raw / "work.json", work)
    receipt = build_current_work_receipt(
        run_id=raw.name,
        owner_pid=os.getpid(),
        events=[],
        inference_substrate="cached_cpu_independent_paired_row_reduction",
        inference_substrate_details=dict(
            operation="numpy_scipy_cached_statistics_no_forward_no_generation",
            rows=len(audit["rows"]),
        ),
        inference_substrate_class="no_model_load",
        execution_venue="host",
        started_monotonic_ns=started,
        ended_monotonic_ns=time.monotonic_ns(),
    )
    value: d.Json = dict(
        experiment_id=9732,
        task_id=d.TASK,
        milestone="2026.12.822",
        run_date="20261202",
        gate_policy=d.POLICY,
        task_classification="synthesis_only",
        honest_verdict="complete_" + verdict + "_decision_audit",
        verdict_class=verdict,
        flagged_adversarial=False,
        required_checks_passed=checked,
        gate_check_summary=work["checks"] + current_checks,
        preconditions_checked=[
            dict(
                resource=c["path"] + ":" + c["artifact_field"],
                available=c["observed"] not in ["missing_file", "missing_field"],
                check_receipt=c,
            )
            for c in work["checks"]
        ],
        branch_outcomes=branches,
        health_run=health_run,
        verifier_is_oracle=False,
        claim_scope=dict(
            exposure_scope="exposed development human panel; original A1 factuality",
            independent_generalization_score=0,
            allowed_claims=[
                "Frozen within-panel static and online contrasts; descriptive sensitivity only."
            ],
        ),
        independent_generalization_score=0,
        MODEL_SPECS=[],
        model_invocation_status="not_requested",
        requested_inference_substrate_class="no_model_load",
        inference_substrate_class="no_model_load",
        inference_substrate=receipt["inference_substrate"],
        model_invocation_counts=dict(
            receipt["invocation_counts"],
            current_llm_invocations=0,
            forward_calls_attempted=0,
            forward_calls_completed=0,
            forward_calls_failed=0,
            generated_tokens=0,
        ),
        current_llm_invocations=0,
        generated_tokens=0,
        current_work_receipts=[receipt],
        duration_s=receipt["duration_s"],
        phase_timings_s=timings,
        random_seed=dict(static=777121, learning=778135, CES=782190),
        source_references=work["sources"],
        code_config_hashes=[
            d.ref(d.ROOT / p)
            for p in [*d.OWNED, d.TEST, "openspec/change-proposals/v782-contract-inputs.json"]
        ],
        work_reference=d.ref(raw / "work.json"),
        validation_receipts=receipts,
        owned_statement_coverage=coverage,
        acceptance_gates=[
            dict(
                name="current_owned_checks",
                passed=checked,
                principle="Every owned check must run and pass; health never changes a gate.",
            ),
            dict(
                name="static_two_bounds_and_defined_nonincreased_accepted_risk",
                passed=bool(checked and audit["energy_increment_score"]),
                principle="Both frozen paired qid lower bounds exceed zero and accepted risk is defined and does not increase.",
            ),
            dict(
                name="online_seven_bounds_and_exact_hard_exit_recovery",
                passed=bool(checked and audit["learning_signal_score"]),
                principle="Five future lower bounds exceed zero, retained Brier upper <=.005, error upper <=0 and exact recovery.",
            ),
        ],
        **audit,
    )
    for key in [
        "static_audit_complete_score",
        "learning_audit_complete_score",
        "energy_increment_score",
        "learning_signal_score",
        "entropy_reference_complete_score",
        "entropy_reference_signal_score",
        "conformal_audit_complete_score",
    ]:
        value[key] = int(checked) * value[key]
    value["sample_size_budget"] = dict(
        intended=2400,
        attempted=len(audit["rows"]),
        completed=len(audit["rows"]),
        failed=0,
        censored=2400 - len(audit["rows"]),
        effective_independent_groups=audit["effective_support"],
    )
    value["field_principles"] = {
        k: "Original authenticated units define every claim; secondary diagnostics never change primary gates."
        for k in value
    }
    value["reproducibility_checksum"] = d.canonical_hash(
        dict(sources=work["sources"], seeds=value["random_seed"], code=value["code_config_hashes"])
    )
    return value


def replay(path: Path) -> d.Json:
    """Recompute authenticated rows and scores rather than trusting saved aggregates."""
    value = json.loads(path.read_bytes())
    work = read_work = d.read(value["work_reference"])
    if work != d.inspect(Path(work["root"])):
        raise ValueError("source_drift")
    for reference in value["code_config_hashes"]:
        if d.ref(Path(reference["path"]))["sha256"] != reference["sha256"]:
            raise ValueError("code_drift")
    audit = d.reduce(read_work)
    checked = validation_ok(value["validation_receipts"], value["owned_statement_coverage"])
    for key, expected in audit.items():
        if key.endswith("_score"):
            expected = int(checked) * expected
        if value[key] != expected:
            raise ValueError("reduction_drift:" + key)
    return dict(passed=True, rows_recomputed=len(audit["rows"]))


def terminal(path: Path, raw: Path) -> d.Json:
    """Run unchanged terminal scanners with bounded heartbeat-supervised children."""
    py = str(d.ROOT / ".venv/bin/python")
    checks = [
        run(
            "adversarial_verify",
            [py, "scripts/adversarial_verify.py", str(path)],
            raw / "terminal",
            deadline=180,
        ),
        run(
            "strict_row_consistency",
            [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(path)],
            raw / "terminal",
            deadline=180,
        ),
    ]
    return dict(passed=all(r["exit_code"] == 0 for r in checks), receipts=checks)


def main(argv: list[str] | None = None) -> int:
    """Keep reduction, validation, health and publication in measured phase order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261202", choices=["20261202"])
    parser.add_argument("--output", type=Path, default=d.ROOT / "results" / (d.NAME + ".json"))
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        try:
            print(json.dumps(replay(args.replay)), flush=True)
            return 0
        except (OSError, ValueError, KeyError, TypeError) as error:
            print("replay_failed:" + str(error), flush=True)
            return 1
    started = time.monotonic_ns()
    timings = {}
    raw = args.output.parent / "raw" / d.NAME / "invocations" / str(started)
    raw.mkdir(parents=True, exist_ok=True)
    d.progress("preconditions_before")
    work = d.inspect(d.ROOT)
    timings["preconditions_complete"] = (time.monotonic_ns() - started) / 1e9
    d.progress("reduction_before")
    audit = d.reduce(work)
    timings["measurement_complete"] = (time.monotonic_ns() - started) / 1e9
    d.progress("gating_before")
    receipts, coverage = qualify(raw)
    timings["gating_complete"] = (time.monotonic_ns() - started) / 1e9
    d.progress("health_before")
    health_run = health(raw)
    timings["health_complete"] = (time.monotonic_ns() - started) / 1e9
    d.progress("publication_before")
    value = build(work, audit, receipts, coverage, health_run, raw, started, timings)
    publish_primary(args.output, value, lambda p: dict(terminal(p, raw), replay=replay(p)))
    d.progress("publication_complete")
    return 0
