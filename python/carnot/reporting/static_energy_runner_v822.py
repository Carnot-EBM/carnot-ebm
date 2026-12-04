"""REQ-REPORT-9730-V822: qualify the owned trainer and publish sealed evidence.

Repository health is recorded after owned validation and cannot change readiness.
Replay recomputes the fit, so editing a sidecar and its hash cannot forge a result.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
import time

from coverage import Coverage

from carnot.reporting import static_energy_v822 as d
from carnot.reporting.current_work_receipt import (
    build_current_work_receipt,
    validate_current_work_receipt,
)
from carnot.reporting.primary_publication import publish_primary
from carnot.reporting.qwen35_single_pass_parity_9687 import run

REQUIRED = {"owned_tests", "ruff_check", "ruff_format", "mypy", "spec_coverage", "owned_coverage"}


def qualify(raw: Path) -> tuple[list[d.Json], d.Json]:
    """Measure unit and real child statements without excluding any owned lines."""
    raw.mkdir(parents=True, exist_ok=True)
    tests = sorted(
        {
            d.TEST,
            *(
                str(p.relative_to(d.ROOT))
                for p in (d.ROOT / "tests/python").rglob("test_*.py")
                if "static_energy_v822" in p.read_text()
                or "static_energy_runner_v822" in p.read_text()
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
    report = raw / "coverage.json"
    percent = cov.json_report(outfile=str(report))
    files = []
    for path in d.OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(d.ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), missing=missing, excluded=excluded)
        )
    coverage = dict(
        complete=all(r["statements"] and not r["missing"] and not r["excluded"] for r in files),
        percent=percent,
        files=files,
        report_reference=d.ref(report),
        data_reference=d.ref(raw / ".coverage"),
    )
    receipts.append(
        dict(
            name="owned_coverage",
            exit_code=0 if coverage["complete"] else 1,
            coverage_reference=d.ref(report),
        )
    )
    return receipts, coverage


def validation_ok(validation: list[d.Json], coverage: d.Json) -> bool:
    """Reopen logs and executed lines because a claimed percentage is insufficient."""
    if (
        {r["name"] for r in validation} != REQUIRED
        or any(r["exit_code"] != 0 for r in validation)
        or coverage.get("complete") is not True
    ):
        return False
    try:
        for receipt in validation:
            if receipt["name"] != "owned_coverage":
                for stream in ["stdout", "stderr"]:
                    if (
                        d.ref(Path(receipt[stream + "_path"]))["sha256"]
                        != receipt[stream + "_sha256"]
                    ):
                        return False
        reference = coverage["data_reference"]
        if d.ref(Path(reference["path"]))["sha256"] != reference["sha256"]:
            return False
        tracer = Coverage(data_file=reference["path"], config_file=False)
        tracer.set_option("report:exclude_lines", [])
        tracer.load()
        files = []
        for path in d.OWNED:
            _, statements, excluded, missing, _ = tracer.analysis2(str(d.ROOT / path))
            files.append(
                dict(path=path, statements=len(statements), excluded=excluded, missing=missing)
            )
        return files == coverage["files"] and all(
            r["statements"] and not r["missing"] and not r["excluded"] for r in files
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def gates(work: d.Json, data: d.Json, validation: list[d.Json], coverage: d.Json) -> d.Json:
    """Do not let absence of checks or an older health failure affect a gate."""
    return dict(
        provenance=bool(work["checks"]) and all(c["passed"] for c in work["checks"]),
        complete_converged_predictions=len(data.get("rows", [])) == 1500
        and len(data.get("heads", {}).get("heads", {})) == 5,
        current_code_checks=validation_ok(validation, coverage),
    )


def build(
    work: d.Json,
    data: d.Json,
    validation: list[d.Json],
    coverage: d.Json,
    health: d.Json,
    raw: Path,
    started: int,
    timings: d.Json,
) -> d.Json:
    """Report prediction completeness without making a verifier-benefit claim."""
    conditions = gates(work, data, validation, coverage)
    ready = int(all(conditions.values()))
    verdict = "positive" if ready else "blocked"
    work_path = raw / "work.json"
    d.atomic_json(work_path, work)
    rows = data.get("rows", [])
    receipt = build_current_work_receipt(
        run_id=raw.name,
        owner_pid=os.getpid(),
        events=[],
        inference_substrate="cached_cpu_binary_gibbs_head_training"
        if rows
        else "precondition_authentication_only",
        inference_substrate_details=dict(
            operation="scipy_float64_small_head_fit_and_calibration" if rows else "no_fit",
            evaluator_accessed=False,
        ),
        inference_substrate_class="no_model_load" if rows else "blocked_no_run",
        execution_venue="host",
        started_monotonic_ns=started,
        ended_monotonic_ns=time.monotonic_ns(),
        small_ebm_training=dict(
            performed=bool(rows),
            head_count=len(data.get("heads", {}).get("heads", {})),
            prediction_seal=data.get("prediction_seal"),
        ),
    )
    return dict(
        experiment_id=9730,
        task_id=d.TASK,
        milestone="2026.12.822",
        run_date="20261202",
        gate_policy=d.POLICY,
        task_classification="synthesis_only",
        honest_verdict="complete_" + verdict + "_static_energy",
        verdict_class=verdict,
        flagged_adversarial=False,
        static_predictions_ready_score=ready,
        required_checks_passed=conditions["current_code_checks"],
        acceptance_gates=[
            dict(
                name=k,
                passed=v,
                principle="Only current-code checks, complete converged sealed predictions and authenticated provenance qualify readiness.",
            )
            for k, v in conditions.items()
        ],
        gate_check_summary=work["checks"],
        preconditions_checked=[
            dict(resource=c["path"] + ":" + c["artifact_field"], available=c["passed"], receipt=c)
            for c in work["checks"]
        ],
        rows=rows,
        sample_size_budget=dict(
            intended=1500,
            attempted=len(rows),
            completed=len(rows),
            failed=0,
            censored=1500 - len(rows),
            effective_independent_groups=len({r["qid"] for r in rows}),
        ),
        static_prediction_reference=data.get("static_prediction_reference"),
        fitted_heads_reference=data.get("fitted_heads_reference"),
        prediction_seal=data.get("prediction_seal"),
        donor_change_rows=data.get("donor_change_rows", []),
        donor_changed_label_count=data.get("donor_changed_label_count", 0),
        verifier_is_oracle=False,
        independent_generalization_score=0,
        claim_scope=dict(
            exposure_scope="previously exposed human development panel; TRAIN/CAL labels only projected for fitting",
            independent_generalization_score=0,
            allowed_claims=[
                "Frozen five-arm training and sealed typed decisions only; benefit and risks reserved for Exp9732."
            ],
        ),
        MODEL_SPECS=[],
        model_invocation_status="not_requested",
        inference_substrate_class=receipt["inference_substrate_class"],
        requested_inference_substrate_class="no_model_load",
        inference_substrate=receipt["inference_substrate"],
        current_llm_invocations=0,
        generated_tokens=0,
        model_invocation_counts=dict(
            receipt["invocation_counts"],
            current_llm_invocations=0,
            generated_tokens=0,
            forward_calls_attempted=0,
            forward_calls_completed=0,
            forward_calls_failed=0,
        ),
        current_work_receipts=[receipt],
        duration_s=receipt["duration_s"],
        phase_timings_s=timings,
        random_seed=d.SEED,
        reproducibility_checksum=d.canonical_hash(
            dict(
                sources=work["sources"],
                protocol=d.protocol(),
                seed=d.SEED,
                code=work["code_config_hashes"],
            )
        ),
        source_references=work["sources"],
        code_config_hashes=work["code_config_hashes"],
        work_reference=d.ref(work_path),
        validation_receipts=validation,
        owned_statement_coverage=coverage,
        health_run=health,
    )


def replay(path: Path) -> d.Json:
    """Recompute sealed predictions so rehashed edited aggregates are refused."""
    value = json.loads(path.read_bytes())
    work = d.read(value["work_reference"])
    for reference in value["code_config_hashes"]:
        if d.ref(Path(reference["path"]))["sha256"] != reference["sha256"]:
            raise ValueError("source_drift")
    fresh = d.inspect(Path(work["root"]))
    upstream_checks = [c for c in work["checks"] if c["artifact_field"] != "training"]
    if upstream_checks != fresh["checks"] or any(
        work[k] != fresh[k] for k in ["sources", "rows", "labels"]
    ):
        raise ValueError("authentication_drift")
    data: d.Json = {}
    if fresh["checks"] and all(c["passed"] for c in fresh["checks"]):
        with tempfile.TemporaryDirectory(prefix="carnot-9730-replay-") as scratch:
            try:
                data = d.train(work["rows"], work["labels"], Path(scratch))
            except (OSError, ValueError, KeyError, TypeError) as error:
                if not any(
                    c["artifact_field"] == "training"
                    and c["observed"] == str(error)
                    and not c["passed"]
                    for c in work["checks"]
                ):
                    raise ValueError("training_failure_drift") from error
            if data:
                for key in [
                    "rows",
                    "prediction_seal",
                    "donor_change_rows",
                    "donor_changed_label_count",
                ]:
                    if value[key] != data[key]:
                        raise ValueError("reduction_drift:" + key)
                if (
                    d.read(value["static_prediction_reference"])
                    != d.read(data["static_prediction_reference"])
                    or d.read(value["fitted_heads_reference"]) != data["heads"]
                ):
                    raise ValueError("sealed_sidecar_drift")
    if not data and value["rows"]:
        raise ValueError("blocked_rows")
    conditions = gates(work, data, value["validation_receipts"], value["owned_statement_coverage"])
    ready = int(all(conditions.values()))
    receipt = value["current_work_receipts"][0]
    if (
        value["experiment_id"] != 9730
        or value["task_id"] != d.TASK
        or value["gate_policy"] != d.POLICY
        or type(value["static_predictions_ready_score"]) is not int
        or value["static_predictions_ready_score"] != ready
        or value["verdict_class"] != ("positive" if ready else "blocked")
        or value["honest_verdict"] != "complete_" + value["verdict_class"] + "_static_energy"
        or value["required_checks_passed"] != conditions["current_code_checks"]
        or {g["name"]: g["passed"] for g in value["acceptance_gates"]} != conditions
        or validate_current_work_receipt(receipt)
        or any(receipt["invocation_counts"].values())
        or any(value["model_invocation_counts"].values())
        or value["MODEL_SPECS"] != []
        or value["current_llm_invocations"] != 0
        or value["generated_tokens"] != 0
        or value["health_run"]["affects_gate"] is not False
    ):
        raise ValueError("readiness_or_current_work_drift")
    rows = value["rows"]
    budget = dict(
        intended=1500,
        attempted=len(rows),
        completed=len(rows),
        failed=0,
        censored=1500 - len(rows),
        effective_independent_groups=len({r["qid"] for r in rows}),
    )
    if value["sample_size_budget"] != budget:
        raise ValueError("budget_drift")
    return dict(passed=True, replay_passed=True)


def terminal(candidate: Path, raw: Path) -> d.Json:
    """Use the unchanged scanners and foreign-directory CLI before atomic publication."""
    replay(candidate)
    py, cli = str(d.ROOT / ".venv/bin/python"), str(d.ROOT / d.CLI)
    commands = [
        ("adversarial", [py, "scripts/adversarial_verify.py", str(candidate)]),
        (
            "strict_rows",
            [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
        ),
        (
            "cold_replay",
            ["env", "--chdir=/tmp", "--unset=PYTHONPATH", py, cli, "--replay", str(candidate)],
        ),
    ]
    receipts = [run(name, argv, raw / "terminal", deadline=180) for name, argv in commands]
    return dict(passed=all(r["exit_code"] == 0 for r in receipts), validation_receipts=receipts)


def health_run(raw: Path) -> d.Json:
    """Keep historical E2E and repository checks bounded and outside the gate."""
    py = str(d.ROOT / ".venv/bin/python")
    commands = [
        (
            "e2e_018_021",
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
        ),
        ("repository_health", [str(d.ROOT / ".venv/bin/pytest"), "tests/python", "-q"]),
    ]
    receipts = [run(name, argv, raw / "health", deadline=120) for name, argv in commands]
    return dict(
        ran=receipts,
        passed=[r["name"] for r in receipts if r["exit_code"] == 0],
        failed=[r for r in receipts if r["exit_code"] != 0],
        timeouts=[r for r in receipts if r.get("timed_out") or r["exit_code"] == -9],
        wall_time_s=sum(r["duration_s"] for r in receipts),
        affects_gate=False,
    )


def main(argv: list[str] | None = None) -> int:
    """Fit first, qualify current code, record bounded health, then publish locally."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261202")
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.date != "20261202":
        parser.error("this frozen experiment requires --date 20261202")
    if args.replay:
        try:
            print(json.dumps(replay(args.replay)), flush=True)
            return 0
        except (OSError, ValueError, KeyError, TypeError) as error:
            d.progress("replay_refused_" + str(error))
            return 1
    started = time.monotonic_ns()
    timings: d.Json = {}
    raw = d.ROOT / "results/raw" / d.NAME / "invocations" / str(started)
    raw.mkdir(parents=True)
    d.progress("authentication_before")
    work = d.inspect(d.ROOT)
    work["code_config_hashes"] = [d.ref(d.ROOT / p) for p in [*d.OWNED, d.TEST]]
    timings["01_authentication_elapsed_s"] = (time.monotonic_ns() - started) / 1e9
    d.progress("authentication_after")
    data: d.Json = {}
    if work["checks"] and all(c["passed"] for c in work["checks"]):
        d.progress("training_before")
        try:
            data = d.train(work["rows"], work["labels"], raw)
        except (OSError, ValueError, KeyError, TypeError) as error:
            work["checks"].append(d.operand(raw, "training", True, str(error)))
        d.progress("training_after")
    timings["02_training_elapsed_s"] = (time.monotonic_ns() - started) / 1e9
    d.progress("owned_checks_before")
    validation, coverage = qualify(raw / "validation")
    timings["03_owned_checks_elapsed_s"] = (time.monotonic_ns() - started) / 1e9
    d.progress("owned_checks_after_health_before")
    health = health_run(raw)
    timings["04_health_elapsed_s"] = (time.monotonic_ns() - started) / 1e9
    d.progress("health_after_publication_before")
    value = build(work, data, validation, coverage, health, raw, started, timings)
    publish_primary(d.ROOT / "results" / (d.NAME + ".json"), value, lambda p: terminal(p, raw))
    d.progress("publication_after_" + value["honest_verdict"])
    return 0
