"""REQ-REPORT-9728-V822: qualify owned code and publish exact frozen rows.

Repository health is recorded separately. It cannot turn a complete collection
into a failure or turn missing inference into a successful shard.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import time
from typing import Any

from coverage import Coverage

from carnot.reporting import logits_shard_v822 as d
from carnot.reporting import logits_shard_runner_v822 as shared
import shutil
from carnot.reporting.current_work_receipt import (
    build_current_work_receipt,
    validate_current_work_receipt,
)
from carnot.reporting.primary_publication import publish_primary
from carnot.reporting.qwen35_single_pass_parity_9687 import run

ROOT = d.ROOT
NAME = "experiment_9728_v822_logits_c"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_logits_c_v822.py"
OWNED = ["python/carnot/reporting/logits_c_runner_v822.py", CLI]
REQUIRED = shared.REQUIRED


def inspect(root: Path) -> d.Json:
    """Bind shard C and the unchanged collector without changing qualified runtime values."""
    work = d.inspect(root, "C")
    work["raw_qids"] = sorted({r["qid"] for r in work["roster"]})[:20]
    dependencies = [*d.OWNED, "python/carnot/reporting/logit_methods_9126.py"]
    work["sources"].extend(
        dict(d.ref(root / p), imported_fields=["unchanged shared execution and reduction"])
        for p in dependencies
    )
    work["checks"].append(
        d.operand(
            root, "free_disk_at_least_2GiB", True, shutil.disk_usage(root).free >= 2 * 1024**3
        )
    )
    for reference in work["sources"]:
        reference.setdefault(
            "imported_fields", ["authority, source identities, protocol, qualified runtime"]
        )
    work["binding"] = d.canonical_hash(
        dict(inputs=work["binding"], raw_qids=work["raw_qids"], sources=work["sources"])
    )
    return work


def qualify(raw: Path) -> tuple[list[d.Json], d.Json]:
    """Run every test importing owned modules, including outside-checkout CLI children."""
    raw.mkdir(parents=True, exist_ok=True)
    tests = sorted(
        {
            TEST,
            *(
                str(p.relative_to(ROOT))
                for p in (ROOT / "tests/python").rglob("test_*.py")
                if "logits_c_runner_v822" in p.read_text()
            ),
        }
    )
    cfg = raw / "coverage.ini"
    cfg.write_text(
        "[run]\nparallel = true\npatch = subprocess\ninclude =\n"
        + "".join("    " + str(ROOT / p) + "\n" for p in OWNED)
        + "[report]\nexclude_lines =\n"
    )
    py = str(ROOT / ".venv/bin/python")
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
        ("ruff_check", [py, "-m", "ruff", "check", *OWNED, *tests]),
        ("ruff_format", [py, "-m", "ruff", "format", "--check", *OWNED, *tests]),
        ("mypy", [py, "-m", "mypy", "--strict", "--follow-imports=silent", *OWNED]),
        ("spec_coverage", [py, "scripts/check_spec_coverage.py", *tests]),
    ]
    receipts = [run(name, argv, raw / "logs", deadline=240) for name, argv in commands]
    cov = Coverage(data_file=str(raw / ".coverage"), config_file=str(cfg))
    cov.combine(data_paths=[str(raw)], strict=False, keep=True)
    cov.save()
    report = raw / "coverage.json"
    percent = cov.json_report(outfile=str(report))
    files = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), missing=missing, excluded=excluded)
        )
    complete = all(r["statements"] and not r["missing"] and not r["excluded"] for r in files)
    coverage = dict(
        complete=complete,
        percent=percent,
        files=files,
        report_reference=d.ref(report),
        data_reference=d.ref(raw / ".coverage"),
    )
    receipts.append(
        dict(
            name="owned_coverage",
            exit_code=0 if complete else 1,
            argv=["coverage", "analysis2"],
            coverage_reference=d.ref(report),
        )
    )
    return receipts, coverage


def build(
    work: d.Json,
    runtime: d.Json,
    validation: list[d.Json],
    coverage: d.Json,
    health: d.Json,
    raw: Path,
    date: str,
    started: int,
) -> d.Json:
    """Reuse the collector's fixed gates and give this shard its own publication identity."""
    value = shared.build(work, runtime, validation, coverage, health, raw, date, started)
    value.update(
        experiment_id=9728,
        task_id="exp9728-logits-c",
        honest_verdict="complete_" + value["verdict_class"] + "_frozen_logits_c",
        logits_c_ready_score=value.pop("logits_a_ready_score"),
    )
    value["field_principles"]["logits_c_ready_score"] = value["field_principles"].pop(
        "logits_a_ready_score"
    )
    value["runner_identity"].update(
        owned_cli=CLI,
        shared_collector="carnot.inference.logits_shard_v822",
        shared_collector_lease_task_id="exp9726-logits-a",
    )
    return value


def replay(path: Path) -> d.Json:
    """Cold readers authenticate sources and recompute claims before trusting readiness."""
    value = json.loads(path.read_bytes())
    if value["experiment_id"] != 9728 or value["task_id"] != "exp9728-logits-c":
        raise ValueError("producer_identity")
    work = d.read(value["work_reference"])
    for reference in [*value["source_references"], *value["code_config_hashes"]]:
        if d.ref(Path(reference["path"]))["sha256"] != reference["sha256"]:
            raise ValueError("replay_source_drift")
    if d.read(value["feature_shard_reference"])["rows"] != value["rows"]:
        raise ValueError("feature_rows_drift")
    if d.verify_rows(work, value["rows"]) != value["sample_size_budget"]:
        raise ValueError("budget_drift")
    receipt = value["current_work_receipts"][0]
    counters = receipt["invocation_counts"]
    validation = value["validation_receipts"]
    valid_checks = (
        set(r["name"] for r in validation) == set(REQUIRED)
        and all(r["exit_code"] == 0 for r in validation)
        and value["owned_statement_coverage"].get("complete") is True
    )
    gates = dict(
        authority=bool(work["checks"]) and all(r["passed"] for r in work["checks"]),
        current_code_checks=valid_checks,
        complete_shard=value["sample_size_budget"]["completed"] == 300,
        current_model_custody=not validate_current_work_receipt(receipt)
        and counters["model_loads_completed"] == 1
        and counters["forward_calls_completed"] == value["sample_size_budget"]["completed"]
        and receipt["duration_s"] >= 2,
        native_resources=value.get("runtime_blocker") is None,
    )
    expected = int(all(gates.values()))
    verdict = (
        "positive"
        if expected
        else "blocked"
        if not gates["authority"] or not gates["complete_shard"] or not gates["native_resources"]
        else "disqualified"
    )
    if (
        {g["name"]: g["passed"] for g in value["acceptance_gates"]} != gates
        or type(value["logits_c_ready_score"]) is not int
        or value["logits_c_ready_score"] != expected
        or value["gate_policy"] != d.POLICY
        or value["verdict_class"] != verdict
        or value["honest_verdict"] != "complete_" + verdict + "_frozen_logits_c"
        or value["required_checks_passed"] != valid_checks
    ):
        raise ValueError("readiness_drift")
    return dict(passed=True, replay_passed=True)


recover = shared.recover


def main(argv: list[str] | None = None) -> int:
    """Keep model work, bounded qualification, health, and publication observable."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261202")
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--raw", type=Path)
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
    if args.worker:
        from carnot.inference.logits_shard_v822 import collect

        collect(json.loads(args.worker.read_bytes()), args.raw or args.worker.parent / "worker")
        return 0
    started = time.monotonic_ns()
    raw = ROOT / "results/raw" / NAME / "invocations" / str(started)
    raw.mkdir(parents=True)
    d.progress("authenticate_before")
    work = inspect(ROOT)
    work["code_config_hashes"] = [d.ref(ROOT / p) for p in [*OWNED, TEST]]
    work["binding"] = d.canonical_hash(
        dict(inputs=work["binding"], code=work["code_config_hashes"])
    )
    d.atomic_json(raw / "work.json", work)
    d.progress("authenticate_after")
    receipt = build_current_work_receipt(
        run_id=raw.name,
        owner_pid=os.getpid(),
        events=[],
        inference_substrate="precondition_refusal_no_model_work",
        inference_substrate_details=dict(generated_tokens=0),
        inference_substrate_class="blocked_no_run",
        execution_venue="host",
        started_monotonic_ns=started,
        ended_monotonic_ns=time.monotonic_ns(),
    )
    runtime: d.Json = dict(
        rows=[],
        blocker="authority_not_ready",
        current_work_receipt=receipt,
        preconditions_checked=[
            dict(resource="authenticated_upstream", available=False, receipt=work["checks"])
        ],
        phase_timings_s={},
        gpu_telemetry=[],
    )
    py, cli = str(ROOT / ".venv/bin/python"), str(ROOT / CLI)
    if work["checks"] and all(r["passed"] for r in work["checks"]):
        scrub = [
            "--unset=" + k
            for k in os.environ
            if k.startswith(("CUDA_", "GGML_CUDA_")) or k == "CUBLAS_WORKSPACE_CONFIG"
        ]
        command = [
            "env",
            *scrub,
            *(k + "=" + v for k, v in work["config"]["env_vars"].items()),
            py,
            "-u",
            cli,
            "--worker",
            str(raw / "work.json"),
            "--raw",
            str(raw / "worker"),
        ]
        d.progress("measurement_subprocess_before")
        measurement = run("measurement", command, raw / "logs", deadline=3300)
        d.atomic_json(raw / "measurement_receipt.json", measurement)
        d.progress("measurement_subprocess_after")
        runtime_path = raw / "worker/runtime.json"
        if runtime_path.is_file():
            runtime = json.loads(runtime_path.read_bytes())
        else:
            runtime["blocker"] = "worker_timeout_or_failure:" + str(measurement["exit_code"])
    if runtime["blocker"] is not None:
        runtime = recover(work, raw, runtime)
    runtime["phase_timings_s"]["authority_and_measurement_s"] = (
        time.monotonic_ns() - started
    ) / 1e9
    d.progress("owned_checks_before")
    began = time.monotonic()
    validation, coverage = qualify(raw / "validation")
    runtime["phase_timings_s"]["gating_checks_s"] = time.monotonic() - began
    d.progress("owned_checks_after")
    d.progress("repository_health_before")
    began = time.monotonic()
    health_receipt = run(
        "repository_health",
        [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
        raw / "health",
        deadline=300,
    )
    health = dict(
        ran=[health_receipt],
        passed=["repository_health"] if health_receipt["exit_code"] == 0 else [],
        failed=[] if health_receipt["exit_code"] == 0 else [health_receipt],
        timeouts=[health_receipt]
        if health_receipt.get("timed_out") or health_receipt["exit_code"] == -9
        else [],
        wall_time_s=health_receipt.get("duration_s"),
        affects_gate=False,
    )
    d.progress("repository_health_after")
    runtime["phase_timings_s"]["health_run_s"] = time.monotonic() - began
    value = build(work, runtime, validation, coverage, health, raw, args.date, started)

    def terminal(candidate: Path) -> d.Json:
        replay(candidate)
        checks = [
            run(name, command, raw / "terminal", deadline=120)
            for name, command in [
                ("adversarial", [py, "scripts/adversarial_verify.py", str(candidate)]),
                (
                    "strict_rows",
                    [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
                ),
                (
                    "cold_replay",
                    [
                        "env",
                        "--chdir=/tmp",
                        "--unset=PYTHONPATH",
                        py,
                        cli,
                        "--replay",
                        str(candidate),
                    ],
                ),
            ]
        ]
        return dict(passed=all(r["exit_code"] == 0 for r in checks), validation_receipts=checks)

    d.progress("publication_before")
    publish_primary(ROOT / "results" / (NAME + ".json"), value, terminal)
    d.progress("publication_after_" + value["honest_verdict"])
    return 0
