"""REQ-REPORT-9726-PUBLICATION: qualify owned code and publish exact frozen rows.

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
from carnot.reporting.current_work_receipt import (
    build_current_work_receipt,
    validate_current_work_receipt,
)
from carnot.reporting.primary_publication import publish_primary
from carnot.reporting.qwen35_single_pass_parity_9687 import run

REQUIRED = ["owned_tests", "ruff_check", "ruff_format", "mypy", "spec_coverage", "owned_coverage"]


def qualify(raw: Path) -> tuple[list[d.Json], d.Json]:
    """Run every test importing owned modules, including outside-checkout CLI children."""
    raw.mkdir(parents=True, exist_ok=True)
    tests = sorted(
        {
            d.TEST,
            *(
                str(p.relative_to(d.ROOT))
                for p in (d.ROOT / "tests/python").rglob("test_*.py")
                if "logits_shard_v822" in p.read_text()
                or "logits_shard_runner_v822" in p.read_text()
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
    """Recompute counts and fixed gates from authenticated independent answer slots."""
    rows = runtime["rows"]
    checks = list(work["checks"])
    if runtime.get("blocker") is not None:
        checks.append(d.operand(raw, "native_resource_failure", None, runtime["blocker"]))
    try:
        budget = d.verify_rows(work, rows)
        replayed = True
    except (OSError, ValueError, KeyError) as error:
        replayed = False
        budget = dict(
            intended=300,
            attempted=0,
            completed=0,
            failed=0,
            censored=300,
            effective_independent_groups=0,
        )
        checks.append(d.operand(raw, "row_replay", True, str(error)))
    valid_checks = (
        set(r["name"] for r in validation) == set(REQUIRED)
        and all(r["exit_code"] == 0 for r in validation)
        and coverage.get("complete") is True
    )
    receipt = runtime["current_work_receipt"]
    counters = receipt["invocation_counts"]
    custody = (
        not validate_current_work_receipt(receipt)
        and counters["model_loads_completed"] == 1
        and counters["forward_calls_completed"] == budget["completed"]
        and receipt["duration_s"] >= 2
    )
    gates = dict(
        authority=bool(work["checks"]) and all(r["passed"] for r in work["checks"]),
        current_code_checks=valid_checks,
        complete_shard=replayed and budget["completed"] == 300,
        current_model_custody=custody,
        native_resources=runtime.get("blocker") is None,
    )
    ready = int(all(gates.values()))
    verdict = (
        "positive"
        if ready
        else "blocked"
        if not gates["authority"] or not gates["complete_shard"] or not gates["native_resources"]
        else "disqualified"
    )
    feature_path = raw / "feature_shard.json"
    d.atomic_json(
        feature_path,
        dict(binding=work["binding"], rows=rows, role_roster_hash=d.canonical_hash(work["roster"])),
    )
    work_path = raw / "work.json"
    d.atomic_json(work_path, work)
    references = [r["statistics_reference"] for r in rows if r["status"] == "completed"]
    raw_vectors = [d.read(r)["raw_vectors"] for r in references if d.read(r)["raw_vectors"]]
    counts = dict(
        counters, current_llm_invocations=counters["model_loads_attempted"], generated_tokens=0
    )
    return dict(
        experiment_id=9726,
        task_id="exp9726-logits-a",
        milestone="2026.12.822",
        run_date=date,
        gate_policy=d.POLICY,
        honest_verdict="complete_" + verdict + "_frozen_logits_a",
        verdict_class=verdict,
        logits_a_ready_score=ready,
        gate_check_summary=checks,
        preconditions_checked=runtime["preconditions_checked"],
        rows=rows,
        sample_size_budget=budget,
        verifier_is_oracle=False,
        claim_scope=dict(
            exposure_scope="exposed_development_human_panel",
            independent_generalization_score=0,
            allowed_claims=["frozen Qwen teacher-forced shard statistics"]
            if ready
            else ["terminal refusal or incomplete shard"],
        ),
        independent_generalization_score=0,
        MODEL_SPECS=d.MODEL_SPECS,
        model_invocation_status="attempted" if counters["model_loads_attempted"] else "not_invoked",
        requested_inference_substrate_class="model_load_no_generation",
        inference_substrate_class=receipt["inference_substrate_class"],
        inference_substrate=receipt["inference_substrate"],
        model_invocation_counts=counts,
        generated_tokens=0,
        current_llm_invocations=counts["current_llm_invocations"],
        duration_s=(time.monotonic_ns() - started) / 1e9,
        random_seed=d.SEED,
        reproducibility_checksum=work["binding"],
        source_references=work["sources"],
        code_config_hashes=work["code_config_hashes"],
        current_work_receipts=[receipt],
        validation_receipts=validation,
        required_checks_passed=bool(valid_checks),
        acceptance_gates=[
            dict(
                name=k,
                passed=v,
                principle="Readiness requires authenticated complete current work and every owned check.",
            )
            for k, v in gates.items()
        ],
        feature_shard_reference=d.ref(feature_path),
        raw_vector_reference=raw_vectors,
        checkpoint_reference=d.ref(raw / "worker/checkpoint.json"),
        work_reference=d.ref(work_path),
        health_run=health,
        qualified_runtime_config=work["config"],
        pad_token_id=runtime.get("pad_token_id"),
        phase_timings_s=runtime["phase_timings_s"],
        gpu_telemetry=runtime["gpu_telemetry"],
        runtime_blocker=runtime.get("blocker"),
        concurrent_model_count=1,
        runner_identity=dict(
            pid=os.getpid(), python=platform.python_version(), host=platform.node(), owned_cli=d.CLI
        ),
        owned_statement_coverage=coverage,
        flagged_adversarial=False,
        field_principles=dict(
            gate_policy="Every readiness artifact declares its governing policy.",
            health_run="Historical failures and timeouts never affect the gate.",
            rows="The intended qid is the independent unit.",
            model_invocation_counts="Only current operation-specific events certify inference.",
            duration_s="Measured elapsed time; no timing threshold except substrate fabrication floor.",
            claim_scope="Exposed development provides no independent generalization evidence.",
            honest_verdict="Terminal prefixes agree with their verdict class.",
            verdict_class="External absence and failed gates are terminal blocked outcomes.",
            gate_check_summary="Missing evidence is distinct from an observed zero.",
            preconditions_checked="Unavailable resources cannot produce invented measurements.",
            sample_size_budget="Siblings do not multiply independent sample size.",
            verifier_is_oracle="Executable truth is not an independent verifier win.",
            MODEL_SPECS="An upstream model reference is not current model work.",
            inference_substrate_class="A refused run differs from an attempted model load.",
            inference_substrate="Teacher-forced forward work generates no tokens.",
            random_seed="The seed is fixed before outcomes.",
            reproducibility_checksum="Changed inputs and code cannot resume original evidence.",
            source_references="Original producers retain their authority and byte identity.",
            code_config_hashes="Validation qualifies the executed revision.",
            current_work_receipts="Only owned operation events certify current work.",
            validation_receipts="Exact commands and hashed logs establish qualification.",
            required_checks_passed="Every affected current-code check must execute and pass.",
            acceptance_gates="Fixed conditions cannot select favorable outcomes.",
            logits_a_ready_score="An incomplete shard cannot authorize a smaller corpus.",
            feature_shard_reference="Features trace to frozen model work and original roles.",
            raw_vector_reference="Retained full vectors permit independent formula checks.",
            checkpoint_reference="Resume cannot duplicate or replace completed evidence.",
        ),
    )


def replay(path: Path) -> d.Json:
    """Cold readers authenticate sources and recompute claims before trusting readiness."""
    value = json.loads(path.read_bytes())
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
        or type(value["logits_a_ready_score"]) is not int
        or value["logits_a_ready_score"] != expected
        or value["gate_policy"] != d.POLICY
        or value["verdict_class"] != verdict
        or value["honest_verdict"] != "complete_" + verdict + "_frozen_logits_a"
        or value["required_checks_passed"] != valid_checks
    ):
        raise ValueError("readiness_drift")
    return dict(passed=True, replay_passed=True)


def recover(work: d.Json, raw: Path, runtime: d.Json) -> d.Json:
    """A killed worker retains saved calls and every intended censored slot."""
    checkpoint = raw / "worker/checkpoint.json"
    rows = d.resume(work, checkpoint.parent) if checkpoint.is_file() else runtime["rows"]
    retained = {r["unit_id"]: r for r in rows}
    runtime["rows"] = []
    for original in work["roster"]:
        row = dict(
            {k: original[k] for k in ["unit_id", "qid", "sibling", "role", "group_id"]},
            arm="frozen_qwen_teacher_forced",
            condition="not_run",
            seed=d.SEED,
            status="censored",
            censor_reason=runtime["blocker"],
            exclusion_reason=None,
            absolute_metric=0,
            numerator=0,
            denominator=1,
            token_count=0,
            features=None,
        )
        runtime["rows"].append(retained.get(original["unit_id"], row))
    path = raw / "worker/events.json"
    if path.is_file():
        events = json.loads(path.read_bytes())["events"]
        terminal = {e["call_id"] for e in events if e["state"] != "attempted"}
        ended = time.monotonic_ns()
        events.extend(
            dict(e, state="cancelled", monotonic_ns=ended)
            for e in list(events)
            if e["state"] == "attempted" and e["call_id"] not in terminal
        )
        if events:
            runtime["current_work_receipt"] = build_current_work_receipt(
                run_id=events[0]["run_id"],
                owner_pid=events[0]["owner_pid"],
                events=events,
                inference_substrate="supervised_teacher_forced_worker_terminated",
                inference_substrate_details=dict(
                    generated_tokens=0, recovery_reason=runtime["blocker"]
                ),
                inference_substrate_class="model_load_no_generation",
                execution_venue="host",
                started_monotonic_ns=events[0]["monotonic_ns"],
                ended_monotonic_ns=ended,
            )
        d.atomic_json(raw / "recovered_events.json", dict(events=events))
    return runtime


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
    raw = d.ROOT / "results/raw" / d.NAME / "invocations" / str(started)
    raw.mkdir(parents=True)
    d.progress("authenticate_before")
    work = d.inspect(d.ROOT)
    work["code_config_hashes"] = [d.ref(d.ROOT / p) for p in [*d.OWNED, d.TEST]]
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
    py, cli = str(d.ROOT / ".venv/bin/python"), str(d.ROOT / d.CLI)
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
        [str(d.ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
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
    publish_primary(d.ROOT / "results" / (d.NAME + ".json"), value, terminal)
    d.progress("publication_after_" + value["honest_verdict"])
    return 0
