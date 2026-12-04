"""REQ-REPORT-9758-PUBLICATION-3: bound live work and publish authenticated costs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import threading
import time
from unittest.mock import patch

from carnot.reporting import complete_cost_v824 as d
from carnot.reporting import complete_cost_worker_v824 as worker
from carnot.reporting import lowdim_delayed_learning_v824 as qualification
from carnot.reporting.complete_cost_runner_v822 import invocations
from carnot.reporting.current_work_receipt import validate_current_work_receipt
from carnot.reporting.primary_publication import publish_primary
from carnot.reporting.ragtruth_admission_v824 import health_run
from carnot.reporting.ragtruth_cohort_runner_v824 import command


def qualify(raw: Path) -> tuple[list[d.Json], d.Json]:
    """Use existing check machinery with only this milestone's files and consumers."""
    with patch.multiple(qualification, OWNED=d.OWNED, TEST=d.TEST, ROOT=d.ROOT, SPEC=d.SPEC):
        return qualification.qualify(raw)


def build(
    work: d.Json,
    runtimes: list[d.Json],
    adaptation: d.Json,
    checks: list[d.Json],
    coverage: d.Json,
    health: d.Json,
    raw: Path,
    phases: d.Json,
    started: float,
) -> d.Json:
    """Keep raw tables in sidecars and reduce readiness solely from current checks."""
    rows = [row for runtime in runtimes for row in runtime["rows"]]
    summary = d.reduce_rows(work, rows)
    scores = d.gate_scores(work, rows, adaptation["rows"], checks, coverage)
    positive = scores["service_cost_ready_score"] == scores["adaptation_cost_ready_score"] == 1
    verdict = "positive" if positive else "null"
    for name, value in [("work", work), ("cost_rows", dict(rows=rows)), ("adaptation", adaptation)]:
        d.atomic_json(raw / (name + ".json"), value)
    receipts = [runtime["current_work_receipt"] for runtime in runtimes]
    counts = invocations(receipts)
    groups = []
    for boundary in ["cold_load", "warm_uncached", "cached_head_only"]:
        selected = [row for row in rows if row["boundary"] == boundary]
        clocks = [
            row["complete_clock_s"] for row in selected if row["complete_clock_s"] is not None
        ]
        groups.append(
            dict(
                unit_id=boundary,
                boundary=boundary,
                intended=len(selected),
                completed=sum(row["status"] == "completed" for row in selected),
                measured=len(clocks),
                wall_time_s=sum(clocks),
                mean_wall_time_s=sum(clocks) / len(clocks) if clocks else None,
            )
        )
    telemetry = [runtime["consensus_telemetry"] for runtime in runtimes]
    return d.seal(
        dict(
            experiment_id=9758,
            milestone="2026.12.824",
            task_id=d.TASK,
            run_date="20261203",
            duration_s=time.monotonic() - started,
            phase_timings_s=phases,
            phase_timing_basis="nondecreasing monotonic elapsed seconds from invocation start",
            task_classification="compute_bound",
            random_seed=d.SEED,
            MODEL_SPECS=d.v822.MODEL_SPECS,
            inference_substrate="live_Qwen_GGUF_teacher_forced_forward_and_CPU_durable_adaptation",
            inference_substrate_class="model_load_no_generation",
            requested_inference_substrate_class="model_load_no_generation",
            generated_tokens=0,
            verifier_is_oracle=False,
            concurrent_model_count=1,
            runner_identity=dict(
                pid=os.getpid(), python=platform.python_version(), host=platform.node(), cli=d.CLI
            ),
            gpu_telemetry=[g for runtime in runtimes for g in runtime["gpu_telemetry"]],
            gate_policy=d.POLICY,
            health_run=health,
            honest_verdict=f"complete_{verdict}_v824_complete_cost",
            verdict_class=verdict,
            **scores,
            execution_mode=work["execution_mode"],
            consensus_telemetry=dict(
                processes=telemetry,
                call_count=sum(t["call_count"] for t in telemetry),
                total_raw_forwards=sum(t["total_raw_forwards"] for t in telemetry),
                retries_caught=sum(t["retries_caught"] for t in telemetry),
            ),
            max_cross_process_prob_diff=summary["max_cross_process_prob_diff"],
            compared_probability_rows=summary["compared_probability_rows"],
            sample_size_budget=summary["budget"],
            original_TEST_qid_count=len({r["qid"] for r in work["panel"]}),
            cost_rows_reference=d.ref(raw / "cost_rows.json"),
            adaptation_cost_rows=adaptation["rows"],
            amdahl_target_requirements=[
                dict(
                    target_speedup=n,
                    minimum_accelerated_fraction=1 - 1 / n,
                    formula="1/(1-f)",
                    scope="infinite-speed necessary condition only",
                )
                for n in [10, 100]
            ],
            hardware_operation_rows=d.amdahl(rows),
            v824_monitoring_cost_and_hardware_leads=dict(
                measurement=adaptation["guard_bundle"],
                external_leads=[
                    dict(
                        name=n,
                        source_url=u,
                        verified_on="20261203",
                        operation_mapping=m,
                        local_speedup_claim=False,
                    )
                    for n, u, m in d.LEADS
                ],
                local_speedup_claim=False,
            ),
            optional_pad1024=dict(
                measured=False,
                reason="Deferred to preserve full required V822 panel and bounded GPU measurement budget; Exp9755/9756 upstream success is not a new raw-service timing.",
            ),
            rows=groups,
            per_unit_rows=groups,
            gate_check_summary=checks,
            owned_statement_coverage=coverage,
            current_work_receipts=receipts,
            model_invocation_counts=counts,
            current_llm_invocations=counts["current_llm_invocations"],
            source_references=[*work["sources"], *adaptation["source_references"]],
            code_references=[d.ref(d.ROOT / p) for p in [*d.OWNED, d.TEST, d.SPEC]],
            work_reference=d.ref(raw / "work.json"),
            adaptation_reference=d.ref(raw / "adaptation.json"),
            runtime_references=[runtime["runtime_reference"] for runtime in runtimes],
            qualified_runtime_config=work["config"],
            measurement_errors=[runtime["error"] for runtime in runtimes if runtime["error"]],
            preconditions_checked=[
                dict(
                    resource="authenticated_V822_operands_and_Exp9748_runtime",
                    available=all(c["passed"] for c in work["checks"]),
                )
            ],
            methodology="Full original V822 20-qid/60-sibling panel, 11 independent calibrated heads and warm/cached clocks across three fresh serial GPU1 processes. Exact Exp9748 runtime, reset plus native memory clear, no token generation. Nonoverlapping component clocks include all consensus retries. Durable TRAIN100/CAL50 replay costs and descriptive released-outcome conformal bundle. No new held-out efficacy or local hardware speedup claim.",
        )
    )


def replay(path: Path) -> d.Json:
    """Authenticate retained bytes and reject rehashed changes to computed headlines."""
    value = json.loads(path.read_bytes())
    if d.seal(dict(value))["reproducibility_checksum"] != value["reproducibility_checksum"]:
        raise ValueError("primary_checksum_drift")
    for reference in [*value["source_references"], *value["code_references"]]:
        if d.sha256_file(Path(reference["path"])) != reference["sha256"]:
            raise ValueError("source_or_code_drift")
    work = d.read(value["work_reference"])
    rows = d.read(value["cost_rows_reference"])["rows"]
    adaptation = d.read(value["adaptation_reference"])
    for reference in value["runtime_references"]:
        runtime = d.read(reference)
        if validate_current_work_receipt(runtime["current_work_receipt"]):
            raise ValueError("current_work_receipt_drift")
    summary = d.reduce_rows(work, rows)
    scores = d.gate_scores(
        work,
        rows,
        adaptation["rows"],
        value["gate_check_summary"],
        value["owned_statement_coverage"],
    )
    expected = dict(
        scores,
        max_cross_process_prob_diff=summary["max_cross_process_prob_diff"],
        sample_size_budget=summary["budget"],
        hardware_operation_rows=d.amdahl(rows),
    )
    verdict = (
        "positive"
        if scores["service_cost_ready_score"] == scores["adaptation_cost_ready_score"] == 1
        else "null"
    )
    expected.update(honest_verdict=f"complete_{verdict}_v824_complete_cost", verdict_class=verdict)
    if (
        any(value[key] != actual for key, actual in expected.items())
        or value["health_run"]["affects_gate"] is not False
    ):
        raise ValueError("reduction_drift")
    return dict(passed=True, replay_passed=True)


def heartbeat(stop: threading.Event) -> None:
    """Even a native model load emits progress while its calling thread is busy."""
    while not stop.wait(60):
        d.progress("heartbeat")


def main(argv: list[str] | None = None) -> int:
    """Run owned gates, then one bounded health run, before the atomic publication."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261203")
    parser.add_argument("--output", type=Path, default=d.ROOT / "results" / (d.NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--process", type=int, default=0)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        print(json.dumps(replay(args.replay)), flush=True)
        return 0
    if args.date != "20261203":
        parser.error("date must be 20261203")
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop,), daemon=True)
    thread.start()
    try:
        if args.worker:
            worker.measure(json.loads(args.worker.read_bytes()), args.raw, args.process)
            return 0
        started = time.monotonic()
        raw = args.resume or args.raw or args.output.parent / "raw" / d.NAME / str(time.time_ns())
        d.progress("authentication_before")
        work = d.inspect(d.ROOT)
        if args.resume:
            prior = json.loads((raw / "request.json").read_bytes())
            work["live_deadline"] = prior["live_deadline"]
            started = prior["live_deadline"] - 3200
        phases = {"01_authentication_complete": time.monotonic() - started}
        d.progress("authentication_after live_measurement_before")
        live_started = time.monotonic()
        if not args.resume:
            work["live_deadline"] = live_started + 3200
        request = raw / "request.json"
        d.atomic_json(request, work)
        runtimes = []
        py = str(d.ROOT / ".venv/bin/python")
        for i in range(3):
            process_raw = raw / f"process_{i}"
            if args.resume and (process_raw / "runtime.json").exists():
                runtime = json.loads((process_raw / "runtime.json").read_bytes())
                runtime["runtime_reference"] = d.ref(process_raw / "runtime.json")
                runtimes.append(runtime)
                d.progress(f"process_{i}_retained_complete_measurement")
                continue
            environment = [
                "env",
                *[
                    "--unset=" + k
                    for k in os.environ
                    if k.startswith(("CUDA_", "GGML_CUDA_")) or k == "CUBLAS_WORKSPACE_CONFIG"
                ],
                *[k + "=" + v for k, v in work["config"]["env_vars"].items()],
            ]
            receipt = command(
                f"process_{i}",
                [
                    *environment,
                    py,
                    "-u",
                    str(d.ROOT / d.CLI),
                    "--worker",
                    str(request),
                    "--raw",
                    str(process_raw),
                    "--process",
                    str(i),
                ],
                raw / "live_logs",
                max(0.001, work["live_deadline"] - time.monotonic() + 10),
            )
            runtime = json.loads((process_raw / "runtime.json").read_bytes())
            runtime["runtime_reference"] = d.ref(process_raw / "runtime.json")
            runtime["subprocess_receipt"] = receipt
            runtimes.append(runtime)
        phases["02_live_measurement_complete"] = time.monotonic() - started
        live_elapsed = time.monotonic() - (work["live_deadline"] - 3200)
        d.progress("live_measurement_after adaptation_benchmark_before")
        adaptation = worker.adapt(d.ROOT, raw / "adaptation")
        phases["03_adaptation_complete"] = time.monotonic() - started
        d.progress("adaptation_benchmark_after owned_checks_before")
        checks, coverage = qualify(raw / "checks")
        phases["04_owned_checks_complete"] = time.monotonic() - started
        candidate = raw / "candidate.json"
        preliminary = build(
            work,
            runtimes,
            adaptation,
            checks,
            coverage,
            dict(affects_gate=False),
            raw,
            phases,
            started,
        )
        preliminary["live_measurement_wall_time_s"] = live_elapsed
        d.atomic_json(candidate, d.seal(preliminary))
        replay(candidate)
        checks.append(dict(name="cold_replay", passed=True))
        for name, arguments in [
            ("adversarial", ["scripts/adversarial_verify.py", str(candidate), "--json"]),
            ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
        ]:
            checks.append(command(name, [py, *arguments], raw / "artifact_checks", 180))
        phases["05_artifact_checks_complete"] = time.monotonic() - started
        d.progress("owned_checks_after health_run_before")
        health = health_run(raw / "health")
        phases["06_health_run_complete"] = time.monotonic() - started
        d.progress("health_run_after publication_before")
        value = build(work, runtimes, adaptation, checks, coverage, health, raw, phases, started)
        value["live_measurement_wall_time_s"] = preliminary["live_measurement_wall_time_s"]
        publish_primary(args.output, d.seal(value), replay)
        d.progress("publication_after " + value["honest_verdict"])
        return 0
    finally:
        stop.set()
        thread.join(timeout=1)
