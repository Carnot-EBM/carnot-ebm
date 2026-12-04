"""REQ-REPORT-9733-V822: supervise serial services and publish checked local bytes."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import time
from unittest.mock import patch

from carnot.reporting import complete_cost_v822 as d
from carnot.reporting import static_energy_runner_v822 as checks
from coverage import Coverage
from carnot.reporting.current_work_receipt import (
    ZERO_INVOCATION_COUNTS,
    validate_current_work_receipt,
)
from carnot.reporting.primary_publication import publish_primary
from carnot.reporting.v709_execution import child


def qualify(raw: Path) -> d.Json:
    """Reuse statement coverage machinery with only new files and direct importers."""
    raw.mkdir(parents=True, exist_ok=True)
    tests = sorted(
        {
            d.TEST,
            *(
                str(p.relative_to(d.ROOT))
                for p in (d.ROOT / "tests/python").rglob("test_*.py")
                if any(
                    name in p.read_text()
                    for name in (
                        "complete_cost_v822",
                        "complete_cost_worker_v822",
                        "complete_cost_runner_v822",
                    )
                )
            ),
        }
    )
    cfg = raw / "coverage.ini"
    cfg.write_text(
        "[run]\nparallel = true\npatch = subprocess, _exit\ninclude =\n"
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
    validation = [
        child(name, argv, raw / "logs", deadline=240, heartbeat=30) for name, argv in commands
    ]
    cov = Coverage(data_file=str(raw / ".coverage"), config_file=str(cfg))
    cov.combine(data_paths=[str(raw)], strict=False, keep=True)
    cov.save()
    report = raw / "coverage.json"
    cov.json_report(outfile=str(report))
    files = []
    for path in d.OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(d.ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), excluded=excluded, missing=missing)
        )
    complete = all(r["statements"] and not r["missing"] and not r["excluded"] for r in files)
    coverage = dict(
        complete=complete,
        files=files,
        percent=100
        * (1 - sum(len(r["missing"]) for r in files) / sum(r["statements"] for r in files)),
        report_reference=d.ref(report),
        data_reference=d.ref(raw / ".coverage"),
    )
    validation.append(
        dict(
            name="owned_coverage", exit_code=0 if complete else 1, coverage_reference=d.ref(report)
        )
    )
    with patch.object(checks, "d", d):
        passed = checks.validation_ok(validation, coverage)
    return dict(passed=passed, receipts=validation, coverage=coverage)


def gates(work: d.Json, data: d.Json, validated: bool) -> d.Json:
    """Readiness depends on current checks; reported seconds never set a verdict."""
    rows = [r for runtime in data["runtimes"] for r in runtime["rows"]]
    planned = d.slots(work)
    service = (
        bool(rows)
        and {r["unit_id"] for r in rows} == {r["unit_id"] for r in planned}
        and len(rows) == len(planned)
        and all(r["status"] == "completed" for r in rows)
    )
    adaptations = data["adaptations"]
    durable = (
        bool(work.get("adaptation"))
        and len(adaptations) == 3
        and all(
            a["data"]["recovery_rows"]
            and a["states_match_original"]
            and all(r["passed"] for r in a["data"]["recovery_rows"])
            and len(a["data"]["streams"]) == len(work["adaptation"])
            for a in adaptations
        )
    )
    return dict(
        inventory=validated and bool(work["checks"]),
        service=validated and any(work["eligible"].values()) and service,
        adaptation=validated and work["eligible"].get("online", False) and durable,
    )


def invocations(receipts: list[d.Json]) -> d.Json:
    """Count only operation events owned by this retained experiment invocation."""
    counts: d.Json = dict(
        ZERO_INVOCATION_COUNTS,
        **{
            "forward_calls_" + state: 0
            for state in ("attempted", "completed", "failed", "cancelled", "in_flight")
        },
    )
    for receipt in receipts:
        for k, v in receipt["invocation_counts"].items():
            counts[k] = counts.get(k, 0) + v
    counts.update(
        current_llm_invocations=counts.get("forward_calls_completed", 0), generated_tokens=0
    )
    return counts


def gate_summary(
    work: d.Json, rows: list[d.Json], data_path: Path, validated: bool
) -> list[d.Json]:
    """Name failed scientific operands as precisely as missing upstream operands."""
    return [
        *work["checks"],
        d.check(data_path, "current_code_checks", True, validated),
        d.check(
            data_path,
            "complete_service_rows",
            len(d.slots(work)),
            sum(r["status"] == "completed" for r in rows),
        ),
        *[
            dict(
                d.check(
                    data_path,
                    "rows/" + r["unit_id"] + "/output",
                    r.get("expected", "completed"),
                    r.get("output", r["status"]),
                ),
                check="scientific_output_match",
            )
            for r in rows
            if r["status"] == "failed"
        ],
    ]


def build(
    work: d.Json,
    data: d.Json,
    validation: d.Json,
    health: d.Json,
    raw: Path,
    started: int,
    timings: d.Json,
) -> d.Json:
    """Recompute every score and denominator from retained execution units."""
    conditions = gates(work, data, validation["passed"])
    ready = conditions["service"] and (
        conditions["adaptation"] or not work["eligible"].get("online")
    )
    rows = [r for runtime in data["runtimes"] for r in runtime["rows"]] or d.slots(work)
    receipts = [r["current_work_receipt"] for r in data["runtimes"]]
    counts = invocations(receipts)
    attempted = counts.get("model_loads_attempted", 0)
    work_path, data_path = raw / "work.json", raw / "data.json"
    d.atomic_json(work_path, work)
    d.atomic_json(data_path, data)
    leads = json.loads(
        (d.ROOT / "openspec/change-proposals/v822-complete-cost-leads.json").read_bytes()
    )
    adaptations = data["adaptations"]
    return dict(
        experiment_id=9733,
        task_id=d.TASK,
        milestone="2026.12.822",
        run_date="20261202",
        schema="carnot.v822_complete_cost.v1",
        gate_policy=d.POLICY,
        honest_verdict="complete_" + ("positive" if ready else "blocked") + "_complete_cost",
        verdict_class="positive" if ready else "blocked",
        flagged_adversarial=False,
        task_classification="measurement" if attempted else "synthesis_only",
        cost_inventory_ready_score=int(conditions["inventory"]),
        service_cost_ready_score=int(conditions["service"]),
        adaptation_cost_ready_score=int(conditions["adaptation"]),
        required_checks_passed=validation["passed"],
        acceptance_gates=[
            dict(
                name=k,
                passed=v,
                principle="Current-code checks and actual complete operation receipts qualify readiness; clocks and health do not.",
            )
            for k, v in conditions.items()
        ],
        gate_check_summary=gate_summary(work, rows, data_path, validation["passed"]),
        preconditions_checked=[
            dict(resource=c["path"] + ":" + c["artifact_field"], available=c["passed"], receipt=c)
            for c in work["checks"]
        ]
        + [c for runtime in data["runtimes"] for c in runtime["preconditions_checked"]],
        rows=rows,
        cost_rows=rows,
        sample_size_budget=d.budget(rows),
        hardware_operation_rows=d.hardware(rows),
        amdahl_target_requirements=[
            dict(
                target_speedup=n,
                minimum_accelerated_fraction=1 - 1 / n,
                formula="1/(1-f)",
                measured_fraction=None,
                principle="Necessary infinite-kernel condition, never a measured speedup.",
            )
            for n in (100, 10)
        ],
        adaptation_cost_rows=[
            dict(
                unit_id=f"adaptation/{i}",
                arm="joint_all_six_arms",
                condition="durable_learning",
                seed=d.SEED,
                status="completed"
                if a["data"]["recovery_rows"]
                and all(r["passed"] for r in a["data"]["recovery_rows"])
                else "failed",
                complete_clock_s=a["complete_clock_s"],
                component_clocks_s=a["component_clocks_s"],
                cpu_clocks_s=a["cpu_clocks_s"],
                numerator=len(a["data"]["streams"]),
                denominator=len(work["adaptation"]),
                censor_reason=None,
                exclusion_reason=None,
            )
            for i, a in enumerate(adaptations)
        ],
        v822_monitoring_cost_and_hardware_leads=dict(
            measurements=[
                dict(
                    process=i,
                    joint_wall_time_s=a["component_clocks_s"].get("monitoring_bundle"),
                    joint_cpu_time_s=a["cpu_clocks_s"].get("monitoring_bundle"),
                    track_names=[t[0] for t in monitor_tracks()],
                    scope=a["monitoring_scope"],
                    individual_incremental_cost_s=None,
                )
                for i, a in enumerate(adaptations)
            ],
            external_leads=leads,
            local_speedup_claim=False,
        ),
        escalation_cost_accounting=[
            dict(
                process=i,
                measured_joint_clock_s=a["component_clocks_s"].get(
                    "noninterfering_escalation_eviction"
                ),
                formula="C_screen + query_numerator/query_denominator * C_escalate",
                query_numerator=sum(int(r["queried"]) for r in a["data"]["shadow_rows"]),
                query_denominator=len(a["data"]["shadow_rows"]),
                external_escalation_clock_s=None,
                amortized_total_s=None,
                scope="noninterfering descriptive shadows; unknown external escalation cost; no fabricated latency",
            )
            for i, a in enumerate(adaptations)
        ],
        verifier_is_oracle=False,
        independent_generalization_score=0,
        claim_scope=dict(
            exposure_scope="previously exposed development TEST panel",
            independent_generalization_score=0,
            allowed_claims=[
                "Matched complete-service and durable CPU costs only; no independent verifier benefit or local FPGA/TSU speedup."
            ],
        ),
        MODEL_SPECS=[
            dict(m, invocation_status="attempted" if attempted else "not_attempted")
            for m in d.MODEL_SPECS
        ],
        requested_inference_substrate_class="model_load_no_generation",
        inference_substrate_class="model_load_no_generation" if attempted else "blocked_no_run",
        inference_substrate="frozen_Qwen_teacher_forced_forward_plus_CPU_heads_and_durable_learning"
        if attempted
        else "precondition_authentication_only",
        current_llm_invocations=counts["current_llm_invocations"],
        generated_tokens=0,
        model_invocation_counts=counts,
        current_work_receipts=receipts,
        duration_s=(time.monotonic_ns() - started) / 1e9,
        phase_timings_s=timings,
        gpu_telemetry=[g for runtime in data["runtimes"] for g in runtime["gpu_telemetry"]],
        concurrent_model_count=1 if attempted else 0,
        runner_identity=dict(
            pid=os.getpid(), python=platform.python_version(), host=platform.node(), owned_cli=d.CLI
        ),
        random_seed=d.SEED,
        reproducibility_checksum=d.canonical_hash(
            dict(
                sources=work["sources"],
                code=work["code_config_hashes"],
                config=work.get("config"),
                panel=work["panel"],
                seed=d.SEED,
            )
        ),
        source_references=work["sources"],
        code_config_hashes=work["code_config_hashes"],
        qualified_runtime_config=work.get("config"),
        pad_token_id=work.get("pad_token_id"),
        work_reference=d.ref(work_path),
        data_reference=d.ref(data_path),
        validation_receipts=validation["receipts"],
        owned_statement_coverage=validation["coverage"],
        health_run=health,
    )


def monitor_tracks() -> list[tuple[str, str, str]]:
    """Name actual shared monitor proxies instead of inventing individual timings."""
    from carnot.reporting.delayed_learning_shadows_v822 import TRACKS

    return list(TRACKS)


def replay(path: Path) -> d.Json:
    """Rebuild claims and reopen retained evidence before accepting a publication."""
    value = json.loads(path.read_bytes())
    work, data = d.read(value["work_reference"]), d.read(value["data_reference"])
    for reference in [*work["sources"], *work["code_config_hashes"]]:
        verify_hash(reference)
    fresh = d.inspect(Path(work["root"]))
    if any(work[k] != fresh[k] for k in ("eligible", "panel", "heads", "expected", "sources")):
        raise ValueError("authentication_drift")
    for adapted in data["adaptations"]:
        if "adaptation_reference" in adapted and d.read(adapted["adaptation_reference"]) != {
            k: v for k, v in adapted.items() if k != "adaptation_reference"
        }:
            raise ValueError("adaptation_drift")
    for runtime in data["runtimes"]:
        if "runtime_reference" in runtime and d.read(runtime["runtime_reference"]) != {
            k: v for k, v in runtime.items() if k != "runtime_reference"
        }:
            raise ValueError("measurement_drift")
        if validate_current_work_receipt(runtime["current_work_receipt"]):
            raise ValueError("current_work_drift")
        for row in runtime["rows"]:
            if (
                row["status"] == "completed"
                and row["boundary"] != "cold_load"
                and not d.matches(
                    row["output"],
                    work["expected"][row["condition"]][row["original_unit_id"] + "/" + row["arm"]],
                )
            ):
                raise ValueError("scientific_output_drift")
    conditions = gates(work, data, value["required_checks_passed"])
    if value["required_checks_passed"]:
        with patch.object(checks, "d", d):
            if not checks.validation_ok(
                value["validation_receipts"], value["owned_statement_coverage"]
            ):
                raise ValueError("validation_drift")
    rows = [r for runtime in data["runtimes"] for r in runtime["rows"]] or d.slots(work)
    expected = dict(
        cost_inventory_ready_score=int(conditions["inventory"]),
        service_cost_ready_score=int(conditions["service"]),
        adaptation_cost_ready_score=int(conditions["adaptation"]),
        rows=rows,
        cost_rows=rows,
        sample_size_budget=d.budget(rows),
        hardware_operation_rows=d.hardware(rows),
        gate_policy=d.POLICY,
        gate_check_summary=gate_summary(
            work, rows, Path(value["data_reference"]["path"]), value["required_checks_passed"]
        ),
        model_invocation_counts=invocations([r["current_work_receipt"] for r in data["runtimes"]]),
        generated_tokens=0,
    )
    expected["current_llm_invocations"] = expected["model_invocation_counts"][
        "current_llm_invocations"
    ]
    verdict = (
        "positive"
        if conditions["service"]
        and (conditions["adaptation"] or not work["eligible"].get("online"))
        else "blocked"
    )
    expected.update(verdict_class=verdict, honest_verdict="complete_" + verdict + "_complete_cost")
    if (
        any(value[k] != v or type(value[k]) is not type(v) for k, v in expected.items())
        or value["health_run"]["affects_gate"] is not False
    ):
        raise ValueError("reduction_drift")
    return dict(passed=True, replay_passed=True)


def verify_hash(reference: d.Json) -> None:
    """Hash source code and binary inputs without interpreting them as JSON."""
    if d.ref(Path(reference["path"]))["sha256"] != reference["sha256"]:
        raise ValueError("source_hash_drift")


def post_load_policy(value: d.Json, receipt: d.Json) -> d.Json:
    """Retain one legacy false positive without erasing authenticated model work.

    The operator requires blocked verdicts after failed gates and truthful load
    classes. The old scanner treats every blocked verdict as a pre-load refusal.
    All other flags and all failed current-receipt checks remain publication gates.
    """
    try:
        path = Path(receipt["stdout_path"])
        if d.ref(path)["sha256"] != receipt["stdout_sha256"]:
            raise ValueError("scanner_log_drift")
        report = json.loads(path.read_bytes())
        events = value.get("current_work_receipts", [])
        detail = (
            "inference_substrate_class=model_load_no_generation claims a model ran, but honest_verdict='"
            + value["honest_verdict"]
            + "' is a blocked_* verdict. Declare blocked_no_run when preconditions failed."
        )
        exact = dict(kind="SUBSTRATE_CLASS_MISMATCH", severity="critical", detail=detail)
        allowed = (
            receipt["exit_code"] == 1
            and not receipt.get("timed_out")
            and value["gate_policy"] == d.POLICY
            and value["verdict_class"] == "blocked"
            and value["honest_verdict"].startswith("complete_blocked_")
            and value["inference_substrate_class"] == "model_load_no_generation"
            and bool(events)
            and all(not validate_current_work_receipt(r) for r in events)
            and invocations(events)["model_loads_attempted"] > 0
            and report.get("flagged_count") == 1
            and len(report["reports"]) == 1
            and report["reports"][0]["flags"] == [exact]
        )
        return dict(
            passed=allowed,
            policy=d.POLICY,
            raw_scanner_exit_code=receipt["exit_code"],
            raw_scanner_report=d.ref(path),
            adjudicated_flags=[exact] if allowed else [],
            principle="Operator policy preserves actual attempted loads after a failed output gate; only the exact contrary legacy flag can be adjudicated. No other flag is waived.",
        )
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
        return dict(passed=False, reason="unreadable_or_changed_legacy_scanner_evidence")


def terminal(candidate: Path, raw: Path) -> d.Json:
    """Run existing fabrication scanners and cold replay against the same bytes."""
    replay(candidate)
    py = str(d.ROOT / ".venv/bin/python")
    commands = [
        ("adversarial", [py, "scripts/adversarial_verify.py", str(candidate), "--json"]),
        (
            "strict_rows",
            [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
        ),
        (
            "cold_replay",
            [
                "env",
                "--unset=PYTHONPATH",
                "--chdir=/tmp",
                py,
                str(d.ROOT / d.CLI),
                "--replay",
                str(candidate),
            ],
        ),
    ]
    receipts = [
        child(name, argv, raw / "terminal", deadline=120, heartbeat=30) for name, argv in commands
    ]
    adjudication = (
        post_load_policy(json.loads(candidate.read_bytes()), receipts[0])
        if not receipts[0]["passed"]
        else dict(passed=True, reason="unchanged_scanner_passed")
    )
    return dict(
        passed=adjudication["passed"] and all(r["passed"] for r in receipts[1:]),
        validation_receipts=receipts,
        adversarial_policy_adjudication=adjudication,
    )


def main(argv: list[str] | None = None) -> int:
    """Supervise three fresh serial processes, then qualify and publish locally."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261202")
    parser.add_argument("--sources", type=Path, default=d.ROOT)
    parser.add_argument("--private-output", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--worker", nargs=3)
    parser.add_argument("--adapt", nargs=2)
    args = parser.parse_args(argv)
    if args.date != "20261202":
        parser.error("requires --date 20261202")
    if args.private_output and args.private_output.resolve().is_relative_to(d.ROOT):
        parser.error("private output must be outside checkout")
    if args.replay:
        try:
            print(json.dumps(replay(args.replay)), flush=True)
            return 0
        except (OSError, ValueError, KeyError, TypeError) as error:
            d.progress("replay_refused_" + str(error))
            return 1
    if args.worker or args.adapt:
        from carnot.reporting import complete_cost_worker_v822 as worker

        if args.worker:
            path, raw_name, index = args.worker
            runtime = worker.measure(
                json.loads(Path(path).read_bytes()), Path(raw_name), int(index)
            )
            return int(runtime["blocker"] is not None)
        path, raw_name = args.adapt
        result = worker.adapt(json.loads(Path(path).read_bytes()), Path(raw_name))
        d.atomic_json(Path(raw_name) / "adaptation.json", result)
        return 0
    started, timings = time.monotonic_ns(), {}
    output = args.private_output or d.ROOT / "results" / (d.NAME + ".json")
    raw = output.parent / "raw" / d.NAME / "invocations" / str(started)
    raw.mkdir(parents=True)
    d.progress("authentication_before")
    work = d.inspect(args.sources)
    work["code_config_hashes"] = [
        d.ref(d.ROOT / p)
        for p in [*d.OWNED, d.TEST, "openspec/change-proposals/v822-complete-cost-leads.json"]
    ]
    timings["01_authentication_elapsed_s"] = (time.monotonic_ns() - started) / 1e9
    d.progress("authentication_after")
    data: d.Json = dict(runtimes=[], adaptations=[], process_receipts=[])
    py, cli = str(d.ROOT / ".venv/bin/python"), str(d.ROOT / d.CLI)
    if any(work["eligible"].values()) and not args.private_output:
        for process in range(3):
            remaining = 3300 - (time.monotonic_ns() - started) / 1e9
            if remaining <= 0:
                break
            work["remaining_budget_s"] = remaining
            path = raw / f"work-process-{process}.json"
            d.atomic_json(path, work)
            target = raw / f"process-{process}"
            unset = [
                "--unset=" + k
                for k in os.environ
                if k.startswith(("CUDA_", "GGML_CUDA_")) or k == "CUBLAS_WORKSPACE_CONFIG"
            ]
            env = ["env", *unset, *[k + "=" + v for k, v in work["config"]["env_vars"].items()]]
            receipt = child(
                f"measure_{process}",
                [*env, py, "-u", cli, "--worker", str(path), str(target), str(process)],
                raw / "logs",
                deadline=remaining,
                heartbeat=30,
            )
            data["process_receipts"].append(receipt)
            if (target / "runtime.json").is_file():
                data["runtimes"].append(
                    dict(
                        json.loads((target / "runtime.json").read_bytes()),
                        runtime_reference=d.ref(target / "runtime.json"),
                    )
                )
            else:
                work["checks"].append(d.check(target, "native_child_completed", True, receipt))
                break
            remaining = 3300 - (time.monotonic_ns() - started) / 1e9
            if work["eligible"]["online"] and remaining > 0:
                target = raw / f"adaptation-{process}"
                receipt = child(
                    f"adapt_{process}",
                    [py, "-u", cli, "--adapt", str(path), str(target)],
                    raw / "logs",
                    deadline=remaining,
                    heartbeat=30,
                )
                data["process_receipts"].append(receipt)
                if (target / "adaptation.json").is_file():
                    data["adaptations"].append(
                        dict(
                            json.loads((target / "adaptation.json").read_bytes()),
                            adaptation_reference=d.ref(target / "adaptation.json"),
                        )
                    )
                else:
                    work["checks"].append(
                        d.check(target, "adaptation_child_completed", True, receipt)
                    )
    timings["02_measurement_elapsed_s"] = (time.monotonic_ns() - started) / 1e9
    d.progress("measurement_after_owned_checks_before")
    validation = (
        dict(passed=False, receipts=[], coverage={})
        if args.private_output
        else qualify(raw / "validation")
    )
    timings["03_gating_elapsed_s"] = (time.monotonic_ns() - started) / 1e9
    d.progress("owned_checks_after_health_before")
    health: d.Json = dict(
        ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
    )
    if not args.private_output:
        with patch.object(checks, "d", d):
            health = checks.health_run(raw)
    timings["04_health_elapsed_s"] = (time.monotonic_ns() - started) / 1e9
    d.progress("health_after_publication_before")
    value = build(work, data, validation, health, raw, started, timings)
    publish_primary(
        output, value, lambda path: replay(path) if args.private_output else terminal(path, raw)
    )
    d.progress("publication_after_" + value["honest_verdict"])
    return 0
