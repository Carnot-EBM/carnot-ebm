"""REQ-REPORT-9841: measure sealed FEVER service with retained native GPU machinery.

The runtime and prior milestones remain unchanged. Scoped bindings select public
FEVER requests and frozen heads; labels are released only to the causal learner.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any
from unittest.mock import patch

import numpy as np
from scipy.special import expit

from carnot.reporting import dialogue_complete_cost_9815 as base
from carnot.reporting import dialogue_prospective_energy_9812 as head_base
from carnot.reporting import fever_prospective_energy_9838 as static
from carnot.reporting import fever_shifted_self_learning_9839 as online
from carnot.reporting import qa_complete_cost_9828 as qa
from carnot.reporting.complete_cost_worker_v822 import Meter
from carnot.reporting.current_work_receipt import (
    atomic_json as atomic_json,
    canonical_hash as canonical_hash,
    sha256_file as sha256_file,
)
from carnot.reporting.fever_gold_cohort_authority_9830 import token_lengths
from carnot.reporting.halueval_admission_9788 import require as require
from carnot.reporting.pad512_runtime_runner_9774 import command as command
from carnot.reporting.v828_contract import verifier_check as verifier_check

Json = dict[str, Any]
ROOT = base.ROOT
NAME, TASK = "experiment_9841_v831_fever_complete_cost", "exp9841-fever-complete-cost"
CLI = "scripts/experiments/" + NAME + ".py"
TEST = "tests/python/test_fever_complete_cost_9841.py"
OWNED = ["python/carnot/reporting/fever_complete_cost_9841.py", CLI]
POLICY, RUNNER = qa.POLICY, qa.RUNNER
SUBSTRATE = "live_gpu_qwen38_27b_fever_complete_cost"
MODEL_SPECS = [{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}]
REQUIRED = base.REQUIRED
ref, read, publish, reduce_rows = base.ref, static.read, base.publish, base.reduce_rows
qa_scores, native_identity, native_external_map = qa.scores, base.identity, qa.external_map
PINS = {
    "results/experiment_9774_v826_pad512_runtime_determinism.json": qa.PINS[
        "results/experiment_9774_v826_pad512_runtime_determinism.json"
    ],
    "results/experiment_9838_v831_fever_prospective_energy.json": "sha256:65a9104290c62c9c3d0983afcd3ccdd9ee96889ed52325ed41db66339ee2e830",
    "results/experiment_9839_v831_fever_shifted_self_learning.json": "sha256:c34d681d43c244407aaec7dcab7e4630292555a33c4954ec8316416ee6bd4592",
    "results/experiment_9830_v830_fever_gold_cohort_authority.json": online.PINS[
        "results/experiment_9830_v830_fever_gold_cohort_authority.json"
    ],
    "results/experiment_9836_v831_fever_admission.json": online.PINS[
        "results/experiment_9836_v831_fever_admission.json"
    ],
}


def progress(phase: str) -> None:
    """Make every phase visible even when the supervising process redirects output."""
    print("[exp9841] " + phase, flush=True)


def identity() -> Json:
    """Bind receipts to the process actually performing this experiment."""
    return dict(native_identity(), cli=CLI, task_id=TASK)


def source(root: Path) -> Json:
    """Authenticate sealed FEVER order, both head lanes and the native runtime."""
    progress("retained_inputs_read_before")
    references = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    runtime, frozen, shifted, cohort, admission = [read(r) for r in references]
    require(
        frozen["fever_static_predictions_ready_score"]
        == shifted["fever_online_predictions_ready_score"]
        == cohort["fever_cohort_authority_ready_score"]
        == admission["fever_admission_ready_score"]
        == 1,
        "upstream_not_ready",
    )
    config = runtime["qualified_runtime_config_pad512"]
    require(
        config == admission["qualified_runtime_config_pad512"]
        and config["rung_id"] == "gpu1_fa_fp32_nographs_nb512"
        and config["llama_kwargs"]["flash_attn"] is True
        and config["llama_kwargs"]["n_batch"]
        == config["llama_kwargs"]["n_ubatch"]
        == config["pad_length"]
        == 512
        and config["reset_method"] == "memory_clear"
        and config["env_vars"]
        == dict(
            CUDA_VISIBLE_DEVICES="1",
            GGML_CUDA_DISABLE_GRAPHS="1",
            GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F="1",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
        ),
        "runtime_drift",
    )

    def load(reference: Json) -> Json:
        references.append(reference)
        return read(reference)

    heads = load(frozen["fitted_heads_reference"])
    predictions = load(frozen["test_prediction_reference"])["rows"]
    seal = load(frozen["prediction_seal_reference"])
    online_seal = load(shifted["online_prediction_seal_reference"])
    require(
        seal["test300_label_access_count"] == 0
        and seal["evaluator_vault_opened"] is False
        and online_seal["test300_labels_accessed"] is False,
        "label_seal_drift",
    )
    public = load(cohort["public_roster_reference"])["rows"]
    splits = load(admission["static_feature_view_reference"])["splits"]
    panel = [r for r in public if r["static_role"] == "TEST300"]
    ids = [r["item_id"] for r in panel]
    require(
        len(ids) == len(set(ids)) == len(predictions) == 300
        and ids == [r["item_id"] for r in predictions] == [r["item_id"] for r in splits["TEST300"]]
        and all(i.startswith("fever/gold:") for i in ids),
        "test_order_drift",
    )
    arms = {
        prefix + a: h
        for key, prefix in [("heads", "static/"), ("pure_heads", "pure/")]
        for a, h in heads[key].items()
    }
    policies = {
        prefix + a: p
        for key, prefix in [("lane_a_policies", "static/"), ("lane_b_policies", "pure/")]
        for a, p in heads[key].items()
    }
    expected, decisions = {}, {}
    for row in predictions:
        values = {
            prefix + a: v
            for key, prefix in [("arms", "static/"), ("pure_arms", "pure/")]
            for a, v in row[key].items()
        }
        expected[row["item_id"]] = {a: v["probability"] for a, v in values.items()}
        decisions[row["item_id"]] = {
            a: {k: v[k] for k in ("decision", "selective_accept")} for a, v in values.items()
        }
    online_work = online.source(root)
    references.extend(online_work["source_references"])
    require(len(arms) == 16 and set(arms) == set(policies), "native_head_scope_drift")
    progress("retained_inputs_read_after")
    return dict(
        root=str(root),
        config=config,
        pad_token_id=runtime["work"]["pad_token_id"],
        native_references=[runtime["work"]["model"], *runtime["work"]["native_libraries"]],
        panel=panel[:100],
        test_features=splits["TEST300"][:100],
        static_heads=arms,
        policies=policies,
        online_work=online_work,
        source_references=references,
        expected=expected,
        expected_scrc=decisions,
    )


def predict(work: Json, rows: list[Json]) -> Json:
    """Evaluate exported float64 FEVER heads without fitting or accessing outcomes."""
    result = {}
    for arm, head in work["static_heads"].items():
        c = head["calibration"]
        raw = static.raw_score(head, rows)
        result[arm] = expit(
            c.get("platt_slope", 1.0) * raw / c["temperature"] + c.get("platt_intercept", 0.0)
        ).tolist()
    return result


def selective_accept(work: Json, probabilities: Json) -> Json:
    """Apply every sealed typed decision and CAL policy, including SCoRE's grid."""
    output = {}
    for arm, policy in work["policies"].items():
        p = probabilities[arm]
        selected = {
            method: {
                a: bool(v["threshold"] is not None and p <= v["threshold"])
                for a, v in policy[method]["targets"].items()
            }
            for method in (
                "scrc_hoeffding_cal150",
                "safer_clopper_pearson_cal150",
                "pac_betting_cal150",
                "fst_cp_cal150",
            )
        }
        selected["score_evalue_cal150"] = {
            a: bool(v["deploy"][min(100, int(np.ceil(p * 100)))])
            for a, v in policy["score_evalue_cal150"]["targets"].items()
        }
        output[arm] = dict(decision=head_base.decision(p), selective_accept=selected)
    return output


def telemetry(device: int) -> Json:
    """Tag utilization, memory, power and temperature samples with their task owner."""
    return dict(
        qa.telemetry(device),
        pid=os.getpid(),
        experiment_id=9841,
        task_id=TASK,
        concurrent_model_count=1,
    )


def worker(work: Json, raw: Path, process: int) -> Json:
    """Use one exclusive lease per fresh model and retain after-unload telemetry."""
    forwards = 0

    def heartbeat(phase: str) -> None:
        nonlocal forwards
        progress(phase)
        if phase.endswith("forward_after"):
            forwards += 1
            if forwards % 50 == 0:
                progress(f"process_{process}_items_{forwards // 2}/100")

    with patch.multiple(
        base,
        CLI=CLI,
        TASK=TASK,
        SUBSTRATE=SUBSTRATE,
        progress=heartbeat,
        identity=identity,
        predict=predict,
        scrc_accept=selective_accept,
        token_lengths=token_lengths,
        telemetry=telemetry,
    ):
        result = base.worker(work, raw, process)
    for sample in result["gpu_telemetry"]:
        sample.update(experiment_id=9841, task_id=TASK, concurrent_model_count=1)
    result["concurrent_model_count"] = 1
    after = dict(telemetry(1), stage="after_unload", process=process, runner_selection=RUNNER)
    result["gpu_telemetry"].append(after)
    result["telemetry_complete"] = result["telemetry_complete"] and after["status"] == "measured"
    atomic_json(raw / "runtime.json", result)
    return dict(result)


def measure(work: Json, raw: Path, deadline: float) -> list[Json]:
    """Spawn three sequential GPU1 children with the exact retained CUDA environment."""
    with patch.multiple(base, CLI=CLI, progress=progress, identity=identity):
        return base.measure(work, raw, deadline)


def adapt(work: Json, raw: Path) -> Json:
    """Time actual six-arm updates and the shared read-only V831/V830 guard bundle."""
    began, meter = time.monotonic(), Meter()
    progress("adaptation_prepare_before")
    prepared = meter.call("released_CAL_and_designs", online.prepare, work["online_work"])
    progress("adaptation_prepare_after durable_learning_before")
    with patch.object(online, "progress", progress):
        state = meter.call("durable_six_arm_learning", online.drive, prepared, raw / "learning")
    progress("durable_learning_after guard_bundle_before")
    before = canonical_hash(state)
    shadows = meter.call("guard_bundle", online.shadows, prepared, state)
    progress("guard_bundle_after")
    envelope = json.loads((raw / "learning/state.json").read_bytes())
    result = dict(
        updates=len(state["guards"]),
        completed_blocks=state["block"],
        readback_exact=envelope["sha256"] == canonical_hash(state) and envelope["state"] == state,
        noninterference=before == canonical_hash(state),
        test_label_access_count=0,
        component_clocks_s=meter.clocks,
        cpu_clocks_s=meter.cpu,
        complete_clock_s=sum(meter.clocks.values()),
        rows=state["guards"],
        guard_tracks=[
            track
            for group in ("v831_shadows_summary", "v830_shadows_summary")
            for track in shadows[group]["tracks"]
        ],
        individual_paper_cost_s=None,
        cost_accounting="Shared guard_bundle includes LACI, COP, Retrospective-OCP, FST-CP, SAFER, SCoRE and retained historical shadows. Individual paper costs cannot be separated; nested operations are not double counted.",
        scope="Actual Exp9839 six-arm released TRAIN450 learning, CAL150 promotion and durable checkpoints; descriptive causal HONEST_HEURISTIC guards, no paper reproduction or coverage guarantee.",
        state_reference=ref(raw / "learning/state.json"),
        gate_policy=POLICY,
        phase_timings_s={"01_adaptation_complete": time.monotonic() - began},
        runner_identity=identity(),
    )
    atomic_json(raw / "adaptation.json", result)
    return result


def amdahl(rows: list[Json], adaptation: Json) -> list[Json]:
    """Keep service components disjoint and disclose the separate adaptation scope."""
    result = base.amdahl(rows)
    warm = [r for r in rows if r["boundary"] == "warm_uncached"]
    total = sum(r["complete_clock_s"] for r in warm)
    guard = sum(r["component_clocks_s"].get("SCRC_decisions", 0.0) for r in warm)
    bundle, complete = (
        adaptation["component_clocks_s"].get("guard_bundle", 0.0),
        adaptation["complete_clock_s"],
    )
    require(0 <= bundle <= complete and 0 <= guard <= total, "guard_overlap_or_invalid_clock")
    result.append(
        dict(
            component="guards",
            measured_fraction=guard / total if total else None,
            amdahl_ceiling=total / (total - guard) if total > guard else None,
            formula="T/(T-component)",
            local_speedup_claim=False,
            scope="warm service CAL policy and typed decisions only",
            adaptation_guard_bundle_s=bundle,
            adaptation_complete_s=complete,
            adaptation_bundle_ceiling=complete / (complete - bundle) if complete > bundle else None,
        )
    )
    return result


def external_map() -> list[Json]:
    """Map verified primary-source leads without transferring their speed claims locally."""
    wanted = {
        "FuncCode",
        "BiKA",
        "Embedded_RISC_V",
        "million_pbit_18_FPGA",
        "KANELÉ",
        "Extropic_Z1",
        "Extropic_THRML",
        "Extropic_Thermalizers",
        "Logical_Intelligence_Kona",
        "Logical_Intelligence_Aleph",
        "jaxKAN",
        "burn-efficient-kan",
        "RustIsing",
    }
    leads = [r for r in native_external_map() if r["lead"] in wanted]
    for name, paper, operation, gap, status in [
        (
            "division_free_FPGA_KAN",
            "2512.18921",
            "online KAN solver updates",
            "Concurrent Newton-Kaczmarz and division-free FPGA updates use a different solver; match causal residual-logistic objective, precision and transfer costs.",
            "matched",
        ),
        (
            "Multilevel_KAN",
            "2603.04827",
            "coarse-to-fine KAN fitting",
            "Nested spline grids and interpolation require matched likelihood, knots and promotion; no frozen LLM acceleration.",
            "matched",
        ),
        (
            "requested_2603_04133",
            "2603.04133",
            "Max-Plus sparse training",
            "Identifier mismatch: this paper concerns sparse subgradients in Max-Plus networks, not division-free FPGA KAN online learning; use 2512.18921 for that lead.",
            "identifier_mismatch",
        ),
    ]:
        leads.append(
            dict(
                lead=name,
                source_url="https://arxiv.org/abs/" + paper,
                verifier_operation=operation,
                integration_gap=gap,
                citation_status=status,
                evidence_class="external_estimate_only",
                local_speedup_claim=False,
                local_speedup=None,
                checked_on="2026-12-05",
                verification_method="primary_source_web_read",
            )
        )
    return leads


def scores(
    work: Json,
    rows: list[Json],
    runs: list[Json],
    adaptation: Json,
    checks: list[Json],
    coverage: Json,
) -> Json:
    """Missing current checks, telemetry or decision parity fail service readiness."""
    result = qa_scores(work, rows, runs, adaptation, checks, coverage)
    fields = {
        "utilization_gpu_pct",
        "used_mb",
        "free_mb",
        "power_w",
        "temperature_c",
        "uuid",
        "pid",
        "stage",
    }
    telemetry_ok = bool(runs) and all(
        run.get("lease_owner", {}).get("task_id") == TASK
        and run.get("concurrent_model_count") == 1
        and bool(run["gpu_telemetry"])
        and all(
            fields <= set(g) and g.get("status") == "measured" and g.get("experiment_id") == 9841
            for g in run["gpu_telemetry"]
        )
        for run in runs
    )
    result["service_cost_ready_score"] *= int(telemetry_ok)
    result["cost_inventory_ready_score"] *= int(telemetry_ok)
    return dict(result)


def qualify(raw: Path, deadline: float = float("inf")) -> tuple[list[Json], Json]:
    """Trace only the two owned implementation files with AST-discovered consumers."""
    with patch.multiple(base, OWNED=OWNED, TEST=TEST, progress=progress):
        return base.qualify(raw, deadline)


def health_run(raw: Path, timeout: float = 240.0) -> Json:
    """Run historical FEVER/E2E checks and the full suite once after current gates."""
    began, receipts = time.monotonic(), []
    for name, args in [
        (
            "historical_fever_e2e",
            [
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                "tests/python/test_qa_complete_cost_9828.py",
                "tests/python/test_fever_prospective_energy_9838.py",
                "tests/python/test_fever_shifted_self_learning_9839.py",
                "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
                "tests/python/test_restricted_decision_audit_8210.py",
            ],
        ),
        ("repository_health", ["tests/python", "-q"]),
    ]:
        progress(name + "_before")
        receipts.append(
            command(
                name,
                [str(ROOT / ".venv/bin/pytest"), *args],
                raw,
                max(0.01, timeout - (time.monotonic() - began)),
            )
        )
        progress(name + "_after")
    failures = [
        line
        for receipt in receipts
        for k in ("stdout_reference", "stderr_reference")
        for line in Path(receipt[k]["path"]).read_text(errors="replace").splitlines()
        if line.startswith(("FAILED", "ERROR", "E "))
    ]
    return dict(
        ran=receipts,
        passed=[r["name"] for r in receipts if r["passed"]],
        failed=[r["name"] for r in receipts if not r["passed"]],
        timeouts=[r["name"] for r in receipts if r["timed_out"]],
        failure_details=failures,
        wall_time_s=time.monotonic() - began,
        affects_gate=False,
    )


def build(
    work: Json,
    runs: list[Json],
    adaptation: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    phases: Json,
    began: float,
    date: str,
    raw: Path,
    retained: Json | None = None,
) -> Json:
    """Reuse audited cost reductions and publish explicit FEVER-owned field names."""
    with patch.multiple(
        qa,
        OWNED=OWNED,
        TEST=TEST,
        identity=identity,
        scores=scores,
        external_map=external_map,
        amdahl=lambda rows: amdahl(rows, adaptation),
    ):
        value = qa.build(
            work, runs, adaptation, checks, coverage, health, phases, began, date, raw, retained
        )
    verdict = (
        "positive"
        if all(
            value[k]
            for k in (
                "service_cost_ready_score",
                "adaptation_cost_ready_score",
                "cost_inventory_ready_score",
            )
        )
        else "disqualified"
    )
    value.update(
        experiment_id=9841,
        milestone="2026.12.831",
        task_id=TASK,
        random_seed=8319841,
        inference_substrate=SUBSTRATE,
        honest_verdict="complete_" + verdict + "_v831_fever_complete_cost",
        verdict_class=verdict,
        max_cross_process_drift=value["max_cross_process_prob_diff"],
        native_head_parity_rate=value["exact_expected_match_rate"],
        native_decision_parity_rate=float(
            all(
                r["scrc_accept"] == work["expected_scrc"][r["item_id"]]
                for run in runs
                for r in run["rows"]
            )
        ),
        guard_overhead_summary=adaptation,
        external_hardware_leads=value["external_hardware_operation_map"],
        methodology="Three fresh sequential exclusive GPU1 leased native flash_attn=True L_pad=512 processes; first100 sealed FEVER Gold TEST300 Wikipedia claims, 200 dual-pass teacher-forced forwards each, 600 total; zero generated tokens. Exp9838 frozen Lane A twelve and Lane B four heads with all five CAL selective policies and typed decisions. Actual Exp9839 six-arm released TRAIN450/CAL150 durable adaptation; V831 LACI/COP/Retrospective-OCP/FST-CP and V830 SAFER/SCoRE descriptive proxies share one measured guard bundle. No TEST outcomes decoded. Component timing is descriptive and external hardware leads make no local speedup claim.",
    )
    return dict(value)


def replay(path: Path) -> Json:
    """Authenticate byte-bound evidence and recompute every deterministic public field."""
    began = time.monotonic()
    result = dict(passed=False, gate_policy=POLICY, runner_identity=identity(), phase_timings_s={})
    try:
        value = json.loads(path.read_bytes())
        require(
            value["reproducibility_checksum"]
            == canonical_hash({k: v for k, v in value.items() if k != "reproducibility_checksum"}),
            "checksum_drift",
        )
        for reference in [
            *value["source_references"],
            *value["code_references"],
            *value["runtime_references"],
            value["measurement_reference"],
        ]:
            require(
                sha256_file(Path(reference["path"])) == reference["sha256"], "evidence_hash_drift"
            )
        work = source(Path(value["root"]))
        require(work["source_references"] == value["source_references"], "source_reference_drift")
        evidence = read(value["measurement_reference"])
        runs, adaptation = evidence["runs"], evidence["adaptation"]
        for reference, run in zip(value["runtime_references"], runs, strict=False):
            measured = read(reference)
            require(all(measured[k] == run[k] for k in measured), "runtime_drift")
        for run in runs:
            for row in run["rows"]:
                predicted = predict(work, [row])
                require(
                    set(predicted) == set(row["probabilities"])
                    and all(
                        abs(p[0] - row["probabilities"][a]) <= 1e-12 for a, p in predicted.items()
                    ),
                    "native_score_drift",
                )
                require(
                    row["scrc_accept"] == selective_accept(work, row["probabilities"]),
                    "native_decision_drift",
                )
        expected = build(
            work,
            runs,
            adaptation,
            value["gate_check_summary"],
            value["owned_statement_coverage"],
            value["health_run"],
            value["phase_timings_s"],
            began,
            value["run_date"],
            path.parent,
            retained=value["measurement_reference"],
        )
        for key in expected.keys() - {"duration_s", "runner_identity"}:
            require(value[key] == expected[key], "reduction_drift_" + key)
        result["passed"] = True
    except (OSError, ValueError, KeyError, TypeError) as error:
        result["reason"] = str(error)
    result["phase_timings_s"] = {"01_replayed": time.monotonic() - began}
    return result


def main(argv: list[str] | None = None) -> int:
    """Bound live measurement, qualify owned code, run health once and publish."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261205")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        result = replay(args.replay)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    if args.worker:
        work = json.loads((args.worker / "work.json").read_bytes())
        return int(worker(work, args.worker, work.get("process", 0))["error"] is not None)
    if args.date != "20261205":
        parser.error("date must be 20261205")
    began = time.monotonic()
    raw = args.output.parent / "raw" / NAME / str(time.time_ns())
    progress("authentication_before")
    work = source(ROOT)
    phases = {"01_authenticated": time.monotonic() - began}
    work["invocation_began"] = began
    progress("authentication_after live_measurement_before")
    runs = measure(work, raw / "live", began + 3300)
    phases["02_live_measured"] = time.monotonic() - began
    progress("live_measurement_after adaptation_before")
    adaptation = adapt(work, raw / "adaptation")
    phases["03_adaptation_complete"] = time.monotonic() - began
    progress("adaptation_after current_gates_before")
    checks, coverage = qualify(raw / "checks", began + 4500)
    phases["04_current_gates_complete"] = time.monotonic() - began
    health = dict(ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False)
    candidate = raw / "candidate.json"
    publish(
        candidate,
        build(work, runs, adaptation, checks, coverage, health, phases, began, args.date, raw),
    )
    for name, arguments in [
        ("cold_replay", [str(ROOT / CLI), "--replay", str(candidate)]),
        ("verifier_check", ["scripts/adversarial_verify.py", "--json", str(candidate)]),
        ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]:
        progress(name + "_before")
        check = command(
            name,
            [str(ROOT / ".venv/bin/python"), *arguments],
            raw / "qa",
            min(180.0, max(1.0, began + 4500 - time.monotonic())),
        )
        checks.append(verifier_check(check) if name == "verifier_check" else check)
        progress(name + "_after")
    phases["05_artifact_gates_complete"] = time.monotonic() - began
    progress("current_gates_after health_run_before")
    health = health_run(raw / "health", min(240.0, max(1.0, began + 4500 - time.monotonic())))
    phases["06_health_complete"] = time.monotonic() - began
    progress("health_run_after publication_before")
    publish(
        args.output,
        build(work, runs, adaptation, checks, coverage, health, phases, began, args.date, raw),
    )
    progress("publication_after_" + str(args.output))
    return 0
