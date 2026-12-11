"""REQ-V848-CODEAGENT-COST-1..5: isolate native service costs from unrelated measurement work."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import platform
import sys
import threading
import time
from typing import Any
from unittest.mock import patch

from carnot.reporting import codeagent_cost_and_factorial_shift_10043 as prior
from carnot.reporting.codeagent_cost_and_factorial_shift_10043 import predict
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file
from carnot.reporting.halueval_admission_9788 import read, ref, require
from carnot.reporting.pad512_runtime_runner_9774 import command as run_command
from carnot.reporting.wiki_complete_cost_10015 import cost_summaries, health_run, verifier_check

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = 10065, "exp10065-codeagent-native-service-cost", "2026.12.848"
NAME = "experiment_10065_v848_codeagent_native_service_cost"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v848_codeagent_native_service_cost_10065.py"
SPEC = "openspec/capabilities/v848-codeagent-native-service-cost-10065/spec.md"
OWNED = ["python/carnot/reporting/codeagent_native_service_cost_10065.py", CLI]
POLICY, RUNNER = "current_milestone_only_v1", "single_gpu_leased_gpu1"
SUBSTRATE = "live_gpu1_frozen_gguf_pad1024_dual_teacher_forcing"
MODEL_HASH = "sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169"
MODEL_SPECS = ["unsloth/Qwen3.8-27B-GGUF"]
REQUIRED = {
    "owned_pytest",
    "owned_statement_coverage",
    "ast_importers",
    "ruff",
    "format",
    "mypy",
    "spec",
    "cold_replay",
    "verifier_check",
    "row_lint",
}
PINS = {
    "experiment_9981_v842_pad1024_runtime_determinism.json": "sha256:dce10001e92f01918b52566cf24611fdc34be3d2856e06ed985c5b1f7cd1a4ff",
    "experiment_10040_v846_codeagent_prospective_energy.json": "sha256:45340dab735b6c518d020074878da4255ab923d3fd5fe405329d7d8a16bd43ec",
    "experiment_10041_v846_codeagent_shifted_self_learning.json": "sha256:909283a41ed4602f219085b7f936ad54972631502bcaf97fb7141e58b84f92ad",
    "experiment_10044_v846_codeagent_rust_parity.json": "sha256:7377209636969f08ec9c71d0d0d271a0cd205355f0d0926c770bf0955f02e727",
}


def progress(message: str) -> None:
    """Show current work so the supervisor can detect a stopped process."""
    print(f"[exp10065] phase={message} utc={datetime.now(UTC).isoformat()}", flush=True)


def envelope(blocked: bool = False) -> Json:
    """Bind every receipt to this task and the retained model bytes."""
    return dict(
        experiment_id=EXPERIMENT,
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        random_seed=EXPERIMENT,
        MODEL_SPECS=MODEL_SPECS,
        inference_substrate_class="blocked_no_run" if blocked else "model_load_no_generation",
        inference_substrate=SUBSTRATE,
        generated_tokens=0,
        label_access_count=0,
        evaluator_vault_opened=False,
        verifier_is_oracle=False,
        target_model=dict(hf_id=MODEL_SPECS[0], sha256=MODEL_HASH, quantization="Q4_K_M"),
    )


def source(root: Path) -> Json:
    """Read public operands and released state without opening evaluator files."""
    progress("source_authentication_before")
    refs = [dict(path=str(root / "results" / name), sha256=h) for name, h in PINS.items()]
    runtime, frozen, shifted, rust = [read(r) for r in refs]
    require(
        [v["experiment_id"] for v in (runtime, frozen, shifted, rust)]
        == [9981, 10040, 10041, 10044],
        "source_identity",
    )

    def load(reference: Json) -> Any:
        refs.append(reference)
        return read(reference)

    config = runtime["qualified_runtime_config_pad1024"]
    kw = config["llama_kwargs"]
    require(
        kw["flash_attn"]
        and kw["n_ctx"] == kw["n_batch"] == kw["n_ubatch"] == config["pad_length"] == 1024
        and config["reset_method"] == "memory_clear"
        and config["env_vars"]["CUDA_VISIBLE_DEVICES"] == "1",
        "runtime_drift",
    )
    seal = load(frozen["prediction_seal_reference"])
    require(
        seal["test180_label_access_count"] == seal["test180_span_access_count"] == 0
        and not frozen["evaluator_vault_opened"]
        and rust["codeagent_rust_parity_ready_score"] == 1,
        "source_seal",
    )
    panel = [
        r
        for r in load(frozen["source_references"]["roster"])["rows"]
        if r["static_role"] == "TEST180"
    ]
    static = load(frozen["source_references"]["static"])["splits"]["TEST180"]["rows"]
    sealed = [
        r
        for r in load(frozen["full_prediction_reference"])["rows"]
        if r["static_role"] == "TEST180"
    ]
    rust_rows = [r for r in load(rust["per_unit_rows"])["rows"] if r["static_role"] == "TEST180"]
    ids = [r["item_id"] for r in panel]
    require(
        len(ids) == len(set(ids)) == 180
        and all(i.startswith("lettucedetect-code-agent:") for i in ids)
        and all(ids == [r["item_id"] for r in rows] for rows in (static, sealed, rust_rows)),
        "cohort_drift",
    )
    fitted = load(frozen["fitted_heads_reference"])
    fitted["policies"] = {
        a: {lane: {"targets": p[lane]["targets"]} for lane in ("fst_cp", "ecrc")}
        for a, p in fitted["policies"].items()
    }
    online = load(shifted["online_seal_reference"])
    checkpoint = load(online["checkpoint_references"][0])
    state = checkpoint["state"]
    require(
        checkpoint["sha256"] == canonical_hash(state)
        and len(state["outcomes"]) == 180
        and len(fitted["heads"]) == 25,
        "released_state_drift",
    )
    work = dict(
        root=str(root),
        panel=panel[:100],
        test_features=static[:100],
        fitted=fitted,
        config=config,
        configs={"native": config},
        online_state=state,
        pad_token_id=runtime["work"]["pad_token_id"],
        source_references=refs,
        native_references=[
            dict(path=kw["model_path"], sha256=MODEL_HASH),
            *runtime["work"]["native_libraries"],
        ],
        expected={
            r["item_id"]: {a: v["probability"] for a, v in r["arms"].items()} for r in sealed
        },
        rust_expected={r["item_id"]: r["rust"] for r in rust_rows},
    )
    work["expected_decisions"] = {r["item_id"]: predict(work, r["features"])[1] for r in static}
    progress("source_authentication_after")
    return work


def bindings() -> Json:
    """Scope reused worker identity to V848 without changing any shared file."""
    return dict(
        EXPERIMENT=EXPERIMENT,
        TASK=TASK,
        MILESTONE=MILESTONE,
        CLI=CLI,
        TEST=TEST,
        SPEC=SPEC,
        OWNED=OWNED,
        ROOT=ROOT,
        envelope=envelope,
        progress=progress,
    )


def worker(work: Json, raw: Path, process: int) -> Json:
    """Use the passed native worker and seal each new process receipt."""
    # Only hashes are compared here; skip writing 135 MB per row.
    os.environ.setdefault("CARNOT_LOGITS_RETENTION", "hash_only")
    with patch.multiple(prior, **bindings()):
        value = prior.worker(work, raw, process)
    publish(raw / "runtime.json", value)
    return value


def command(name: str, argv: list[str], raw: Path, timeout: float) -> Json:
    """Retain child output and enforce the process safety deadline."""
    progress(name + "_before")
    value = run_command(name, argv, raw, timeout)
    progress(name + "_after")
    return value


def measure(work: Json, raw: Path, deadline: float) -> list[Json]:
    """Run exactly three fresh children with one resident model at a time."""
    for reference in work["native_references"]:
        progress("native_hash_before_" + Path(reference["path"]).name)
        require(sha256_file(Path(reference["path"])) == reference["sha256"], "native_hash_drift")
        progress("native_hash_after_" + Path(reference["path"]).name)
    runs = []
    for process in range(3):
        require(time.monotonic() < deadline, "measurement_safety_deadline")
        child = raw / str(process)
        atomic_json(
            child / "work.json",
            dict(work, process=process, cell=f"A{process}", pad=1024, deadline=deadline),
        )
        receipt = command(
            f"gpu1_process_{process}",
            [
                "env",
                *[k + "=" + v for k, v in work["config"]["env_vars"].items()],
                sys.executable,
                "-u",
                str(ROOT / CLI),
                "--worker",
                str(child),
            ],
            child,
            max(0.01, deadline - time.monotonic()),
        )
        require(receipt["passed"], "gpu_process_failed_or_timed_out")
        value = read(ref(child / "runtime.json"))
        require(
            value["error"] is None
            and value["reproducibility_checksum"]
            == canonical_hash({k: v for k, v in value.items() if k != "reproducibility_checksum"}),
            "runtime_receipt_invalid",
        )
        value["runtime_reference"] = ref(child / "runtime.json")
        value["subprocess_receipt"] = receipt
        runs.append(value)
        atomic_json(raw / "completed.json", dict(envelope(), runs=runs))
    return runs


def adapt(work: Json, raw: Path) -> Json:
    """Reuse released TRAIN180 updates and keep all guard clocks."""
    with patch.multiple(prior, **bindings()):
        return prior.adapt(work, raw)


def qualify(raw: Path, deadline: float) -> tuple[list[Json], Json]:
    """Measure only owned statements and tests found through direct imports."""
    with patch.multiple(prior, **bindings(), command=command):
        return prior.qualify(raw, deadline)


def reductions(work: Json, runs: list[Json]) -> Json:
    """Compare measured logits and every matched native and Rust decision."""
    rows = [r for run in runs for r in run["rows"]]
    require(len(runs) == 3 and bool(rows), "measurement_population")
    pairs = [(a, b) for run in runs[1:] for a, b in zip(runs[0]["rows"], run["rows"], strict=True)]
    require(all(a["item_id"] == b["item_id"] for a, b in pairs), "pair_identity_drift")
    exact_logits = all(
        a["logits_reference"]["sha256"] == b["logits_reference"]["sha256"] for a, b in pairs
    )
    probability_drift = max(
        abs(a["probabilities"][h] - b["probabilities"][h])
        for a, b in pairs
        for h in work["fitted"]["heads"]
    )
    rust_errors, native_errors, agreements = [], [], []
    for row in rows:
        item_id = row["item_id"]
        require(set(row["probabilities"]) == set(work["fitted"]["heads"]), "head_inventory")
        for arm, probability in row["probabilities"].items():
            rust = work["rust_expected"][item_id]["arms"][arm]
            native_errors.append(abs(probability - work["expected"][item_id][arm]))
            rust_errors.append(abs(probability - rust["probability"]))
            for lane, targets in row["decisions"][arm].items():
                for alpha, decision in targets.items():
                    agreements.append(
                        decision == work["expected_decisions"][item_id][arm][lane][alpha]
                        and (decision == "accept") == rust["selective_accept"][lane][alpha]
                    )
    equal = all(r["prep_tensor_equal"] for r in rows) and all(
        a["tensor_sha256"] == b["tensor_sha256"]
        for run in runs[1:]
        for a, b in zip(runs[0]["rows"], run["rows"], strict=True)
    )
    return dict(
        cross_process_max_abs_drift=0.0 if exact_logits else None,
        max_cross_process_prob_diff=probability_drift,
        native_max_abs_prob_diff=max(native_errors),
        rust_max_abs_prob_diff=max(rust_errors),
        native_decision_parity_rate=sum(agreements) / len(agreements),
        native_decision_comparison_count=len(agreements),
        drift_basis="Equal SHA256 hashes bind full native cond and uncond matrices",
        all_prep_tensors_equal=equal,
        shared_prep_ab_max_abs_diff=0.0 if equal else None,
    )


def scores(work: Json, measured: Json, checks: list[Json], coverage: Json, reduced: Json) -> Json:
    """Keep health and measured timing outside all readiness decisions."""
    qa = (
        bool(checks)
        and REQUIRED <= {c["name"] for c in checks if c["passed"]}
        and all(c["passed"] for c in checks)
    )
    qa = qa and coverage.get("percent_covered") == 100.0 and coverage.get("excluded") == 0
    runs, adaptation = measured["runs"], measured["adaptation"]
    ids = [r["item_id"] for r in work.get("panel", [])]
    integrity = len(runs) == 3 and len({r["pid"] for r in runs}) == 3 and len(ids) == 100
    integrity = integrity and all(
        run["error"] is None
        and run["forward_count"] == 200
        and [r["item_id"] for r in run["rows"]] == ids
        and run["config"] == work["config"]
        and all(
            run[k] == envelope()[k]
            for k in (
                "task_id",
                "experiment_id",
                "milestone",
                "generated_tokens",
                "label_access_count",
                "evaluator_vault_opened",
            )
        )
        and run["lease_owner"]["task_id"] == TASK
        and run["lease_release"]["released"]
        and run["concurrent_model_count"] == 1
        and run["runner_selection"] == RUNNER
        and run["loaded_model"] == work["native_references"][0]
        and run["gpu_monitor_available"]
        and bool(run["gpu_telemetry"])
        and all(
            t["status"] == "measured"
            and t["index"] == 1
            and t["task_id"] == TASK
            and t["pid"] == run["pid"]
            for t in run["gpu_telemetry"]
        )
        for run in runs
    )
    service = (
        qa
        and integrity
        and reduced.get("cross_process_max_abs_drift") == 0.0
        and reduced.get("max_cross_process_prob_diff") == 0.0
    )
    service = (
        service
        and reduced["shared_prep_ab_max_abs_diff"] == 0.0
        and reduced["native_decision_parity_rate"] == 1.0
    )
    service = (
        service
        and max(reduced["native_max_abs_prob_diff"], reduced["rust_max_abs_prob_diff"]) <= 1e-12
    )
    learning = (
        qa and adaptation.get("completed_blocks") == 6 and adaptation.get("released_count") == 180
    )
    learning = (
        learning
        and adaptation["readback_exact"]
        and adaptation["noninterference"]
        and adaptation["label_access_count"] == 0
    )
    return dict(
        service_cost_ready_score=int(bool(service)),
        adaptation_cost_ready_score=int(bool(learning)),
        cost_inventory_ready_score=int(bool(service and learning)),
    )


def external_map() -> list[Json]:
    """Map public operations and state which local costs remain unmeasured."""
    leads = [
        (
            "TBIK",
            "https://arxiv.org/abs/2511.17826",
            "Tree based invariant matrix multiplication and reduction",
            "Match GGUF kernels, precision, padding, and complete service costs",
        ),
        (
            "AWS Kani",
            "https://arxiv.org/abs/2607.01504",
            "Bounded model checking for Rust safety and contracts",
            "Write bounded harnesses for native scorer invariants; no speed claim",
        ),
        (
            "LLM-42",
            "https://arxiv.org/abs/2601.17768",
            "Verified speculation and deterministic reference validation",
            "Match native logits and account for verification work",
        ),
        (
            "BlockLock",
            "https://arxiv.org/abs/2611.06977",
            "Fixed batch geometry for reproducible inference",
            "Match this GGUF runtime and padded operands",
        ),
        (
            "Scaling Up Thermodynamic AI Models",
            "https://arxiv.org/abs/2607.00170",
            "Gibbs sampled Ising inference",
            "Different model and accuracy tradeoff; no equivalent local workload",
        ),
        (
            "Optical KAN and Ising",
            "https://arxiv.org/abs/2508.17440",
            "Repeated optical encounters and higher order Ising terms",
            "Need calibrated encoding, detector precision, and transfer costs",
        ),
        (
            "Concurrent FPGA KAN",
            "https://arxiv.org/abs/2512.18921",
            "Concurrent Newton Kaczmarz KAN training",
            "Need matching basis, update rules, precision, and durable state",
        ),
        (
            "Duchstf/KANELE",
            "https://github.com/Duchstf/KANELE",
            "Quantized spline lookup table evaluation",
            "Need matching calibration, synthesis, transfers, and exact decisions",
        ),
        (
            "philtomson/KAN_LUT",
            "https://github.com/philtomson/KAN_LUT",
            "FPGA lookup table KAN evaluation",
            "Need a local bitstream and matched end to end measurement",
        ),
        (
            "srigas/jaxKAN",
            "https://github.com/srigas/jaxKAN",
            "JAX spline training and evaluation",
            "Charge compilation, transfers, and state persistence",
        ),
        (
            "AlexandreSinger/rust-fpga-arch-visualizer",
            "https://github.com/AlexandreSinger/rust-fpga-arch-visualizer",
            "Rust FPGA architecture parsing and visualization",
            "Architecture tooling provides no local inference measurement",
        ),
        (
            "Extropic Z1",
            "https://extropic.ai",
            "Thermodynamic sampling units",
            "Vendor platform; no local TSU operation measured",
        ),
        (
            "Extropic THRML",
            "https://github.com/extropic-ai/thrml",
            "JAX thermodynamic graph simulation",
            "Simulation provides no physical hardware speed measurement",
        ),
        (
            "Logical Intelligence Kona",
            "https://logicalintelligence.com/kona",
            "Energy based constraint reasoning",
            "Vendor evidence provides no matched calibrated scoring benchmark",
        ),
    ]
    return [
        dict(
            lead=name,
            source_url=url,
            verifier_operation=operation,
            integration_gap=gap,
            checked_on="2026-12-10",
            citation_status="primary_source_observed",
            verification_method="Primary source web read; operation mapping is an inference",
            evidence_class="external_operation_mapping_only",
            local_speedup_claim=False,
            local_speedup=None,
        )
        for name, url, operation, gap in leads
    ]


def mark(clock: Json, raw: Path, phase: str) -> None:
    """Close adjacent clock intervals so later phases cannot erase earlier work."""
    end = time.monotonic()
    require(phase not in clock["phases"], "duplicate_phase")
    clock["phases"][phase] = dict(
        start_monotonic_s=clock["boundary"], end_monotonic_s=end, duration_s=end - clock["boundary"]
    )
    clock["boundary"] = end
    atomic_json(raw / "clock.json", clock)
    progress(phase + "_after")


def publish(path: Path, value: Json) -> None:
    """Hash the full payload before its atomic replacement."""
    value["reproducibility_checksum"] = canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    require(len(json.dumps(value).encode()) < 10_000_000, "primary_json_size")
    atomic_json(path, value)


def seal_measurements(raw: Path, work: Json, measured: Json) -> None:
    """Keep replay operands in one hashed sidecar without source or model reads."""
    replay_work: Json = {
        k: work[k]
        for k in (
            "root",
            "config",
            "fitted",
            "expected",
            "rust_expected",
            "expected_decisions",
            "native_references",
            "source_references",
        )
        if k in work
    }
    replay_work["panel"] = [dict(item_id=r["item_id"]) for r in work.get("panel", [])]
    atomic_json(raw / "measurements.json", dict(measured, replay_work=replay_work))


def build(
    work: Json,
    measured: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    clock: Json,
    raw: Path,
) -> Json:
    """Publish measured evidence and fail closed when work remains incomplete."""
    blocked = bool(measured.get("blocker"))
    runs, adaptation = measured["runs"], measured["adaptation"]
    reduced = (
        dict(
            cross_process_max_abs_drift=None,
            native_decision_parity_rate=None,
            shared_prep_ab_max_abs_diff=None,
        )
        if blocked
        else reductions(work, runs)
    )
    readiness = scores(work, measured, checks, coverage, reduced)
    complete = all(readiness.values()) and not blocked
    costs = (
        dict(
            amdahl_ceiling_summary=[],
            complete_service_latency_summary=dict(measured=False),
            adaptation_guard_overhead=dict(measured=False),
        )
        if blocked
        else cost_summaries(runs, adaptation)
    )
    telemetry = [t for run in runs for t in run["gpu_telemetry"]]
    verdict = (
        "blocked_native_precondition_or_safety_deadline"
        if blocked
        else (
            "complete_positive_v848_codeagent_native_service_cost"
            if complete
            else "complete_null_v848_codeagent_native_service_cost"
        )
    )
    value = dict(
        envelope(blocked),
        **reduced,
        **readiness,
        **costs,
        honest_verdict=verdict,
        verdict_class="blocked" if blocked else ("positive" if complete else "null"),
        root=work.get("root", str(ROOT)),
        run_date="20261210",
        execution_blocker=measured.get("blocker"),
        duration_s=clock["boundary"] - clock["began"],
        run_spec=dict(planned_forwards=600, fresh_processes=3, slice_start=0, slice_end=100),
        total_live_forwards=sum(r["forward_count"] for r in runs),
        benchmark_item_count=len(work.get("panel", [])),
        concurrent_model_count=1,
        runner_selection=RUNNER,
        gpu_monitor_available=bool(telemetry) and all(r["gpu_monitor_available"] for r in runs),
        gpu_telemetry=telemetry,
        gpu_memory_summary=dict(
            peak_used_mb=max((t["used_mb"] for t in telemetry), default=None),
            minimum_free_mb=min((t["free_mb"] for t in telemetry), default=None),
            basis="Observed GPU1 samples",
        ),
        runner_identity=dict(
            pid=os.getpid(), host=platform.node(), executable=sys.executable, task_id=TASK, cli=CLI
        ),
        phase_timings_s=deepcopy(clock["phases"]),
        task_clock_reference=ref(raw / "clock.json"),
        task_timestamps=dict(
            started_at_utc=clock["utc"],
            ended_at_utc=datetime.now(UTC).isoformat(),
            wall_time_s=clock["boundary"] - clock["began"],
        ),
        measurement_reference=ref(raw / "measurements.json"),
        code_references=[ref(ROOT / p) for p in [*OWNED, TEST, SPEC]],
        source_references=work.get("source_references", []),
        native_references=work.get("native_references", []),
        qualified_runtime_config=work.get("config"),
        current_work_receipts=[r.get("current_work_receipt", {}) for r in runs],
        gpu_phase_timings_s={str(r["process"]): r["phase_timings_s"] for r in runs},
        health_run=health,
        gate_check_summary=deepcopy(checks),
        owned_statement_coverage=coverage,
        external_hardware_rust_map=external_map(),
        rows=[
            dict(
                row_id="native_service_cost",
                gate_policy=POLICY,
                verdict_class="blocked" if blocked else ("positive" if complete else "null"),
                absolute_metric=sum(r["forward_count"] for r in runs),
                **readiness,
                local_speedup_claim=False,
            )
        ],
        per_unit_rows=[
            dict(
                unit_id=f"process_{run['process']}",
                process=run["process"],
                pid=run["pid"],
                live_forwards=run["forward_count"],
                model_load_s=run["model_load_s"],
                item_count=len(run["rows"]),
                prep_arm=run["prep_arm"],
                complete_service_mean_s=sum(r["complete_clock_s"] for r in run["rows"])
                / len(run["rows"]),
            )
            for run in runs
        ]
        or [dict(unit_id="measurement", measured=False)],
        methodology=(
            "First 100 sealed Code-Agent TEST180 items. Three fresh GPU1 processes use the retained Exp9981 runtime. "
            "Two memory-cleared forwards score supplied answers. Frozen heads match Exp10040 and Exp10044. "
            "Released TRAIN180 state supplies adaptation outcomes. No evaluator access or generation occurs. "
            "External leads provide no local hardware speed evidence."
        ),
    )
    value["target_model"].update(
        inference_weights_loaded=bool(runs), inference_invoked=bool(runs), physical_gpu=1
    )
    return value


def replay(path: Path) -> Json:
    """Recompute retained operands and claims in a fresh process outside the checkout."""
    progress("cold_replay_before")
    try:
        value = json.loads(path.read_bytes())
        require(
            value["reproducibility_checksum"]
            == canonical_hash({k: v for k, v in value.items() if k != "reproducibility_checksum"}),
            "checksum_drift",
        )
        blocked = value["honest_verdict"].startswith("blocked_")
        require(
            all(value[k] == v for k, v in envelope(blocked).items() if k != "target_model")
            and type(value["random_seed"]) is int
            and value["target_model"]["sha256"] == MODEL_HASH,
            "identity_drift",
        )
        measured = read(value["measurement_reference"])
        clock = read(value["task_clock_reference"])
        work = measured["replay_work"]
        for reference in value["code_references"]:
            require(sha256_file(Path(reference["path"])) == reference["sha256"], "code_hash_drift")
        expected = build(
            work,
            measured,
            value["gate_check_summary"],
            value["owned_statement_coverage"],
            value["health_run"],
            clock,
            Path(value["task_clock_reference"]["path"]).parent,
        )
        require(
            all(
                value.get(k) == v
                for k, v in expected.items()
                if k not in ("runner_identity", "task_timestamps")
            ),
            "aggregate_drift",
        )
        return dict(
            passed=True,
            gate_policy=POLICY,
            measurement_complete=not blocked,
            cpu_reduction_only=True,
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, reason=str(error), gate_policy=POLICY)
    finally:
        progress("cold_replay_after")


def heartbeat(stop: Any) -> None:
    """Show activity during native calls and gate subprocesses."""
    while not stop.wait(30):
        progress("heartbeat")


def main(
    argv: list[str] | None = None,
    started: float | None = None,
    utc_origin: str | None = None,
    phases: Json | None = None,
) -> int:
    """Measure within the safety budget, verify owned code, and publish once."""
    began = time.monotonic() if started is None else started
    clock: Json = dict(
        began=began,
        boundary=began,
        utc=utc_origin or datetime.now(UTC).isoformat(),
        phases={} if phases is None else phases,
    )
    progress("runner_entry")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261210")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--replay", "--cold-replay", type=Path)
    args = parser.parse_args(argv)
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop,), daemon=True)
    thread.start()
    try:
        if args.replay:
            result = replay(args.replay)
            print(json.dumps(result), flush=True)
            return int(not result["passed"])
        if args.worker:
            work = json.loads((args.worker / "work.json").read_bytes())
            return int(worker(work, args.worker, work["process"])["error"] is not None)
        if args.date != "20261210":
            parser.error("date must be 20261210")
        raw = args.output.parent / "raw" / NAME / str(time.time_ns())
        mark(clock, raw, "launch")
        work = dict(root=str(ROOT))
        measured: Json = dict(runs=[], adaptation={})
        try:
            progress("input_load_before")
            work = source(ROOT)
            mark(clock, raw, "input_load")
            progress("compute_before")
            measured["runs"] = measure(work, raw / "live", began + 3300)
            measured["adaptation"] = adapt(work, raw / "adaptation")
            require(time.monotonic() < began + 3300, "measurement_safety_deadline")
        except (OSError, ValueError, RuntimeError) as error:
            measured["blocker"] = type(error).__name__ + ":" + str(error)
            progress("measurement_blocked_" + measured["blocker"])
        seal_measurements(raw, work, measured)
        mark(clock, raw, "compute")
        progress("owned_gates_before")
        checks, coverage = qualify(raw / "checks", began + 4500)
        mark(clock, raw, "owned_gates")
        health: Json = dict(ran=[], passed=[], failed=[], timeouts=[], affects_gate=False)
        candidate = raw / "candidate.json"
        publish(candidate, build(work, measured, checks, coverage, health, clock, raw))
        checks.append(
            command(
                "cold_replay",
                [sys.executable, "-I", str(ROOT / CLI), "--replay", str(candidate)],
                raw / "qa",
                min(120.0, max(0.01, began + 4500 - time.monotonic())),
            )
        )
        mark(clock, raw, "cold_replay")
        progress("artifact_gates_before")
        for name, script in [
            ("verifier_check", "adversarial_verify.py"),
            ("row_lint", "verdict_row_consistency_lint.py"),
        ]:
            receipt = command(
                name,
                [
                    sys.executable,
                    str(ROOT / "scripts" / script),
                    "--json" if name == "verifier_check" else "--strict",
                    str(candidate),
                ],
                raw / "qa",
                120,
            )
            if name == "verifier_check":
                report = json.loads(Path(receipt["stdout_reference"]["path"]).read_bytes())
                receipt["passed"] = bool(report["reports"]) and all(
                    verifier_check(r, receipt["timed_out"], receipt["exit_code"])
                    for r in report["reports"]
                )
                receipt["verifier_report"] = report
            checks.append(receipt)
        mark(clock, raw, "artifact_gates")
        progress("post_gate_health_run_before")
        health = health_run(raw / "health", min(180.0, max(0.01, began + 4500 - time.monotonic())))
        mark(clock, raw, "health_run")
        progress("publication_before")
        final = build(work, measured, checks, coverage, health, clock, raw)
        mark(clock, raw, "publication")
        final.update(
            phase_timings_s=deepcopy(clock["phases"]),
            task_clock_reference=ref(raw / "clock.json"),
            duration_s=clock["boundary"] - began,
            task_timestamps=dict(
                started_at_utc=clock["utc"],
                ended_at_utc=datetime.now(UTC).isoformat(),
                wall_time_s=clock["boundary"] - began,
            ),
        )
        require(time.monotonic() < began + 4800, "publication_safety_deadline")
        publish(args.output, final)
        progress(
            final["honest_verdict"]
            + "_forwards="
            + str(final["total_live_forwards"])
            + "_coverage="
            + str(coverage["percent_covered"])
        )
        progress("final_cpu_replay_before")
        final_replay = replay(args.output)
        require(final_replay["passed"], "final_replay_failed")
        progress("final_cpu_replay_after")
        return int(not final["cost_inventory_ready_score"])
    finally:
        stop.set()
        thread.join(timeout=1)
