"""REQ-REPORT-9828: measure sealed QA service and released-feedback adaptation.

The retained native worker and V830 learner remain unchanged. Scoped bindings
adapt their orchestration to this experiment; no TEST outcome enters scoring.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import time
from typing import Any
from unittest.mock import patch

from scipy.special import expit

from carnot.reporting import dialogue_complete_cost_9815 as base
from carnot.reporting import qa_shifted_self_learning_9826 as online
from carnot.reporting.complete_cost_worker_v822 import Meter
from carnot.reporting.current_work_receipt import (
    atomic_json as atomic_json,
    canonical_hash as canonical_hash,
    sha256_file as sha256_file,
)
from carnot.reporting.halueval_admission_9788 import require as require
from carnot.reporting.halueval_qa_cohort_9817 import token_lengths
from carnot.reporting.pad512_runtime_runner_9774 import command as command
from carnot.reporting.pad512_runtime_worker_9774 import telemetry as memory_telemetry
from carnot.reporting.v828_contract import verifier_check as verifier_check

Json = dict[str, Any]
ROOT = base.ROOT
NAME = "experiment_9828_v830_qa_complete_cost"
TASK = "exp9828-qa-complete-cost"
CLI = "scripts/experiments/" + NAME + ".py"
TEST = "tests/python/test_qa_complete_cost_9828.py"
OWNED = ["python/carnot/reporting/qa_complete_cost_9828.py", CLI]
POLICY, RUNNER = "current_milestone_only_v1", "single_gpu_leased_gpu1"
SUBSTRATE = "live_gpu_qwen38_27b_pad512_qa_complete_cost"
MODEL_SPECS = [{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}]
REQUIRED = base.REQUIRED
ref, read, publish = base.ref, base.read, base.publish
reduce_rows, amdahl = base.reduce_rows, base.amdahl
PINS = {
    "results/experiment_9774_v826_pad512_runtime_determinism.json": "sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7",
    "results/experiment_9815_v829_dialogue_complete_cost.json": "sha256:3adc215231a29f20848ca41763a3e6366635ab41cfdf87bafb14f19b23341001",
    "results/experiment_9825_v830_qa_prospective_energy.json": "sha256:a0dbc712823fc547937a4f5e7b7722ae13c1520000a0bd2e27232dc0aecdcd2a",
    "results/experiment_9826_v830_qa_shifted_self_learning.json": "sha256:c01c88f3719c5bbfc59bcc1dabfcc6d92f9b1f9e15fbe00a0ed3bd9c3c89b693",
    "results/experiment_9823_v830_qa_admission.json": "sha256:52d1c7d2e4aa11d1183d86a3f4c9ff2c5e4c09e407b2f1229540e98b1a4e75a1",
    "results/experiment_9817_v829_halueval_qa_cohort_authority.json": "sha256:69fc6383fdb01d9e6485abc67287009e0cfa7f657cd4ee737695690566967c95",
}


def progress(phase: str) -> None:
    """Keep model waits and qualification visible to the supervising operator."""
    print("[exp9828] " + phase, flush=True)


def identity() -> Json:
    """Identify the process actually producing each receipt, including children."""
    return dict(
        pid=os.getpid(),
        host=platform.node(),
        python=platform.python_version(),
        cli=CLI,
        runner_selection=RUNNER,
        concurrent_model_count=1,
    )


def source(root: Path) -> Json:
    """Authenticate public QA inputs without reading the evaluator label vault."""
    references = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    runtime, precedent, static, shifted, admission, cohort = [read(r) for r in references]
    require(
        static["qa_static_predictions_ready_score"]
        == shifted["qa_online_predictions_ready_score"]
        == admission["qa_admission_ready_score"]
        == cohort["qa_cohort_authority_ready_score"]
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

    heads = load(static["fitted_heads_reference"])
    predictions = load(static["test_prediction_reference"])["rows"]
    seal = load(static["prediction_seal_reference"])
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
        and all(i.startswith("halueval/qa:") for i in ids),
        "test_order_drift",
    )
    online_work = online.source(root)
    references.extend(online_work["source_references"])
    require(
        precedent["service_cost_ready_score"] == 1 and len(heads["heads"]) == 11,
        "native_scope_drift",
    )
    return dict(
        root=str(root),
        config=config,
        pad_token_id=runtime["work"]["pad_token_id"],
        native_references=[runtime["work"]["model"], *runtime["work"]["native_libraries"]],
        panel=panel[:100],
        test_features=splits["TEST300"][:100],
        static_heads=heads["heads"],
        policies=heads["selective_policies"],
        online_work=online_work,
        source_references=references,
        expected={
            r["item_id"]: {"static/" + a: v["probability"] for a, v in r["arms"].items()}
            for r in predictions
        },
        expected_scrc={
            r["item_id"]: {a: v["selective_accept"] for a, v in r["arms"].items()}
            for r in predictions
        },
    )


def predict(work: Json, rows: list[Json]) -> Json:
    """Decode frozen exported float64 heads independently of the fitting producer."""
    result = {}
    for arm, head in work["static_heads"].items():
        raw, _ = base.raw_score(head, rows)
        c = head["calibration"]
        result["static/" + arm] = expit(
            c["platt_slope"] * raw / c["temperature"] + c["platt_intercept"]
        ).tolist()
    return result


def selective_accept(work: Json, probabilities: Json) -> Json:
    """Apply all three sealed CAL policies; TEST labels are neither inputs nor outputs."""
    return {
        arm: {
            method: {
                alpha: bool(
                    cut["threshold"] is not None
                    and probabilities["static/" + arm] <= cut["threshold"]
                )
                for alpha, cut in policy["targets"].items()
            }
            for method, policy in methods.items()
        }
        for arm, methods in work["policies"].items()
    }


def telemetry(device: int) -> Json:
    """Augment memory evidence with utilization, power and temperature from nvidia-smi."""
    value = memory_telemetry(device)
    try:
        fields = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    str(device),
                    "--query-gpu=utilization.gpu,power.draw,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=15,
            )
            .strip()
            .split(",")
        )
        value.update(
            zip(
                ("utilization_gpu_pct", "power_w", "temperature_c"), map(float, fields), strict=True
            )
        )
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        value.update(status="unavailable", reason=str(error))
    return value


def worker(work: Json, raw: Path, process: int) -> Json:
    """Use the retained leased worker with QA prompts, then persist unload telemetry."""
    with patch.multiple(
        base,
        CLI=CLI,
        TASK=TASK,
        SUBSTRATE=SUBSTRATE,
        progress=progress,
        identity=identity,
        predict=predict,
        scrc_accept=selective_accept,
        token_lengths=token_lengths,
        telemetry=telemetry,
    ):
        result = base.worker(work, raw, process)
    for sample in result["gpu_telemetry"]:
        sample["experiment_id"] = 9828
        sample["concurrent_model_count"] = 1
    result["concurrent_model_count"] = 1
    after = dict(
        telemetry(1),
        stage="after_unload",
        process=process,
        experiment_id=9828,
        runner_selection=RUNNER,
        concurrent_model_count=1,
    )
    result["gpu_telemetry"].append(after)
    result["telemetry_complete"] = result["telemetry_complete"] and after["status"] == "measured"
    atomic_json(raw / "runtime.json", result)
    return dict(result)


def measure(work: Json, raw: Path, deadline: float) -> list[Json]:
    """Spawn three sequential fresh native processes with sanitized CUDA flags."""
    with patch.multiple(base, CLI=CLI, progress=progress, identity=identity):
        return base.measure(work, raw, deadline)


def adapt(work: Json, raw: Path) -> Json:
    """Time the actual six V830 learners and their unchanged causal shadow bundle.

    Individual paper runtimes cannot be inferred from a shared bundle. Its four
    V830 traces are descriptive proxies, with the original formulas retained.
    """
    began, meter = time.monotonic(), Meter()
    progress("adaptation_prepare_before")
    prepared = meter.call("released_CAL_and_designs", online.prepare, work["online_work"])
    progress("adaptation_prepare_after durable_learning_before")
    state = meter.call("durable_six_arm_learning", online.drive, prepared, raw / "learning")
    progress("durable_learning_after shadow_bundle_before")
    before = canonical_hash(state)
    shadows = meter.call("guard_bundle", online.shadows, prepared, state)
    progress("shadow_bundle_after")
    envelope = json.loads((raw / "learning/state.json").read_bytes())
    tracks = shadows["v830_shadows_summary"]["tracks"]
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
        guard_tracks=tracks,
        individual_paper_cost_s=None,
        individual_operation_cost_s=None,
        cost_accounting="Four named V830 guards plus retained historical shadows share guard_bundle; nested work is not double counted; individual paper costs unavailable.",
        scope="Actual Exp9826 six-arm TRAIN450 learning and CAL150 promotion; 15 causal blocks; read-only HONEST_HEURISTIC monitors, not paper reproduction or coverage certification.",
        state_reference=ref(raw / "learning/state.json"),
        gate_policy=POLICY,
        phase_timings_s={"01_adaptation_complete": time.monotonic() - began},
        runner_identity=identity(),
    )
    atomic_json(raw / "adaptation.json", result)
    return result


def external_map() -> list[Json]:
    """Map verified primary sources to possible operations without local acceleration claims."""
    leads = [
        (
            "FuncCode",
            "https://arxiv.org/abs/2609.26067",
            "KAN head storage/evaluation",
            "Function-space codebooks and hardware-aware quantization; memory compression is not a latency speedup; match probability arithmetic and index costs.",
        ),
        (
            "BiKA",
            "https://arxiv.org/abs/2602.23455",
            "head comparator/accumulator evaluation",
            "Ultra96-V2 FPGA prototype replaces nonlinearities with binary thresholds; retraining and parity required.",
        ),
        (
            "Embedded_RISC_V",
            "https://arxiv.org/abs/2608.00737",
            "scalar spline evaluation warning",
            "Accuracy-comparable KAN branches were 8.0-13.5x slower on RV64GC U74 without vectors; parameter savings do not establish latency or energy savings.",
        ),
        (
            "IEDG",
            "https://arxiv.org/abs/2609.37043",
            "discrete energy sampling",
            "Stagewise Boltzmann guidance needs a discrete target and error controls; no replacement for frozen Qwen forwards or logistic refits.",
        ),
        (
            "million_pbit_18_FPGA",
            "https://arxiv.org/abs/2606.25313",
            "Ising sampling",
            "One million p-bits across 18 FPGAs; graph encoding and boundary communication change costs; no local hardware run.",
        ),
        (
            "KANELÉ",
            "https://arxiv.org/abs/2512.12850",
            "LUT spline head inference",
            "FPGA2026 quantization/pruning and LUT mapping need native probability parity and synthesis; external speed ratios excluded from Amdahl.",
        ),
        (
            "EBR",
            "https://arxiv.org/abs/2611.08977",
            "latent energy descent",
            "Energy-Based Reasoners require a trained recurrent energy model, not a frozen GGUF backend substitution.",
        ),
        (
            "OpenESM",
            "https://arxiv.org/abs/2610.33005",
            "latent energy steering and generation",
            "Current arXiv title OpenEBFM; energy-steered foundation architecture requires pretraining, unlike this zero-generation service.",
        ),
        (
            "Extropic_Z1",
            "https://extropic.ai/writing/from-one-to-one-billion",
            "physical sparse Ising sampling",
            "Vendor hardware lead requires graph mapping, access, noise and sampling validation.",
        ),
        (
            "Extropic_Z1T",
            "https://extropic.ai/writing/z1t",
            "sparse transformer-like inference",
            "Vendor energy-efficiency claim concerns redesigned probabilistic models, not native frozen Qwen GGUF execution.",
        ),
        (
            "Extropic_THRML",
            "https://github.com/extropic-ai/thrml",
            "JAX graphical-model simulation",
            "Simulation timings do not measure physical TSU throughput.",
        ),
        (
            "Extropic_Torx",
            "https://extropic.ai/writing/from-one-to-one-billion",
            "stochastic program representation",
            "Compiler semantics and target graph must be validated before integration.",
        ),
        (
            "Extropic_Thermalizers",
            "https://extropic.ai/writing/from-one-to-one-billion",
            "stochastic transition compilation",
            "Variational compilation requires approximation-error and hardware validation.",
        ),
        (
            "Logical_Intelligence_Kona",
            "https://logicalintelligence.com/kona",
            "constraint verification",
            "Vendor Kona 1.0 requires a matched decision workload and independent correctness evidence.",
        ),
        (
            "Logical_Intelligence_Aleph",
            "https://alephprover.logicalintelligence.com/docs",
            "Lean4 proof validation",
            "Formal theorem proving needs a formal specification; does not estimate HaluEval error probabilities.",
        ),
        (
            "jaxKAN",
            "https://github.com/srigas/jaxKAN",
            "KAN fit/inference",
            "Match frozen spline definitions, precision, transfer and compilation costs.",
        ),
        (
            "kanx",
            "https://github.com/stergiosba/kanx",
            "JAX KAN approximation",
            "Initial experimental approximation needs matched basis and probability parity.",
        ),
        (
            "burn-efficient-kan",
            "https://github.com/VlaDexa/burn-efficient-kan",
            "Rust Burn KAN fit/inference",
            "Validate backend kernels, spline arithmetic and gradients on native exported heads.",
        ),
        (
            "isax",
            "https://github.com/lockwo/isax",
            "Ising simulation",
            "Graph encoding and mixing validation required; simulation is not p-bit hardware evidence.",
        ),
        (
            "RustIsing",
            "https://github.com/tchaumeny/RustIsing",
            "Rust Ising simulation",
            "A lattice simulator is not a general logistic optimizer or LLM accelerator.",
        ),
    ]
    return [
        dict(
            lead=n,
            source_url=url,
            verifier_operation=op,
            integration_gap=gap,
            evidence_class="external_estimate_only",
            local_speedup_claim=False,
            local_speedup=None,
            checked_on="2026-12-05",
            verification_method="primary_source_web_read",
        )
        for n, url, op, gap in leads
    ]


def scores(
    work: Json,
    rows: list[Json],
    runs: list[Json],
    adaptation: Json,
    checks: list[Json],
    coverage: Json,
) -> Json:
    """Require executed current-code checks; historical health is never a gate input."""
    validated = (
        REQUIRED <= {r["name"] for r in checks}
        and all(r["passed"] for r in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("excluded") == 0
        and bool(coverage.get("per_file"))
        and all(r["statements"] and not r["missing"] for r in coverage["per_file"])
    )
    service = (
        reduce_rows(work, rows)["service_complete"]
        and len(runs) == 3
        and {r["process"] for r in runs} == {0, 1, 2}
        and len({r["pid"] for r in runs}) == 3
        and all(
            r["forward_count"] == 200
            and r["error"] is None
            and r.get("oom_count") == 0
            and r.get("telemetry_complete") is True
            and any(
                g.get("stage") == "after_unload" and g.get("status") == "measured"
                for g in r["gpu_telemetry"]
            )
            for r in runs
        )
        and all(r["scrc_accept"] == work["expected_scrc"][r["item_id"]] for r in rows)
    )
    durable = (
        adaptation["readback_exact"]
        and adaptation["noninterference"]
        and adaptation["updates"] == 90
        and adaptation["completed_blocks"] == 15
        and adaptation["test_label_access_count"] == 0
    )
    return dict(
        service_cost_ready_score=int(validated and service),
        adaptation_cost_ready_score=int(validated and durable),
        cost_inventory_ready_score=int(validated and service and durable),
    )


def qualify(raw: Path, deadline: float = float("inf")) -> tuple[list[Json], Json]:
    """Trace only newly owned files with zero exclusions and AST consumer discovery."""
    with patch.multiple(base, OWNED=OWNED, TEST=TEST, progress=progress):
        return base.qualify(raw, deadline)


def health_run(raw: Path, timeout: float = 600.0) -> Json:
    """Run historical cost/V830/E2E tests then the full suite once under one health cap."""
    began, receipts = time.monotonic(), []
    for name, args in [
        (
            "historical_health",
            [
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                "tests/python/test_dialogue_complete_cost_9815.py",
                "tests/python/test_qa_prospective_energy_9825.py",
                "tests/python/test_qa_shifted_self_learning_9826.py",
                "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
                "tests/python/test_restricted_decision_audit_8210.py",
            ],
        ),
        ("repository_health", ["tests/python", "-q"]),
    ]:
        receipts.append(
            command(
                name,
                [str(ROOT / ".venv/bin/pytest"), *args],
                raw,
                max(0.01, min(600.0, timeout) - (time.monotonic() - began)),
            )
        )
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
    """Keep bulky measured rows in hashed sidecars and publish auditable reductions."""
    rows = [r for run in runs for r in run["rows"]]
    summary = reduce_rows(work, rows)
    readiness = scores(work, rows, runs, adaptation, checks, coverage)
    verdict = "positive" if all(readiness.values()) else "null"
    timing = []
    for boundary in ("warm_uncached", "cached_head_only"):
        selected = [r for r in rows if r["boundary"] == boundary]
        total = sum(r["complete_clock_s"] for r in selected)
        timing.append(
            dict(
                boundary=boundary,
                n=len(selected),
                wall_time_s=total,
                mean_wall_time_s=total / len(selected) if selected else None,
                absolute_metric=sum(r["status"] == "completed" for r in selected),
            )
        )
    evidence = raw / "measurements.json"
    if retained is None:
        atomic_json(
            evidence,
            dict(
                runs=runs,
                adaptation=adaptation,
                gate_policy=POLICY,
                phase_timings_s=dict(phases),
                runner_identity=identity(),
            ),
        )
    return dict(
        experiment_id=9828,
        milestone="2026.12.830",
        task_id=TASK,
        run_date=date,
        duration_s=time.monotonic() - began,
        phase_timings_s=dict(phases),
        runner_identity=identity(),
        runner_selection=RUNNER,
        concurrent_model_count=1,
        task_classification="compute_bound",
        phase_timing_basis="nondecreasing cumulative monotonic elapsed seconds from invocation start",
        random_seed=830828,
        MODEL_SPECS=MODEL_SPECS,
        target_model=MODEL_SPECS[0]["hf_id"],
        inference_substrate=SUBSTRATE,
        inference_substrate_class="model_load_no_generation",
        requested_inference_substrate_class="model_load_no_generation",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=POLICY,
        health_run=health,
        honest_verdict="complete_" + verdict + "_v830_qa_complete_cost",
        verdict_class=verdict,
        **readiness,
        max_cross_process_prob_diff=summary["max_cross_process_prob_diff"],
        exact_expected_match_rate=summary["exact_expected_match_rate"],
        cold_model_load_timings_s=[r.get("model_load_s") for r in runs],
        gpu_telemetry=[g for r in runs for g in r.get("gpu_telemetry", [])],
        adaptation_guard_overhead=adaptation,
        amdahl_ceiling_summary=amdahl(rows),
        external_hardware_operation_map=external_map(),
        rows=timing,
        per_unit_rows=[
            {k: r[k] for k in ("process", "item_id", "boundary", "status", "complete_clock_s")}
            for r in rows
        ],
        measurement_reference=ref(evidence) if retained is None else retained,
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        preconditions_checked=[
            dict(resource="authenticated_native_runtime_heads_and_QA_order", available=True),
            dict(resource="exclusive_gpu1", available=len(runs) == 3),
        ],
        sample_size_budget=dict(
            intended_items=100,
            fresh_processes=3,
            intended_forwards=600,
            completed_forwards=sum(r.get("forward_count", 0) for r in runs),
            independent_questions=100,
            probability_comparisons=summary["compared_probability_rows"],
        ),
        current_work_receipts=[r.get("current_work_receipt", {}) for r in runs],
        source_references=work["source_references"],
        code_references=[ref(ROOT / p) for p in [*OWNED, TEST]],
        runtime_references=[r["runtime_reference"] for r in runs if "runtime_reference" in r],
        root=work["root"],
        qualified_runtime_config_pad512=work["config"],
        test_label_access_count=0,
        claim_scope="Native probability parity and measured service cost; no TEST efficacy or local external-hardware acceleration claim.",
        methodology="Three sequential fresh exclusive-GpuLease GPU1 processes, one native flash-attention Qwen model each. First100 sealed HaluEval/qa TEST300 items; 600 memory-cleared padded512 teacher-forced forwards, no generation. Frozen eleven Exp9825 heads and all three CAL-only selective policies. Actual six-arm Exp9826 TRAIN450 adaptation with CAL150 promotion and durable checkpoints; four V830 monitors share a read-only shadow bundle, with no paper-reproduction claim. Wall-clock timing is descriptive only.",
    )


def replay(path: Path) -> Json:
    """Authenticate retained bytes and independently recompute native scores and readiness."""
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
        rows = [r for run in runs for r in run["rows"]]
        for reference, run in zip(value["runtime_references"], runs, strict=False):
            retained = read(reference)
            require(all(retained[k] == run[k] for k in retained), "runtime_drift")
        for row in rows:
            predicted = predict(work, [row])
            require(
                set(predicted) == set(row["probabilities"])
                and all(abs(p[0] - row["probabilities"][a]) <= 1e-12 for a, p in predicted.items()),
                "native_score_drift",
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
        for key in [
            "max_cross_process_prob_diff",
            "exact_expected_match_rate",
            "rows",
            "per_unit_rows",
            "adaptation_guard_overhead",
            "amdahl_ceiling_summary",
            "external_hardware_operation_map",
            "honest_verdict",
            "verdict_class",
            "sample_size_budget",
            *scores(
                work,
                rows,
                runs,
                adaptation,
                value["gate_check_summary"],
                value["owned_statement_coverage"],
            ),
        ]:
            require(value[key] == expected[key], "reduction_drift_" + key)
        result["passed"] = True
    except (OSError, ValueError, KeyError, TypeError) as error:
        result["reason"] = str(error)
    result["phase_timings_s"] = {"01_replayed": time.monotonic() - began}
    return result


def main(argv: list[str] | None = None) -> int:
    """Bound live work, run current gates and one historical health run, then publish."""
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
    health = health_run(raw / "health", min(600.0, max(1.0, began + 4500 - time.monotonic())))
    phases["06_health_complete"] = time.monotonic() - began
    progress("health_run_after publication_before")
    publish(
        args.output,
        build(work, runs, adaptation, checks, coverage, health, phases, began, args.date, raw),
    )
    progress("publication_after_" + str(args.output))
    return 0
