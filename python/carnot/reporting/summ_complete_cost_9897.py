"""REQ-COST-9897: measure native HaluEval/summarization service and released-feedback costs.

Frozen native helpers run unchanged. Scoped bindings select this milestone's
public requests and heads; the evaluator vault is never opened.
"""

from __future__ import annotations

import argparse
from datetime import datetime, UTC
from functools import partial
import json
import os
from pathlib import Path
import time
from typing import Any
from unittest.mock import patch

import numpy as np
from scipy.special import expit

from carnot.reporting import dialogue_complete_cost_9815 as base
from carnot.reporting import fever_complete_cost_9841 as reference
from carnot.reporting import summ_admission_9893 as admission
from carnot.reporting import summ_cohort_authority_9888 as cohort
from carnot.reporting import summ_prospective_energy_9894 as static
from carnot.reporting import summ_shifted_self_learning_9895 as online
from carnot.reporting import prmbench_prospective_energy_9868 as certification
from carnot.reporting import qa_complete_cost_9828 as qa
from carnot.reporting.complete_cost_worker_v822 import Meter
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file
from carnot.reporting.dialogue_prospective_energy_9812 import decision
from carnot.reporting.halueval_admission_9788 import require

Json = dict[str, Any]
ROOT = base.ROOT
NAME = "experiment_9897_v835_summ_complete_cost"
TASK = "exp9897-summ-complete-cost"
CLI = "scripts/experiments/" + NAME + ".py"
TEST = "tests/python/test_v835_summ_complete_cost_9897.py"
SPEC = "openspec/capabilities/v835-summ-complete-cost-9897/spec.md"
OWNED = ["python/carnot/reporting/summ_complete_cost_9897.py", CLI]
POLICY, RUNNER = qa.POLICY, qa.RUNNER
SUBSTRATE = "live_gpu1_llama_cpp_qwen38_27b_pad512_no_generation"
MODEL_SPECS = ["unsloth/Qwen3.8-27B-GGUF"]
PHASES = ("model_setup", "forward_pass", "output_persistence", "validation", "orchestration")
GUARDS = ("cfc_pac", "citeguard", "paraphrase", "duet", "hardnet")
REQUIRED = base.REQUIRED
read, ref, publish = base.read, base.ref, base.publish
native_identity = base.identity
PINS = {
    "results/experiment_9774_v826_pad512_runtime_determinism.json": "sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7",
    "results/experiment_9894_v835_summ_prospective_energy.json": "sha256:f76338b306abed9f4450b22324990574786a334d33fdfec4c8c11139a9fddf12",
    "results/experiment_9895_v835_summ_shifted_self_learning.json": "sha256:3c961f94f01b9394eabd23deb47576cde044821764cb842ea9250df52040e83a",
}


def progress(phase: str) -> None:
    """Flush boundaries and long-loop progress for the supervising operator."""
    print("[exp9897] " + phase, flush=True)


def identity() -> Json:
    """Bind observations to the actual process and single-model GPU1 runner."""
    return dict(native_identity(), cli=CLI, task_id=TASK)


def span(start: float, end: float, pid: int) -> Json:
    """Keep absolute monotonic endpoints for an independent disjointness check."""
    require(np.isfinite([start, end]).all() and end >= start, "invalid_phase_span")
    return dict(start_monotonic_s=start, end_monotonic_s=end, duration_s=end - start, owner_pid=pid)


def phase_valid(phases: Json) -> bool:
    """Reject missing, overlapping and invalid spans without a speed threshold."""
    if set(phases) != set(PHASES) or not all(phases.values()):
        return False
    ordered = sorted((s for g in phases.values() for s in g), key=lambda s: s["start_monotonic_s"])
    return bool(
        all(
            np.isfinite([s["start_monotonic_s"], s["end_monotonic_s"], s["duration_s"]]).all()
            and s["end_monotonic_s"] >= s["start_monotonic_s"]
            and s["duration_s"] == s["end_monotonic_s"] - s["start_monotonic_s"]
            for s in ordered
        )
        and all(
            a["end_monotonic_s"] <= b["start_monotonic_s"] for a, b in zip(ordered, ordered[1:])
        )
    )


def source(root: Path) -> Json:
    """Authenticate frozen heads, public order and feedback without opening a vault."""
    progress("retained_inputs_read_before")
    refs = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    runtime, frozen, shifted = [read(r) for r in refs]
    require(
        all(
            type(v["experiment_id"]) is int and v["experiment_id"] == n
            for v, n in [(runtime, 9774), (frozen, 9894), (shifted, 9895)]
        ),
        "upstream_identity_drift",
    )

    def load(reference: Json) -> Json:
        refs.append(reference)
        return read(reference)

    config = runtime["qualified_runtime_config_pad512"]
    admitted = load(frozen["source_references"]["admission"])
    require(
        config == admitted["qualified_runtime_config_pad512"]
        and config["rung_id"] == "gpu1_fa_fp32_nographs_nb512"
        and config["pad_length"]
        == config["llama_kwargs"]["n_batch"]
        == config["llama_kwargs"]["n_ubatch"]
        == 512
        and config["llama_kwargs"]["flash_attn"] is True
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
    heads = load(frozen["fitted_heads_reference"])
    predictions = [
        r
        for r in load(frozen["full_prediction_reference"])["rows"]
        if r["static_role"] == "TEST300"
    ]
    seal = load(frozen["prediction_seal_reference"])
    online_seal = load(shifted["online_prediction_seal_reference"])
    export = load(shifted["fitted_online_heads_reference"])
    checkpoint = load(shifted["checkpoint_references"][0])
    request_path = Path(shifted["checkpoint_references"][0]["path"]).parent.parent / "request.json"
    request = load(ref(request_path))
    state = checkpoint["state"]
    require(
        checkpoint["sha256"] == canonical_hash(state)
        and state["request_hash"] == canonical_hash(request)
        and state["heads"] == export["heads"]
        and state["block"] == 15
        and frozen["summ_static_predictions_ready_score"] == 1
        and shifted["summ_online_predictions_ready_score"] == 1
        and seal["test300_label_access_count"]
        == online_seal["test300_label_access_count"]
        == state["test300_label_access_count"]
        == 0
        and online_seal["test300_labels_accessed"] is False,
        "seal_or_online_state_drift",
    )
    public = load(frozen["source_references"]["roster"])["rows"]
    splits = load(frozen["source_references"]["features"])["static"]["splits"]
    panel = [r for r in public if r["static_role"] == "TEST300"]
    ids = [r["item_id"] for r in panel]
    require(
        len(ids) == len(set(ids)) == len(predictions) == 300
        and ids == [r["item_id"] for r in predictions] == [r["item_id"] for r in splits["TEST300"]]
        and all(i.startswith("halueval/summarization:") for i in ids),
        "test_order_drift",
    )
    arms = {
        prefix + a: h
        for k, prefix in [("heads", "static/"), ("pure_heads", "pure/")]
        for a, h in heads[k].items()
    }
    policies = {
        prefix + a: p
        for k, prefix in [("lane_a_policies", "static/"), ("lane_b_policies", "pure/")]
        for a, p in heads[k].items()
    }
    expected, decisions = {}, {}
    for row in predictions:
        values = {
            prefix + a: v
            for k, prefix in [("arms", "static/"), ("pure_arms", "pure/")]
            for a, v in row[k].items()
        }
        expected[row["item_id"]] = {a: v["probability"] for a, v in values.items()}
        decisions[row["item_id"]] = {
            a: {k: v[k] for k in ("decision", "selective_accept")} for a, v in values.items()
        }
    require(len(arms) == 30 and set(arms) == set(policies), "head_scope_drift")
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
        certification_cuts=heads["lane_b_policies"][static.PRIMARY]["eclosure_cal150"][
            "threshold_sequence"
        ],
        expected=expected,
        expected_scrc=decisions,
        online_work=request,
        online_state=state,
        source_references=refs,
    )


def predict(work: Json, rows: list[Json]) -> Json:
    """Evaluate the exact frozen float64 heads without fitting or outcome inputs."""
    return {
        a: expit(
            h["calibration"].get("platt_slope", 1.0)
            * static.raw_score(h, rows)
            / h["calibration"]["temperature"]
            + h["calibration"].get("platt_intercept", 0.0)
        ).tolist()
        for a, h in work["static_heads"].items()
    }


def selective_accept(work: Json, probabilities: Json) -> Json:
    """Apply native CAL150 thresholds and typed decisions in both sealed lanes."""
    result = {}
    for arm, policy in work["policies"].items():
        p = probabilities[arm]
        selected = {
            method: {
                a: bool(v["deploy"][min(100, int(np.ceil(p * 100)))])
                if method == "score_evalue_cal150"
                else bool(v["threshold"] is not None and p <= v["threshold"])
                for a, v in settings["targets"].items()
            }
            for method, settings in policy.items()
            if isinstance(settings, dict) and "targets" in settings
        }
        result[arm] = dict(decision=decision(p), selective_accept=selected)
    return result


def token_lengths(model: Any, row: Json) -> Json:
    """Retokenize the public question and candidate without consulting correctness."""
    return dict(cohort.measure(model, row, row["candidate"]))


def telemetry(device: int) -> Json:
    """Expose missing sensors explicitly and bind observations to this loaded model."""
    value = qa.telemetry(device)
    for key in ("utilization_gpu_pct", "used_mb", "free_mb", "power_w", "temperature_c"):
        value.setdefault(key, None)
    return dict(
        value,
        experiment_id=9897,
        task_id=TASK,
        observation_status="observed" if value["status"] == "measured" else "unavailable",
        pid=os.getpid(),
        concurrent_model_count=1,
        runner_selection=RUNNER,
    )


def worker(work: Json, raw: Path, process: int) -> Json:
    """Instrument the unchanged leased dual-pass worker with disjoint native spans."""
    phases: Json = {name: [] for name in PHASES}
    current, started = "orchestration", time.monotonic()
    completed_forwards = 0

    def switch(name: str) -> None:
        nonlocal current, started
        ended = time.monotonic()
        phases[current].append(span(started, ended, os.getpid()))
        current, started = name, ended

    def heartbeat(phase: str) -> None:
        nonlocal completed_forwards
        progress(phase)
        for suffix, name in [
            ("model_load_before", "model_setup"),
            ("model_load_after", "orchestration"),
            ("forward_before", "forward_pass"),
            ("forward_after", "orchestration"),
            ("unload_before", "validation"),
        ]:
            if phase.endswith(suffix):
                switch(name)
        if phase.endswith("forward_after"):
            completed_forwards += 1
            if completed_forwards % 40 == 0:
                progress(f"process_{process}_items_{completed_forwards // 2}/100")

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
        features=admission.features,
        telemetry=telemetry,
    ):
        result = base.worker(work, raw, process)
    for sample in result["gpu_telemetry"]:
        sample.update(
            experiment_id=9897, task_id=TASK, concurrent_model_count=1, runner_selection=RUNNER
        )
    completed = [s for s in result["gpu_telemetry"] if s["stage"] == "forward_completed"]
    for segment, sample in zip(phases["forward_pass"], completed, strict=False):
        segment["gpu_telemetry"] = sample
    result["gpu_telemetry"].append(dict(telemetry(1), stage="after_unload", process=process))
    result.update(
        concurrent_model_count=1,
        loaded_model=work["native_references"][0],
        phase_timings_s=phases,
        phase_timing_basis="disjoint absolute monotonic spans; sensor sampled after each forward",
    )
    switch("output_persistence")
    atomic_json(raw / "runtime.json", result)
    phases["output_persistence"].append(span(started, time.monotonic(), os.getpid()))
    atomic_json(raw / "runtime.json", result)
    progress(f"process_{process}_persistence_after")
    return dict(result)


def command(name: str, argv: list[str], raw: Path, timeout: float) -> Json:
    """Supervise calls with flushed boundaries and 45-second child heartbeats."""
    progress(name + "_before")
    result = online.command(name, argv, raw, timeout)
    progress(name + "_after")
    return result


def measure(work: Json, raw: Path, deadline: float) -> list[Json]:
    """Use three fresh sequential native children under the shared safety deadline."""
    with patch.multiple(base, CLI=CLI, progress=progress, identity=identity, command=command):
        return base.measure(work, raw, deadline)


def released_labels(work: Json, rows: list[Json], role: str) -> Json:
    """Read only previously released feedback from the authenticated online checkpoint."""
    require(
        role in ("TRAIN450", "CAL150")
        and bool(rows)
        and all(r["static_role"] == role for r in rows),
        "forbidden_label_role",
    )
    allowed = dict(work["online_state"]["outcomes"])
    allowed.update(
        {
            work["online_work"]["rows"][i]["item_id"]: y
            for i, y in zip(
                work["online_work"]["cal"], work["online_work"]["guard_labels"], strict=True
            )
        }
    )
    return {r["item_id"]: allowed[r["item_id"]] for r in rows}


def adapt(work: Json, raw: Path) -> Json:
    """Replay durable learning and causal guards from released feedback, with no vault IO."""
    meter = Meter()
    progress("durable_adaptation_before")

    def reader(reference: Json, rows: list[Json], role: str) -> Json:
        return released_labels(work, rows, role)

    with patch.multiple(online, read_labels=reader, progress=progress):
        state = meter.call("learning", online.drive, work["online_work"], raw / "learning")
    progress("durable_adaptation_after guard_bundle_before")
    before = canonical_hash(state)
    shadows = meter.call("guard_bundle", online.v835_shadows, work["online_work"], state)
    progress("guard_bundle_after pure_CAL150_before")
    cal = [work["online_work"]["rows"][i] for i in work["online_work"]["cal"]]
    arm = "pure/" + static.PRIMARY
    p = predict(work, cal)[arm]
    policy = work["policies"][arm]
    y = work["online_work"]["guard_labels"]
    fst = meter.call(
        "minimum_support_oof_quantile_fst_cp",
        static.fst_cp,
        p,
        y,
        policy["fst_cp_cal150"]["threshold_sequences"],
    )
    family = {}
    for key, head in work["static_heads"].items():
        if key.startswith("pure/") and key != arm:
            family[key] = meter.call(
                "hierarchical_family_fst_cp",
                static.fst_cp,
                predict(work, cal)[key],
                y,
                work["policies"][key]["fst_cp_family_cal150"]["threshold_sequences"],
                static.FAMILY_DELTA,
            )
    hierarchy = dict(
        primary_alpha=0.1,
        primary_passed=fst["targets"]["0.1"]["certified"],
        primary=fst,
        family=family,
        promotion_allowed=bool(fst["targets"]["0.1"]["certified"]),
        scope="Family calculations are timed diagnostics; promotion requires primary alpha=.1 success.",
    )
    closure = meter.call("eclosure", certification.eclosure, p, y, work["certification_cuts"])
    envelope = json.loads((raw / "learning/state.json").read_bytes())
    result = dict(
        updates=len(state["guards"]),
        completed_blocks=state["block"],
        readback_exact=envelope["sha256"] == canonical_hash(state) and envelope["state"] == state,
        noninterference=canonical_hash(state) == before,
        test300_label_access_count=0,
        evaluator_vault_opened=False,
        component_clocks_s=meter.clocks,
        cpu_clocks_s=meter.cpu,
        complete_clock_s=sum(meter.clocks.values()),
        guard_tracks=shadows["tracks"],
        pure_CAL_certification=dict(
            arm=arm, fst_cp=fst, primary_first_hierarchical_fst_cp=hierarchy, eclosure=closure
        ),
        individual_paper_cost_s=None,
        paraphrase_uq=dict(
            status="unavailable",
            reason="No independent paraphrase pairs in sealed views",
            measured=False,
        ),
        cost_accounting="Shared CFC-PAC/CiteGuard BH-FDR/Paraphrase-UQ/DUET/Screened HardNet++ diagnostic bundle; separate primary-first hierarchical FST-CP and e-Closure; disjoint clocks.",
        scope="Actual released-feedback five-arm durable adaptation; HONEST_HEURISTIC paper-inspired diagnostics, no paper reproduction or unconditional guarantee.",
        state_reference=ref(raw / "learning/state.json"),
        gate_policy=POLICY,
        runner_identity=identity(),
    )
    atomic_json(raw / "adaptation.json", result)
    progress("pure_CAL150_after")
    return result


def amdahl(rows: list[Json], adaptation: Json) -> list[Json]:
    """Report component ceilings without using any measured speed as a verdict gate."""
    return reference.amdahl(rows, adaptation)


def scores(
    work: Json,
    rows: list[Json],
    runs: list[Json],
    adaptation: Json,
    checks: list[Json],
    coverage: Json,
) -> Json:
    """Gate current executed code, native parity and evidence; historical health is separate."""
    result = base.scores(work, rows, runs, adaptation, checks, coverage)
    fields = {"utilization_gpu_pct", "used_mb", "free_mb", "power_w", "temperature_c"}
    valid = bool(runs) and all(
        r.get("lease_owner", {}).get("task_id") == TASK
        and r.get("runner_selection") == RUNNER
        and r.get("concurrent_model_count") == 1
        and r.get("loaded_model") == work["native_references"][0]
        and phase_valid(r["phase_timings_s"])
        and bool(r["gpu_telemetry"])
        and all(fields <= set(s) and s["status"] == "measured" for s in r["gpu_telemetry"])
        for r in runs
    )
    result["service_cost_ready_score"] *= int(valid)
    result["adaptation_cost_ready_score"] *= int(
        adaptation["completed_blocks"] == 15
        and adaptation["test300_label_access_count"] == 0
        and set(GUARDS) <= {t["key"] for t in adaptation["guard_tracks"]}
    )
    result["cost_inventory_ready_score"] = int(all(result.values()))
    return dict(result)


def qualify(raw: Path, deadline: float = float("inf")) -> tuple[list[Json], Json]:
    """Trace all owned statements and AST-discovered consumers with zero exclusions."""
    with patch.multiple(base, OWNED=OWNED, TEST=TEST, progress=progress, command=command):
        return base.qualify(raw, deadline)


def health_run(raw: Path, timeout: float = 240.0) -> Json:
    """Run unchanged historical/E2E and repository suites once as bounded health."""
    with patch.multiple(reference, command=command, progress=progress):
        return reference.health_run(raw, timeout)


def external_map() -> list[Json]:
    """Retain supplied leads and verified citation corrections without local speed claims."""
    leads = [
        (
            "2611.11543 distributed digital Ising cost models up to 1M spins",
            "https://arxiv.org/abs/2611.11543",
            "distributed Ising sweep cost decomposition",
            "citation_mismatch: supplied ID is Infinite sumsets via model theory; matched title is 2611.23883",
            "https://arxiv.org/abs/2611.23883",
        ),
        (
            "2603.03719 stochastic Ising NQS",
            "https://arxiv.org/abs/2603.03719",
            "NQS Ising sampling and autocorrelation accounting",
            "citation_mismatch: supplied ID is OTFS/VOFDM spectrum; matched paper is 2504.18359v2, revised March2026",
            "https://arxiv.org/abs/2504.18359",
        ),
        (
            "2611.41793 Screened HardNet++",
            "https://arxiv.org/abs/2611.41793",
            "constraint Jacobian screening",
            "AC power-flow constraints require matched local constraint encoding",
            None,
        ),
        (
            "dcharlot-physicalai-bmi/efa",
            "https://github.com/dcharlot-physicalai-bmi/efa",
            "Rust/WebGPU EBM latent verification",
            "Different learned energy architecture; validate objective, transfer and calibrated decisions",
            None,
        ),
        (
            "dcharlot-physicalai-bmi/ferrotherm",
            "https://github.com/dcharlot-physicalai-bmi/ferrotherm",
            "Gibbs sampling and joules ledger",
            "Separate device-model energy from measured watts; validate mixing and IO",
            None,
        ),
        (
            "AndresCdo/kan-rust",
            "https://github.com/AndresCdo/kan-rust",
            "fixed-grid cubic spline heads",
            "Match basis, dtype, gradients and native probability/decision parity",
            None,
        ),
        (
            "VlaDexa/burn-efficient-kan",
            "https://github.com/VlaDexa/burn-efficient-kan",
            "Rust Burn KAN evaluation",
            "Match backend kernels, basis and transfer costs",
            None,
        ),
        (
            "srigas/jaxKAN",
            "https://github.com/srigas/jaxKAN",
            "JAX KAN training/inference",
            "Measure compilation and transfers with identical spline definitions",
            None,
        ),
        (
            "Extropic Z1",
            "https://extropic.ai/writing/from-one-to-one-billion",
            "physical sparse Ising sampling",
            "Requires hardware access, graph compilation and distribution validation",
            None,
        ),
        (
            "Extropic THRML",
            "https://github.com/extropic-ai/thrml",
            "JAX hypergraphical-model simulation",
            "Simulation does not establish physical Z1 performance",
            None,
        ),
        (
            "Logical Intelligence Kona",
            "https://logicalintelligence.com/kona",
            "constraint reasoning",
            "Vendor system needs matched constraints and independent validity checks",
            None,
        ),
        (
            "Logical Intelligence Aleph",
            "https://alephprover.logicalintelligence.com/docs",
            "Lean4 proof validation",
            "Formal statements and verified proofs do not estimate HaluEval probabilities",
            None,
        ),
    ]
    return [
        dict(
            lead=name,
            source_url=url,
            verifier_operation=op,
            integration_gap=gap,
            corrected_source_url=corrected,
            evidence_class="external_estimate_only",
            citation_status="mismatch_corrected" if corrected else "primary_source_observed",
            local_speedup_claim=False,
            local_speedup=None,
            checked_on="2026-12-06",
            verification_method="primary_source_web_read; operation mapping is inference",
        )
        for name, url, op, gap, corrected in leads
    ]


def amortization(runs: list[Json]) -> Json:
    """Project reuse of a loaded model from measured loads and persistent request costs."""
    loads = [r["model_load_s"] for r in runs if r.get("model_load_s") is not None]
    selected = [row for run in runs for row in run["rows"] if row["boundary"] == "warm_uncached"]
    per_item = [
        dict(
            process=r["process"],
            item_id=r["item_id"],
            dual_forward_s=r["component_clocks_s"]["forward"],
            persistent_service_s=r["complete_clock_s"],
        )
        for r in selected
    ]
    mean_load = float(np.mean(loads)) if loads else None
    shard_service = sum(r["persistent_service_s"] for r in per_item) / len(runs) if runs else 0.0
    return dict(
        measured_items=len(selected),
        cold_model_load_timings_s=loads,
        mean_cold_model_load_s=mean_load,
        per_item_steady_state=per_item,
        mean_dual_forward_s=float(np.mean([r["dual_forward_s"] for r in per_item]))
        if per_item
        else None,
        first_item_included=True,
        model_remains_resident_between_items=True,
        shard_items=100,
        measured_shard_service_s=shard_service,
        multi_shard_reuse_projection=[
            dict(
                shard_count=n,
                fresh_process_total_s=n * (mean_load + shard_service),
                persistent_total_s=mean_load + n * shard_service,
                saved_model_load_s=(n - 1) * mean_load,
                load_amortized_per_item_s=mean_load / (100 * n),
            )
            for n in (1, 3, 10, 100)
        ]
        if mean_load is not None
        else [],
        affects_gate=False,
        local_speedup_claim=False,
        assumptions="Equal 100-item shards and measured mean cold load/service; one resident model, no contention or cache degradation; projection only.",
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
    """Publish explicit V835 identity and reductions over hash-bound measurement bytes."""
    with patch.multiple(
        qa,
        OWNED=OWNED,
        TEST=TEST,
        identity=identity,
        scores=scores,
        external_map=external_map,
        amdahl=partial(amdahl, adaptation=adaptation),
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
        experiment_id=9897,
        task_id=TASK,
        milestone="2026.12.835",
        random_seed=9897,
        inference_substrate=SUBSTRATE,
        MODEL_SPECS=MODEL_SPECS,
        target_model=dict(
            work["native_references"][0],
            inference_weights_loaded=True,
            inference_invoked=True,
            quantization="Q4_K_M",
        ),
        honest_verdict="complete_" + verdict + "_v835_summ_complete_cost",
        verdict_class=verdict,
        process_count=len(runs),
        total_live_forwards=sum(r.get("forward_count", 0) for r in runs),
        cross_process_max_abs_diff=value["max_cross_process_prob_diff"],
        native_decision_parity_rate=float(
            bool(runs)
            and all(
                r["scrc_accept"] == work["expected_scrc"][r["item_id"]]
                for run in runs
                for r in run["rows"]
            )
        ),
        test300_label_access_count=0,
        evaluator_vault_opened=False,
        phase_timing_basis="Disjoint absolute monotonic start/end/duration spans, grouped by phase and owner PID; no cumulative clocks. Forward sensor samples are taken immediately after each compute span. Parent wait gaps and final seal write excluded.",
        methodology="Three fresh sequential exclusive GpuLease GPU1 native pad512 FP32 flash-attention processes, 200 memory-cleared teacher-forced forwards each on the first100 sealed HaluEval/summarization TEST300 requests, 600 total, zero generated tokens. Both frozen Exp9894 15-head lanes and native CAL150 policies. Exp9895 durable adaptation replays only sealed released TRAIN450/CAL150 feedback; evaluator vault never opened. Shared V835 CFC-PAC/CiteGuard/Paraphrase-UQ/DUET/Screened HardNet++ diagnostic bundle and separately measured primary pure minimum-support OOF-quantile FST-CP/e-Closure. Timing descriptive; no TEST efficacy, theorem-reproduction or external local-speedup claim.",
    )
    value["preconditions_checked"] = dict(
        authenticated_exp9774_exp9894_exp9895=True,
        sealed_test_order=True,
        test300_labels_accessed=False,
        evaluator_vault_opened=False,
        native_runtime_unchanged=True,
    )
    timestamp_path = raw / "task_timestamps.json"
    value["task_timestamps"] = (
        json.loads(timestamp_path.read_bytes())
        if timestamp_path.exists()
        else dict(started_utc="fixture", ended_utc="fixture")
    )
    value["persistent_model_amortization_summary"] = amortization(runs)
    value["resumed_live_measurements"] = bool(work.get("resumed_live_measurements"))
    value["code_references"] = [ref(ROOT / p) for p in [*OWNED, TEST, SPEC]]
    return dict(value)


def replay(path: Path) -> Json:
    """Authenticate bytes and independently recompute scores, policies and reductions."""
    try:
        value = json.loads(path.read_bytes())
        require(
            value["reproducibility_checksum"]
            == canonical_hash({k: v for k, v in value.items() if k != "reproducibility_checksum"}),
            "checksum_drift",
        )
        for r in [
            *value["source_references"],
            *value["code_references"],
            *value["runtime_references"],
            value["measurement_reference"],
        ]:
            require(sha256_file(Path(r["path"])) == r["sha256"], "evidence_hash_drift")
        work = source(Path(value["root"]))
        work["resumed_live_measurements"] = value["resumed_live_measurements"]
        require(value["source_references"] == work["source_references"], "source_drift")
        evidence = read(value["measurement_reference"])
        runs, adaptation = evidence["runs"], evidence["adaptation"]
        for r, run in zip(value["runtime_references"], runs, strict=False):
            require(read(r) == {k: run[k] for k in read(r)}, "runtime_drift")
        for run in runs:
            for row in run["rows"]:
                predicted = predict(work, [row])
                require(
                    set(predicted) == set(row["probabilities"])
                    and all(
                        abs(v[0] - row["probabilities"][a]) <= 1e-12 for a, v in predicted.items()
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
            time.monotonic(),
            value["run_date"],
            path.parent,
            retained=value["measurement_reference"],
        )
        require(
            all(
                value[k] == v
                for k, v in expected.items()
                if k not in ("duration_s", "runner_identity", "task_timestamps")
            ),
            "aggregate_drift",
        )
        return dict(passed=True, gate_policy=POLICY)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, reason=str(error), gate_policy=POLICY)


def main(argv: list[str] | None = None) -> int:
    """Qualify before measurement, verify a candidate, then publish once after health."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261206")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--resume-live", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        result = replay(args.replay)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    if args.worker:
        work = json.loads((args.worker / "work.json").read_bytes())
        return int(worker(work, args.worker, work.get("process", 0))["error"] is not None)
    if args.date != "20261206":
        parser.error("date must be 20261206")
    began = time.monotonic()
    task_started_utc = datetime.now(UTC).isoformat()
    raw = args.output.parent / "raw" / NAME / str(time.time_ns())
    retained: Json = {}
    if args.resume_live:
        raw = args.resume_live.parent
        prior = json.loads((args.resume_live / "process-0/work.json").read_bytes())
        began = prior["invocation_began"]
        task_started_utc = json.loads((raw / "task_timestamps.json").read_bytes())["started_utc"]
        retained = read(ref(raw / "measurements.json"))
    phases: Json = retained.get("phase_timings_s", {n: [] for n in PHASES})
    atomic_json(raw / "task_timestamps.json", dict(started_utc=task_started_utc, ended_utc=None))
    progress("authentication_before")
    started = time.monotonic()
    work = source(ROOT)
    work["resumed_live_measurements"] = bool(args.resume_live)
    ended = time.monotonic()
    phases["orchestration"].append(span(started, ended, os.getpid()))
    progress("authentication_after owned_checks_before")
    checks, coverage = qualify(raw / "checks", began + 1200)
    phases["validation"].append(span(ended, time.monotonic(), os.getpid()))
    require(bool(checks) and all(r["passed"] for r in checks), "pre_gpu_owned_checks_failed")
    work["invocation_began"] = began
    progress("owned_checks_after live_measurement_before")
    runs = retained["runs"] if args.resume_live else measure(work, raw / "live", began + 3300)
    for run in [] if args.resume_live else runs:
        for name, segments in run.get("phase_timings_s", {}).items():
            phases[name].extend(segments)
    progress("live_measurement_after adaptation_before")
    started = time.monotonic()
    adaptation = retained["adaptation"] if args.resume_live else adapt(work, raw / "adaptation")
    require(time.monotonic() <= began + 3300, "measurement_process_safety_deadline")
    phases["orchestration"].append(span(started, time.monotonic(), os.getpid()))
    health: Json = dict(
        ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
    )
    candidate = raw / "candidate.json"
    progress("adaptation_after candidate_before")
    started = time.monotonic()
    value = build(work, runs, adaptation, checks, coverage, health, phases, began, args.date, raw)
    phases["output_persistence"].append(span(started, time.monotonic(), os.getpid()))
    publish(candidate, value)
    progress("candidate_after artifact_gates_before")
    started = time.monotonic()
    for name, arguments in [
        ("cold_replay", [str(ROOT / CLI), "--replay", str(candidate)]),
        ("verifier_check", ["scripts/adversarial_verify.py", "--json", str(candidate)]),
        ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]:
        receipt = command(
            name,
            [str(ROOT / ".venv/bin/python"), *arguments],
            raw / "qa",
            min(180.0, max(1.0, began + 4500 - time.monotonic())),
        )
        if name == "verifier_check":
            receipt = online.verifier_check(receipt)
            receipt["max_severity"] = max(
                [
                    0,
                    *[
                        r["max_severity"]
                        for r in receipt.get("verifier_report", {}).get("reports", [])
                    ],
                ]
            )
        checks.append(receipt)
    progress("artifact_gates_after health_run_before")
    health = health_run(raw / "health", min(240.0, max(1.0, began + 4500 - time.monotonic())))
    phases["validation"].append(span(started, time.monotonic(), os.getpid()))
    progress("health_run_after publication_before")
    started = time.monotonic()
    atomic_json(
        raw / "task_timestamps.json",
        dict(started_utc=task_started_utc, ended_utc=datetime.now(UTC).isoformat()),
    )
    final = build(
        work,
        runs,
        adaptation,
        checks,
        coverage,
        health,
        phases,
        began,
        args.date,
        raw,
        retained=value["measurement_reference"],
    )
    phases["output_persistence"].append(span(started, time.monotonic(), os.getpid()))
    require(time.monotonic() < began + 4800, "publication_process_safety_deadline")
    publish(args.output, final)
    progress("publication_after_" + final["honest_verdict"])
    return int(final["cost_inventory_ready_score"] != 1)
