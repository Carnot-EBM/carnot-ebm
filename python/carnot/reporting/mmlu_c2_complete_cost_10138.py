"""REQ-V853-MMLU-COST-1..6: Measure native C2 costs without evaluator access."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any
from unittest.mock import patch

import numpy as np

from carnot.reporting import codeagent_cost_and_factorial_shift_10043 as prior
from carnot.reporting import codeagent_native_service_cost_10065 as native
from carnot.reporting import mmlu_shifted_self_learning_10136 as online
from carnot.reporting.acl_admission_9986 import derive, pool, topk
from carnot.reporting.mmlu_logits_a_10122 import features as native_features
from carnot.reporting.codeagent_cost_and_factorial_shift_10043 import predict
from carnot.reporting.complete_cost_worker_v822 import Meter
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file
from carnot.reporting.halueval_admission_9788 import ref, require
from carnot.reporting.mmlupro_admission_9957 import semantic, trace_values
from carnot.reporting.pad1024_runtime_worker_9981 import telemetry as gpu_sample
from carnot.reporting.pad512_runtime_runner_9774 import command as run_command
from carnot.reporting.mmlu_admission_10134 import read, temperatures
from carnot.reporting.mmlu_logits_a_10122 import prepare as tokenize
from carnot.reporting.dialogue_prospective_energy_9812 import matrix
from carnot.reporting.wiki_complete_cost_10015 import cost_summaries, health_run, verifier_check

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = 10138, "exp10138-mmlu-c2-complete-cost", "2026.12.853"
NAME = "experiment_10138_v853_mmlu_c2_complete_cost"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v853_mmlu_c2_complete_cost_10138.py"
SPEC = "openspec/capabilities/v853-mmlu-c2-complete-cost-10138/spec.md"
OWNED = ["python/carnot/reporting/mmlu_c2_complete_cost_10138.py", CLI]
POLICY, RUNNER = "current_milestone_only_v1", "single_gpu_leased_gpu1"
MODEL_HASH = "sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169"
HEADS_HASH = "sha256:373f09f4970e8511494fed6710804fdda8e2f2a81b0f9ec1f23dec8e0688ac64"
MODEL_SPECS = ["unsloth/Qwen3.8-27B-GGUF"]
REQUIRED = native.REQUIRED
PINS = {
    "experiment_10078_v849_zero_shift_chunked1024_runtime.json": "sha256:e65650af6f3311284f2046f54c47fc395d50eb50ee1bfcb1b3c682ac6026dba2",
    "experiment_10135_v853_mmlu_prospective_energy.json": "sha256:4910146d0d50548e7c0da07fac104a6c0159d293094d565009dfb7128f382070",
    "experiment_10136_v853_mmlu_shifted_self_learning.json": "sha256:9fba5a97c16f06f76060f6db096bb0ee55ff23cc9273993652bdc739fcbf4adc",
    "experiment_10134_v853_mmlu_admission.json": "sha256:a377a70c915d1a252f8b3e3c58c969b2d319660e9c0c23b0eb0263bfdff685f8",
    "experiment_10106_v851_ragtruth_data2txt_c2_complete_cost.json": "sha256:26ee7459b3117fad35972eaf86e1e5c121717fe88368b80e0f7977317b5c6b0d",
}


def progress(message: str) -> None:
    """Flush each phase so long calls stay visible."""
    print(f"[exp10138] phase={message} utc={datetime.now(UTC).isoformat()}", flush=True)


def envelope(blocked: bool = False) -> Json:
    """Bind task identity to the retained model bytes."""
    return dict(
        experiment_id=EXPERIMENT,
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        random_seed=EXPERIMENT,
        MODEL_SPECS=MODEL_SPECS,
        inference_substrate_class="blocked_no_run" if blocked else "model_load_no_generation",
        inference_substrate="live_gpu1_frozen_gguf_pad1024_dual_teacher_forcing",
        generated_tokens=0,
        label_access_count=0,
        evaluator_vault_opened=False,
        verifier_is_oracle=False,
        target_model=dict(hf_id=MODEL_SPECS[0], sha256=MODEL_HASH, quantization="Q4_K_M"),
    )


def source(root: Path) -> Json:
    """Read public inputs and released states. Keep source labels closed."""
    progress("source_before")
    refs = [dict(path=str(root / "results" / name), sha256=h) for name, h in PINS.items()]
    runtime, frozen, shifted, admission, baseline = [read(r) for r in refs]

    def load(reference: Json) -> Any:
        refs.append(reference)
        return read(reference)

    config = runtime["qualified_runtime_config"]
    kw = config["llama_kwargs"]
    require(
        config["pad_length"] == 1024
        and kw["n_batch"] == kw["n_ubatch"] == 512
        and kw["n_ctx"] == 2048
        and kw["flash_attn"] is True
        and config["reset_method"] == "memory_clear"
        and config["env_vars"]["CUDA_VISIBLE_DEVICES"] == "1",
        "c2_runtime_drift",
    )
    authority = load(frozen["source_references"]["authority"])
    panel = load(authority["public_roster_reference"])["rows"][:100]
    static = load(admission["admitted_views_reference"]["static"])["splits"]["TRAIN360"]["rows"][
        :100
    ]
    predictions = load(frozen["full_prediction_reference"])["rows"][:100]
    fitted = load(frozen["fitted_heads_reference"])
    require(
        len(panel) == len({r["item_id"] for r in panel}) == 100
        and all(r["static_role"] == "TRAIN360" and r["source_split"] == "validation" for r in panel)
        and [r["selection_order"] for r in panel] == list(range(100))
        and all(
            [r["item_id"] for r in rows] == [r["item_id"] for r in panel]
            for rows in (static, predictions)
        )
        and len(fitted["heads"]) == 30,
        "public_population_drift",
    )
    for row in static:
        row["features"] = head_aliases(row["features"])
    fitted = dict(
        heads=fitted["heads"],
        policies={
            a: {
                lane: dict(targets={"0.1": p[key]["targets"]["0.1"]})
                for lane, p, key in [
                    ("fst_cp", policy, "fst_cp"),
                    ("ecrc", policy["ecrc_and_slice"], "ecrc"),
                ]
            }
            for a, policy in fitted["policies"].items()
        },
    )
    seal = load(shifted["online_seal_reference"])
    online_work = load(seal["work_reference"])
    state = load(
        ref(Path(seal["work_reference"]["path"]).parent.parent / "recovery/full/state.json")
    )
    require(
        state["sha256"] == canonical_hash(state["state"])
        and len(state["state"]["outcomes"]) == 360
        and state["state"]["block"] == 12,
        "released_state_drift",
    )
    runtime_work = load(runtime["work_reference"])
    work = dict(
        root=str(root),
        panel=panel,
        test_features=static,
        fitted=fitted,
        config=config,
        fitted_heads_reference=frozen["fitted_heads_reference"],
        admitted_dataset_reference=admission["admitted_views_reference"]["static"],
        configs={"native": config},
        pad_token_id=runtime_work["pad_token_id"],
        native_references=runtime_work["native_references"],
        source_references=refs,
        expected={
            r["item_id"]: {a: p["probability"] for a, p in r["arms"].items()} for r in predictions
        },
        expected_decisions={
            r["item_id"]: {
                a: {
                    lane: {"0.1": "accept" if p["accepts"][lane] else "abstain"}
                    for lane in ("fst_cp", "ecrc")
                }
                for a, p in r["arms"].items()
            }
            for r in predictions
        },
        online_work=online_work,
        online_state=state["state"],
        c3_baselines=[],
        cross_family_baseline=dict(
            experiment_id=10106,
            corpus="RAGTruth Data2txt",
            reference=refs[4],
            latency=baseline["complete_service_latency_summary"],
            amdahl=baseline["amdahl_ceiling_summary"],
        ),
        adaptation_reference=dict(experiment_id=10136, phase_timings_s=shifted["phase_timings_s"]),
    )
    work["real_heads_preflight"] = real_heads_preflight(work)
    progress("source_after")
    return work


def bindings() -> Json:
    """Scope reused helpers to this milestone without changing shared files."""
    return dict(
        EXPERIMENT=EXPERIMENT,
        TASK=TASK,
        MILESTONE=MILESTONE,
        CLI=CLI,
        TEST=TEST,
        SPEC=SPEC,
        OWNED=OWNED,
        ROOT=ROOT,
        progress=progress,
    )


def prepare(model: Any, item: Json, work: Json, pad: int) -> Json:
    """Check literal tokens before padding both independent passes."""
    tokenize(model, item)
    require(max(len(item["tokens_" + m]) for m in ("cond", "uncond")) <= pad, "padding_overflow")
    return {
        m: item["tokens_" + m] + [work["pad_token_id"]] * (pad - len(item["tokens_" + m]))
        for m in ("cond", "uncond")
    }


def features(c: Any, u: Any, tokens: list[int]) -> Json:
    """Rebuild every MMLU design from both live vocabulary matrices."""
    value = native_features(c, u, tokens)
    signals = trace_values(value)
    designs, _ = derive(signals, topk(value), tokens)
    designs.update(semantic(signals))
    designs.update(
        {
            k: value[k]
            for k in (
                "localized_contrastive_energy",
                "probability_length_rich",
                "raw_energy",
                "energy_donor",
                "legacy_raw_energy",
                "localized_energy_summary_11",
            )
        }
    )
    temp = temperatures(value)
    for mode in ("conditional", "unconditional"):
        for row in temp[mode]:
            for name in ("free_energy_t", "internal_energy_t", "entropy_t", "heat_capacity_t"):
                designs[f"{mode}_T{row['temperature']}_{name}"] = pool(
                    np.asarray(row[name], dtype=np.float64)
                )
        designs[mode + "_tecp_entropy"] = pool(
            np.asarray(value["token_potentials"][mode]["entropy_t"])
        )
        for rank in range(4):
            designs[f"{mode}_rank_gap_{rank + 1}"] = pool(
                np.asarray(value[mode + "_rank_gaps_t"])[:, rank]
            )
        for field in ("energy_range_t", "entropy_range_t"):
            designs[mode + "_hallufield_" + field] = pool(
                np.asarray(value["hallu_field"][mode][field])
            )
    return head_aliases(designs)


def head_aliases(values: Json) -> Json:
    """Build the four MMLU feature groups from admitted operands."""
    f = dict(values)
    f["spilled_energy_control"] = [f["localized_contrastive_energy"][i] for i in [0, 7, 8, 9, 10]]
    f["rank_gap_energy"] = [
        v
        for m in ("conditional", "unconditional")
        for rank in range(1, 5)
        for v in f[f"{m}_rank_gap_{rank}"]
    ]
    f["fes_free_energy_proxy"] = [
        v for m in ("conditional", "unconditional") for v in f[m + "_T1.0_free_energy_t"]
    ]
    f["hallufield_thermo_energy"] = [
        v
        for m in ("conditional", "unconditional")
        for field in ("energy_range_t", "entropy_range_t")
        for v in f[m + "_hallufield_" + field]
    ]
    return f


def real_heads_preflight(work: Json) -> Json:
    """Check actual released heads and public item zero before any GPU lease."""
    progress("real_heads_cpu_preflight_before")
    began = time.monotonic()
    reference = work["fitted_heads_reference"]
    require(reference["sha256"] == HEADS_HASH, "preflight_heads_hash")
    heads = read(reference)["heads"]
    require(heads == work["fitted"]["heads"] and len(heads) == 30, "preflight_heads_drift")
    row = read(work["admitted_dataset_reference"])["splits"]["TRAIN360"]["rows"][0]
    require(
        row["item_id"] == work["panel"][0]["item_id"]
        and row["static_role"] == "TRAIN360"
        and row["selection_order"] == 0,
        "preflight_public_item_drift",
    )
    values = head_aliases(row["features"])
    required = {key for head in heads.values() for key in head.get("feature_groups", [])}
    require(required <= values.keys(), "preflight_feature_keys")
    designs = {
        arm: matrix(
            [dict(features=values)], head["feature_groups"], head.get("drop_shared_length", False)
        ).tolist()
        for arm, head in heads.items()
    }
    require(set(heads.keys()) <= set(designs.keys()), "preflight_design_keys")
    probabilities, decisions = predict(work, values)
    item = row["item_id"]
    error = max(abs(p - work["expected"][item][arm]) for arm, p in probabilities.items())
    require(error <= 1e-12 and decisions == work["expected_decisions"][item], "preflight_parity")
    result = dict(
        passed=True,
        head_count=len(heads),
        item_id=item,
        fitted_heads_reference=reference,
        admitted_dataset_reference=work["admitted_dataset_reference"],
        required_feature_keys=sorted(required),
        design_keys=sorted(designs),
        max_abs_probability_diff=error,
        decision_parity_rate=1.0,
        gpu_lease_acquired=False,
        duration_s=time.monotonic() - began,
        timing_affects_gate=False,
    )
    progress("real_heads_cpu_preflight_after_duration_s=" + str(result["duration_s"]))
    return result


def save_logits(path: Path, **matrices: Any) -> None:
    """Keep exact matrix hashes without storing gigabytes of raw floats."""
    atomic_json(
        path,
        dict(
            storage="full_float32_matrix_sha256",
            matrices={
                k: dict(
                    shape=list(v.shape),
                    dtype=str(v.dtype),
                    sha256="sha256:"
                    + hashlib.sha256(memoryview(np.ascontiguousarray(v))).hexdigest(),
                )
                for k, v in matrices.items()
            },
        ),
    )


def telemetry(index: int) -> Json:
    """Stamp physical GPU samples with the current task identity."""
    return dict(gpu_sample(index), milestone=MILESTONE, experiment_id=EXPERIMENT, task_id=TASK)


def worker(work: Json, raw: Path, process: int) -> Json:
    """Run the leased worker with MMLU tokenization and designs."""
    preflight = real_heads_preflight(work)
    with (
        patch.multiple(
            prior,
            **bindings(),
            envelope=envelope,
            prepare=prepare,
            features=features,
            gpu_sample=telemetry,
        ),
        patch.object(np, "savez", save_logits),
    ):
        result = prior.worker(work, raw, process)
    result["real_heads_preflight"] = preflight
    publish(raw / "runtime.json", result)
    return result


def command(name: str, argv: list[str], raw: Path, timeout: float) -> Json:
    """Expose both boundaries of every bounded subprocess."""
    progress(name + "_before")
    value = run_command(name, argv, raw, timeout)
    progress(name + "_after")
    return value


def measure(work: Json, raw: Path, deadline: float) -> list[Json]:
    """Run three fresh GPU1 processes before the measurement deadline."""
    with patch.multiple(native, **bindings(), envelope=envelope, command=command):
        return native.measure(work, raw, deadline)


def adapt(work: Json, raw: Path) -> Json:
    """Replay released training state and time adaptation and guards separately."""
    progress("adaptation_before")
    meter = Meter()

    def reader(current: Json, indices: list[int], role: str, severities: Json) -> Json:
        require(
            role == "TRAIN360" and all(current["rows"][i]["static_role"] == role for i in indices),
            "forbidden_label_role",
        )
        ids = [current["rows"][i]["item_id"] for i in indices]
        severities.update({i: work["online_state"]["severities"][i] for i in ids})
        return {i: work["online_state"]["outcomes"][i] for i in ids}

    with patch.object(online, "read_labels", reader), patch.object(online, "progress", progress):
        state = meter.call(
            "durable_learning_KAN_CL", online.drive, work["online_work"], raw / "learning"
        )
    before = canonical_hash(state)
    tracks = meter.call("diagnostic_guards", online.shadows, work["online_work"], state)
    saved = json.loads((raw / "learning/state.json").read_bytes())
    result = dict(
        completed_blocks=state["block"],
        released_count=len(state["outcomes"]),
        label_access_count=0,
        evaluator_vault_opened=False,
        readback_exact=saved["sha256"] == canonical_hash(state) and saved["state"] == state,
        noninterference=before == canonical_hash(state),
        component_clocks_s=meter.clocks,
        complete_clock_s=sum(meter.clocks.values()),
        state_reference=ref(raw / "learning/state.json"),
        guard_tracks=tracks,
        source_comparison=dict(
            work["adaptation_reference"],
            current_adaptation_and_guards_s=sum(meter.clocks.values()),
            comparison_scope="Exp10136 includes startup and recovery. Timing does not gate readiness.",
            affects_gate=False,
        ),
        scope="Replay released TRAIN360 state. Keep source labels closed.",
    )
    atomic_json(raw / "adaptation.json", result)
    progress("adaptation_after")
    return result


def qualify(raw: Path, deadline: float) -> tuple[list[Json], Json]:
    """Gate owned statements and direct AST consumers with strict types."""
    with patch.multiple(prior, **bindings(), command=command):
        return prior.qualify(raw, deadline)


def reductions(work: Json, runs: list[Json]) -> Json:
    """Reduce matrix hashes and compare all matched native head decisions."""
    require(len(runs) == 3 and all(len(r["rows"]) == 100 for r in runs), "measurement_population")
    pairs = [(a, b) for run in runs[1:] for a, b in zip(runs[0]["rows"], run["rows"], strict=True)]
    require(all(a["item_id"] == b["item_id"] for a, b in pairs), "pair_identity_drift")
    exact = all(
        a["logits_reference"]["sha256"] == b["logits_reference"]["sha256"] for a, b in pairs
    )
    prep = all(r["prep_tensor_equal"] for run in runs for r in run["rows"]) and all(
        a["tensor_sha256"] == b["tensor_sha256"] for a, b in pairs
    )
    errors: list[float] = []
    agrees: list[bool] = []
    for run in runs:
        for row in run["rows"]:
            item = row["item_id"]
            require(set(row["probabilities"]) == set(work["fitted"]["heads"]), "head_inventory")
            for arm, p in row["probabilities"].items():
                errors.append(abs(p - work["expected"][item][arm]))
                agrees.extend(
                    row["decisions"][arm][lane] == work["expected_decisions"][item][arm][lane]
                    for lane in ("fst_cp", "ecrc")
                )
    return dict(
        cross_process_max_abs_drift=0.0 if exact else None,
        max_cross_process_prob_diff=max(
            abs(a["probabilities"][h] - b["probabilities"][h])
            for a, b in pairs
            for h in work["fitted"]["heads"]
        ),
        native_max_abs_prob_diff=max(errors),
        native_decision_parity_rate=sum(agrees) / len(agrees),
        shared_prep_ab_max_abs_diff=0.0 if prep else None,
        all_prep_tensors_equal=prep,
        drift_basis="Equal hashes bind complete float32 matrices. Different hashes leave numeric drift unmeasured.",
    )


def scores(work: Json, measured: Json, checks: list[Json], coverage: Json, reduced: Json) -> Json:
    """Keep health and timing outside readiness decisions."""
    qa = (
        bool(checks)
        and REQUIRED <= {c["name"] for c in checks if c["passed"]}
        and all(c["passed"] for c in checks)
    )
    qa = qa and work.get("real_heads_preflight", {}).get("passed") is True
    qa = qa and coverage.get("percent_covered") == 100.0 and coverage.get("excluded") == 0
    runs, adaptation = measured["runs"], measured["adaptation"]
    ids = [r["item_id"] for r in work.get("panel", [])]
    integrity = len(runs) == 3 and len({r["pid"] for r in runs}) == 3 and len(ids) == 100
    integrity = integrity and all(
        r["error"] is None
        and r["forward_count"] == 200
        and [v["item_id"] for v in r["rows"]] == ids
        and r["config"] == work["config"]
        and r["loaded_model"] == work["native_references"][0]
        and all(
            r[k] == envelope()[k]
            for k in (
                "task_id",
                "experiment_id",
                "milestone",
                "generated_tokens",
                "label_access_count",
                "evaluator_vault_opened",
            )
        )
        and r["lease_owner"]["task_id"] == TASK
        and r["lease_release"]["released"]
        and r["concurrent_model_count"] == 1
        and r["runner_selection"] == RUNNER
        and r["gpu_monitor_available"]
        and bool(r["gpu_telemetry"])
        and all(
            t["status"] == "measured"
            and t["index"] == 1
            and t["task_id"] == TASK
            and t["experiment_id"] == EXPERIMENT
            and t["milestone"] == MILESTONE
            and t["pid"] == r["pid"]
            for t in r["gpu_telemetry"]
        )
        for r in runs
    )
    service = (
        qa
        and integrity
        and all(
            reduced.get(k) == 0.0
            for k in (
                "cross_process_max_abs_drift",
                "max_cross_process_prob_diff",
                "shared_prep_ab_max_abs_diff",
            )
        )
    )
    service = (
        service
        and reduced["native_decision_parity_rate"] == 1.0
        and reduced["native_max_abs_prob_diff"] <= 1e-12
    )
    learning = (
        qa and adaptation.get("completed_blocks") == 12 and adaptation.get("released_count") == 360
    )
    learning = (
        learning
        and adaptation["readback_exact"]
        and adaptation["noninterference"]
        and adaptation["label_access_count"] == 0
    )
    return dict(
        c2_complete_cost_ready_score=int(bool(service and learning)),
        service_cost_ready_score=int(bool(service)),
        adaptation_cost_ready_score=int(bool(learning)),
        cost_inventory_ready_score=int(bool(service and learning)),
    )


def external_map() -> list[Json]:
    """Map checked external operations. Make no local hardware speed claim."""
    leads = [
        (
            "EnerGNN",
            "https://arxiv.org/abs/2610.33930",
            "Constrained energy minimization with mixed integer programming",
            "Map local decisions and constraints. Charge solver and transfer costs",
        ),
        (
            "KANELÉ",
            "https://arxiv.org/abs/2512.12850",
            "Quantized spline lookup tables on FPGA",
            "Match basis and precision. Measure synthesis and durable state costs",
        ),
        (
            "FunKANLite",
            "https://arxiv.org/abs/2609.36134",
            "Rank reduction and distillation for compact functional networks",
            "Match local scorer accuracy and precision. Measure all service costs",
        ),
        (
            "Distributed Digital Ising Machines",
            "https://arxiv.org/abs/2611.23883",
            "Compute, memory, synchronization, and communication cost terms",
            "Calibrate equivalent local operations and transfer costs",
        ),
        (
            "Kani",
            "https://model-checking.github.io/kani/",
            "Rust model checking with proof harnesses",
            "Add scorer invariant harnesses. Formal checks give no hardware speed evidence",
        ),
    ]
    return [
        dict(
            lead=n,
            source_url=u,
            verifier_operation=o,
            integration_gap=g,
            checked_on="2026-12-12",
            citation_status="primary_source_observed",
            verification_method="Primary web read. Operation mapping is an inference",
            evidence_class="external_operation_mapping_only",
            local_speedup_claim=False,
            local_speedup=None,
        )
        for n, u, o, g in leads
    ]


def mark(clock: Json, raw: Path, phase: str) -> None:
    """Close adjacent clock intervals and retain the task clock."""
    with patch.object(native, "progress", progress):
        native.mark(clock, raw, phase)


def publish(path: Path, value: Json) -> None:
    """Seal the primary payload and enforce its exact byte limit."""
    value["reproducibility_checksum"] = canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    require(
        len((json.dumps(value, indent=2, sort_keys=True) + "\n").encode()) < 10_000_000,
        "primary_json_size",
    )
    atomic_json(path, value)


def seal_measurements(raw: Path, work: Json, measured: Json) -> None:
    """Keep replay operands separate from source data and model reads."""
    keys = (
        "root",
        "config",
        "fitted",
        "expected",
        "expected_decisions",
        "native_references",
        "source_references",
        "c3_baselines",
        "cross_family_baseline",
        "real_heads_preflight",
    )
    current = {k: work[k] for k in keys if k in work}
    current["panel"] = [dict(item_id=r["item_id"]) for r in work.get("panel", [])]
    atomic_json(raw / "measurements.json", dict(measured, replay_work=current))


def build(
    work: Json,
    measured: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    clock: Json,
    raw: Path,
) -> Json:
    """Publish measured costs and fail closed when work remains incomplete."""
    with patch.multiple(
        native,
        **bindings(),
        envelope=envelope,
        scores=scores,
        reductions=reductions,
        external_map=external_map,
        cost_summaries=cost_summaries,
    ):
        value = native.build(work, measured, checks, coverage, health, clock, raw)
    value["run_date"] = "20261212"
    value["real_heads_preflight_parity_passed"] = work.get("real_heads_preflight", {}).get(
        "passed", False
    )
    value["real_heads_preflight"] = work.get("real_heads_preflight", {})
    value["honest_verdict"] = value["honest_verdict"].replace(
        "v848_codeagent_native_service_cost", "v853_mmlu_c2_complete_cost"
    )
    value["methodology"] = (
        "First 100 public cais/mmlu TRAIN360 items. Three fresh GPU1 processes retain Zero-Shift C2. "
        "Two memory-cleared forwards score each supplied answer. All 30 frozen Exp10135 heads are checked. "
        "Released Exp10136 state supplies CPU adaptation. Source labels and evaluator files stay closed. "
        "Costs and cross-family comparisons are descriptive. External leads give no local hardware speed evidence."
    )
    value["mmlu_c2_complete_cost_ready_score"] = value["c2_complete_cost_ready_score"]
    value["max_abs_head_prob_diff"] = value.pop("native_max_abs_prob_diff", None)
    value["spot_check_max_abs_logit_error"] = dict(
        conditional=value["cross_process_max_abs_drift"],
        unconditional=value["cross_process_max_abs_drift"],
        basis="SHA256 equality of complete float32 matrices across fresh processes",
    )
    value["external_hw_rust_map"] = value["external_hardware_rust_map"]
    value["complete_service_cost_summary"] = dict(
        service=value["complete_service_latency_summary"],
        adaptation=value["adaptation_guard_overhead"],
        verification_s={
            k: v
            for k, v in clock["phases"].items()
            if k in ("owned_gates", "cold_replay", "artifact_gates")
        },
        persistence="Per-item output and durable learning costs are included",
        timing_affects_gate=False,
    )
    value["cross_family_c2_amdahl_comparison"] = (
        [
            dict(work["cross_family_baseline"], affects_gate=False, local_speedup_claim=False),
            dict(
                experiment_id=EXPERIMENT,
                corpus="cais/mmlu",
                latency=value["complete_service_latency_summary"],
                amdahl=value["amdahl_ceiling_summary"],
                affects_gate=False,
                local_speedup_claim=False,
            ),
        ]
        if work.get("cross_family_baseline")
        else []
    )
    value["c2_vs_c3_cost_comparison"] = [
        dict(
            b,
            c2_latency=value["complete_service_latency_summary"],
            c2_peak_used_mb=value["gpu_memory_summary"]["peak_used_mb"],
            c2_config=work.get("config"),
            affects_gate=False,
            local_speedup_claim=False,
            comparison_scope="Descriptive comparison. Corpus, answer lengths, and context capacity differ.",
        )
        for b in work.get("c3_baselines", [])
    ]
    value["run_spec"].update(
        role="TRAIN360",
        preflight_target_s=2.0,
        measurement_cap_s=3300,
        runner_cap_s=4800,
        head_count=30,
        reference_experiment=10135,
    )
    return value


def replay(path: Path) -> Json:
    """Recompute claims from one hashed measurement sidecar with CPU reductions."""
    progress("cold_replay_before")
    try:
        value = json.loads(path.read_bytes())
        require(
            value["reproducibility_checksum"]
            == canonical_hash({k: v for k, v in value.items() if k != "reproducibility_checksum"}),
            "checksum_drift",
        )
        measured = read(value["measurement_reference"])
        clock = read(value["task_clock_reference"])
        for reference in value["code_references"]:
            require(sha256_file(Path(reference["path"])) == reference["sha256"], "code_hash_drift")
        expected = build(
            measured["replay_work"],
            measured,
            value["gate_check_summary"],
            value["owned_statement_coverage"],
            value["health_run"],
            clock,
            Path(value["measurement_reference"]["path"]).parent,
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
            measurement_complete=not bool(measured.get("blocker")),
            cpu_reduction_only=True,
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, reason=str(error), gate_policy=POLICY)
    finally:
        progress("cold_replay_after")


def heartbeat(stop: Any) -> None:
    """Keep native calls and subprocess waits visible every thirty seconds."""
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
    parser.add_argument("--date", default="20261212")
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
        if args.date != "20261212":
            parser.error("date must be 20261212")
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
                min(30.0, max(0.01, began + 4500 - time.monotonic())),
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
        health = health_run(raw / "health", min(300.0, max(0.01, began + 4750 - time.monotonic())))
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
