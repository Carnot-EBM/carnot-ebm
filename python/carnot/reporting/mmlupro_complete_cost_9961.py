"""REQ-COST-9961: measure native MMLU-Pro service without TEST300 labels.

The passed V837 supervisor remains read-only. V840 supplies native prompt
preparation, all frozen item heads, and released-feedback CPU adaptation.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

from carnot.reporting import tool_complete_cost_9923 as reference
from carnot.reporting import dialogue_complete_cost_9815 as supervisor
from carnot.reporting import qa_complete_cost_9828 as gpu
from carnot.reporting import pad512_runtime_9774 as runtime_module
from carnot.reporting import summ_complete_cost_9897 as timing
from carnot.reporting import mmlupro_logits_a_9954 as native
from carnot.reporting import mmlupro_admission_9957 as admission
from carnot.reporting import mmlupro_prospective_energy_9958 as static
from carnot.reporting import mmlupro_shifted_self_learning_9959 as online
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file
from carnot.reporting.complete_cost_worker_v822 import Meter
from carnot.reporting.halueval_admission_9788 import require
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9961_v840_mmlupro_complete_cost"
TASK = "exp9961-mmlupro-complete-cost"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v840_mmlupro_complete_cost_9961.py"
SPEC = "openspec/capabilities/v840-mmlupro-complete-cost-9961/spec.md"
OWNED = ["python/carnot/reporting/mmlupro_complete_cost_9961.py", CLI]
POLICY, RUNNER = "current_milestone_only_v1", "single_gpu_leased_gpu1"
SUBSTRATE = "live_gpu_gguf_qwen38_27b_pad512_service_cost"
MODEL_SPECS = ["unsloth/Qwen3.8-27B-GGUF"]
PHASES, REQUIRED = reference.PHASES, reference.REQUIRED
read, ref, publish = native.read, reference.ref, reference.publish
cache_key, reused, phase_valid = reference.cache_key, reference.reused, reference.phase_valid
summaries = reference.summaries
PINS = {
    "results/experiment_9958_v840_mmlupro_prospective_energy.json": "sha256:5564f133af1104643b812570fc8d794255f317605d3e2d597dfe1dc0fb0a2c8c",
    "results/experiment_9959_v840_mmlupro_shifted_self_learning.json": "sha256:25284d61c7cb23f8ad34b4311149e67ddf876a973c6eb658df804089f821dd30",
    "results/experiment_9774_v826_pad512_runtime_determinism.json": "sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7",
}
verifier_check = admission.verifier_check


def progress(phase: str) -> None:
    """Flush every phase boundary and supervisor heartbeat."""
    print("[exp9961] " + phase, flush=True)


def identity() -> Json:
    """Identify the actual V840 process that owns each receipt."""
    return dict(reference.native_identity(), cli=CLI, task_id=TASK)


def span(start: float, end: float, pid: int) -> Json:
    """Bind a closed monotonic interval to this task and process."""
    return dict(timing.span(start, end, pid), task_id=TASK, experiment_id=9961)


def record(raw: Path, phases: Json, name: str, segment: Json) -> None:
    """Append a closed interval without revising any previous journal entry."""
    previous = [s for group in phases.values() for s in group]
    require(
        not previous or max(s["end_monotonic_s"] for s in previous) <= segment["start_monotonic_s"],
        "overlapping_phase_receipts",
    )
    phases[name].append(segment)
    raw.mkdir(parents=True, exist_ok=True)
    with (raw / "phase_timings.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(phase=name, **segment)) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def source(root: Path) -> Json:
    """Authenticate sealed MMLU-Pro public prompts and released TRAIN360 only."""
    progress("source_read_before")
    refs = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    frozen, shifted, runtime = [read(r) for r in refs]
    require(
        type(frozen["experiment_id"]) is int
        and frozen["experiment_id"] == 9958
        and type(shifted["experiment_id"]) is int
        and shifted["experiment_id"] == 9959
        and frozen["milestone"] == shifted["milestone"] == "2026.12.840",
        "source_identity",
    )

    def load(r: Json) -> Json:
        refs.append(r)
        return dict(read(r))

    config = runtime["qualified_runtime_config_pad512"]
    require(
        config["rung_id"] == "gpu1_fa_fp32_nographs_nb512"
        and config["pad_length"]
        == config["llama_kwargs"]["n_batch"]
        == config["llama_kwargs"]["n_ubatch"]
        == 512
        and config["llama_kwargs"]["flash_attn"] is True
        and config["env_vars"] == runtime_module.ENV
        and config["reset_method"] == "memory_clear",
        "runtime_drift",
    )
    seal = load(frozen["prediction_seal_reference"])
    require(seal["test300_label_access_count"] == 0, "seal_label_exposure")
    roster = load(frozen["source_references"]["roster"])["rows"]
    feature_rows = load(frozen["source_references"]["features"])["rows"]
    features_table = [r for r in feature_rows if r["role"] == "TEST300"]
    predictions = [
        r
        for r in load(frozen["full_prediction_reference"])["rows"]
        if r["static_role"] == "TEST300"
    ]
    fitted = load(frozen["fitted_heads_reference"])
    panel = []
    for order, r in enumerate(roster):
        r.update(static_role=r["role"], selection_order=order)
        if r["role"] != "TEST300":
            continue
        r.update(answer=r["answer_text"], evidence_length_tertile=r["domain"])
        for mode, suffix in [("conditional", ""), ("unconditional", "_uncond")]:
            r["answer_start" + suffix], r["answer_end" + suffix] = r["answer_token_span"][mode]
        panel.append(r)
    ids = [r["item_id"] for r in panel]
    require(
        len(ids) == len(set(ids)) == 300
        and ids == [r["item_id"] for r in features_table] == [r["item_id"] for r in predictions]
        and all(i.startswith("mmlupro:") for i in ids)
        and [r["selection_order"] for r in panel] == list(range(600, 900))
        and len(fitted["heads"]) == 21,
        "sealed_order_or_heads_drift",
    )
    online_seal = load(shifted["online_seal_reference"])
    state = load(online_seal["checkpoint_references"][0])
    require(
        state["sha256"] == canonical_hash(state["state"])
        and state["state"]["block"] == 12
        and len(state["state"]["outcomes"]) == 360
        and set(state["state"]["outcomes"])
        == {r["item_id"] for r in roster if r["static_role"] == "TRAIN360"}
        and shifted["label_access_audit"]["TEST300"] == 0,
        "released_state_drift",
    )
    for row in features_table:
        row["features"]["raw_energy"] = row["features"]["legacy_raw_energy"]
    expected = {
        r["item_id"]: {a: v["probability"] for a, v in r["arms"].items()} for r in predictions
    }
    decisions = {
        r["item_id"]: {
            a: {k: v[k] for k in ("fst_cp_accept", "hgcrc_accept")} for a, v in r["arms"].items()
        }
        for r in predictions
    }
    progress("source_read_after")
    return dict(
        root=str(root),
        config=config,
        panel=panel[:100],
        protocol=dict(tokenizer="GGUF embedded; add_bos=False special=False", pad_length=512),
        test_features=features_table[:100],
        fitted=fitted,
        expected=expected,
        expected_decisions=decisions,
        online_state=state["state"],
        pad_token_id=runtime["work"]["pad_token_id"],
        native_references=[runtime["work"]["model"], *runtime["work"]["native_libraries"]],
        source_references=refs,
    )


def features(conditional: Any, unconditional: Any, tokens: list[int]) -> Json:
    """Recompute admitted semantic residual features from live teacher-forced logits."""
    value = admission.features(conditional, unconditional, tokens, "C")
    value.update(admission.semantic(admission.trace_values(value)))
    return value


def predict(work: Json, values: Json, group: str) -> tuple[Json, Json]:
    """Evaluate all frozen heads and both sealed acceptance decisions."""
    p = {
        a: float(static.probability(h, [dict(features=values)])[0])
        for a, h in work["fitted"]["heads"].items()
    }
    decisions = {}
    for a, v in p.items():
        policy = work["fitted"]["policies"][a]
        cut = policy["hgcrc"]["groups"][group]["threshold"]
        decisions[a] = dict(
            fst_cp_accept={
                k: bool(t["threshold"] is not None and v <= t["threshold"])
                for k, t in policy["fst_cp"]["targets"].items()
            },
            hgcrc_accept=bool(cut is not None and v <= cut),
        )
    return p, decisions


def prepare(model: Any, item: Json, work: Json) -> Json:
    """Retokenize literal claim prompts before constructing the padded tensors."""
    native.prepare(model, item)
    return {
        mode: np.asarray(
            item["tokens_" + mode] + [work["pad_token_id"]] * (512 - len(item["tokens_" + mode])),
            dtype=np.int32,
        ).tolist()
        for mode in ("cond", "uncond")
    }


def telemetry() -> Json:
    """Join real GPU1 sensors to the current task and model process."""
    measured = gpu.telemetry(1)
    return dict(
        measured,
        experiment_id=9961,
        task_id=TASK,
        pid=os.getpid(),
        gpu_monitor_available=measured["status"] == "measured",
        runner_selection=RUNNER,
        concurrent_model_count=1,
    )


def worker(work: Json, raw: Path, process: int) -> Json:
    """Use the passed lease/forward supervisor with V840 item-only adapters."""
    items = iter(work["panel"])

    def score(w: Json, values: Json) -> tuple[Json, Json]:
        return predict(w, values, next(items)["evidence_length_tertile"])

    adapters = SimpleNamespace(token_offsets=lambda *a: [], token_trace=lambda *a: {})
    with patch.multiple(
        reference,
        TASK=TASK,
        CLI=CLI,
        SUBSTRATE=SUBSTRATE,
        progress=progress,
        identity=identity,
        span=span,
        telemetry=telemetry,
        prepare=prepare,
        native=adapters,
        admission=SimpleNamespace(features=features),
        predict=score,
        localize=lambda *a: {},
    ):
        result = reference.worker(work, raw, process)
    result["experiment_id"] = 9961
    atomic_json(raw / "runtime.json", result)
    return result


def command(name: str, argv: list[str], raw: Path, timeout: float) -> Json:
    """Emit flushed boundaries around every supervised bounded subprocess."""
    progress(name + "_before")
    with patch.object(online, "progress", progress):
        result = online.command(name, argv, raw, timeout)
    progress(name + "_after")
    return result


def measure(work: Json, raw: Path, deadline: float) -> list[Json]:
    """Authenticate native bytes and launch three fresh sequential GPU1 children."""
    with patch.multiple(supervisor, CLI=CLI, progress=progress, identity=identity, command=command):
        return supervisor.measure(work, raw, deadline)


def qualify(raw: Path, deadline: float = float("inf")) -> tuple[list[Json], Json]:
    """Measure owned statements and AST consumers with zero coverage exclusions."""
    progress("ast_importer_check_before")
    consumers = code_importers(ROOT, OWNED, TEST)
    progress("ast_importer_check_after consumers=" + str(consumers))
    progress("owned_statement_coverage_before")
    with patch.multiple(supervisor, OWNED=OWNED, TEST=TEST, progress=progress, command=command):
        result = supervisor.qualify(raw, deadline)
    progress("owned_statement_coverage_after percent=" + str(result[1].get("percent_covered")))
    return result


def health_run(raw: Path, timeout: float) -> Json:
    """Run bounded historical and full Python health after all current gates."""
    with patch.multiple(supervisor, command=command, progress=progress):
        return supervisor.health_run(raw, timeout)


def released_labels(work: Json, rows: list[Json], role: str) -> Json:
    """Restrict adaptation feedback to already released TRAIN360 outcomes."""
    require(
        role == "TRAIN360" and bool(rows) and all(r["static_role"] == role for r in rows),
        "forbidden_label_role",
    )
    return {r["item_id"]: work["online_state"]["outcomes"][r["item_id"]] for r in rows}


def adapt(work: Json, raw: Path) -> Json:
    """Measure durable KAN-CL updates and named diagnostic guards on CPU."""
    progress("overhead_measurement_before")
    meter = Meter()
    online_work = meter.call("preparation", online.prepare, online.source(Path(work["root"])))

    def reader(reference: Json, rows: list[Json], role: str) -> Json:
        return released_labels(work, rows, role)

    with patch.multiple(online, read_labels=reader, progress=progress):
        state = meter.call(
            "durable_learning_including_KAN_CL", online.drive, online_work, raw / "learning"
        )
        before = canonical_hash(state)
        tracks = meter.call("HG_CRC_CSA_ConfigShift", online.shadows, online_work, state)
        tracks["v840_corrupted_feedback_ocp"] = meter.call(
            "V840_corrupted_feedback_OCP", online.corrupted_feedback_ocp, online_work, state
        )
    envelope = json.loads((raw / "learning/state.json").read_bytes())
    value = dict(
        completed_blocks=state["block"],
        test300_label_access_count=0,
        readback_exact=envelope["sha256"] == canonical_hash(state) and envelope["state"] == state,
        noninterference=before == canonical_hash(state),
        guard_names=["HG-CRC", "CSA", "ConfigShift", "KAN-CL", "Corrupted-Feedback OCP"],
        component_clocks_s=meter.clocks,
        cpu_clocks_s=meter.cpu,
        complete_clock_s=sum(meter.clocks.values()),
        guard_tracks=tracks,
        state_reference=ref(raw / "learning/state.json"),
        scope="Released TRAIN360 actual learning and V840 OCP / inherited causal proxy diagnostics; no TEST efficacy or paper reproduction claim",
    )
    atomic_json(raw / "adaptation.json", value)
    progress("overhead_measurement_after")
    return value


def reductions(work: Json, runs: list[Json]) -> Json:
    """Reduce all 5700 item-head comparisons and preparation equality receipts."""
    rows = [r for run in runs for r in run["rows"]]
    pairs = [(r, b) for run in runs[1:] for r, b in zip(run["rows"], runs[0]["rows"], strict=True)]
    return dict(
        max_cross_process_prob_diff=max(
            (
                abs(v - b["probabilities"][a])
                for r, b in pairs
                for a, v in r["probabilities"].items()
            ),
            default=None,
        ),
        native_max_abs_prob_diff=max(
            (
                abs(v - work["expected"][r["item_id"]][a])
                for r in rows
                for a, v in r["probabilities"].items()
            ),
            default=None,
        ),
        native_decision_parity_rate=sum(
            r["decisions"] == work["expected_decisions"][r["item_id"]] for r in rows
        )
        / len(rows)
        if rows
        else 0.0,
        all_prep_tensors_equal=bool(rows)
        and all(r["prep_tensor_equal"] for r in rows)
        and all(r["tensor_sha256"] == b["tensor_sha256"] for r, b in pairs),
        prep_reuse_max_abs_diff=0.0
        if rows
        and all(r["prep_tensor_equal"] for r in rows)
        and all(r["tensor_sha256"] == b["tensor_sha256"] for r, b in pairs)
        else None,
    )


def scores(
    work: Json, runs: list[Json], adaptation: Json, checks: list[Json], coverage: Json
) -> Json:
    """Gate current code and authenticated measurements; never gate wall time."""
    qa = bool(checks) and REQUIRED <= {r["name"] for r in checks if r["passed"]}
    qa = qa and all(r["passed"] for r in checks) and coverage.get("percent_covered") == 100.0
    qa = qa and coverage.get("excluded") == 0
    reduced = reductions(work, runs)
    ids = [r["item_id"] for r in work["panel"]]
    service = qa and len(runs) == 3 and len({r["pid"] for r in runs}) == 3
    service = service and all(
        run["error"] is None
        and run["forward_count"] == 200
        and run["generated_tokens"] == run["test300_label_access_count"] == 0
        and run["task_id"] == TASK
        and run["experiment_id"] == 9961
        and [r["item_id"] for r in run["rows"]] == ids
        and len(ids) == 100
        and all(set(r["probabilities"]) == set(work["fitted"]["heads"]) for r in run["rows"])
        and run["lease_owner"]["task_id"] == TASK
        and run["lease_release"]["released"]
        and run["loaded_model"] == work["native_references"][0]
        and run["concurrent_model_count"] == 1
        and run["runner_selection"] == RUNNER
        and phase_valid(run["phase_timings_s"])
        and run["gpu_monitor_available"]
        and bool(run["gpu_telemetry"])
        and all(
            t["status"] == "measured" and t["task_id"] == TASK and t["pid"] == run["pid"]
            for t in run["gpu_telemetry"]
        )
        for run in runs
    )
    service = service and reduced["max_cross_process_prob_diff"] == 0.0
    service = service and reduced["prep_reuse_max_abs_diff"] == 0.0
    service = service and reduced["all_prep_tensors_equal"]
    service = service and reduced["native_decision_parity_rate"] == 1.0
    service = service and reduced["native_max_abs_prob_diff"] is not None
    service = service and reduced["native_max_abs_prob_diff"] <= 1e-6
    adaptation_ok = qa and adaptation["completed_blocks"] == 12
    adaptation_ok = adaptation_ok and adaptation["test300_label_access_count"] == 0
    adaptation_ok = adaptation_ok and adaptation["readback_exact"] and adaptation["noninterference"]
    adaptation_ok = adaptation_ok and set(adaptation["guard_names"]) == {
        "HG-CRC",
        "CSA",
        "ConfigShift",
        "KAN-CL",
        "Corrupted-Feedback OCP",
    }
    return dict(
        service_cost_ready_score=int(bool(service)),
        adaptation_cost_ready_score=int(bool(adaptation_ok)),
        cost_inventory_ready_score=int(bool(service and adaptation_ok)),
    )


def external_map() -> list[Json]:
    """Map reviewed external operations without claiming a measured local speedup."""
    leads = [
        (
            "Duchstf/KANELE FPGA26 Best Paper; Zynq UltraScale+ MPSoC",
            "https://github.com/Duchstf/KANELE",
            "quantized KAN spline LUT evaluation",
            "FPGA26 award independently confirmed at https://isfpga.org/past/fpga2026/; require synthesis, transfers, calibration and dtype parity",
        ),
        (
            "Concurrent KAN Newton-Kaczmarz FPGA training 2512.18921",
            "https://arxiv.org/abs/2512.18921",
            "division-free updates and disjoint-data model merging",
            "Different optimizer; preserve causal order and learned-head parity",
        ),
        (
            "Hardware KAN acceleration 2509.05937",
            "https://arxiv.org/abs/2509.05937",
            "spline quantization and analog compute-in-memory",
            "Include nonidealities, calibration error and transfer costs",
        ),
        (
            "1M p-bit multi-FPGA DSIM",
            "https://arxiv.org/abs/2606.25313",
            "partitioned stochastic updates and boundary exchange",
            "Require matched graph encoding, mixing and inter-FPGA traffic",
        ),
        (
            "Parallel inertia Ising",
            "https://arxiv.org/abs/2604.17109",
            "parallel densely connected stochastic updates",
            "Inertia and stationary distribution differ from native scorer",
        ),
        (
            "p-dits/p-ints",
            "https://arxiv.org/abs/2506.00269",
            "categorical/integer quadratic sampling",
            "Require matched variable encoding and solution quality",
        ),
        (
            "wwillchen/ebr",
            "https://github.com/wwillchen/ebr",
            "energy-based recurrent reasoning",
            "Different learned architecture; no drop-in GGUF or calibrated head replacement",
        ),
        (
            "srigas/jaxKAN",
            "https://github.com/srigas/jaxKAN",
            "JAX spline fitting and evaluation",
            "Charge JIT, transfers, dtype and durable-state parity",
        ),
        (
            "VlaDexa/burn-efficient-kan Rust",
            "https://github.com/VlaDexa/burn-efficient-kan",
            "Rust Burn efficient spline heads",
            "Port basis, calibration and serialized state; measure host costs",
        ),
        (
            "Extropic Z1",
            "https://extropic.ai/writing/from-one-to-one-billion",
            "thermodynamic sampling",
            "Vendor roadmap; no locally measured equivalent inference",
        ),
        (
            "Extropic THRML",
            "https://github.com/extropic-ai/thrml",
            "JAX probabilistic graphical model simulation",
            "Simulation is not measured hardware acceleration",
        ),
        (
            "Logical Intelligence Kona",
            "https://logicalintelligence.com/kona",
            "constraint reasoning",
            "Match constraints, calibrated outputs and complete service costs",
        ),
        (
            "Logical Intelligence Aleph",
            "https://alephprover.logicalintelligence.com/docs",
            "Lean formal proof operations",
            "Proof validation does not compute MMLU-Pro calibrated probabilities",
        ),
    ]
    return [
        dict(
            lead=n,
            source_url=url,
            verifier_operation=op,
            integration_gap=gap,
            checked_on="2026-12-08",
            citation_status="primary_source_observed",
            verification_method="primary source web read; operation mapping is inference",
            evidence_class="external_operation_mapping_only",
            local_speedup_claim=False,
            local_speedup=None,
        )
        for n, url, op, gap in leads
    ]


def build(
    work: Json,
    runs: list[Json],
    adaptation: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    phases: Json,
    timestamps: Json,
    date: str,
    measurement: Json,
) -> Json:
    """Build the exact V840 identity and hash-bound measured service inventory."""
    compatible = dict(work, fitted=dict(work["fitted"], token_heads={}))
    with patch.multiple(
        reference,
        TASK=TASK,
        CLI=CLI,
        OWNED=OWNED,
        TEST=TEST,
        SPEC=SPEC,
        SUBSTRATE=SUBSTRATE,
        identity=identity,
        scores=scores,
        reductions=reductions,
        external_map=external_map,
    ):
        value = reference.build(
            compatible,
            runs,
            adaptation,
            checks,
            coverage,
            health,
            phases,
            timestamps,
            date,
            measurement,
        )
    verdict = value["verdict_class"]
    value.update(
        experiment_id=9961,
        task_id=TASK,
        milestone="2026.12.840",
        random_seed=9961,
        honest_verdict="complete_" + verdict + "_v840_mmlupro_complete_cost",
        methodology="Three fresh exclusive GPU1 Exp9774 flash-attention FP32 pad512 processes on the first100 sealed MMLU-Pro TEST300 items. Two memory-cleared teacher-forced forwards per item; 600 live forwards, zero generated tokens and zero TEST300 label access. Twenty-one frozen Exp9958 item heads including admitted semantic energy and matched probability residuals. Paired uncached tokenization/padding versus content-pinned int32 preparation, alternating order, with inference arms A/B/A; construction reported separately and no extra forwards. Actual released TRAIN360 durable Exp9959 KAN-CL learning plus HG-CRC, CSA, ConfigShift and V840 corrupted-feedback OCP causal diagnostic proxies. No TEST efficacy, semantic entropy-production, paper reproduction or external local speedup claim. Timings are measurements only.",
        phase_timing_basis="Runner-entry clock; append-only closed disjoint absolute monotonic spans with owner PID and task identity, fsynced journal. Child work spans merged in temporal order. Uninstrumented gaps and final seal excluded. No disk mtime.",
    )
    value["phase_timing_log_reference"] = ref(
        Path(measurement["path"]).parent / "phase_timings.jsonl"
    )
    value["target_model"].update(flash_attn=True, physical_gpu=1)
    total = value["amdahl_ceiling_summary"][0]["complete_service_s"]
    inference = value["amdahl_ceiling_summary"][0]["component_s"]
    value["amdahl_ceiling_summary"].append(
        dict(
            component="all_non_LLM_with_frozen_LLM",
            component_s=total - inference,
            complete_service_s=total,
            amdahl_ceiling=total / inference,
            formula="T/T_LLM; all non-LLM work eliminated, frozen LLM unchanged",
            affects_gate=False,
            local_speedup_claim=False,
        )
    )
    value["v840_overhead"] = dict(
        component_clocks_s=adaptation["component_clocks_s"],
        complete_clock_s=adaptation["complete_clock_s"],
        scope="durable learning and diagnostic guards; CPU only",
        affects_gate=False,
    )
    value["native_cost_shared_prep_continuation"] = dict(
        source_experiment=9951,
        qualified_inputs=[9958, 9959],
        service_inventory_qualified=bool(value["cost_inventory_ready_score"]),
        timing_affects_gate=False,
        gate_policy=POLICY,
    )
    dependencies = [
        reference.__file__,
        supervisor.__file__,
        native.__file__,
        admission.__file__,
        static.__file__,
        online.__file__,
    ]
    value["code_references"].extend(ref(Path(str(p))) for p in dependencies)
    return value


def replay(path: Path) -> Json:
    """Authenticate source bytes and recompute item heads and aggregate fields."""
    progress("cold_replay_before")
    try:
        value = json.loads(path.read_bytes())
        require(
            value["reproducibility_checksum"]
            == canonical_hash({k: v for k, v in value.items() if k != "reproducibility_checksum"}),
            "checksum_drift",
        )
        require(
            type(value["experiment_id"]) is int
            and value["experiment_id"] == 9961
            and value["task_id"] == TASK
            and value["milestone"] == "2026.12.840",
            "identity_drift",
        )
        for r in [
            *value["source_references"],
            *value["code_references"],
            *value["runtime_references"],
            value["measurement_reference"],
            value["phase_timing_log_reference"],
        ]:
            require(sha256_file(Path(r["path"])) == r["sha256"], "evidence_hash_drift")
        journal = [
            json.loads(line)
            for line in Path(value["phase_timing_log_reference"]["path"]).read_text().splitlines()
        ]
        observed = [
            dict(phase=n, **s) for n, group in value["phase_timings_s"].items() for s in group
        ]
        require(
            sorted(journal, key=lambda s: s["start_monotonic_s"])
            == sorted(observed, key=lambda s: s["start_monotonic_s"]),
            "phase_journal_drift",
        )
        work = source(Path(value["root"]))
        require(work["source_references"] == value["source_references"], "source_drift")
        evidence = read(value["measurement_reference"])
        groups = {r["item_id"]: r["evidence_length_tertile"] for r in work["panel"]}
        for run in evidence["runs"]:
            for row in run["rows"]:
                p, decisions = predict(work, row["features"], groups[row["item_id"]])
                require(
                    p == row["probabilities"] and decisions == row["decisions"],
                    "native_score_drift",
                )
        expected = build(
            work,
            evidence["runs"],
            evidence["adaptation"],
            value["gate_check_summary"],
            value["owned_statement_coverage"],
            value["health_run"],
            value["phase_timings_s"],
            value["task_timestamps"],
            value["run_date"],
            value["measurement_reference"],
        )
        require(
            all(value.get(k) == v for k, v in expected.items() if k != "runner_identity"),
            "aggregate_drift",
        )
        result = dict(passed=True, gate_policy=POLICY)
    except (OSError, ValueError, KeyError, TypeError) as error:
        result = dict(passed=False, reason=str(error), gate_policy=POLICY)
    progress("cold_replay_after")
    return result


def main(argv: list[str] | None = None) -> int:
    """Measure, gate, run bounded health, then publish within the task safety cap."""
    began = time.monotonic()
    started_utc = datetime.now(UTC).isoformat()
    progress("runner_entry")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261208")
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
        return int(worker(work, args.worker, work["process"])["error"] is not None)
    if args.date != "20261208":
        parser.error("date must be 20261208")
    timestamps = dict(
        started_utc=started_utc, started_monotonic_s=began, ended_utc=None, ended_monotonic_s=None
    )
    raw = args.output.parent / "raw" / NAME / str(time.time_ns())
    phases: Json = {n: [] for n in PHASES}
    progress("authentication_before")
    work = source(ROOT)
    record(raw, phases, "setup", span(began, time.monotonic(), os.getpid()))
    progress("authentication_after live_measurement_before")
    runs = measure(work, raw / "live", began + 3300)
    segments = sorted(
        (
            (s["start_monotonic_s"], n, s)
            for run in runs
            for n, group in run["phase_timings_s"].items()
            for s in group
        ),
        key=lambda v: v[0],
    )
    for _, name, segment in segments:
        record(raw, phases, name, segment)
    progress("live_measurement_after shared_prep_AB_after")
    started = time.monotonic()
    adaptation = adapt(work, raw / "adaptation")
    record(raw, phases, "adaptation", span(started, time.monotonic(), os.getpid()))
    require(time.monotonic() < began + 3300, "measurement_process_safety_deadline")
    atomic_json(raw / "measurements.json", dict(runs=runs, adaptation=adaptation))
    measurement = ref(raw / "measurements.json")
    progress("owned_gates_before")
    started = time.monotonic()
    checks, coverage = qualify(raw / "checks", began + 4500)
    record(raw, phases, "checks", span(started, time.monotonic(), os.getpid()))
    health: Json = dict(
        ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
    )
    candidate = raw / "candidate.json"
    timestamps.update(ended_utc=datetime.now(UTC).isoformat(), ended_monotonic_s=time.monotonic())
    publish(
        candidate,
        build(
            work,
            runs,
            adaptation,
            checks,
            coverage,
            health,
            phases,
            timestamps,
            args.date,
            measurement,
        ),
    )
    progress("owned_gates_after artifact_gates_before")
    started = time.monotonic()
    for name, arguments in [
        (
            "cold_replay",
            [
                "-I",
                "-c",
                'import os,runpy;os.chdir("/tmp");runpy.run_path('
                + repr(str(ROOT / CLI))
                + ',run_name="__main__")',
                "--replay",
                str(candidate),
            ],
        ),
        ("verifier_check", ["scripts/adversarial_verify.py", "--json", str(candidate)]),
        ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]:
        receipt = command(name, [str(ROOT / ".venv/bin/python"), *arguments], raw / "qa", 180.0)
        if name == "verifier_check":
            receipt = verifier_check(receipt)
        checks.append(receipt)
    record(raw, phases, "checks", span(started, time.monotonic(), os.getpid()))
    progress("artifact_gates_after health_run_before")
    started = time.monotonic()
    health = health_run(raw / "health", min(180.0, max(0.01, began + 4500 - time.monotonic())))
    record(raw, phases, "checks", span(started, time.monotonic(), os.getpid()))
    progress("health_run_after publication_before")
    timestamps.update(ended_utc=datetime.now(UTC).isoformat(), ended_monotonic_s=time.monotonic())
    atomic_json(raw / "task_timestamps.json", timestamps)
    final = build(
        work, runs, adaptation, checks, coverage, health, phases, timestamps, args.date, measurement
    )
    require(phase_valid(phases), "overlapping_phase_receipts")
    require(time.monotonic() < began + 4800, "publication_process_safety_deadline")
    publish(args.output, final)
    progress("final_" + final["honest_verdict"] + "_forwards=" + str(final["total_live_forwards"]))
    return int(final["cost_inventory_ready_score"] != 1)
