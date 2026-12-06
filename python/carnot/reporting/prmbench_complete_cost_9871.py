"""REQ-REPORT-9871: measure sealed reasoning service and released-data guard costs.

The native runtime stays unchanged. Scoped bindings select PRMBench public
requests, frozen heads and descriptive guards without opening the outcome vault.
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
from carnot.reporting import fever_complete_cost_9841 as reference
from carnot.reporting import prmbench_admission_9867 as admission
from carnot.reporting import prmbench_prospective_energy_9868 as static
from carnot.reporting import prmbench_shifted_self_learning_9869 as online
from carnot.reporting import qa_complete_cost_9828 as qa
from carnot.reporting.complete_cost_worker_v822 import Meter
from carnot.reporting.current_work_receipt import (
    atomic_json as atomic_json,
    canonical_hash as canonical_hash,
    sha256_file as sha256_file,
)
from carnot.reporting.dialogue_prospective_energy_9812 import decision
from carnot.reporting.halueval_admission_9788 import require
from carnot.reporting.pad512_runtime_runner_9774 import command as retained_command
from carnot.reporting.prmbench_cohort_authority_9862 import token_lengths as native_tokens
from carnot.reporting.v828_contract import verifier_check as verifier_check

Json = dict[str, Any]
ROOT = base.ROOT
NAME, TASK = "experiment_9871_v833_prmbench_complete_cost", "exp9871-prmbench-complete-cost"
CLI = "scripts/experiments/" + NAME + ".py"
TEST = "tests/python/test_prmbench_complete_cost_9871.py"
OWNED = ["python/carnot/reporting/prmbench_complete_cost_9871.py", CLI]
POLICY, RUNNER, SUBSTRATE = qa.POLICY, qa.RUNNER, "live_gpu_qwen38_27b_prmbench_complete_cost"
PHASES = ("launch", "model_load", "compute", "validation", "publication")
GUARDS = ("ca_ocrc", "bayesianprm", "ocs", "eclosure", "pricecheck")
MODEL_SPECS = ["unsloth/Qwen3.8-27B-GGUF"]
REQUIRED = base.REQUIRED
ref, read, publish, reduce_rows = base.ref, static.read, base.publish, base.reduce_rows
native_identity = base.identity
PINS = {
    "results/experiment_9774_v826_pad512_runtime_determinism.json": qa.PINS[
        "results/experiment_9774_v826_pad512_runtime_determinism.json"
    ],
    "results/experiment_9861_v833_contract.json": "sha256:629b451d4f39ec53f2f2de798b110914a7944b8019c560c3f5b9d49717d9636f",
    "results/experiment_9868_v833_prmbench_prospective_energy.json": "sha256:b2e4586b63b935718be789a441ed7093ce8c7200daf905af3a9eb1ff96063d75",
    "results/experiment_9869_v833_prmbench_shifted_self_learning.json": "sha256:be10793d216842ec92e573486b7795f9346e9e96aee79d8d6c258195db26a3a4",
}


def progress(phase: str) -> None:
    """Flush boundaries so the supervisor can distinguish work from a stalled child."""
    print("[exp9871] " + phase, flush=True)


def identity() -> Json:
    """Bind evidence to the process that actually performs this milestone's work."""
    return dict(native_identity(), cli=CLI, task_id=TASK)


def span(start: float, end: float, pid: int) -> Json:
    """Keep absolute monotonic endpoints and duration together for independent audit."""
    require(np.isfinite([start, end]).all() and end >= start, "invalid_phase_span")
    return dict(start_monotonic_s=start, end_monotonic_s=end, duration_s=end - start, owner_pid=pid)


def phase_valid(phases: Json) -> bool:
    """Reject missing, overlapping or nonfinite spans without imposing speed limits."""
    if set(phases) != set(PHASES) or not all(phases.values()):
        return False
    ordered = sorted(
        (s for group in phases.values() for s in group), key=lambda s: s["start_monotonic_s"]
    )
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
    """Authenticate native runtime, both sealed head lanes and public TEST200 order."""
    progress("retained_inputs_read_before")
    references = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    runtime, contract, frozen, shifted = [read(r) for r in references]
    require(
        contract["retained_exp9774_reference"] == references[0]
        and frozen["prmbench_static_predictions_ready_score"] == 1
        and shifted["prmbench_online_predictions_ready_score"] == 1,
        "upstream_drift",
    )
    config = runtime["qualified_runtime_config_pad512"]
    admitted = read(frozen["source_references"]["admission"])
    require(
        config == admitted["qualified_runtime_config_pad512"]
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
        seal["test200_label_access_count"] == online_seal["test200_label_access_count"] == 0
        and seal["evaluator_vault_opened"] is False
        and online_seal["test200_labels_accessed"] is False,
        "label_seal_drift",
    )
    public = load(frozen["source_references"]["roster"])["rows"]
    splits = load(frozen["source_references"]["features"])["splits"]
    panel = [r for r in public if r["static_role"] == "TEST200"]
    ids = [r["item_id"] for r in panel]
    require(
        len(ids) == len(set(ids)) == len(predictions) == 200
        and ids == [r["item_id"] for r in predictions] == [r["item_id"] for r in splits["TEST200"]]
        and all(i.startswith("prmbench/preview:") for i in ids),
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
    require(len(arms) == 26 and set(arms) == set(policies), "native_head_scope_drift")
    progress("retained_inputs_read_after")
    return dict(
        root=str(root),
        config=config,
        pad_token_id=runtime["work"]["pad_token_id"],
        native_references=[runtime["work"]["model"], *runtime["work"]["native_libraries"]],
        panel=panel[:100],
        test_features=splits["TEST200"][:100],
        static_heads=arms,
        policies=policies,
        online_work=online_work,
        source_references=references,
        expected=expected,
        expected_scrc=decisions,
    )


def predict(work: Json, rows: list[Json]) -> Json:
    """Evaluate all exported float64 heads without fitting or touching outcomes."""
    result = {}
    for arm, head in work["static_heads"].items():
        c = head["calibration"]
        result[arm] = expit(
            c.get("platt_slope", 1.0) * static.raw_score(head, rows) / c["temperature"]
            + c.get("platt_intercept", 0.0)
        ).tolist()
    return result


def selective_accept(work: Json, probabilities: Json) -> Json:
    """Apply frozen typed decisions and every native policy, including pure CAL lanes."""
    output = {}
    for arm, policy in work["policies"].items():
        p = probabilities[arm]
        selected = {}
        for method, settings in policy.items():
            if isinstance(settings, dict) and "targets" in settings:
                selected[method] = {
                    a: bool(v["deploy"][min(100, int(np.ceil(p * 100)))])
                    if method == "score_evalue_cal100"
                    else bool(v["threshold"] is not None and p <= v["threshold"])
                    for a, v in settings["targets"].items()
                }
        output[arm] = dict(decision=decision(p), selective_accept=selected)
    return output


def token_lengths(model: Any, row: Json) -> Json:
    """Retokenize the public next-step template without accessing its correctness."""
    return native_tokens(model, row, row["step"])


def telemetry(device: int) -> Json:
    """Attach the current task owner to memory, utilization, power and temperature."""
    return dict(
        qa.telemetry(device),
        pid=os.getpid(),
        experiment_id=9871,
        task_id=TASK,
        concurrent_model_count=1,
        runner_selection=RUNNER,
    )


def worker(work: Json, raw: Path, process: int) -> Json:
    """Use one exclusive retained native worker and replace cumulative phase clocks."""
    phases: Json = {name: [] for name in PHASES}
    current, started = "launch", time.monotonic()

    def switch(name: str) -> None:
        nonlocal current, started
        ended = time.monotonic()
        phases[current].append(span(started, ended, os.getpid()))
        current, started = name, ended

    def heartbeat(phase: str) -> None:
        progress(phase)
        if phase.endswith("model_load_before"):
            switch("model_load")
        elif phase.endswith("model_load_after"):
            switch("compute")
        elif phase.endswith("unload_before"):
            switch("validation")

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
            experiment_id=9871, task_id=TASK, concurrent_model_count=1, runner_selection=RUNNER
        )
    after = dict(telemetry(1), stage="after_unload", process=process)
    result["gpu_telemetry"].append(after)
    result["telemetry_complete"] = result["telemetry_complete"] and after["status"] == "measured"
    result.update(
        concurrent_model_count=1,
        phase_timings_s=phases,
        phase_timing_basis="disjoint absolute monotonic spans; final seal write excluded",
    )
    switch("publication")
    atomic_json(raw / "runtime.json", result)
    phases["publication"].append(span(started, time.monotonic(), os.getpid()))
    atomic_json(raw / "runtime.json", result)
    progress(f"process_{process}_publication_after")
    return dict(result)


def command(name: str, argv: list[str], raw: Path, timeout: float) -> Json:
    """Flush around each supervised call, which also emits minute heartbeats."""
    progress(name + "_before")
    result = retained_command(name, argv, raw, timeout)
    progress(name + "_after")
    return result


def measure(work: Json, raw: Path, deadline: float) -> list[Json]:
    """Run three fresh sequential children with exact CUDA environment and native pins."""
    with patch.multiple(base, CLI=CLI, progress=progress, identity=identity, command=command):
        return base.measure(work, raw, deadline)


def released_labels(reference: Json, rows: list[Json], role: str) -> Json:
    """Use only the sealed permitted TRAIN/CAL rule; never open or hash the vault."""
    require(role in ("TRAIN300", "CAL100"), "forbidden_label_role")
    return {r["item_id"]: int(v) for r, v in zip(rows, static.labels_for(rows), strict=True)}


def adapt(work: Json, raw: Path) -> Json:
    """Time durable five-arm learning and the actual shared V833 guard operations."""
    meter = Meter()
    progress("adaptation_prepare_before")
    with patch.multiple(online, progress=progress, read_labels=released_labels):
        prepared = meter.call("released_CAL_and_designs", online.prepare, work["online_work"])
        progress("adaptation_prepare_after durable_learning_before")
        state = meter.call("durable_five_arm_learning", online.drive, prepared, raw / "learning")
        progress("durable_learning_after guard_bundle_before")
        before = canonical_hash(state)
        shadows = meter.call("guard_bundle", online.shadows, prepared, state)
    progress("guard_bundle_after pure_CAL_certification_before")
    cal = [r for r in work["online_work"]["rows"] if r["static_role"] == "CAL100"]
    arm = "pure/" + static.PRIMARY
    p = predict(work, cal)[arm]
    cuts = work["policies"][arm]["fst_cp_cal100"]["threshold_sequence"]
    y = static.labels_for(cal)
    fst = meter.call("OOF_Quantile_FST_CP_CAL100", static.fst_cp, p, y, cuts)
    closure = meter.call("eclosure_Algorithm1_CAL100", static.eclosure, p, y, cuts)
    progress("pure_CAL_certification_after")
    envelope = json.loads((raw / "learning/state.json").read_bytes())
    result = dict(
        updates=len(state["guards"]),
        completed_blocks=state["block"],
        readback_exact=envelope["sha256"] == canonical_hash(state) and envelope["state"] == state,
        noninterference=before == canonical_hash(state),
        test_label_access_count=0,
        label_access_method="sealed TRAIN300/CAL100 public rule; vault never opened or hashed",
        component_clocks_s=meter.clocks,
        cpu_clocks_s=meter.cpu,
        complete_clock_s=sum(meter.clocks.values()),
        rows=state["guards"],
        guard_tracks=[
            track
            for group in ("v833_shadows_summary", "v832_shadows_summary", "v831_shadows_summary")
            for track in shadows[group]["tracks"]
            if track["key"] in GUARDS
        ],
        pure_CAL_certification=dict(arm=arm, fst_cp=fst, eclosure=closure),
        individual_paper_cost_s=None,
        cost_accounting="CA-OCRC/BayesianPRM/OCS/e-Closure/FST-CP proxies share guard_bundle; exact primary-head pure CAL FST-CP and e-Closure operations timed separately; no nested double counting.",
        scope="Actual Exp9869 five-arm TRAIN300/CAL100 adaptation and durable checkpoints. Shared guards are causal HONEST_HEURISTIC proxies, not paper reproductions or coverage guarantees.",
        state_reference=ref(raw / "learning/state.json"),
        gate_policy=POLICY,
        runner_identity=identity(),
    )
    atomic_json(raw / "adaptation.json", result)
    return result


def amdahl(rows: list[Json], adaptation: Json) -> list[Json]:
    """Separate service ceilings from the released-data adaptation guard bundle."""
    return reference.amdahl(rows, adaptation)


def scores(
    work: Json,
    rows: list[Json],
    runs: list[Json],
    adaptation: Json,
    checks: list[Json],
    coverage: Json,
) -> Json:
    """Gate only current executed code checks, parity, telemetry and durable evidence."""
    result = base.scores(work, rows, runs, adaptation, checks, coverage)
    fields = {
        "utilization_gpu_pct",
        "used_mb",
        "free_mb",
        "power_w",
        "temperature_c",
        "uuid",
        "pid",
        "stage",
        "monotonic_s",
    }
    telemetry_ok = bool(runs) and all(
        run.get("lease_owner", {}).get("task_id") == TASK
        and run.get("concurrent_model_count") == 1
        and run.get("runner_selection") == RUNNER
        and phase_valid(run["phase_timings_s"])
        and {"before_load", "resident", "forward_completed", "after_unload"}
        <= {g["stage"] for g in run["gpu_telemetry"]}
        and all(
            fields <= set(g)
            and g.get("status") == "measured"
            and g.get("experiment_id") == 9871
            and g.get("task_id") == TASK
            and g.get("concurrent_model_count") == 1
            and g.get("runner_selection") == RUNNER
            for g in run["gpu_telemetry"]
        )
        for run in runs
    )
    result["service_cost_ready_score"] *= int(telemetry_ok)
    result["adaptation_cost_ready_score"] *= int(
        adaptation["completed_blocks"] == 15
        and adaptation["test_label_access_count"] == 0
        and set(GUARDS) <= {t["key"] for t in adaptation["guard_tracks"]}
    )
    result["cost_inventory_ready_score"] = int(all(result.values()))
    return dict(result)


def qualify(raw: Path, deadline: float = float("inf")) -> tuple[list[Json], Json]:
    """Trace only owned statements and every AST-discovered test consumer."""
    with patch.multiple(base, OWNED=OWNED, TEST=TEST, progress=progress, command=command):
        return base.qualify(raw, deadline)


def health_run(raw: Path, timeout: float = 240.0) -> Json:
    """Run unchanged cost/E2E consumers and full repository health once after gates."""
    with patch.multiple(reference, command=command, progress=progress):
        return reference.health_run(raw, timeout)


def external_map() -> list[Json]:
    """Map checked primary-source leads to operations, with no local speedup transfer."""
    leads = [
        (
            "KAEM",
            "https://arxiv.org/abs/2506.14167",
            "1D energy evaluation and sampling",
            "Generative univariate-prior model differs from residual logistic fitting and frozen LLM inference.",
        ),
        (
            "ferrotherm",
            "https://github.com/dcharlot-physicalai-bmi/ferrotherm",
            "Rust EBM sampling and thermodynamic linear algebra",
            "Match objective, precision, mixing and transfer costs; repository hardware adapters do not establish local device execution.",
        ),
        (
            "FPGA_KAN_online",
            "https://arxiv.org/abs/2602.02056",
            "local B-spline updates",
            "Fixed-point FPGA training needs synthesis, gradients, precision and CAL-promotion parity; Qwen forwards remain frozen.",
        ),
        (
            "KANELÉ",
            "https://arxiv.org/abs/2512.12850",
            "LUT spline head inference",
            "Quantization and pruning need probability parity, device synthesis and host-transfer accounting.",
        ),
        (
            "FPGA_ASIC_Ising",
            "https://arxiv.org/abs/2602.15985",
            "capacity-limited Ising decomposition and orchestration",
            "Discrete graph encoding and boundary clamping do not implement continuous residual logloss updates.",
        ),
        (
            "Anechoic",
            "https://arxiv.org/abs/2610.13368",
            "Onsager-corrected parallel Max-Cut annealing",
            "Dense binary couplings, solution quality and annealing budgets differ from this service; ASIC projections are external.",
        ),
        (
            "CN101",
            "https://arxiv.org/abs/2608.00754",
            "digital CMOS stochastic equilibration",
            "Require a matched stochastic program, precision horizon and device access; no native GGUF substitution.",
        ),
        (
            "EnerGNN",
            "https://arxiv.org/abs/2610.33930",
            "learned energy with exact constrained MIP inference",
            "Train optimization-compatible energy and encode constraints; exact optimization is not a statistical probability certificate.",
        ),
        (
            "Extropic_Z1",
            "https://extropic.ai/",
            "physical sparse Ising sampling",
            "Vendor hardware requires access, graph mapping, sampling error and complete transfer measurements.",
        ),
        (
            "Extropic_THRML",
            "https://docs.thrml.ai/en/latest/",
            "JAX block Gibbs graphical-model simulation",
            "Simulation does not measure TSU hardware throughput; verify model, mixing and precision.",
        ),
        (
            "Extropic_Thermalizers",
            "https://arxiv.org/abs/2608.01615",
            "stochastic program compilation",
            "Compilation and finite-sampling approximation require objective, error and hardware validation.",
        ),
        (
            "Logical_Intelligence_Kona",
            "https://logicalintelligence.com/kona-ebms-energy-based-models",
            "energy-based constraint reasoning",
            "Vendor platform requires matched constraints, independent correctness and available integration; no local speed measurement.",
        ),
        (
            "Logical_Intelligence_Aleph",
            "https://logicalintelligence.com/aleph-coding-ai/",
            "formal verification and proof generation",
            "Needs formal specifications and machine-checked proofs; does not certify PRMBench error probabilities.",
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
            checked_on="2026-12-06",
            verification_method="primary_source_web_read; operation mapping is an inference",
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
    began: float,
    date: str,
    raw: Path,
    retained: Json | None = None,
) -> Json:
    """Reduce byte-bound evidence into explicit V833 service and adaptation fields."""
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
        experiment_id=9871,
        milestone="2026.12.833",
        task_id=TASK,
        random_seed=8339871,
        inference_substrate=SUBSTRATE,
        MODEL_SPECS=MODEL_SPECS,
        target_model=MODEL_SPECS[0],
        honest_verdict="complete_" + verdict + "_v833_prmbench_complete_cost",
        verdict_class=verdict,
        cross_process_max_abs_diff=value["max_cross_process_prob_diff"],
        test200_label_access_count=0,
        evaluator_vault_opened=False,
        process_count=len(runs),
        total_live_forwards=sum(r.get("forward_count", 0) for r in runs),
        phase_timing_basis="Disjoint absolute monotonic start/end/duration spans in seconds, grouped by phase and process. Supervisor idle gaps and final seal write excluded; no cumulative intervals.",
        native_decision_parity_rate=float(
            all(
                r["scrc_accept"] == work["expected_scrc"][r["item_id"]]
                for run in runs
                for r in run["rows"]
            )
        ),
        methodology="Three fresh sequential exclusive leased GPU1 native flash_attn=True L_pad=512 processes; first100 sealed PRMBench_Preview TEST200 multi-step inputs, 200 memory-cleared dual-pass teacher-forced forwards each, 600 total, zero generation. Exp9868 static13/pure13 frozen heads and all native CAL policies; no TEST labels opened or inferred. Actual five-arm Exp9869 released TRAIN300/CAL100 durable adaptation; causal V833 shared heuristic guards plus separately timed primary pure CAL OOF-Quantile FST-CP/e-Closure certification. No paper reproduction or unconditional coverage claim. Component timing is descriptive and no external hardware speedup transfers locally.",
    )
    return dict(value)


def replay(path: Path) -> Json:
    """Authenticate evidence bytes and recompute predictions and deterministic reductions."""
    result = dict(passed=False, gate_policy=POLICY, runner_identity=identity())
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
        for reference, run in zip(value["runtime_references"], runs, strict=True):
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
            time.monotonic(),
            value["run_date"],
            path.parent,
            retained=value["measurement_reference"],
        )
        for key in expected.keys() - {"duration_s", "runner_identity"}:
            require(value[key] == expected[key], "reduction_drift_" + key)
        result["passed"] = True
    except (OSError, ValueError, KeyError, TypeError) as error:
        result["reason"] = str(error)
    return result


def main(argv: list[str] | None = None) -> int:
    """Qualify owned code, measure within budget, verify a candidate and publish once."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261206")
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
    if args.date != "20261206":
        parser.error("date must be 20261206")
    began = time.monotonic()
    raw = args.output.parent / "raw" / NAME / str(time.time_ns())
    phases: Json = {name: [] for name in PHASES}
    progress("launch_before")
    work = source(ROOT)
    ended = time.monotonic()
    phases["launch"].append(span(began, ended, os.getpid()))
    progress("launch_after owned_checks_before")
    checks, coverage = qualify(raw / "checks", began + 1200)
    phases["validation"].append(span(ended, time.monotonic(), os.getpid()))
    work["invocation_began"] = began
    progress("owned_checks_after live_measurement_before")
    runs = measure(work, raw / "live", began + 3300)
    for run in runs:
        for name, spans in run.get("phase_timings_s", {}).items():
            phases[name].extend(spans)
    progress("live_measurement_after adaptation_before")
    started = time.monotonic()
    adaptation = adapt(work, raw / "adaptation")
    phases["compute"].append(span(started, time.monotonic(), os.getpid()))
    progress("adaptation_after candidate_publication_before")
    health = dict(ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False)
    candidate = raw / "candidate.json"
    started = time.monotonic()
    value = build(work, runs, adaptation, checks, coverage, health, phases, began, args.date, raw)
    phases["publication"].append(span(started, time.monotonic(), os.getpid()))
    publish(candidate, value)
    progress("candidate_publication_after artifact_gates_before")
    started = time.monotonic()
    for name, arguments in [
        ("cold_replay", [str(ROOT / CLI), "--replay", str(candidate)]),
        ("verifier_check", ["scripts/adversarial_verify.py", "--json", str(candidate)]),
        ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]:
        check = command(
            name,
            [str(ROOT / ".venv/bin/python"), *arguments],
            raw / "qa",
            min(180.0, max(1.0, began + 4500 - time.monotonic())),
        )
        checks.append(verifier_check(check) if name == "verifier_check" else check)
    progress("artifact_gates_after health_run_before")
    health = health_run(raw / "health", min(240.0, max(1.0, began + 4500 - time.monotonic())))
    phases["validation"].append(span(started, time.monotonic(), os.getpid()))
    progress("health_run_after publication_before")
    started = time.monotonic()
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
    phases["publication"].append(span(started, time.monotonic(), os.getpid()))
    publish(args.output, final)
    progress("publication_after_" + final["honest_verdict"])
    return 0
