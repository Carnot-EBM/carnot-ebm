"""REQ-V855-MUSR-COST-1..6: measure native MuSR costs without TEST labels."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import time
from typing import Any, Iterator
from unittest.mock import patch

from carnot.reporting import codeagent_cost_and_factorial_shift_10043 as prior
from carnot.reporting import codeagent_native_service_cost_10065 as native
from carnot.reporting import mmlu_c2_complete_cost_10138 as base
from carnot.reporting import musr_shifted_self_learning_10148 as online
from carnot.reporting.acl_admission_9986 import derive, topk
from carnot.reporting.codeagent_cost_and_factorial_shift_10043 import predict
from carnot.reporting.complete_cost_worker_v822 import Meter
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash
from carnot.reporting.dialogue_prospective_energy_9812 import matrix
from carnot.reporting.halueval_admission_9788 import ref, require
from carnot.reporting.mmlu_admission_10134 import read
from carnot.reporting.mmlu_logits_b_10133 import prepare as tokenize
from carnot.reporting.mmlupro_admission_9957 import trace_values
from carnot.reporting.musr_admission_10146 import features as admitted_features
from carnot.reporting.musr_logits_a_10145 import features as live_features
from carnot.reporting.pad1024_runtime_worker_9981 import telemetry as gpu_sample
from carnot.reporting.wiki_complete_cost_10015 import cost_summaries, health_run, verifier_check

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = 10159, "exp10159-musr-c2-complete-cost", "2026.12.855"
NAME = "experiment_10159_v855_musr_c2_complete_cost"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_musr_c2_complete_cost_10159.py"
SPEC = "openspec/capabilities/v855-musr-c2-complete-cost-10159/spec.md"
OWNED = ["python/carnot/reporting/musr_c2_complete_cost_10159.py", CLI]
POLICY, RUNNER = "current_milestone_only_v1", "single_gpu_leased_gpu1"
REQUIRED = native.REQUIRED
HEADS_HASH = "sha256:4d605b43a71be70694bd2bee9268e0df000f27dd206959f92e4a99299c56f897"
BASE_ENVELOPE = base.envelope
BASE_MAIN = base.main
BASE_REPLAY = base.replay
BASE_COMMAND = base.command
BASE_SAVE_LOGITS = base.save_logits
reductions = base.reductions
publish = base.publish


def progress(phase: str) -> None:
    """Flush timestamps so the operator can detect stalled calls."""
    print(f"[exp10159] phase={phase} utc={datetime.now(UTC).isoformat()}", flush=True)


def envelope(blocked: bool = False) -> Json:
    """Bind all receipts to this task and the retained model bytes."""
    value = BASE_ENVELOPE(blocked)
    value.update(
        experiment_id=EXPERIMENT, task_id=TASK, milestone=MILESTONE, random_seed=EXPERIMENT
    )
    value.update(inference_substrate="live_gpu1_frozen_gguf_chunked1024_complete_service_cost")
    value.update(test90_label_access_count=0, evaluator_vault_unopened=True)
    return value


def head_aliases(values: Json) -> Json:
    """Match the released MuSR designs so retained heads see the same columns."""
    f = dict(values)
    f["spilled_energy_control"] = [f["localized_contrastive_energy"][i] for i in [0, 7, 8, 9, 10]]
    f["rank_gap_energy"] = [
        v
        for m in ("conditional", "unconditional")
        for r in range(1, 5)
        for v in f[f"{m}_rank_gap_{r}"]
    ]
    f["fes_proxy_energy"] = [
        v for m in ("conditional", "unconditional") for v in f[m + "_T1.0_free_energy_t"]
    ]
    f["hallufield_thermo_energy"] = [
        v
        for m in ("conditional", "unconditional")
        for k in ("energy", "entropy")
        for v in f[m + "_hallufield_" + k]
    ]
    return f


def designs_from_raw(values: Json, tokens: list[int], admitted: Json) -> Json:
    """Rebuild missing base groups without opening annotation sources."""
    f = dict(admitted)
    f.update(
        {
            k: values[k]
            for k in ("localized_contrastive_energy", "probability_length_rich", "raw_energy")
        }
    )
    derived, _ = derive(trace_values(values), topk(values), tokens)
    f.update({k: derived[k] for k in ("cgm_energy", "cgm_probability_control")})
    return head_aliases(f)


def features(c: Any, u: Any, tokens: list[int]) -> Json:
    """Use full vocabulary rows so every frozen head receives native features."""
    values = live_features(c, u, tokens)
    trace = dict(values, **trace_values(values))
    return designs_from_raw(values, tokens, admitted_features(values, trace, tokens))


def source(root: Path) -> Json:
    """Read public features and released states; leave TEST90 labels closed."""
    progress("source_before")
    names = [
        "experiment_10157_v855_musr_prospective_energy.json",
        "experiment_10146_v854_musr_admission.json",
        "experiment_10148_v854_musr_shifted_self_learning.json",
        "experiment_10078_v849_zero_shift_chunked1024_runtime.json",
    ]
    hashes = [
        "sha256:8925fb1292f058a6e2e1cc01366f945f5a5db8337919f10b15eb9922294a49b3",
        "sha256:2908cfb25c851d68f9ffc1563a214daf8a82b47432fb9962ea22057104488a34",
        "sha256:0d30240dfba8cf22cf930cf9a3e201ec856b928cee812d38d4b3924a43464362",
        "sha256:e65650af6f3311284f2046f54c47fc395d50eb50ee1bfcb1b3c682ac6026dba2",
    ]
    refs = [
        dict(path=str(root / "results" / n), sha256=h) for n, h in zip(names, hashes, strict=True)
    ]
    frozen, admission, shifted, runtime = [read(r) for r in refs]

    def load(reference: Json) -> Any:
        refs.append(reference)
        return read(reference)

    authority = load(frozen["source_references"]["authority"])
    panel = load(authority["public_roster_reference"])["rows"][:100]
    static = load(admission["view_references"]["TRAIN120"])["rows"][:100]
    raw = load(frozen["source_references"]["base"])["rows"][:100]
    for row, item in zip(static, raw, strict=True):
        require(row["item_id"] == item["item_id"], "source_item_drift")
        row["features"] = designs_from_raw(item["features"], item["token_ids"], row["features"])
    fitted = load(frozen["fitted_heads_reference"])
    policies = {
        a: {
            lane: dict(targets={"0.1": dict(threshold=p[key]["threshold"])})
            for lane, key in (("fst_cp", "fst_cp"), ("ecrc", "betting_ecrc"))
        }
        for a, p in fitted["policies"].items()
    }
    predictions = load(frozen["sealed_predictions_reference"])["rows"][:100]
    config = runtime["qualified_runtime_config"]
    kw = config["llama_kwargs"]
    require(
        config["pad_length"] == 1024
        and config["reset_method"] == "memory_clear"
        and kw["n_ctx"] == 2048
        and kw["n_batch"] == kw["n_ubatch"] == 512
        and kw["flash_attn"] is True
        and config["env_vars"]["CUDA_VISIBLE_DEVICES"] == "1",
        "c2_runtime_drift",
    )
    require(
        len(panel) == len(static) == len(predictions) == 100
        and len(fitted["heads"]) == 31
        and all(
            r["static_role"] == "TRAIN120" and r["selection_order"] == i
            for i, r in enumerate(panel)
        )
        and [r["item_id"] for r in panel]
        == [r["item_id"] for r in static]
        == [r["item_id"] for r in predictions],
        "population_drift",
    )
    seal = load(shifted["online_seal_reference"])
    online_work = load(seal["work_reference"])
    state = load(
        ref(Path(seal["work_reference"]["path"]).parent.parent / "recovery/full/state.json")
    )
    require(
        state["sha256"] == canonical_hash(state["state"])
        and len(state["state"]["outcomes"]) == 120
        and state["state"]["block"] == 4,
        "released_state_drift",
    )
    runtime_work = load(runtime["work_reference"])
    baselines = []
    for name, corpus in (
        ("experiment_10106_v851_ragtruth_data2txt_c2_complete_cost.json", "RAGTruth Data2txt"),
        ("experiment_10138_v853_mmlu_c2_complete_cost.json", "cais/mmlu"),
    ):
        receipt = ref(root / "results" / name)
        baseline = load(receipt)
        baselines.append(
            dict(
                experiment_id=baseline["experiment_id"],
                corpus=corpus,
                reference=receipt,
                latency=baseline["complete_service_latency_summary"],
                amdahl=baseline["amdahl_ceiling_summary"],
                affects_gate=False,
                local_speedup_claim=False,
            )
        )
    work = dict(
        root=str(root),
        panel=panel,
        test_features=static,
        fitted=dict(heads=fitted["heads"], policies=policies),
        config=config,
        configs={"native": config},
        fitted_heads_reference=frozen["fitted_heads_reference"],
        admitted_dataset_reference=admission["view_references"]["TRAIN120"],
        raw_features_reference=frozen["source_references"]["base"],
        pad_token_id=runtime_work["pad_token_id"],
        native_references=runtime_work["native_references"],
        source_references=refs,
        expected={
            r["item_id"]: {a: p["probability"] for a, p in r["arms"].items()} for r in predictions
        },
        expected_decisions={
            r["item_id"]: {
                a: {
                    lane: {"0.1": "accept" if p["accepts"][key] else "abstain"}
                    for lane, key in (("fst_cp", "fst_cp"), ("ecrc", "betting_ecrc"))
                }
                for a, p in r["arms"].items()
            }
            for r in predictions
        },
        online_work=online_work,
        online_state=state["state"],
        family_baselines=baselines,
    )
    work["real_heads_preflight"] = real_heads_preflight(work)
    progress("source_after")
    return work


def real_heads_preflight(work: Json) -> Json:
    """Score actual item zero before GPU admission so missing designs fail early."""
    progress("real_heads_cpu_preflight_before")
    began = time.monotonic()
    reference = work["fitted_heads_reference"]
    heads = read(reference)["heads"]
    require(
        reference["sha256"] == HEADS_HASH and heads == work["fitted"]["heads"] and len(heads) == 31,
        "preflight_heads_drift",
    )
    row = read(work["admitted_dataset_reference"])["rows"][0]
    raw = read(work["raw_features_reference"])["rows"][0]
    require(
        row["static_role"] == "TRAIN120"
        and row["selection_order"] == 0
        and row["item_id"] == raw["item_id"] == work["panel"][0]["item_id"],
        "preflight_item_drift",
    )
    values = designs_from_raw(raw["features"], raw["token_ids"], row["features"])
    require(
        {k for h in heads.values() for k in h["feature_groups"]} <= values.keys(),
        "preflight_feature_keys",
    )
    designs = {
        a: matrix(
            [dict(features=values)], h["feature_groups"], h.get("drop_shared_length", False)
        ).tolist()
        for a, h in heads.items()
    }
    require(set(heads.keys()) <= set(designs.keys()), "preflight_design_keys")
    probabilities, decisions = predict(work, values)
    error = max(abs(p - work["expected"][row["item_id"]][a]) for a, p in probabilities.items())
    require(
        error <= 1e-12 and decisions == work["expected_decisions"][row["item_id"]],
        "preflight_parity",
    )
    value = dict(
        passed=True,
        head_count=31,
        item_id=row["item_id"],
        fitted_heads_reference=reference,
        admitted_dataset_reference=work["admitted_dataset_reference"],
        design_keys=sorted(designs),
        max_abs_probability_diff=error,
        decision_parity_rate=1.0,
        gpu_lease_acquired=False,
        duration_s=time.monotonic() - began,
        timing_affects_gate=False,
    )
    progress("real_heads_cpu_preflight_after duration_s=" + str(value["duration_s"]))
    return value


def prepare(model: Any, item: Json, work: Json, pad: int) -> Json:
    """Check literal answer tokens before padding each independent pass."""
    tokenize(model, item)
    require(max(len(item["tokens_" + m]) for m in ("cond", "uncond")) <= pad, "padding_overflow")
    return {
        m: item["tokens_" + m] + [work["pad_token_id"]] * (pad - len(item["tokens_" + m]))
        for m in ("cond", "uncond")
    }


def write_logits(path: Path, matrices: Json) -> None:
    """Keep matrix hashes so durable writes do not retain large logits."""
    BASE_SAVE_LOGITS(path, **matrices)


def telemetry(index: int) -> Json:
    """Stamp physical samples so stale milestone rows cannot pass."""
    return dict(gpu_sample(index), milestone=MILESTONE, experiment_id=EXPERIMENT, task_id=TASK)


def worker(work: Json, raw: Path, process: int) -> Json:
    """Require CPU parity before the reused worker can acquire a lease."""
    preflight = real_heads_preflight(work)
    with patch.multiple(
        prior,
        **bindings(),
        envelope=envelope,
        prepare=prepare,
        features=features,
        gpu_sample=telemetry,
        write_logits=write_logits,
        logits_ref=ref,
    ):
        value = prior.worker(work, raw, process)
    value["real_heads_preflight"] = preflight
    publish(raw / "runtime.json", value)
    return value


def adapt(work: Json, raw: Path) -> Json:
    """Replay released TRAIN120 outcomes so source labels stay closed."""
    progress("adaptation_before")
    meter = Meter()

    def reader(current: Json, indices: list[int], role: str, severities: Json) -> Json:
        require(
            role == "TRAIN120" and all(current["rows"][i]["static_role"] == role for i in indices),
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
    value = dict(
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
        scope="Released TRAIN120 replay. TEST90 labels remain closed.",
    )
    atomic_json(raw / "adaptation.json", value)
    progress("adaptation_after")
    return value


def scores(work: Json, measured: Json, checks: list[Json], coverage: Json, reduced: Json) -> Json:
    """Use owned checks and measurement integrity; exclude health and timing."""
    qa = (
        bool(checks)
        and REQUIRED <= {r["name"] for r in checks if r["passed"]}
        and all(r["passed"] for r in checks)
    )
    qa = (
        qa
        and coverage.get("percent_covered") == 100.0
        and coverage.get("excluded") == 0
        and work.get("real_heads_preflight", {}).get("passed") is True
    )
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
        and reduced["native_decision_parity_rate"] == 1.0
        and reduced["native_max_abs_prob_diff"] <= 1e-12
    )
    learning = (
        qa
        and adaptation.get("completed_blocks") == 4
        and adaptation.get("released_count") == 120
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
    """Keep checked external operations separate from measured local speed."""
    leads = [
        (
            "Thermodynamic blueprint",
            "https://arxiv.org/abs/2607.16183",
            "Langevin sampling with tunable energy potentials",
            "Need an equivalent model and transfer, calibration, and readout costs",
        ),
        (
            "Generative thermodynamic computing",
            "https://arxiv.org/abs/2506.15121",
            "Trajectory training for Langevin generative dynamics",
            "Digital simulation does not establish local hardware service speed",
        ),
        (
            "FPGA-ASIC Ising co-design",
            "https://arxiv.org/abs/2602.15985",
            "Graph decomposition and digital solver orchestration",
            "Need a scoring encoding and measured orchestration and solver costs",
        ),
        (
            "KANELÉ",
            "https://arxiv.org/abs/2512.12850",
            "Quantized spline lookup tables on FPGA",
            "Match basis and precision; measure synthesis, updates, and durable writes",
        ),
        (
            "Kani",
            "https://model-checking.github.io/kani/",
            "Rust safety and correctness model checking",
            "Need scorer invariant harnesses; proofs do not measure service speed",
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


def build(
    work: Json,
    measured: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    clock: Json,
    raw: Path,
) -> Json:
    """Publish complete costs and retain blocked evidence when measurement cannot run."""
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
    value["honest_verdict"] = value["honest_verdict"].replace(
        "v848_codeagent_native_service_cost", "v855_musr_c2_complete_cost"
    )
    value["real_heads_preflight"] = work.get("real_heads_preflight", {})
    value["musr_c2_complete_cost_ready_score"] = value["cost_inventory_ready_score"]
    value["cross_process_max_abs_diff"] = value["cross_process_max_abs_drift"]
    value["parity_pass_rate"] = value["native_decision_parity_rate"]
    value["peak_vram_mb"] = value["gpu_memory_summary"]["peak_used_mb"]
    value["external_hw_rust_map"] = value.pop("external_hardware_rust_map")
    value["amdahl_ceiling"] = value["amdahl_ceiling_summary"]
    value["mean_service_s"] = (
        value["amdahl_ceiling_summary"][0]["complete_service_s"]
        if value["amdahl_ceiling_summary"]
        else None
    )
    value["three_family_cost_comparison"] = work.get("family_baselines", []) + [
        dict(
            experiment_id=EXPERIMENT,
            corpus="TAUR-Lab/MuSR",
            latency=value["complete_service_latency_summary"],
            amdahl=value["amdahl_ceiling_summary"],
            affects_gate=False,
            local_speedup_claim=False,
        )
    ]
    value["run_spec"].update(
        role="TRAIN120",
        head_count=31,
        reference_experiment=10157,
        preflight_target_s=2.0,
        measurement_cap_s=3300,
        runner_cap_s=4800,
        logits_retention="hash_only",
    )
    value["methodology"] = (
        "First 100 public MuSR TRAIN120 items. Three fresh GPU1 processes run native C2 with 31 frozen Exp10157 heads. Two independent forwards score supplied answers. Released TRAIN120 state supplies online updates and durable persistence. TEST90 labels stay closed. Costs and Amdahl ceilings are descriptive. External leads give no local hardware speed evidence."
    )
    return value


def seal_measurements(raw: Path, work: Json, measured: Json) -> None:
    """Retain replay operands without requiring model or dataset reads."""
    keys = (
        "root",
        "config",
        "fitted",
        "expected",
        "expected_decisions",
        "native_references",
        "source_references",
        "real_heads_preflight",
        "family_baselines",
    )
    current = {k: work[k] for k in keys if k in work}
    current["panel"] = [dict(item_id=r["item_id"]) for r in work.get("panel", [])]
    atomic_json(raw / "measurements.json", dict(measured, replay_work=current))


def bindings() -> Json:
    """Scope reused helpers so shared files keep their original identities."""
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


def command(name: str, argv: list[str], raw: Path, timeout: float) -> Json:
    """Expose subprocess boundaries with the current task stamp."""
    with patch.object(base, "progress", progress):
        return BASE_COMMAND(name, argv, raw, timeout)


def bounded_health(raw: Path, timeout: float) -> Json:
    """Bound the repository health run so it cannot consume measurement time."""
    progress("health_pytest_before")
    value = health_run(raw, min(timeout, 120.0))
    progress("health_pytest_after")
    return value


@contextmanager
def scoped() -> Iterator[None]:
    """Bind orchestration helpers without editing historical source files."""
    with ExitStack() as stack:
        stack.enter_context(
            patch.multiple(
                base,
                **bindings(),
                NAME=NAME,
                envelope=envelope,
                source=source,
                real_heads_preflight=real_heads_preflight,
                worker=worker,
                adapt=adapt,
                scores=scores,
                build=build,
                seal_measurements=seal_measurements,
                command=command,
                health_run=bounded_health,
                replay=replay,
                verifier_check=verifier_check,
            )
        )
        yield


def replay(path: Path) -> Json:
    """Recompute claims from authenticated CPU operands in a fresh process."""
    with scoped():
        return BASE_REPLAY(path)


def main(
    argv: list[str] | None = None,
    started: float | None = None,
    utc_origin: str | None = None,
    phases: Json | None = None,
) -> int:
    """Retain the entry clock and stop measurement before the safety cap."""
    os.environ["CARNOT_LOGITS_RETENTION"] = "hash_only"
    with scoped():
        return BASE_MAIN(argv, started, utc_origin, phases)
