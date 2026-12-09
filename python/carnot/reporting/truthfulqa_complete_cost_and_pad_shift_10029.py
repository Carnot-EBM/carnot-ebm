"""REQ-REPORT-10029: measure service costs and matched configuration changes.

Supplied answers are scored without generation or evaluator annotations. A shared
context capacity removes a second runtime difference from the padding comparison.
"""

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

from coverage import Coverage
import numpy as np

from carnot.gpu_lease_phase_journal import GpuLease
from carnot.reporting.acl_admission_9986 import derive, pool, topk
from carnot.reporting.acl_logits_a_9983 import features as native_features
from carnot.reporting.acl_prospective_energy_9987 import portable_features, probability
from carnot.reporting.complete_cost_worker_v822 import Meter
from carnot.reporting.current_work_receipt import (
    atomic_json as write_json,
    build_current_work_receipt,
    canonical_hash,
    sha256_file,
)
from carnot.reporting.halueval_admission_9788 import ref, require
from carnot.reporting.mmlupro_admission_9957 import trace_values
from carnot.reporting.pad1024_runtime_worker_9981 import telemetry as gpu_sample
from carnot.reporting.pad512_runtime_runner_9774 import command as run_command
from carnot.reporting.truthfulqa_admission_10025 import read, symmetric_cgm
from carnot.reporting.truthfulqa_logits_a_10022 import prepare as tokenize
from carnot.reporting.truthfulqa_shifted_self_learning_10027 import (
    drive,
    martingale_shadows,
    prepare as online_prepare,
    shadows,
    source as online_source,
)
from carnot.reporting.wiki_complete_cost_10015 import (
    cost_summaries,
    external_map as prior_external_map,
    health_run,
    verifier_check,
)
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = (
    10029,
    "exp10029-truthfulqa-complete-cost-and-pad-shift",
    "2026.12.845",
)
NAME = "experiment_10029_v845_truthfulqa_complete_cost_and_pad_shift"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v845_truthfulqa_complete_cost_and_pad_shift_10029.py"
SPEC = "openspec/capabilities/v845-truthfulqa-complete-cost-and-pad-shift-10029/spec.md"
OWNED = ["python/carnot/reporting/truthfulqa_complete_cost_and_pad_shift_10029.py", CLI]
POLICY, RUNNER = "current_milestone_only_v1", "single_gpu_leased_gpu1"
MODEL_HASH = "sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169"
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
    "results/experiment_10019_v845_contract.json": "sha256:473158f5ccebf424c45b2027bcbffdefd3fc951aaf98b060118413c863ef21ed",
    "results/experiment_10026_v845_truthfulqa_prospective_energy.json": "sha256:98afe89d201d6e46fab8fd6e480aae4a460c97b79ed18cca073e140aac8497c6",
    "results/experiment_10027_v845_truthfulqa_shifted_self_learning.json": "sha256:4ce4479eaef9d49c2f67ec26560bc1b52302cdffcdfdf4127354542c18f49b3d",
    "results/experiment_9774_v826_pad512_runtime_determinism.json": "sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7",
    "results/experiment_9981_v842_pad1024_runtime_determinism.json": "sha256:dce10001e92f01918b52566cf24611fdc34be3d2856e06ed985c5b1f7cd1a4ff",
}


def progress(phase: str) -> None:
    """Keep long native operations visible to the supervising process."""
    print("[exp10029] " + phase, flush=True)


def envelope() -> Json:
    """Bind each receipt to the current task and frozen model bytes."""
    return dict(
        experiment_id=EXPERIMENT,
        task_id=TASK,
        milestone=MILESTONE,
        random_seed=EXPERIMENT,
        gate_policy=POLICY,
        MODEL_SPECS=["unsloth/Qwen3.8-27B-GGUF"],
        generated_tokens=0,
        inference_substrate_class="model_load_no_generation",
        verifier_is_oracle=False,
        evaluator_vault_opened=False,
        label_access_count=0,
        target_model=dict(
            hf_id="unsloth/Qwen3.8-27B-GGUF", sha256=MODEL_HASH, quantization="Q4_K_M"
        ),
    )


def new_clock(began: float, utc: str) -> Json:
    """Use only the entrypoint's actual monotonic and UTC origins."""
    return dict(began=began, utc=utc, boundary=began, phases={})


def mark(clock: Json, raw: Path, name: str) -> None:
    """Append a closed interval without rewriting earlier measurements."""
    require(name not in clock["phases"], "duplicate_phase")
    end = time.monotonic()
    clock["phases"][name] = dict(
        start_monotonic_s=clock["boundary"], end_monotonic_s=end, duration_s=end - clock["boundary"]
    )
    clock["boundary"] = end
    write_json(raw / "clock.json", clock)
    progress(name + "_after")


def source(root: Path) -> Json:
    """Authenticate retained public requests, heads and released training state."""
    progress("Exp10019_Exp10026_Exp10027_authentication_before")
    refs = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    contract, frozen, shifted, runtime, other = [read(r) for r in refs]

    def load(r: Json) -> Any:
        refs.append(r)
        return read(r)

    require(
        [v["experiment_id"] for v in [contract, frozen, shifted, runtime, other]]
        == [10019, 10026, 10027, 9774, 9981],
        "source_identity",
    )
    seal = load(frozen["prediction_seal_reference"])
    require(
        seal["test300_label_access_count"] == 0 and not seal["evaluator_vault_opened"],
        "evaluator_exposure",
    )
    public = load(frozen["source_references"]["roster"])["rows"]
    panel = [r for r in public if r["static_role"] == "TEST300"]
    static = load(frozen["source_references"]["static"])["splits"]["TEST300"]["rows"]
    predictions = [
        r
        for r in load(frozen["full_prediction_reference"])["rows"]
        if r["static_role"] == "TEST300"
    ]
    require(
        len(panel) == 300
        and [r["item_id"] for r in panel]
        == [r["item_id"] for r in predictions]
        == [r["item_id"] for r in static]
        and max(max(len(r["tokens_cond"]), len(r["tokens_uncond"])) for r in public) <= 71,
        "cohort_drift",
    )
    configs = {
        "512": deepcopy(runtime["qualified_runtime_config_pad512"]),
        "1024": deepcopy(other["qualified_runtime_config_pad1024"]),
    }
    original = deepcopy(configs)
    for pad, config in configs.items():
        require(
            config["pad_length"]
            == config["llama_kwargs"]["n_batch"]
            == config["llama_kwargs"]["n_ubatch"]
            == int(pad)
            and config["reset_method"] == "memory_clear",
            "runtime_drift",
        )
        config["llama_kwargs"]["n_ctx"] = 2048
    a, b = [configs[k]["llama_kwargs"] for k in ["512", "1024"]]
    require(
        {k: v for k, v in a.items() if k not in ["n_batch", "n_ubatch"]}
        == {k: v for k, v in b.items() if k not in ["n_batch", "n_ubatch"]}
        and configs["512"]["env_vars"] == configs["1024"]["env_vars"],
        "runtime_confound",
    )
    online_seal = load(shifted["online_seal_reference"])
    checkpoint = load(online_seal["checkpoint_references"][0])
    state = checkpoint["state"]
    require(
        checkpoint["sha256"] == canonical_hash(state) and len(state["outcomes"]) == 300,
        "released_state_drift",
    )
    progress("Exp10019_Exp10026_Exp10027_authentication_after")
    return dict(
        root=str(root),
        panel=panel[:100],
        test_features=static[:100],
        configs=configs,
        original_configs=original,
        fitted=load(frozen["fitted_heads_reference"]),
        online_state=state,
        pad_token_id=runtime["work"]["pad_token_id"],
        native_references=[
            dict(path=a["model_path"], sha256=MODEL_HASH),
            *other["work"]["native_libraries"],
        ],
        source_references=refs,
        expected={
            r["item_id"]: {a: v["probability"] for a, v in r["arms"].items()} for r in predictions
        },
        expected_decisions={
            r["item_id"]: {
                a: {
                    lane: {
                        alpha: "accept" if ok else "abstain"
                        for alpha, ok in v["accept"][lane].items()
                    }
                    for lane in ["fst_cp", "ecrc"]
                }
                for a, v in r["arms"].items()
            }
            for r in predictions
        },
    )


def prepare(model: Any, item: Json, work: Json, pad: int) -> Json:
    """Retokenize public prompts before padding exact int32 operands."""
    tokenize(model, item)
    return {
        m: np.asarray(
            item["tokens_" + m] + [work["pad_token_id"]] * (pad - len(item["tokens_" + m])),
            dtype=np.int32,
        ).tolist()
        for m in ["cond", "uncond"]
    }


def features(c: Any, u: Any, tokens: list[int]) -> Json:
    """Recompute the admission's designs from full live vocabulary rows."""
    value = native_features(c, u, tokens)
    signals = trace_values(value)
    designs, _ = derive(signals, topk(value), tokens)
    designs.update(portable_features(signals))
    paired = symmetric_cgm(signals, topk(value), tokens)
    mask = np.asarray(paired["available_mask"])
    for target, field in [
        ("cgm_semantic_energy", "energy_margin_t"),
        ("cgm_prob_control", "probability_control_t"),
    ]:
        designs[target] = pool(np.asarray(paired[field])[mask] if mask.any() else np.array([0.0]))
    return designs


def predict(work: Json, values: Json) -> tuple[Json, Json]:
    """Apply frozen heads and CAL216 policies without reading outcomes."""
    probabilities = {
        a: float(probability(h, [dict(features=values)])[0])
        for a, h in work["fitted"]["heads"].items()
    }
    decisions = {
        a: {
            lane: {
                alpha: "accept" if t["threshold"] is not None and p <= t["threshold"] else "abstain"
                for alpha, t in policy[lane]["targets"].items()
            }
            for lane in ["fst_cp", "ecrc"]
        }
        for a, p in probabilities.items()
        for policy in [work["fitted"]["policies"][a]]
    }
    return probabilities, decisions


def worker(work: Json, raw: Path, process: int) -> Json:
    """Own one leased model and release it after success or native failure."""
    import llama_cpp

    pad = 512 if process < 3 else 1024
    config = work["configs"][str(pad)]
    result: Json = dict(
        envelope(),
        process=process,
        pid=os.getpid(),
        pad_length=pad,
        rows=[],
        error=None,
        forward_count=0,
        gpu_telemetry=[],
        phase_timings_s=[],
        model_load_s=None,
        cache_construction_s=None,
        concurrent_model_count=1,
        runner_selection=RUNNER,
        loaded_model=work["native_references"][0],
        prep_arm="reused" if process == 1 else "uncached",
    )
    worker_started = time.monotonic_ns()
    events: list[Json] = []
    model: Any = None
    lease: Any = None

    def call(name: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
        began = time.monotonic()
        event = dict(
            call_id=str(len(events)),
            operation=name,
            scope="current",
            transport="owned_runtime",
            run_id=raw.name,
            owner_pid=os.getpid(),
        )
        events.append(dict(event, state="attempted", monotonic_ns=time.monotonic_ns()))
        status = "failed"
        try:
            value = fn(*args, **kwargs)
            status = "completed"
            return value
        finally:
            events.append(dict(event, state=status, monotonic_ns=time.monotonic_ns()))
            end = time.monotonic()
            result["phase_timings_s"].append(
                dict(
                    phase=name, start_monotonic_s=began, end_monotonic_s=end, duration_s=end - began
                )
            )

    def sample(stage: str) -> Json:
        v = dict(
            call("telemetry", gpu_sample, 1),
            task_id=TASK,
            experiment_id=EXPERIMENT,
            pid=os.getpid(),
            runner_selection=RUNNER,
            concurrent_model_count=1,
            stage=stage,
        )
        result["gpu_telemetry"].append(v)
        require(v["status"] == "measured" and v["index"] == 1, "gpu1_monitor_unavailable")
        return v

    try:
        require(
            llama_cpp.llama_supports_gpu_offload()
            and all(os.environ.get(k) == v for k, v in config["env_vars"].items()),
            "native_environment",
        )
        gpu = sample("before_load")
        require(gpu["free_mb"] >= 18000, "insufficient_vram")
        lease = call(
            "lease",
            GpuLease.acquire,
            runtime_dir=os.environ.get("CARNOT_GPU_LEASE_RUNTIME_DIR", "/tmp/carnot-gpu-leases"),
            task_id=TASK,
            device_uuid=gpu["uuid"],
            expected_model=config["llama_kwargs"]["model_path"],
            vram_before_mb=gpu["used_mb"],
            ttl_s=3400,
        )
        result["lease_owner"] = lease.owner_receipt()
        lease.transition("admitted")
        lease.transition("loading")
        progress(f"process_{process}_pad{pad}_model_load_before")
        model = call("model_load", llama_cpp.Llama, **config["llama_kwargs"])
        result["model_load_s"] = result["phase_timings_s"][-1]["duration_s"]
        progress(f"process_{process}_pad{pad}_model_load_after")
        require(
            model.metadata.get("general.architecture") == "qwen35"
            and model.token_eos() == work["pad_token_id"],
            "model_identity",
        )
        lease.transition("resident", vram_mb=sample("resident")["used_mb"])
        lease.transition("inferencing")
        progress(f"process_{process}_shared_prep_ab_before")
        cache = {}
        began = time.monotonic()
        for item in work["panel"]:
            cache[item["item_id"]] = call("cache_construction", prepare, model, item, work, pad)
        result["cache_construction_s"] = time.monotonic() - began
        for index, item in enumerate(work["panel"]):
            require(time.monotonic() < work["deadline"], "measurement_deadline")
            meter = Meter()
            prepared, costs = {}, {}
            for arm in ["uncached", "reused"] if index % 2 == 0 else ["reused", "uncached"]:
                before = time.monotonic()
                prepared[arm] = (
                    call("preparation", prepare, model, item, work, pad)
                    if arm == "uncached"
                    else call("preparation", deepcopy, cache[item["item_id"]])
                )
                costs[arm] = time.monotonic() - before
            require(prepared["uncached"] == prepared["reused"], "preparation_drift")
            tensors = prepared["reused" if process == 1 else "uncached"]
            began = time.monotonic()
            matrices = {}
            for mode, suffix in [("cond", ""), ("uncond", "_uncond")]:
                progress(f"process_{process}_item_{index}_forward_{mode}_before")

                def evaluate() -> Any:
                    model.reset()
                    llama_cpp.llama_memory_clear(llama_cpp.llama_get_memory(model._ctx.ctx), True)
                    model.eval(tensors[mode])
                    z = np.asarray(
                        model.scores[
                            item["answer_start" + suffix] - 1 : len(item["tokens_" + mode])
                        ],
                        dtype=np.float32,
                    ).copy()
                    require(np.isfinite(z).all(), "nonfinite_logits")
                    return z

                matrices[mode] = meter.call("inference", call, "forward", evaluate)
                result["forward_count"] += 1
                sample("forward_completed")
                lease.heartbeat()
                progress(f"process_{process}_item_{index}_forward_{mode}_after")
            tokens = item["tokens_cond"][item["answer_start"] :]
            values = meter.call(
                "statistics",
                call,
                "statistics",
                features,
                matrices["cond"],
                matrices["uncond"],
                tokens,
            )
            p, decisions = meter.call("item_heads", call, "item_heads", predict, work, values)
            path = raw / f"logits-{index:03}.npz"
            meter.call("output", call, "logits_write", np.savez, path, **matrices)
            clocks = dict(meter.clocks, preparation=costs["reused" if process == 1 else "uncached"])
            clocks["orchestration"] = time.monotonic() - began - sum(meter.clocks.values())
            row = dict(
                item_id=item["item_id"],
                features=values,
                probabilities=p,
                decisions=decisions,
                component_clocks_s=clocks,
                complete_clock_s=sum(clocks.values()),
                uncached_preparation_s=costs["uncached"],
                reused_preparation_s=costs["reused"],
                prep_tensor_equal=True,
                tensor_sha256=canonical_hash(tensors),
                logits_reference=ref(path),
            )
            result["rows"].append(row)
            if (index + 1) % 25 == 0:
                progress(f"process_{process}_items_{index + 1}/{len(work['panel'])}")
        progress(f"process_{process}_shared_prep_ab_after")
    except Exception as error:
        result["error"] = type(error).__name__ + ":" + str(error)
        progress("worker_error_" + result["error"])
    finally:
        progress(f"process_{process}_unload_before")
        if model is not None:
            call("model_unload", model.close)
        if lease is not None:
            if lease.document["phase"] in ("resident", "inferencing"):
                lease.transition("unloading")
                lease.transition(
                    "validating",
                    vram_mb=sample("unloaded")["used_mb"],
                    exit_code=int(result["error"] is not None),
                    unload_observed=True,
                )
            lease.transition("terminal_blocked" if result["error"] else "terminal_complete")
            result["lease_release"] = lease.release()
            lease.close()
        result["gpu_monitor_available"] = bool(result["gpu_telemetry"])
        result["current_work_receipt"] = build_current_work_receipt(
            run_id=raw.name,
            owner_pid=os.getpid(),
            events=[e for e in events if e["operation"] in ("model_load", "forward")],
            inference_substrate="live_gpu1_frozen_gguf_dual_teacher_forcing",
            inference_substrate_class="model_load_no_generation",
            execution_venue="host_gpu1",
            inference_substrate_details=dict(generated_tokens=0),
            started_monotonic_ns=worker_started,
            ended_monotonic_ns=time.monotonic_ns(),
        )
        write_json(raw / "runtime.json", result)
        progress(f"process_{process}_unload_after")
    return result


def command(name: str, argv: list[str], raw: Path, timeout: float) -> Json:
    """Retain child output and kill the whole child group at its safety limit."""
    progress(name + "_before")
    result = run_command(name, argv, raw, timeout)
    progress(name + "_after")
    return result


def measure(work: Json, raw: Path, deadline: float) -> list[Json]:
    """Authenticate native bytes before four fresh sequential GPU processes."""
    for r in work["native_references"]:
        progress("native_hash_before_" + Path(r["path"]).name)
        require(sha256_file(Path(r["path"])) == r["sha256"], "native_hash_drift")
        progress("native_hash_after_" + Path(r["path"]).name)
    runs = []
    for process in range(4):
        child = raw / str(process)
        write_json(child / "work.json", dict(work, process=process, deadline=deadline))
        config = work["configs"]["512" if process < 3 else "1024"]
        receipt = command(
            f"gpu1_process_{process}",
            [
                "env",
                *[k + "=" + v for k, v in config["env_vars"].items()],
                sys.executable,
                "-u",
                str(ROOT / CLI),
                "--worker",
                str(child),
            ],
            child,
            max(0.01, deadline - time.monotonic()),
        )
        path = child / "runtime.json"
        run = (
            json.loads(path.read_bytes())
            if path.exists()
            else dict(rows=[], error="missing_runtime", forward_count=0)
        )
        run["subprocess_receipt"] = receipt
        require(
            receipt["passed"] and run["error"] is None, "gpu_process_failed:" + str(run["error"])
        )
        runs.append(run)
    return runs


def adapt(work: Json, raw: Path) -> Json:
    """Replay released training updates without reopening any annotation source."""
    progress("adaptation_overhead_before")
    meter = Meter()
    current = meter.call("preparation", online_prepare, online_source(Path(work["root"])))

    def reader(reference: Json, rows: list[Json], role: str) -> Json:
        require(
            role == "TRAIN300" and all(r["static_role"] == role for r in rows),
            "forbidden_label_role",
        )
        return {r["item_id"]: work["online_state"]["outcomes"][r["item_id"]] for r in rows}

    with patch("carnot.reporting.truthfulqa_shifted_self_learning_10027.read_labels", reader):
        state = meter.call("KAN_CL", drive, current, raw / "learning")
    before = canonical_hash(state)
    tracks = meter.call("PACE", shadows, current, state)
    tracks["martingales"] = meter.call("SLICE_eCRC", martingale_shadows, current, state)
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
        scope="Released TRAIN300 CPU adaptation and diagnostic guards; no efficacy claim",
    )
    write_json(raw / "adaptation.json", result)
    progress("adaptation_overhead_after")
    return result


def reduce(work: Json, runs: list[Json]) -> tuple[Json, Json]:
    """Compare full logits and label-free fixed-policy decisions on matched items."""
    native = runs[:3]
    rows = [r for run in native for r in run["rows"]]
    pairs = [
        (r, b) for run in native[1:] for r, b in zip(run["rows"], native[0]["rows"], strict=True)
    ]
    logit_drift = []
    shift_items = []
    matched = len(runs) == 4 and bool(rows)
    all_pairs = [(r, b, False) for r, b in pairs]
    if matched:
        all_pairs += [(r, b, True) for r, b in zip(runs[3]["rows"], runs[0]["rows"], strict=True)]
    for r, b, shift in all_pairs:
        require(r["item_id"] == b["item_id"], "pair_identity_drift")
        operands = []
        for row in [r, b]:
            receipt = row["logits_reference"]
            require(sha256_file(Path(receipt["path"])) == receipt["sha256"], "logits_hash_drift")
            operands.append(np.load(receipt["path"], allow_pickle=False))
        with operands[0] as x, operands[1] as y:
            diff = max(float(np.max(np.abs(x[m] - y[m]))) for m in ["cond", "uncond"])
        if shift:
            shift_items.append(
                dict(
                    item_id=r["item_id"],
                    max_abs_logit_diff=diff,
                    energy_diff=(
                        np.asarray(r["features"]["localized_contrastive_energy"])
                        - np.asarray(b["features"]["localized_contrastive_energy"])
                    ).tolist(),
                    probability_diff={
                        a: p - b["probabilities"][a] for a, p in r["probabilities"].items()
                    },
                )
            )
        else:
            logit_drift.append(diff)
    tensors_equal = (
        bool(rows)
        and all(r["prep_tensor_equal"] for r in rows)
        and all(r["tensor_sha256"] == b["tensor_sha256"] for r, b in pairs)
    )
    reduced = dict(
        cross_process_max_abs_drift=max(logit_drift, default=None),
        max_cross_process_prob_diff=max(
            (
                abs(p - b["probabilities"][a])
                for r, b in pairs
                for a, p in r["probabilities"].items()
            ),
            default=None,
        ),
        native_max_abs_prob_diff=max(
            (
                abs(p - work["expected"][r["item_id"]][a])
                for r in rows
                for a, p in r["probabilities"].items()
            ),
            default=None,
        ),
        native_decision_parity_rate=sum(
            r["decisions"] == work["expected_decisions"][r["item_id"]] for r in rows
        )
        / len(rows)
        if rows
        else 0.0,
        all_prep_tensors_equal=tensors_equal,
        shared_prep_ab_max_abs_diff=0.0 if tensors_equal else None,
    )
    decisions = []
    if matched:
        for arm in work["fitted"]["heads"]:
            for lane in ["fst_cp", "ecrc"]:
                for alpha in work["fitted"]["policies"][arm][lane]["targets"]:
                    pairs_d = [
                        (b["decisions"][arm][lane][alpha], r["decisions"][arm][lane][alpha])
                        for b, r in zip(runs[0]["rows"], runs[3]["rows"], strict=True)
                    ]
                    flips = sum(a != b for a, b in pairs_d)
                    accepted = [
                        sum(pair[i] == "accept" for pair in pairs_d) / len(pairs_d) for i in [0, 1]
                    ]
                    decisions.append(
                        dict(
                            arm=arm,
                            policy=lane,
                            alpha=alpha,
                            flip_count=flips,
                            flip_rate=flips / len(pairs_d),
                            accepted_coverage_pad512=accepted[0],
                            accepted_coverage_pad1024=accepted[1],
                            accepted_coverage_shift=accepted[1] - accepted[0],
                            transitions={
                                a + "->" + b: sum(pair == (a, b) for pair in pairs_d)
                                for a in ["accept", "abstain", "reject"]
                                for b in ["accept", "abstain", "reject"]
                            },
                        )
                    )
    shift_summary = dict(
        matched_item_count=len(shift_items),
        causal_padding_effect_identified=matched,
        intervention="L_pad and coupled n_batch/n_ubatch: 512 -> 1024; n_ctx fixed at 2048",
        frozen_controls=[
            "model",
            "weights",
            "tokenizer",
            "prompts",
            "cohort",
            "heads",
            "CAL216",
            "seed",
            "n_ctx",
        ],
        max_abs_logit_diff=max((r["max_abs_logit_diff"] for r in shift_items), default=None),
        max_abs_probability_diff=max(
            (abs(p) for r in shift_items for p in r["probability_diff"].values()), default=None
        ),
        per_item_rows=shift_items,
        decision_rows=decisions,
        label_access_count=0,
        evaluator_vault_opened=False,
        formal_risk_guarantee_claimed=False,
        references=["https://arxiv.org/abs/2610.28937", "https://arxiv.org/abs/2608.01460"],
    )
    return reduced, shift_summary


def scores(work: Json, measured: Json, checks: list[Json], coverage: Json) -> Json:
    """Gate current code checks and integrity, keeping timing and health separate."""
    reduced, shift = reduce(work, measured["runs"])
    qa = (
        bool(checks)
        and REQUIRED <= {r["name"] for r in checks if r["passed"]}
        and all(r["passed"] for r in checks)
    )
    qa = qa and coverage.get("percent_covered") == 100.0 and coverage.get("excluded") == 0
    runs, adaptation = measured["runs"], measured["adaptation"]
    ids = [r["item_id"] for r in work["panel"]]
    integrity = (
        len(runs) == 4
        and len({r["pid"] for r in runs}) == 4
        and len(ids) == 100
        and all(
            run["error"] is None
            and run["forward_count"] == 200
            and [r["item_id"] for r in run["rows"]] == ids
            and run["lease_release"]["released"]
            and run["lease_owner"]["task_id"] == TASK
            and run["loaded_model"] == work["native_references"][0]
            and run["task_id"] == TASK
            and run["concurrent_model_count"] == 1
            and run["runner_selection"] == RUNNER
            and run["gpu_monitor_available"]
            and bool(run["gpu_telemetry"])
            and all(
                t["task_id"] == TASK
                and t["pid"] == run["pid"]
                and t["index"] == 1
                and t["status"] == "measured"
                for t in run["gpu_telemetry"]
            )
            for run in runs
        )
    )
    service = (
        qa
        and integrity
        and reduced["cross_process_max_abs_drift"] == 0.0
        and reduced["max_cross_process_prob_diff"] == 0.0
    )
    service = (
        service
        and reduced["all_prep_tensors_equal"]
        and reduced["native_decision_parity_rate"] == 1.0
    )
    service = (
        service
        and reduced["native_max_abs_prob_diff"] is not None
        and reduced["native_max_abs_prob_diff"] <= 1e-6
    )
    adapt_ok = (
        qa
        and adaptation["completed_blocks"] == 10
        and adaptation["released_count"] == 300
        and adaptation["readback_exact"]
        and adaptation["noninterference"]
        and adaptation["label_access_count"] == 0
    )
    causal = qa and integrity and shift["matched_item_count"] == 100
    return dict(
        service_cost_ready_score=int(bool(service)),
        adaptation_cost_ready_score=int(bool(adapt_ok)),
        cost_inventory_ready_score=int(bool(service and adapt_ok)),
        causal_pad_shift_ready_score=int(bool(causal)),
    )


def external_map() -> list[Json]:
    """Map external operations without converting vendor claims into local evidence."""
    rows = prior_external_map()
    rows.append(
        dict(
            lead="Neuromorphic Constraint Compilation",
            source_url="https://arxiv.org/abs/2611.25352",
            verifier_operation="compile constraints into neuromorphic Ising dynamics",
            integration_gap="No matched local encoding, solver, precision or transfer benchmark",
            checked_on="2026-12-09",
            citation_status="primary_source_observed",
            evidence_class="external_operation_mapping_only",
            local_speedup_claim=False,
            local_speedup=None,
        )
    )
    for row in rows:
        row["local_speedup_claim"] = False
        row["integration_gap"] = row["integration_gap"].replace("Wikipedia", "TruthfulQA")
        if "Aleph" in row["lead"]:
            row["citation_status"] = "retained_lead_current_web_access_failed"
    return rows


def qualify(raw: Path, deadline: float) -> tuple[list[Json], Json]:
    """Run only owned code and discovered consumers with zero coverage exclusions."""
    raw.mkdir(parents=True, exist_ok=True)
    config = raw / "coverage.ini"
    config.write_text(
        "[run]\nparallel=true\npatch=subprocess, _exit\ninclude="
        + ",".join(str(ROOT / p) for p in OWNED)
        + "\n[report]\nexclude_lines=\n"
    )
    progress("ast_importers_before")
    consumers = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in consumers if p.startswith("tests/"))})
    checks = [
        dict(name="ast_importers", passed=all(p in tests for p in consumers), observed=consumers)
    ]
    progress("ast_importers_after")
    py = str(ROOT / ".venv/bin/python")
    jobs = [
        (
            "owned_pytest",
            [
                "env",
                "COVERAGE_FILE=" + str(raw / ".coverage"),
                py,
                "-m",
                "coverage",
                "run",
                "--rcfile=" + str(config),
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
        (
            "coverage_combine",
            [
                py,
                "-m",
                "coverage",
                "combine",
                "--rcfile=" + str(config),
                "--data-file=" + str(raw / ".coverage"),
                str(raw),
            ],
        ),
        ("ruff", [py, "-m", "ruff", "check", *OWNED, *tests]),
        ("format", [py, "-m", "ruff", "format", "--check", *OWNED, *tests]),
        (
            "mypy",
            [
                py,
                "-m",
                "mypy",
                "--config-file=/dev/null",
                "--strict",
                "--follow-imports=silent",
                "--ignore-missing-imports",
                *OWNED,
            ],
        ),
        ("spec", [py, "scripts/check_spec_coverage.py", *tests]),
    ]
    for name, argv in jobs:
        checks.append(
            command(name, argv, raw / "logs", min(240.0, max(0.01, deadline - time.monotonic())))
        )
    progress("owned_statement_coverage_before")
    cov = Coverage(data_file=str(raw / ".coverage"), config_file=str(config))
    cov.load()
    files: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), excluded=excluded, missing=missing)
        )
    total = sum(f["statements"] for f in files)
    missing_count = sum(len(f["missing"]) for f in files)
    coverage = dict(
        percent_covered=100.0 * (total - missing_count) / total if total else 0.0,
        excluded=sum(len(f["excluded"]) for f in files),
        per_file=files,
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and missing_count == 0 and coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    progress("owned_statement_coverage_after_" + str(coverage["percent_covered"]))
    return checks, coverage


def publish(path: Path, value: Json) -> None:
    """Seal exactly the published dictionary, including its complete identity."""
    value["reproducibility_checksum"] = canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    write_json(path, value)


def build(
    work: Json,
    measured: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    clock: Json,
    raw: Path,
) -> Json:
    """Reduce measurements into a reviewable artifact without health affecting gates."""
    runs, adaptation = measured["runs"], measured["adaptation"]
    reduced, shift = reduce(work, runs)
    readiness = scores(work, measured, checks, coverage)
    costs = cost_summaries(runs[:3], adaptation)
    costs["cold_model_load_timings_s"] = [r["model_load_s"] for r in runs]
    complete = all(readiness.values())
    ended = datetime.now(UTC).isoformat()
    base = envelope()
    base["target_model"].update(
        inference_weights_loaded=True, inference_invoked=True, physical_gpu=1
    )
    return dict(
        base,
        **readiness,
        **reduced,
        **costs,
        root=work["root"],
        run_date="20261209",
        duration_s=clock["boundary"] - clock["began"],
        verdict_class="positive" if complete else "null",
        honest_verdict="complete_positive_v845_truthfulqa_service_and_causal_pad_audit"
        if complete
        else "complete_null_v845_truthfulqa_service_and_causal_pad_audit",
        benchmark_item_count=len(work["panel"]),
        total_live_forwards=sum(r["forward_count"] for r in runs),
        process_count=len(runs),
        concurrent_model_count=1,
        runner_selection=RUNNER,
        gpu_monitor_available=all(r["gpu_monitor_available"] for r in runs),
        gpu_telemetry=[t for r in runs for t in r["gpu_telemetry"]],
        current_work_receipts=[r.get("current_work_receipt", {}) for r in runs],
        causal_same_cohort_pad_shift_summary=shift,
        qualified_runtime_configs=work["configs"],
        retained_runtime_configs=work["original_configs"],
        context_capacity_control=dict(
            common_n_ctx=2048,
            retained_pad512_n_ctx=2048,
            retained_pad1024_n_ctx=1024,
            explanation="Exp9981 kernel settings with harmonized context capacity; not an exact replay of its n_ctx",
        ),
        runner_identity=dict(
            pid=os.getpid(),
            host=platform.node(),
            task_id=TASK,
            cli=CLI,
            runner_selection=RUNNER,
            concurrent_model_count=1,
        ),
        phase_timing_basis="runner-entry append-only disjoint monotonic intervals; GPU subphases retained separately",
        phase_timings_s=deepcopy(clock["phases"]),
        gpu_phase_timings_s={str(r["process"]): r["phase_timings_s"] for r in runs},
        task_timestamps=dict(
            started_at_utc=clock["utc"],
            ended_at_utc=ended,
            wall_time_s=clock["boundary"] - clock["began"],
        ),
        task_clock_reference=ref(raw / "clock.json"),
        measurement_reference=ref(raw / "measurements.json"),
        code_references=[ref(ROOT / p) for p in [*OWNED, TEST, SPEC]],
        source_references=work["source_references"],
        native_references=work["native_references"],
        health_run=health,
        gate_check_summary=checks,
        owned_statement_coverage=coverage,
        external_hardware_rust_map=external_map(),
        rows=[
            dict(
                row_id="complete_service_and_matched_padding",
                absolute_metric=sum(r["forward_count"] for r in runs),
                verdict_class="positive" if complete else "null",
                **readiness,
                local_speedup_claim=False,
            )
        ],
        per_unit_rows=[
            dict(
                process=r["process"],
                pad_length=r["pad_length"],
                **{k: v for k, v in row.items() if k != "features"},
            )
            for r in runs
            for row in r["rows"]
        ],
        methodology="First100 sealed TruthfulQA TEST300; 3x512 plus 1x1024; two memory-cleared forwards per item; frozen Exp10026 heads and Pure-CAL216 policies; no label, efficacy or generation claim",
    )


def replay(path: Path) -> Json:
    """Authenticate operands and recompute heads, full-logit differences and aggregates."""
    progress("cold_replay_before")
    try:
        value = json.loads(path.read_bytes())
        require(
            value["reproducibility_checksum"]
            == canonical_hash({k: v for k, v in value.items() if k != "reproducibility_checksum"}),
            "checksum_drift",
        )
        require(
            all(value[k] == v for k, v in envelope().items() if k != "target_model")
            and value["target_model"]["sha256"] == MODEL_HASH
            and type(value["experiment_id"]) is int
            and type(value["random_seed"]) is int,
            "identity_drift",
        )
        for r in [
            *value["source_references"],
            *value["code_references"],
            value["measurement_reference"],
            value["task_clock_reference"],
        ]:
            require(sha256_file(Path(r["path"])) == r["sha256"], "evidence_hash_drift")
        work = source(Path(value["root"]))
        measured = read(value["measurement_reference"])
        for run in measured["runs"]:
            for row in run["rows"]:
                p, decisions = predict(work, row["features"])
                require(
                    p == row["probabilities"] and decisions == row["decisions"], "head_replay_drift"
                )
        clock = read(value["task_clock_reference"])
        require(clock["phases"] == value["phase_timings_s"], "phase_drift")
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
                if k not in ["runner_identity", "task_timestamps"]
            ),
            "aggregate_drift",
        )
        return dict(passed=True, gate_policy=POLICY)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, reason=str(error), gate_policy=POLICY)
    finally:
        progress("cold_replay_after")


def heartbeat(stop: Any) -> None:
    """Keep model loads, reductions and checks observable even between item receipts."""
    while not stop.wait(45):
        progress("heartbeat")


def main(
    argv: list[str] | None = None, started: float | None = None, utc_origin: str | None = None
) -> int:
    """Measure, qualify, cold replay, record bounded health and publish once."""
    began = time.monotonic() if started is None else started
    utc = datetime.now(UTC).isoformat() if utc_origin is None else utc_origin
    progress("runner_entry")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261209")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        result = replay(args.replay)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop,), daemon=True)
    thread.start()
    try:
        if args.worker:
            work = json.loads((args.worker / "work.json").read_bytes())
            return int(worker(work, args.worker, work["process"])["error"] is not None)
        if args.date != "20261209":
            parser.error("date must be 20261209")
        raw = args.output.parent / "raw" / NAME / str(time.time_ns())
        clock = new_clock(began, utc)
        mark(clock, raw, "launch")
        progress("input_load_before")
        work = source(ROOT)
        mark(clock, raw, "input_load")
        progress("compute_before")
        runs = measure(work, raw / "live", began + 3300)
        adaptation = adapt(work, raw / "adaptation")
        require(time.monotonic() < began + 3300, "measurement_safety_deadline")
        measured = dict(runs=runs, adaptation=adaptation)
        write_json(raw / "measurements.json", measured)
        mark(clock, raw, "compute")
        progress("owned_gates_before")
        checks, coverage = qualify(raw / "checks", began + 4500)
        mark(clock, raw, "owned_gates")
        health: Json = dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
        )
        candidate = raw / "candidate.json"
        publish(candidate, build(work, measured, checks, coverage, health, clock, raw))
        progress("cold_replay_before")
        receipt = command(
            "cold_replay",
            [sys.executable, "-I", str(ROOT / CLI), "--replay", str(candidate)],
            raw / "qa",
            180,
        )
        checks.append(receipt)
        mark(clock, raw, "cold_replay")
        progress("artifact_gates_before")
        for name, arguments in [
            ("verifier_check", ["scripts/adversarial_verify.py", "--json", str(candidate)]),
            ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
        ]:
            receipt = command(name, [sys.executable, *arguments], raw / "qa", 180)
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
        health = health_run(raw / "health", min(300.0, max(0.01, began + 4500 - time.monotonic())))
        mark(clock, raw, "health_run")
        progress("publication_before")
        final = build(work, measured, checks, coverage, health, clock, raw)
        mark(clock, raw, "publication")
        final.update(
            phase_timings_s=deepcopy(clock["phases"]),
            task_clock_reference=ref(raw / "clock.json"),
            duration_s=clock["boundary"] - began,
            task_timestamps=dict(
                started_at_utc=utc,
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
        return int(
            not all(
                final[k] for k in ["cost_inventory_ready_score", "causal_pad_shift_ready_score"]
            )
        )
    finally:
        stop.set()
        thread.join(timeout=1)
