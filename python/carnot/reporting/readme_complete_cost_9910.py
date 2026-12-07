"""REQ-COST-9910: measure sealed README native service with honest phase costs.

The model performs teacher-forced scoring only. CPU preparation reuse preserves
the exact padded inputs; external operation mappings imply no local acceleration.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import time
from typing import Any
from unittest.mock import patch

import numpy as np
from scipy.special import expit

from carnot.gpu_lease_phase_journal import GpuLease
from carnot.reporting import dialogue_complete_cost_9815 as base
from carnot.reporting import readme_logits_a_9903 as native
from carnot.reporting import readme_prospective_energy_9907 as static
from carnot.reporting import readme_shifted_self_learning_9908 as online
from carnot.reporting import pad512_runtime_9774 as qualified_runtime
from carnot.reporting import qa_complete_cost_9828 as qa
from carnot.reporting import summ_complete_cost_9897 as reference
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file
from carnot.reporting.complete_cost_worker_v822 import Meter
from carnot.reporting.halueval_admission_9788 import require

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9910_v836_readme_complete_cost"
TASK = "exp9910-readme-complete-cost"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v836_readme_complete_cost_9910.py"
SPEC = "openspec/capabilities/v836-readme-cost-9910/spec.md"
OWNED = ["python/carnot/reporting/readme_complete_cost_9910.py", CLI]
POLICY, RUNNER = "current_milestone_only_v1", "single_gpu_leased_gpu1"
SUBSTRATE = "live_gpu1_llama_cpp_qwen38_27b_pad512_no_generation"
MODEL_SPECS = ["unsloth/Qwen3.8-27B-GGUF"]
PHASES = (
    "setup",
    "model_load",
    "preparation",
    "inference",
    "statistics",
    "item_heads",
    "localization",
    "adaptation",
    "validation",
    "artifact_write",
    "orchestration",
)
REQUIRED = {*base.REQUIRED, "cold_replay", "verifier_check", "row_lint"}
PINS = {
    "results/experiment_9774_v826_pad512_runtime_determinism.json": "sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7",
    "results/experiment_9900_v836_contract.json": "sha256:a8137881b9e4cd9d34a591e525f8538498924eb89564792f90f26779cfa6e857",
    "results/experiment_9907_v836_readme_prospective_energy.json": "sha256:6c22ae7a85657b94843afb5c8e52b1e819340248b918dbfab84750e4317d12a6",
    "results/experiment_9908_v836_readme_shifted_self_learning.json": "sha256:372c25190c35d4b1fc9dd4474b14c821cdb249699a7b576d64540ac098c2b1ac",
}
read, ref, publish = base.read, base.ref, base.publish
native_identity = base.identity
span = reference.span


def progress(phase: str) -> None:
    """Flush phase boundaries and heartbeats for the supervising operator."""
    print("[exp9910] " + phase, flush=True)


def identity() -> Json:
    """Bind evidence to this actual process and the single resident GPU1 model."""
    return dict(native_identity(), cli=CLI, task_id=TASK)


def phase_valid(phases: Json) -> bool:
    """Check disjoint monotonic receipts without imposing duration thresholds."""
    segments = sorted(
        (s for group in phases.values() for s in group), key=lambda s: s["start_monotonic_s"]
    )
    return bool(
        set(phases) == set(PHASES)
        and segments
        and all(
            np.isfinite([s["start_monotonic_s"], s["end_monotonic_s"], s["duration_s"]]).all()
            and s["end_monotonic_s"] >= s["start_monotonic_s"]
            and s["duration_s"] == s["end_monotonic_s"] - s["start_monotonic_s"]
            for s in segments
        )
        and all(
            a["end_monotonic_s"] <= b["start_monotonic_s"] for a, b in zip(segments, segments[1:])
        )
    )


def source(root: Path) -> Json:
    """Authenticate sealed public operands and released feedback; never open TEST labels."""
    progress("source_before")
    refs = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    runtime, contract, frozen, shifted = [read(r) for r in refs]

    def load(r: Json) -> Json:
        refs.append(r)
        return read(r)

    require(
        all(
            type(v["experiment_id"]) is int and v["experiment_id"] == n
            for v, n in [(runtime, 9774), (contract, 9900), (frozen, 9907), (shifted, 9908)]
        ),
        "source_identity_drift",
    )
    config = runtime["qualified_runtime_config_pad512"]
    require(
        config["rung_id"] == "gpu1_fa_fp32_nographs_nb512"
        and config["pad_length"]
        == config["llama_kwargs"]["n_batch"]
        == config["llama_kwargs"]["n_ubatch"]
        == 512
        and config["llama_kwargs"]["flash_attn"] is True
        and config["env_vars"] == qualified_runtime.ENV
        and config["reset_method"] == "memory_clear",
        "runtime_drift",
    )
    seal = load(frozen["prediction_seal_reference"])
    online_seal = load(shifted["online_prediction_seal_reference"])
    require(
        frozen["milestone"] == shifted["milestone"] == "2026.12.836"
        and frozen["readme_static_predictions_ready_score"] == 1
        and shifted["readme_online_predictions_ready_score"] == 1
        and seal["test300_label_access_count"] == online_seal["test300_label_access_count"] == 0
        and seal["test300_span_access_count"] == 0,
        "seal_drift",
    )
    public = load(frozen["source_references"]["roster"])["rows"]
    protocol = load(frozen["source_references"]["protocol"])
    features = load(frozen["source_references"]["static"])["splits"]["TEST300"]
    panel = [r for r in public if r["static_role"] == "TEST300"]
    full = load(frozen["full_prediction_reference"])["rows"]
    predictions = [r for r in full if r["static_role"] == "TEST300"]
    token_predictions = [
        r
        for r in load(frozen["token_prediction_reference"])["rows"]
        if r["static_role"] == "TEST300"
    ]
    ids = [r["item_id"] for r in panel]
    require(
        len(ids) == len(set(ids)) == 300
        and ids
        == [r["item_id"] for r in features]
        == [r["item_id"] for r in predictions]
        == [r["item_id"] for r in token_predictions]
        and all(i.startswith("lettucedetect-readme:") for i in ids),
        "sealed_order_drift",
    )
    fitted = load(frozen["fitted_heads_reference"])
    checkpoint = load(shifted["checkpoint_references"][0])
    state = checkpoint["state"]
    require(
        checkpoint["sha256"] == online.canonical_hash(state)
        and state["block"] == 12
        and len(state["outcomes"]) == 360
        and state["test300_label_access_count"] == 0,
        "released_state_drift",
    )
    progress("source_after")
    return dict(
        root=str(root),
        config=config,
        panel=panel[:100],
        protocol=protocol,
        test_features=features[:100],
        fitted=fitted,
        online_state=state,
        pad_token_id=runtime["work"]["pad_token_id"],
        native_references=[runtime["work"]["model"], *runtime["work"]["native_libraries"]],
        source_references=refs,
        expected={
            r["item_id"]: {a: v["probability"] for a, v in r["arms"].items()} for r in predictions
        },
        expected_decisions={
            r["item_id"]: {
                a: dict(
                    decision=online.typed(v["probability"], False), fst_cp_accept=v["fst_cp_accept"]
                )
                for a, v in r["arms"].items()
            }
            for r in predictions
        },
        expected_tokens={
            r["item_id"]: {
                a: {k: v[k] for k in ("probability", "pvalues", "windows")}
                for a, v in r["arms"].items()
            }
            for r in token_predictions
        },
    )


def predict(work: Json, features: Json) -> tuple[Json, Json]:
    """Apply the exact frozen item heads and CAL240 decisions with no outcomes."""
    p = {
        a: float(static.probability(h, [dict(features=features)])[0])
        for a, h in work["fitted"]["heads"].items()
    }
    decisions = {
        a: dict(
            decision=online.typed(v, False),
            fst_cp_accept={
                alpha: bool(t["threshold"] is not None and v <= t["threshold"])
                for alpha, t in work["fitted"]["policies"][a]["fst_cp"]["targets"].items()
            },
        )
        for a, v in p.items()
    }
    return p, decisions


def localize(work: Json, trace: Json) -> Json:
    """Score real answer tokens and fixed eight-token windows using frozen heads."""
    result = {}
    for arm, head in work["fitted"]["token_heads"].items():
        x = (static.token_matrix(trace, head["features"]) - head["mean"]) / head["std"]
        values = expit(x @ np.asarray(head["weights"]) + head["bias"]).tolist()
        null = work["fitted"]["token_policies"][arm]["null_context_maxima"]
        windows = [
            dict(start=i, end=min(i + 8, len(values)), score=float(np.mean(values[i : i + 8])))
            for i in range(0, len(values), 8)
        ]
        result[arm] = dict(
            probability=values,
            pvalues=static.tail_p(null, values),
            windows=[
                dict(s, pvalue=p)
                for s, p in zip(
                    windows, static.tail_p(null, [s["score"] for s in windows]), strict=True
                )
            ],
        )
    return result


def prepare(model: Any, item: Json, work: Json) -> Json:
    """Retokenize public prompts before creating content-pinned padded int32 tensors."""
    native.prepare(model, item, work["protocol"])
    return {
        mode: np.asarray(
            item["tokens_" + mode] + [work["pad_token_id"]] * (512 - len(item["tokens_" + mode])),
            dtype=np.int32,
        ).tolist()
        for mode in ("cond", "uncond")
    }


def cache_key(item: Json, work: Json) -> str:
    """Invalidate preparation when any public content, tokenizer or runtime input changes."""
    return canonical_hash(
        dict(
            item=item,
            config=work["config"],
            model=work["native_references"][0],
            pad_id=work["pad_token_id"],
            protocol=work["protocol"],
        )
    )


def reused(cache: Json, item: Json, work: Json) -> Json:
    """Verify content and tensor hashes at the cache boundary before reuse."""
    entry = cache[cache_key(item, work)]
    require(canonical_hash(entry["tensors"]) == entry["sha256"], "tensor_cache_drift")
    require(
        all(len(v) == 512 and all(type(t) is int for t in v) for v in entry["tensors"].values()),
        "invalid_cached_tensors",
    )
    return dict(entry["tensors"])


def telemetry() -> Json:
    """Link measured GPU sensors to this task and the process holding the lease."""
    return dict(
        qa.telemetry(1),
        experiment_id=9910,
        task_id=TASK,
        pid=os.getpid(),
        runner_selection=RUNNER,
        concurrent_model_count=1,
    )


def worker(work: Json, raw: Path, process: int) -> Json:
    """Keep one leased model resident for the full sealed 100-item service shard."""
    import llama_cpp
    from carnot.reporting.current_work_receipt import build_current_work_receipt

    began = time.monotonic_ns()
    phases: Json = {n: [] for n in PHASES}
    events: list[Json] = []
    result: Json = dict(
        process=process,
        pid=os.getpid(),
        rows=[],
        forward_count=0,
        error=None,
        model_load_s=None,
        cache_construction_s=None,
        phase_timings_s=phases,
        gpu_telemetry=[],
        runner_identity=identity(),
        runner_selection=RUNNER,
        concurrent_model_count=1,
        loaded_model=work["native_references"][0],
        prep_arm="reused" if process == 1 else "uncached",
        generated_tokens=0,
        test300_label_access_count=0,
        gate_policy=POLICY,
    )
    model: Any = None
    lease: Any = None

    def call(name: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
        started = time.monotonic()
        try:
            return fn(*args, **kwargs)
        finally:
            phases[name].append(span(started, time.monotonic(), os.getpid()))

    def invoke(operation: str, phase: str, fn: Any) -> Any:
        event = dict(
            call_id=str(len(events)),
            operation=operation,
            scope="current",
            transport="owned_runtime",
            run_id=raw.name,
            owner_pid=os.getpid(),
        )
        events.append(dict(event, state="attempted", monotonic_ns=time.monotonic_ns()))
        state = "failed"
        try:
            value = call(phase, fn)
            state = "completed"
            return value
        finally:
            events.append(dict(event, state=state, monotonic_ns=time.monotonic_ns()))

    def sample(stage: str, index: int = -1) -> Json:
        value = dict(
            call("orchestration", telemetry), stage=stage, process=process, item_index=index
        )
        result["gpu_telemetry"].append(value)
        require(value["status"] == "measured", "missing_gpu_telemetry")
        return value

    try:
        started = time.monotonic()
        config = work["config"]
        require(
            all(os.environ.get(k) == v for k, v in config["env_vars"].items())
            and llama_cpp.llama_supports_gpu_offload(),
            "native_environment_drift",
        )
        raw.mkdir(parents=True, exist_ok=True)
        phases["setup"].append(span(started, time.monotonic(), os.getpid()))
        gpu = sample("before_load")
        require(gpu["free_mb"] >= 18000, "insufficient_vram")
        lease = call(
            "setup",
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
        progress(f"process_{process}_model_load_before")
        model = invoke(
            "model_load", "model_load", lambda: llama_cpp.Llama(**config["llama_kwargs"])
        )
        result["model_load_s"] = phases["model_load"][-1]["duration_s"]
        progress(f"process_{process}_model_load_after")
        require(
            model.metadata.get("general.architecture") == "qwen35"
            and model.token_eos() == work["pad_token_id"],
            "model_architecture_drift",
        )
        gpu = sample("resident")
        lease.transition("resident", vram_mb=gpu["used_mb"])
        lease.transition("inferencing")
        cache: Json = {}
        started = time.monotonic()
        for item in work["panel"]:
            tensors = call("preparation", prepare, model, item, work)
            cache[cache_key(item, work)] = dict(tensors=tensors, sha256=canonical_hash(tensors))
        result["cache_construction_s"] = time.monotonic() - started
        call("artifact_write", atomic_json, raw / "preparation_cache.json", cache)
        result["preparation_cache_reference"] = ref(raw / "preparation_cache.json")
        progress(f"process_{process}_inference_before")
        for index, item in enumerate(work["panel"]):
            require(time.monotonic() < work["deadline"], "measurement_process_safety_deadline")
            prepared, costs = {}, {}
            for arm in ("uncached", "reused") if index % 2 == 0 else ("reused", "uncached"):
                prepared[arm] = (
                    call("preparation", prepare, model, item, work)
                    if arm == "uncached"
                    else call("preparation", reused, cache, item, work)
                )
                costs[arm] = phases["preparation"][-1]["duration_s"]
            require(prepared["uncached"] == prepared["reused"], "prep_tensor_mismatch")
            service_began = time.monotonic()
            timer = Meter()
            tensors = prepared[result["prep_arm"]]
            matrices = []
            for mode, suffix in [("cond", ""), ("uncond", "_uncond")]:

                def evaluate() -> Any:
                    model.reset()
                    llama_cpp.llama_memory_clear(llama_cpp.llama_get_memory(model._ctx.ctx), True)
                    model.eval(tensors[mode])
                    z = np.asarray(
                        model.scores[
                            item["answer_start" + suffix] - 1 : item["answer_end" + suffix] - 1
                        ],
                        dtype=np.float32,
                    ).copy()
                    require(np.isfinite(z).all(), "nonfinite_logits")
                    return z

                matrices.append(timer.call("inference", invoke, "forward", "inference", evaluate))
                result["forward_count"] += 1
                sample("forward_completed", index)
                lease.heartbeat()
            tokens = item["tokens_cond"][item["answer_start"] : item["answer_end"]]
            features = timer.call(
                "statistics", call, "statistics", native.features, *matrices, tokens
            )
            probabilities, decisions = timer.call(
                "item_heads", call, "item_heads", predict, work, features
            )
            offsets = timer.call(
                "localization",
                call,
                "localization",
                native.token_offsets,
                model,
                tokens,
                item["answer"],
            )
            trace = timer.call(
                "localization",
                call,
                "localization",
                native.token_trace,
                item,
                tokens,
                offsets,
                features,
            )
            localized = timer.call("localization", call, "localization", localize, work, trace)
            timer.call(
                "validation",
                call,
                "validation",
                require,
                decisions == work["expected_decisions"][item["item_id"]],
                "native_decision_drift",
            )
            clocks = dict(timer.clocks, preparation=costs[result["prep_arm"]])
            row = dict(
                item_id=item["item_id"],
                process=process,
                probabilities=probabilities,
                decisions=decisions,
                token_localization=localized,
                features=features,
                component_clocks_s=clocks,
                complete_clock_s=sum(clocks.values()),
                uncached_preparation_s=costs["uncached"],
                reused_preparation_s=costs["reused"],
                prep_tensor_equal=True,
                cache_key=cache_key(item, work),
                tensor_sha256=canonical_hash(tensors),
            )
            timer.call(
                "artifact_write",
                call,
                "artifact_write",
                atomic_json,
                raw / f"item-{index:03d}.json",
                row,
            )
            clocks.update(timer.clocks)
            clocks["orchestration"] = time.monotonic() - service_began - sum(timer.clocks.values())
            row["complete_clock_s"] = sum(clocks.values())
            call("artifact_write", atomic_json, raw / f"item-{index:03d}.json", row)
            result["rows"].append(row)
            if (index + 1) % 20 == 0:
                progress(f"process_{process}_items_{index + 1}/{len(work['panel'])}")
        progress(f"process_{process}_inference_after")
        call(
            "validation",
            require,
            result["forward_count"] == 2 * len(work["panel"]),
            "incomplete_forwards",
        )
    except Exception as error:
        result["error"] = type(error).__name__ + ":" + str(error)
        progress("worker_error_" + result["error"])
    finally:
        progress(f"process_{process}_unload_before")
        if model is not None:
            call("setup", model.close)
        if lease is not None:
            if lease.document["phase"] == "inferencing":
                lease.transition("unloading")
                lease.transition(
                    "validating",
                    vram_mb=telemetry().get("used_mb"),
                    exit_code=int(result["error"] is not None),
                    unload_observed=True,
                )
            lease.transition("terminal_blocked" if result["error"] else "terminal_complete")
            result["lease_release"] = lease.release()
            lease.close()
        result["current_work_receipt"] = build_current_work_receipt(
            run_id=raw.name,
            owner_pid=os.getpid(),
            events=events,
            inference_substrate=SUBSTRATE,
            inference_substrate_details=dict(generated_tokens=0),
            inference_substrate_class="model_load_no_generation",
            execution_venue="host_gpu1",
            started_monotonic_ns=began,
            ended_monotonic_ns=time.monotonic_ns(),
        )
        call("artifact_write", atomic_json, raw / "runtime.json", result)
        atomic_json(raw / "runtime.json", result)
        progress(f"process_{process}_unload_after")
    return result


def command(name: str, argv: list[str], raw: Path, timeout: float) -> Json:
    """Supervise subprocesses with 45-second heartbeats and bounded process groups."""
    progress(name + "_before")
    result = online.command(name, argv, raw, timeout)
    progress(name + "_after")
    return result


def measure(work: Json, raw: Path, deadline: float) -> list[Json]:
    """Authenticate native bytes, then launch three fresh sequential GPU1 children."""
    with patch.multiple(base, CLI=CLI, progress=progress, identity=identity, command=command):
        return base.measure(work, raw, deadline)


def qualify(raw: Path, deadline: float = float("inf")) -> tuple[list[Json], Json]:
    """Trace every owned statement and AST-discovered consumer with zero exclusions."""
    with patch.multiple(base, OWNED=OWNED, TEST=TEST, progress=progress, command=command):
        return base.qualify(raw, deadline)


def health_run(raw: Path, timeout: float) -> Json:
    """Run historical cost/E2E checks and the repository once, outside owned gates."""
    with patch.multiple(base, command=command, progress=progress):
        return base.health_run(raw, timeout)


def released_labels(work: Json, rows: list[Json], role: str) -> Json:
    """Restrict replay feedback to previously released TRAIN360 checkpoint outcomes."""
    require(
        role == "TRAIN360" and bool(rows) and all(r["static_role"] == role for r in rows),
        "forbidden_label_role",
    )
    return {r["item_id"]: work["online_state"]["outcomes"][r["item_id"]] for r in rows}


def adapt(work: Json, raw: Path) -> Json:
    """Measure actual durable adaptation and diagnostic guards without vault access."""
    progress("adaptation_before")
    meter = Meter()
    online_work = meter.call("preparation", online.prepare, online.source(Path(work["root"])))

    def reader(reference: Json, rows: list[Json], role: str) -> Json:
        return released_labels(work, rows, role)

    with patch.multiple(online, read_labels=reader, progress=progress):
        state = meter.call("learning", online.drive, online_work, raw / "learning")
    before = online.canonical_hash(state)
    tracks = {}
    for name, fn in [
        ("causal_shadows", online.shadows),
        ("v834", online.v834_shadows),
        ("v835", online.v835_shadows),
        ("v836", online.v836_shadows),
    ]:
        progress(name + "_before")
        tracks[name] = meter.call(name, fn, online_work, state)
        progress(name + "_after")
    envelope = json.loads((raw / "learning/state.json").read_bytes())
    result = dict(
        completed_blocks=state["block"],
        test300_label_access_count=state["test300_label_access_count"],
        readback_exact=envelope["sha256"] == online.canonical_hash(state)
        and envelope["state"] == state,
        noninterference=online.canonical_hash(state) == before,
        component_clocks_s=meter.clocks,
        complete_clock_s=sum(meter.clocks.values()),
        state_reference=ref(raw / "learning/state.json"),
        guard_tracks=tracks,
        scope="Released TRAIN360 adaptation and paper-inspired diagnostic guards; no TEST efficacy claim.",
    )
    atomic_json(raw / "adaptation.json", result)
    progress("adaptation_after")
    return result


def reductions(work: Json, runs: list[Json]) -> Json:
    """Recompute parity and preparation differences from all measured per-item outputs."""
    rows = [r for run in runs for r in run["rows"]]
    pairs = [
        (r, runs[0]["rows"][i])
        for run in runs[1:]
        for i, r in enumerate(run["rows"])
        if i < len(runs[0]["rows"])
    ]
    diff = (
        max(
            [
                0.0,
                *[
                    abs(v - b["probabilities"][a])
                    for r, b in pairs
                    for a, v in r["probabilities"].items()
                ],
            ]
        )
        if pairs
        else None
    )
    native_diff = (
        max(
            [
                0.0,
                *[
                    abs(v - work["expected"][r["item_id"]][a])
                    for r in rows
                    for a, v in r["probabilities"].items()
                ],
            ]
        )
        if rows
        else None
    )
    token_diff = (
        max(
            [
                0.0,
                *[
                    abs(v - w)
                    for r, b in pairs
                    for arm, t in r["token_localization"].items()
                    for v, w in zip(
                        t["probability"], b["token_localization"][arm]["probability"], strict=True
                    )
                ],
            ]
        )
        if pairs
        else None
    )
    return dict(
        max_cross_process_prob_diff=diff,
        native_max_abs_prob_diff=native_diff,
        native_decision_parity_rate=sum(
            r["decisions"] == work["expected_decisions"][r["item_id"]] for r in rows
        )
        / len(rows)
        if rows
        else 0.0,
        max_cross_process_token_diff=token_diff,
        prep_reuse_max_abs_diff=diff,
        all_prep_tensors_equal=bool(rows) and all(r["prep_tensor_equal"] for r in rows),
    )


def scores(
    work: Json, runs: list[Json], adaptation: Json, checks: list[Json], coverage: Json
) -> Json:
    """Gate executed current code and authenticated measurements; never gate elapsed time."""
    qa = bool(checks) and REQUIRED <= {r["name"] for r in checks if r["passed"]}
    qa = qa and all(r["passed"] for r in checks) and coverage.get("percent_covered") == 100.0
    qa = qa and coverage.get("excluded") == 0
    reduced = reductions(work, runs)
    ids = [r["item_id"] for r in work["panel"]]
    service = (
        qa
        and len(runs) == 3
        and len({r["pid"] for r in runs}) == 3
        and all(
            run["error"] is None
            and run["forward_count"] == 200
            and [r["item_id"] for r in run["rows"]] == ids
            and len(ids) == 100
            and run["lease_owner"]["task_id"] == TASK
            and run["loaded_model"] == work["native_references"][0]
            and run["concurrent_model_count"] == 1
            and run["runner_selection"] == RUNNER
            and phase_valid(run["phase_timings_s"])
            and bool(run["gpu_telemetry"])
            and all(
                t["status"] == "measured" and t["task_id"] == TASK and t["pid"] == run["pid"]
                for t in run["gpu_telemetry"]
            )
            for run in runs
        )
    )
    service = service and reduced["max_cross_process_prob_diff"] == 0.0
    service = (
        service and reduced["prep_reuse_max_abs_diff"] == 0.0 and reduced["all_prep_tensors_equal"]
    )
    service = service and reduced["max_cross_process_token_diff"] == 0.0
    service = service and reduced["native_decision_parity_rate"] == 1.0
    service = service and reduced["native_max_abs_prob_diff"] is not None
    service = service and reduced["native_max_abs_prob_diff"] <= 1e-12
    adaptation_ok = bool(
        qa
        and adaptation["completed_blocks"] == 12
        and adaptation["test300_label_access_count"] == 0
        and adaptation["readback_exact"]
        and adaptation["noninterference"]
    )
    return dict(
        service_cost_ready_score=int(bool(service)),
        adaptation_cost_ready_score=int(adaptation_ok),
        cost_inventory_ready_score=int(bool(service and adaptation_ok)),
    )


def external_map() -> list[Json]:
    """Map verified leads to operations; preserve citation errors and inaccessible sources."""
    retained = [r for r in reference.external_map() if "2611.41793" not in r["lead"]]
    additions = [
        (
            "2602.15985 ICCAD 2026 hybrid FPGA-ASIC Ising orchestration",
            "https://arxiv.org/abs/2602.15985",
            "Graph partition, boundary clamp and subproblem dispatch",
            "No local Ising encoding or FPGA-ASIC deployment measured",
        ),
        (
            "wwillchen/ebr",
            "https://github.com/wwillchen/ebr",
            "Recurrent energy minimization",
            "Different learned reasoner; match targets, calibration and complete service costs",
        ),
        (
            "QuipNetwork/xquad",
            "https://github.com/QuipNetwork/xquad",
            "Solver-neutral problem lowering",
            "Need equivalent constraints, lowering and transfer receipts",
        ),
        (
            "anulum/sc-neurocore",
            "https://github.com/anulum/sc-neurocore",
            "Stochastic SIMD and RTL kernels",
            "Match bitstream variance, precision and decision parity",
        ),
        (
            "neoma-pcam/pcam-live",
            "https://github.com/neoma-pcam/pcam-live",
            "Potential associative-memory operation",
            "Source inaccessible during web read; operation mapping is provisional, not verified",
        ),
    ]
    return [dict(r, checked_on="2026-12-07") for r in retained] + [
        dict(
            lead=name,
            source_url=url,
            verifier_operation=operation,
            integration_gap=gap,
            local_speedup_claim=False,
            local_speedup=None,
            evidence_class="external_estimate_only",
            checked_on="2026-12-07",
            citation_status="unavailable" if "pcam-live" in name else "primary_source_observed",
            verification_method="primary source web read; operation mapping is inference",
        )
        for name, url, operation, gap in additions
    ]


def summaries(runs: list[Json], adaptation: Json) -> Json:
    """Report observed costs and explicitly conditional persistent-model/Amdahl projections."""
    rows = [r for run in runs for r in run["rows"]]
    loads = [run["model_load_s"] for run in runs]
    load = float(np.mean(loads))
    service = float(np.mean([r["complete_clock_s"] for r in rows]))
    inference = float(np.mean([r["component_clocks_s"]["inference"] for r in rows]))
    uncached = sum(r["uncached_preparation_s"] for r in rows)
    reused_s = sum(r["reused_preparation_s"] for r in rows)
    return dict(
        cold_model_load_timings_s=loads,
        persistent_model_amortization_summary=dict(
            mean_cold_model_load_s=load,
            mean_persistent_service_s=service,
            model_remains_resident_between_items=True,
            first_item_included=True,
            affects_gate=False,
            projection_assumptions="Equal shards; one resident model; no contention or cache degradation",
            projections=[
                dict(
                    item_count=n,
                    fresh_per_item_s=load + service,
                    persistent_per_item_s=load / n + service,
                    saved_load_s=(n - 1) * load,
                )
                for n in (1, 100, 300, 1000)
            ],
        ),
        prep_reuse_ab_summary=dict(
            uncached_preparation_s=uncached,
            reused_preparation_s=reused_s,
            cache_construction_timings_s=[r["cache_construction_s"] for r in runs],
            measured_saved_preparation_s=uncached - reused_s,
            affects_gate=False,
            design="Paired preparation per item, alternating measurement order; fresh-process inference arms A/B/A. Construction separate; no extra forwards; no randomized steady-state speed claim",
            process_arms=[r["prep_arm"] for r in runs],
        ),
        amdahl_ceiling_summary=[
            dict(
                component="frozen_LLM",
                component_s=inference,
                complete_service_s=service + adaptation["complete_clock_s"] / 300,
                amdahl_ceiling=(service + adaptation["complete_clock_s"] / 300)
                / (service + adaptation["complete_clock_s"] / 300 - inference),
                formula="T/(T-T_component); infinite component acceleration, all other work fixed",
                affects_gate=False,
                local_speedup_claim=False,
            )
        ],
        adaptation_guard_overhead=adaptation,
    )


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
    """Build the exact V836 identity and reductions over hash-bound raw measurement bytes."""
    readiness = scores(work, runs, adaptation, checks, coverage)
    verdict = "positive" if all(readiness.values()) else "disqualified"
    rows = [r for run in runs for r in run["rows"]]
    inventory = [
        dict(
            process=run["process"],
            prep_arm=run["prep_arm"],
            measured_items=len(run["rows"]),
            forward_count=run["forward_count"],
            wall_time_s=sum(r["complete_clock_s"] for r in run["rows"]),
            absolute_metric=len(run["rows"]),
        )
        for run in runs
    ]
    value = dict(
        experiment_id=9910,
        task_id=TASK,
        milestone="2026.12.836",
        run_date=date,
        duration_s=timestamps["ended_monotonic_s"] - timestamps["started_monotonic_s"],
        gate_policy=POLICY,
        inference_substrate=SUBSTRATE,
        inference_substrate_class="model_load_no_generation",
        MODEL_SPECS=MODEL_SPECS,
        target_model=dict(
            work["native_references"][0],
            hf_id=MODEL_SPECS[0],
            inference_invoked=True,
            inference_weights_loaded=True,
            quantization="Q4_K_M",
        ),
        generated_tokens=0,
        verifier_is_oracle=False,
        random_seed=9910,
        runner_identity=identity(),
        runner_selection=RUNNER,
        concurrent_model_count=1,
        gpu_telemetry=[s for run in runs for s in run["gpu_telemetry"]],
        phase_timings_s=phases,
        phase_timing_basis="Disjoint absolute monotonic start/end/duration spans, owner PID; separate setup, load, preparation, inference, statistics, item heads, token/span localization, adaptation, validation and writes. Uninstrumented gaps and final sealing write excluded. No disk mtime clocks.",
        task_timestamps=timestamps,
        task_start_utc=timestamps["started_utc"],
        task_end_utc=timestamps["ended_utc"],
        health_run=health,
        honest_verdict="complete_" + verdict + "_v836_readme_complete_cost",
        verdict_class=verdict,
        **readiness,
        process_count=len(runs),
        total_live_forwards=sum(r["forward_count"] for r in runs),
        **reductions(work, runs),
        **summaries(runs, adaptation),
        test300_label_access_count=0,
        test300_span_access_count=0,
        evaluator_vault_opened=False,
        external_hardware_operation_map=external_map(),
        rows=inventory,
        per_unit_rows=[
            {
                k: r[k]
                for k in (
                    "item_id",
                    "process",
                    "probabilities",
                    "decisions",
                    "component_clocks_s",
                    "complete_clock_s",
                    "uncached_preparation_s",
                    "reused_preparation_s",
                    "prep_tensor_equal",
                    "cache_key",
                    "tensor_sha256",
                )
            }
            for r in rows
        ],
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        root=work["root"],
        source_references=work["source_references"],
        code_references=[ref(ROOT / p) for p in [*OWNED, TEST, SPEC]],
        measurement_reference=measurement,
        runtime_references=[r["runtime_reference"] for r in runs if "runtime_reference" in r],
        current_work_receipts=[r.get("current_work_receipt", {}) for r in runs],
        qualified_runtime_config_pad512=work["config"],
        sample_size_budget=dict(independent_items=100, fresh_processes=3, intended_forwards=600),
        preconditions_checked=dict(
            public_sealed_order=True, zero_test_labels=True, exclusive_gpu1=True
        ),
        methodology="Three fresh sequential exclusive GpuLease GPU1 flash-attention FP32 L_pad512 processes on the first100 sealed lettucedetect-readme TEST300 requests. Two memory-cleared teacher-forced forwards per item; 600 live forwards and zero generated tokens. Sixteen frozen Exp9907 item heads, three native token heads and eight-token span windows. Paired uncached tokenization/padding versus content-hash-pinned padded int32 preparation; actual inference arms A/B/A, no extra model calls. Cache construction reported separately. Actual Exp9908 released TRAIN360 durable adaptation and causal diagnostic guards; evaluator vault never opened. Timing descriptive; no held-out efficacy, paper reproduction or external local acceleration claim.",
    )
    value["prep_reuse_ab_summary"]["prep_reuse_max_abs_diff"] = value["prep_reuse_max_abs_diff"]
    return value


def replay(path: Path) -> Json:
    """Authenticate bytes, recompute native scores and reductions, then reject aggregate drift."""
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
        require(work["source_references"] == value["source_references"], "source_drift")
        evidence = read(value["measurement_reference"])
        for run in evidence["runs"]:
            for row in run["rows"]:
                p, decisions = predict(work, row["features"])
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
        return dict(passed=True, gate_policy=POLICY)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, reason=str(error), gate_policy=POLICY)


def main(argv: list[str] | None = None) -> int:
    """Measure within 3300 seconds, verify owned evidence, run bounded health, then publish."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261207")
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
    if args.date != "20261207":
        parser.error("date must be 20261207")
    began = time.monotonic()
    timestamps = dict(
        started_utc=datetime.now(UTC).isoformat(),
        started_monotonic_s=began,
        ended_utc=None,
        ended_monotonic_s=None,
    )
    raw = args.output.parent / "raw" / NAME / str(time.time_ns())
    atomic_json(raw / "task_timestamps.json", timestamps)
    phases: Json = {n: [] for n in PHASES}
    progress("authentication_before")
    started = time.monotonic()
    work = source(ROOT)
    work["invocation_began"] = began
    phases["setup"].append(span(started, time.monotonic(), os.getpid()))
    progress("authentication_after live_measurement_before")
    runs = measure(work, raw / "live", began + 3300)
    for run in runs:
        for name, segments in run["phase_timings_s"].items():
            phases[name].extend(segments)
    progress("live_measurement_after adaptation_before")
    started = time.monotonic()
    adaptation = adapt(work, raw / "adaptation")
    phases["adaptation"].append(span(started, time.monotonic(), os.getpid()))
    require(time.monotonic() < began + 3300, "measurement_process_safety_deadline")
    atomic_json(raw / "measurements.json", dict(runs=runs, adaptation=adaptation))
    measurement = ref(raw / "measurements.json")
    progress("adaptation_after owned_gates_before")
    started = time.monotonic()
    checks, coverage = qualify(raw / "checks", began + 4500)
    phases["validation"].append(span(started, time.monotonic(), os.getpid()))
    health: Json = dict(
        ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
    )
    candidate = raw / "candidate.json"
    timestamps.update(ended_utc=datetime.now(UTC).isoformat(), ended_monotonic_s=time.monotonic())
    progress("owned_gates_after artifact_gates_before")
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
    started = time.monotonic()
    for name, arguments in [
        ("cold_replay", [str(ROOT / CLI), "--replay", str(candidate)]),
        ("verifier_check", ["scripts/adversarial_verify.py", "--json", str(candidate)]),
        ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]:
        receipt = command(name, [str(ROOT / ".venv/bin/python"), *arguments], raw / "qa", 180.0)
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
    phases["validation"].append(span(started, time.monotonic(), os.getpid()))
    progress("artifact_gates_after health_run_before")
    started = time.monotonic()
    health = health_run(raw / "health", min(180.0, max(0.01, began + 4500 - time.monotonic())))
    phases["validation"].append(span(started, time.monotonic(), os.getpid()))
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
