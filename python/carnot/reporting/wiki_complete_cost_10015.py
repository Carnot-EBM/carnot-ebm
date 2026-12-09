"""REQ-REPORT-10015: measure sealed Wikipedia service, with separate health evidence.

Native forwards score supplied answers only. The evaluator stays closed; external
operation mappings and timing projections do not establish a local speedup.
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
import time
from typing import Any
from unittest.mock import patch

from coverage import Coverage
import numpy as np

from carnot.gpu_lease_phase_journal import GpuLease
from carnot.reporting.acl_admission_9986 import derive, pool, topk
from carnot.reporting.wiki_admission_10011 import symmetric_cgm
from carnot.reporting.acl_logits_a_9983 import features as native_features, prepare as tokenize
from carnot.reporting.acl_prospective_energy_9987 import portable_features, probability
from carnot.reporting.wiki_shifted_self_learning_10013 import (
    ocp_shadows as corrupted_feedback_ocp,
    predict as online_predict,
    drive,
    prepare as online_prepare,
    shadows,
    source as online_source,
)
from carnot.reporting.complete_cost_worker_v822 import Meter
from carnot.reporting.current_work_receipt import (
    atomic_json as write_json,
    build_current_work_receipt,
    canonical_hash,
    sha256_file,
)
from carnot.reporting.halueval_admission_9788 import read, ref, require
from carnot.reporting.mmlupro_admission_9957 import trace_values
from carnot.reporting.pad1024_runtime_worker_9981 import telemetry as gpu_telemetry
from carnot.reporting.pad512_runtime_runner_9774 import command as run_command
from carnot.reporting.readme_complete_cost_9910 import summaries
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = 10015, "exp10015-wiki-complete-cost", "2026.12.844"
NAME = "experiment_10015_v844_wiki_complete_cost"
CLI, TEST = f"scripts/experiments/{NAME}.py", "tests/python/test_v844_wiki_complete_cost_10015.py"
SPEC = "openspec/capabilities/v844-wiki-complete-cost-10015/spec.md"
OWNED = ["python/carnot/reporting/wiki_complete_cost_10015.py", CLI]
POLICY, RUNNER = "current_milestone_only_v1", "single_gpu_leased_gpu1"
MODEL_SPECS = ["unsloth/Qwen3.8-27B-GGUF"]
MODEL_HASH = "sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169"
SUBSTRATE = "live_gpu1_frozen_gguf_pad1024_dual_teacher_forcing"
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
    "results/experiment_9981_v842_pad1024_runtime_determinism.json": "sha256:dce10001e92f01918b52566cf24611fdc34be3d2856e06ed985c5b1f7cd1a4ff",
    "results/experiment_10012_v844_wiki_prospective_energy.json": "sha256:95c724e0154111fb98469d5b8e50a9529feb3ccc1a2d8e498dbb9aa4ebd93695",
    "results/experiment_10013_v844_wiki_shifted_self_learning.json": "sha256:a827cc9be8d341c4fed90c1aa4c0cc202154c38a2ff7310853d42ac0ae8f12b5",
}


def progress(phase: str) -> None:
    """Flush each boundary so the supervisor can observe live work."""
    print("[exp10015] " + phase, flush=True)


def envelope() -> Json:
    """Give every sidecar exact ownership and explicit model provenance."""
    return dict(
        experiment_id=EXPERIMENT,
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        random_seed=EXPERIMENT,
        MODEL_SPECS=MODEL_SPECS,
        generated_tokens=0,
        inference_substrate_class="model_load_no_generation",
        verifier_is_oracle=False,
        target_model=dict(hf_id=MODEL_SPECS[0], sha256=MODEL_HASH, quantization="Q4_K_M"),
    )


def atomic_json(path: Path, value: Json) -> None:
    """Persist a sidecar with V844 ownership without changing caller dictionaries."""
    write_json(path, {**envelope(), **value})


def identity() -> Json:
    """Identify the actual process holding the single-model lease."""
    return dict(
        pid=os.getpid(),
        host=platform.node(),
        python=platform.python_version(),
        task_id=TASK,
        cli=CLI,
        runner_selection=RUNNER,
        concurrent_model_count=1,
    )


def phase_valid(phases: list[Json]) -> bool:
    """Validate interval arithmetic and ordering without a duration threshold."""
    return (
        bool(phases)
        and all(
            np.isfinite([s["start_monotonic_s"], s["end_monotonic_s"], s["duration_s"]]).all()
            and s["end_monotonic_s"] >= s["start_monotonic_s"]
            and s["duration_s"] == s["end_monotonic_s"] - s["start_monotonic_s"]
            for s in phases
        )
        and all(a["end_monotonic_s"] <= b["start_monotonic_s"] for a, b in zip(phases, phases[1:]))
    )


def record(
    raw: Path, phases: list[Json], name: str, start: float, end: float, pid: int | None = None
) -> None:
    """Append an immutable closed interval and sync the journal."""
    segment = dict(
        phase=name,
        start_monotonic_s=start,
        end_monotonic_s=end,
        duration_s=end - start,
        pid=os.getpid() if pid is None else pid,
        task_id=TASK,
        experiment_id=EXPERIMENT,
    )
    require(phase_valid([*phases, segment]), "overlapping_or_invalid_phase")
    phases.append(segment)
    raw.mkdir(parents=True, exist_ok=True)
    with (raw / "phase_timings.jsonl").open("a") as stream:
        stream.write(json.dumps(segment) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def source(root: Path) -> Json:
    """Authenticate public operands and released TRAIN360 state, never TEST gold."""
    references = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    runtime, frozen, shifted = [read(r) for r in references]

    def load(reference: Json) -> Json:
        references.append(reference)
        return dict(read(reference))

    require(
        [v["experiment_id"] for v in (runtime, frozen, shifted)] == [9981, 10012, 10013]
        and runtime["milestone"] == "2026.12.842"
        and all(v["milestone"] == MILESTONE for v in (frozen, shifted)),
        "source_identity",
    )
    config = runtime["qualified_runtime_config_pad1024"]
    require(
        config["pad_length"]
        == config["llama_kwargs"]["n_batch"]
        == config["llama_kwargs"]["n_ubatch"]
        == 1024
        and config["rung_id"] == "gpu1_fa_fp32_nographs_nb1024"
        and config["reset_method"] == "memory_clear"
        and config["llama_kwargs"]["flash_attn"],
        "runtime_drift",
    )
    seal = load(frozen["prediction_seal_reference"])
    require(
        seal["test300_label_access_count"] == seal["test300_span_access_count"] == 0,
        "test_exposure",
    )
    panel = [
        r
        for r in load(frozen["source_references"]["roster"])["rows"]
        if r["static_role"] == "TEST300"
    ]
    features = load(frozen["source_references"]["static"])["splits"]["TEST300"]["rows"]
    traces = load(frozen["source_references"]["traces"])["rows"]
    traces = [r for r in traces if r["static_role"] == "TEST300"]
    for row, trace in zip(features, traces, strict=True):
        row["features"].update(
            portable_features(trace),
            cgm_semantic_energy=row["features"]["symmetric_cgm_energy"],
            cgm_prob_control=row["features"]["symmetric_cgm_probability_control"],
        )
    predictions = [
        r
        for r in load(frozen["full_prediction_reference"])["rows"]
        if r["static_role"] == "TEST300"
    ]
    ids = [r["item_id"] for r in panel]
    require(
        len(ids) == len(set(ids)) == 300
        and ids == [r["item_id"] for r in features] == [r["item_id"] for r in predictions]
        and all(i.startswith("lettucedetect-wikipedia:") for i in ids),
        "sealed_order_drift",
    )
    fitted = load(frozen["fitted_heads_reference"])
    online_seal = load(shifted["online_seal_reference"])
    checkpoint = load(online_seal["checkpoint_references"][0])
    state = checkpoint["state"]
    require(
        checkpoint["sha256"] == canonical_hash(state)
        and state["block"] == 12
        and len(state["outcomes"]) == 360
        and shifted["test300_label_access_count"] == 0,
        "released_state_drift",
    )
    online_work = load(online_seal["work_reference"])
    online_rows = [
        r for r in load(online_seal["prediction_reference"])["rows"] if r["role"] == "TEST300"
    ]
    expected = {
        r["item_id"]: {a: v["probability"] for a, v in r["arms"].items()} for r in predictions
    }
    decisions = {
        r["item_id"]: {a: v["fst_cp_accept"] for a, v in r["arms"].items()} for r in predictions
    }
    require(
        len(online_rows) == 2100 and len({r["item_id"] for r in online_rows}) == 300,
        "online_seal_population",
    )
    for row in online_rows:
        expected[row["item_id"]]["online:" + row["arm"]] = row["p_error"]
        decisions[row["item_id"]]["online:" + row["arm"]] = row["decision"]
    model = dict(path=runtime["work"]["model"]["model_path"], sha256=MODEL_HASH)
    return dict(
        root=str(root),
        config=config,
        panel=panel[:100],
        test_features=features[:100],
        fitted=fitted,
        online_state=state,
        online_work=online_work,
        source_references=references,
        native_references=[model, *runtime["work"]["native_libraries"]],
        pad_token_id=runtime["work"]["pad_token_id"],
        expected=expected,
        expected_decisions=decisions,
    )


def cache_key(item: Json, work: Json) -> str:
    """Invalidate prepared tensors on any public input or runtime change."""
    return canonical_hash(
        dict(
            item=item,
            config=work["config"],
            model=work["native_references"][0],
            pad_id=work["pad_token_id"],
        )
    )


def prepare(model: Any, item: Json, work: Json) -> Json:
    """Retokenize literal prompts before creating exact padded int32 operands."""
    tokenize(model, item)
    return {
        m: np.asarray(
            item["tokens_" + m] + [work["pad_token_id"]] * (1024 - len(item["tokens_" + m])),
            dtype=np.int32,
        ).tolist()
        for m in ("cond", "uncond")
    }


def reused(cache: Json, item: Json, work: Json) -> Json:
    """Reject changed cache bytes before reusing padded operands."""
    entry = cache[cache_key(item, work)]
    require(
        canonical_hash(entry["tensors"]) == entry["sha256"]
        and set(entry["tensors"]) == {"cond", "uncond"}
        and all(
            len(v) == 1024 and all(type(t) is int for t in v) for v in entry["tensors"].values()
        ),
        "tensor_cache_drift",
    )
    return dict(entry["tensors"])


def features(c: Any, u: Any, tokens: list[int]) -> Json:
    """Recompute admitted and portable designs from live vocabulary logits."""
    value = native_features(c, u, tokens)
    signals = trace_values(value)
    matrices, _ = derive(signals, topk(value), tokens)
    matrices.update(
        portable_features(signals),
        cgm_semantic_energy=matrices["cgm_energy"],
        cgm_prob_control=matrices["cgm_probability_control"],
    )
    paired = symmetric_cgm(signals, topk(value), tokens)
    available = np.asarray(paired["available_mask"])
    for target, field in [
        ("cgm_semantic_energy", "energy_margin_t"),
        ("cgm_prob_control", "probability_control_t"),
    ]:
        matrices[target] = pool(
            np.asarray(paired[field])[available] if available.any() else np.array([0.0])
        )
    return matrices


def predict(work: Json, values: Json) -> tuple[Json, Json]:
    """Apply frozen heads and CAL240-only cuts without any TEST outcome."""
    probabilities = {
        a: float(probability(h, [dict(features=values)])[0])
        for a, h in work["fitted"]["heads"].items()
    }
    decisions = {
        a: {
            k: bool(t["threshold"] is not None and v <= t["threshold"])
            for k, t in work["fitted"]["policies"][a]["fst_cp"]["targets"].items()
        }
        for a, v in probabilities.items()
    }
    current = dict(
        work["online_work"],
        rows=[dict(item_id="live", answer_token_count=1)],
        designs={},
        priors={},
    )
    for key, transform in current["transforms"].items():
        x = np.asarray([values[key]])
        current["designs"][key] = np.column_stack(
            (np.ones(1), np.clip((x - transform["mean"]) / transform["scale"], -8, 8))
        ).tolist()
        for origin in ("fever", "acl"):
            head = current["prior_heads"][origin]["heads"][key]
            current["priors"][origin + ":" + key] = (
                (head["bias"] + ((x - head["mean"]) / head["std"]) @ np.asarray(head["weights"]))
                / head["calibration"]["temperature"]
            ).tolist()
    for row in online_predict(current, work["online_state"], [0], "TEST300", 12):
        probabilities["online:" + row["arm"]] = row["p_error"]
        decisions["online:" + row["arm"]] = row["decision"]
    return probabilities, decisions


def telemetry() -> Json:
    """Associate actual physical GPU1 sensors with this task and process."""
    value = gpu_telemetry(1)
    return dict(
        value,
        **identity(),
        experiment_id=EXPERIMENT,
        milestone=MILESTONE,
        gpu_monitor_available=value["status"] == "measured",
    )


def worker(work: Json, raw: Path, process: int, started: float) -> Json:
    """Own one resident native model and two memory-cleared forwards per item."""
    import llama_cpp

    phases: list[Json] = []
    events: list[Json] = []
    result: Json = dict(
        envelope(),
        process=process,
        pid=os.getpid(),
        rows=[],
        error=None,
        forward_count=0,
        model_load_s=None,
        cache_construction_s=None,
        phase_timings_s=phases,
        gpu_telemetry=[],
        runner_identity=identity(),
        runner_selection=RUNNER,
        concurrent_model_count=1,
        loaded_model=work["native_references"][0],
        test300_label_access_count=0,
        test300_span_access_count=0,
        prep_arm="reused" if process == 1 else "uncached",
    )
    record(raw, phases, "worker_imports", started, time.monotonic())
    model: Any = None
    lease: Any = None

    def call(name: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
        began = time.monotonic()
        try:
            return fn(*args, **kwargs)
        finally:
            record(raw, phases, name, began, time.monotonic())

    def invoke(name: str, fn: Any) -> Any:
        event = dict(
            call_id=str(len(events)),
            operation=name,
            scope="current",
            transport="owned_runtime",
            run_id=raw.name,
            owner_pid=os.getpid(),
        )
        events.append(dict(event, state="attempted", monotonic_ns=time.monotonic_ns()))
        progress(f"process_{process}_{name}_before")
        status = "failed"
        try:
            value = call(name, fn)
            status = "completed"
            return value
        finally:
            events.append(dict(event, state=status, monotonic_ns=time.monotonic_ns()))
            progress(f"process_{process}_{name}_after")

    def sample(stage: str) -> Json:
        value = dict(call("telemetry", telemetry), stage=stage, process=process)
        result["gpu_telemetry"].append(value)
        require(value["status"] == "measured" and value["index"] == 1, "missing_gpu1_telemetry")
        return value

    try:
        config = work["config"]
        require(
            all(os.environ.get(k) == v for k, v in config["env_vars"].items())
            and llama_cpp.llama_supports_gpu_offload(),
            "native_environment_drift",
        )
        gpu = sample("before_load")
        require(gpu["free_mb"] >= 18000, "insufficient_vram")
        lease = call(
            "lease_acquisition",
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
        model = invoke("model_load", lambda: llama_cpp.Llama(**config["llama_kwargs"]))
        result["model_load_s"] = phases[-1]["duration_s"]
        result["target_model"].update(
            inference_weights_loaded=True, inference_invoked=True, physical_gpu=1
        )
        require(
            model.metadata.get("general.architecture") == "qwen35"
            and model.token_eos() == work["pad_token_id"],
            "model_drift",
        )
        gpu = sample("resident")
        lease.transition("resident", vram_mb=gpu["used_mb"])
        lease.transition("inferencing")
        cache: Json = {}
        began = time.monotonic()
        for item in work["panel"]:
            tensors = call("cache_construction", prepare, model, item, work)
            cache[cache_key(item, work)] = dict(tensors=tensors, sha256=canonical_hash(tensors))
        result["cache_construction_s"] = time.monotonic() - began
        call("cache_write", atomic_json, raw / "preparation_cache.json", dict(entries=cache))
        progress(f"process_{process}_inference_before")
        for index, item in enumerate(work["panel"]):
            require(time.monotonic() < work["deadline"], "measurement_process_safety_deadline")
            prepared, costs = {}, {}
            for arm in ("uncached", "reused") if index % 2 == 0 else ("reused", "uncached"):
                prepared[arm] = (
                    call("prep_" + arm, prepare, model, item, work)
                    if arm == "uncached"
                    else call("prep_" + arm, reused, cache, item, work)
                )
                costs[arm] = phases[-1]["duration_s"]
            require(prepared["uncached"] == prepared["reused"], "prep_tensor_mismatch")
            tensors = prepared[result["prep_arm"]]
            service_began = time.monotonic()
            meter = Meter()
            matrices = []
            for mode, suffix in [("cond", ""), ("uncond", "_uncond")]:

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

                matrices.append(meter.call("inference", invoke, "forward", evaluate))
                result["forward_count"] += 1
                sample("forward_completed")
                lease.heartbeat()
            tokens = item["tokens_cond"][item["answer_start"] :]
            values = meter.call("statistics", call, "statistics", features, *matrices, tokens)
            p, decisions = meter.call("item_heads", call, "item_heads", predict, work, values)
            meter.call(
                "validation",
                call,
                "validation",
                require,
                decisions == work["expected_decisions"][item["item_id"]],
                "native_decision_drift",
            )
            clocks = dict(meter.clocks, preparation=costs[result["prep_arm"]])
            row = dict(
                item_id=item["item_id"],
                process=process,
                features=values,
                probabilities=p,
                decisions=decisions,
                component_clocks_s=clocks,
                complete_clock_s=sum(clocks.values()),
                uncached_preparation_s=costs["uncached"],
                reused_preparation_s=costs["reused"],
                prep_tensor_equal=True,
                cache_key=cache_key(item, work),
                tensor_sha256=canonical_hash(tensors),
            )
            meter.call(
                "output", call, "item_write", atomic_json, raw / f"item-{index:03}.json", row
            )
            row["component_clocks_s"].update(meter.clocks)
            row["component_clocks_s"]["orchestration"] = (
                time.monotonic() - service_began - sum(meter.clocks.values())
            )
            row["complete_clock_s"] = sum(row["component_clocks_s"].values())
            result["rows"].append(row)
            if (index + 1) % 25 == 0:
                progress(f"process_{process}_items_{index + 1}/{len(work['panel'])}")
        progress(f"process_{process}_inference_after")
        require(result["forward_count"] == 2 * len(work["panel"]), "incomplete_forwards")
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
                gpu = sample("after_unload")
                lease.transition(
                    "validating",
                    vram_mb=gpu["used_mb"],
                    exit_code=int(result["error"] is not None),
                    unload_observed=True,
                )
            lease.transition("terminal_blocked" if result["error"] else "terminal_complete")
            result["lease_release"] = lease.release()
            lease.close()
        result["gpu_monitor_available"] = bool(result["gpu_telemetry"]) and all(
            t["status"] == "measured" for t in result["gpu_telemetry"]
        )
        result["current_work_receipt"] = build_current_work_receipt(
            run_id=raw.name,
            owner_pid=os.getpid(),
            events=events,
            inference_substrate=SUBSTRATE,
            inference_substrate_class="model_load_no_generation",
            execution_venue="host_gpu1",
            inference_substrate_details=dict(generated_tokens=0),
            started_monotonic_ns=int(started * 1e9),
            ended_monotonic_ns=time.monotonic_ns(),
        )
        atomic_json(raw / "runtime.json", result)
        progress(f"process_{process}_unload_after")
    return result


def command(name: str, argv: list[str], raw: Path, timeout: float) -> Json:
    """Bound each child process and retain stdout, stderr and heartbeat receipts."""
    progress(name + "_before")
    result = run_command(name, argv, raw, timeout)
    progress(name + "_after")
    return result


def verifier_check(report: Json, timed_out: bool, exit_code: int) -> bool:
    """Use the same clean-or-info-only verifier predicate for every receipt."""
    return bool(
        not timed_out
        and report.get("loaded")
        and report.get("max_severity", 99) <= 0
        and report.get(
            "warning_count",
            sum(f.get("severity") in ("warn", "warning") for f in report.get("flags", [])),
        )
        == 0
        and report.get(
            "critical_count", sum(f.get("severity") == "critical" for f in report.get("flags", []))
        )
        == 0
        and all(f.get("severity") == "info" for f in report.get("flags", []))
        and exit_code in (0, 1)
    )


def mypy_argv() -> list[str]:
    """Require strict typing, including explicit imports from defining modules."""
    return [
        sys.executable,
        "-m",
        "mypy",
        "--config-file=/dev/null",
        "--strict",
        "--follow-imports=silent",
        "--ignore-missing-imports",
        *OWNED,
    ]


def measure(work: Json, raw: Path, deadline: float) -> list[Json]:
    """Authenticate native bytes and start three fresh sequential leased children."""
    for reference in work["native_references"]:
        progress("native_hash_before_" + Path(reference["path"]).name)
        require(sha256_file(Path(reference["path"])) == reference["sha256"], "native_hash_drift")
        progress("native_hash_after_" + Path(reference["path"]).name)
    runs = []
    for process in range(3):
        child = raw / str(process)
        atomic_json(child / "work.json", dict(work, process=process, deadline=deadline))
        argv = [
            "env",
            *[k + "=" + v for k, v in work["config"]["env_vars"].items()],
            sys.executable,
            "-u",
            str(ROOT / CLI),
            "--worker",
            str(child),
        ]
        receipt = command(
            f"gpu1_process_{process}", argv, child, max(0.01, deadline - time.monotonic())
        )
        path = child / "runtime.json"
        run = (
            json.loads(path.read_bytes())
            if path.exists()
            else dict(rows=[], error="missing_runtime", forward_count=0, phase_timings_s=[])
        )
        run["subprocess_receipt"] = receipt
        if not receipt["passed"]:
            run["error"] = run.get("error") or "child_failed_or_timed_out"
        runs.append(run)
        if run["error"]:
            break
    return runs


def released_labels(work: Json, rows: list[Json], role: str) -> Json:
    """Supply only already released training outcomes; refuse evaluator requests."""
    require(
        role == "TRAIN360" and bool(rows) and all(r["static_role"] == role for r in rows),
        "forbidden_label_role",
    )
    return {r["item_id"]: work["online_state"]["outcomes"][r["item_id"]] for r in rows}


def adapt(work: Json, raw: Path) -> Json:
    """Measure durable CPU learning and causal guards against released feedback."""
    progress("adaptation_before")
    meter = Meter()
    current = meter.call("preparation", online_prepare, online_source(Path(work["root"])))

    def reader(reference: Json, rows: list[Json], role: str) -> Json:
        return released_labels(work, rows, role)

    with patch("carnot.reporting.wiki_shifted_self_learning_10013.read_labels", reader):
        state = meter.call("durable_learning_KAN_CL", drive, current, raw / "learning")
    before = canonical_hash(state)
    tracks = meter.call("HG_CRC_CSA_ConfigShift", shadows, current, state)
    tracks["corrupted_feedback_ocp"] = meter.call(
        "corrupted_feedback_OCP", corrupted_feedback_ocp, current, state
    )
    saved = json.loads((raw / "learning/state.json").read_bytes())
    result = dict(
        completed_blocks=state["block"],
        released_count=len(state["outcomes"]),
        test300_label_access_count=0,
        readback_exact=saved["sha256"] == canonical_hash(state) and saved["state"] == state,
        noninterference=before == canonical_hash(state),
        component_clocks_s=meter.clocks,
        complete_clock_s=sum(meter.clocks.values()),
        state_reference=ref(raw / "learning/state.json"),
        guard_tracks=tracks,
        scope="Released TRAIN360 durable KAN-CL and causal diagnostic guards; no held-out efficacy or paper reproduction claim",
    )
    atomic_json(raw / "adaptation.json", result)
    progress("adaptation_after")
    return result


def reductions(work: Json, runs: list[Json]) -> Json:
    """Reduce all item-head comparisons and controlled preparation equality."""
    rows = [r for run in runs for r in run["rows"]]
    pairs = [(r, b) for run in runs[1:] for r, b in zip(run["rows"], runs[0]["rows"], strict=True)]
    tensors_equal = (
        bool(rows)
        and all(r["prep_tensor_equal"] for r in rows)
        and all(r["tensor_sha256"] == b["tensor_sha256"] for r, b in pairs)
    )
    drift = max(
        (abs(v - b["probabilities"][a]) for r, b in pairs for a, v in r["probabilities"].items()),
        default=None,
    )
    return dict(
        max_cross_process_prob_diff=drift,
        cross_process_max_abs_drift=drift,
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
        all_prep_tensors_equal=tensors_equal,
        prep_reuse_max_abs_diff=drift if tensors_equal else None,
        shared_prep_ab_max_abs_diff=drift if tensors_equal else None,
    )


def scores(
    work: Json, runs: list[Json], adaptation: Json, checks: list[Json], coverage: Json
) -> Json:
    """Gate only owned checks, discovered consumers and measured integrity."""
    qa = bool(checks) and REQUIRED <= {r["name"] for r in checks if r["passed"]}
    qa = (
        qa
        and all(r["passed"] for r in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("excluded") == 0
    )
    reduced = reductions(work, runs)
    ids = [r["item_id"] for r in work["panel"]]
    service = qa and len(runs) == 3 and len({r.get("pid") for r in runs}) == 3 and len(ids) == 100
    service = service and all(
        run["error"] is None
        and run["forward_count"] == 200
        and run["task_id"] == TASK
        and run["experiment_id"] == EXPERIMENT
        and run["milestone"] == MILESTONE
        and run["generated_tokens"]
        == run["test300_label_access_count"]
        == run["test300_span_access_count"]
        == 0
        and [r["item_id"] for r in run["rows"]] == ids
        and all(set(r["probabilities"]) == set(work["expected"][r["item_id"]]) for r in run["rows"])
        and run["lease_owner"]["task_id"] == TASK
        and run["lease_release"]["released"]
        and run["loaded_model"] == work["native_references"][0]
        and run["concurrent_model_count"] == 1
        and run["runner_selection"] == RUNNER
        and phase_valid(run["phase_timings_s"])
        and run["prep_arm"] == ("reused" if index == 1 else "uncached")
        and run["gpu_monitor_available"]
        and bool(run["gpu_telemetry"])
        and all(
            t["status"] == "measured"
            and t["task_id"] == TASK
            and t["pid"] == run["pid"]
            and t["index"] == 1
            for t in run["gpu_telemetry"]
        )
        for index, run in enumerate(runs)
    )
    service = (
        service
        and reduced["max_cross_process_prob_diff"] == reduced["prep_reuse_max_abs_diff"] == 0.0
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
    adaptation_ok = (
        qa and adaptation["completed_blocks"] == 12 and adaptation["released_count"] == 360
    )
    adaptation_ok = (
        adaptation_ok
        and adaptation["test300_label_access_count"] == 0
        and adaptation["readback_exact"]
        and adaptation["noninterference"]
    )
    return dict(
        service_cost_ready_score=int(bool(service)),
        adaptation_cost_ready_score=int(bool(adaptation_ok)),
        cost_inventory_ready_score=int(bool(service and adaptation_ok)),
    )


def cost_summaries(runs: list[Json], adaptation: Json) -> Json:
    """Report measured costs and conditional ceilings with frozen LLM work."""
    value = summaries(runs, adaptation)
    # Shadow provenance belongs to the CPU subtask retained in measurement_reference.
    value["adaptation_guard_overhead"] = {
        k: v for k, v in adaptation.items() if k != "guard_tracks"
    }
    rows = [r for run in runs for r in run["rows"]]
    value["adaptation_items"] = adaptation["released_count"]
    value["complete_service_latency_summary"] = dict(
        affects_gate=False,
        component_mean_s={
            key: float(np.mean([r["component_clocks_s"].get(key, 0.0) for r in rows]))
            for key in sorted({k for r in rows for k in r["component_clocks_s"]})
        },
        complete_service_mean_s=float(np.mean([r["complete_clock_s"] for r in rows])),
        complete_service_p50_p95_s=np.quantile(
            [r["complete_clock_s"] for r in rows], [0.5, 0.95]
        ).tolist(),
    )
    row = value["amdahl_ceiling_summary"][0]
    row["complete_service_s"] = (
        value["complete_service_latency_summary"]["complete_service_mean_s"]
        + adaptation["complete_clock_s"] / adaptation["released_count"]
    )
    row["amdahl_ceiling"] = row["complete_service_s"] / (
        row["complete_service_s"] - row["component_s"]
    )
    total, llm = row["complete_service_s"], row["component_s"]
    value["amdahl_ceiling_summary"].append(
        dict(
            component="all_non_LLM_with_frozen_LLM",
            component_s=total - llm,
            complete_service_s=total,
            amdahl_ceiling=total / llm,
            formula="T/T_LLM; frozen LLM unchanged",
            affects_gate=False,
            local_speedup_claim=False,
        )
    )
    return value


def external_map() -> list[Json]:
    """Map checked external operations without borrowing upstream speed claims."""
    leads = [
        (
            "CN101 Digital Thermodynamic Computer",
            "https://arxiv.org/abs/2608.00754",
            "digital stochastic equilibration",
            "Need equivalent calibrated scoring and transfer accounting",
        ),
        (
            "Scaling Up Thermodynamic AI",
            "https://arxiv.org/abs/2607.00170",
            "Gibbs-sampled Ising neural inference",
            "Model family and accuracy tradeoff differ from frozen GGUF",
        ),
        (
            "Anechoic Onsager FPGA Ising",
            "https://arxiv.org/abs/2610.13368",
            "echo-corrected dense Max-Cut updates",
            "No equivalent local solver or FPGA image measured",
        ),
        (
            "FPGA-ASIC Ising Co-Design",
            "https://arxiv.org/abs/2602.15985",
            "graph partition and solver orchestration",
            "Encoding and orchestration costs remain unmeasured",
        ),
        (
            "KANELE FPGA26 Best Paper 2512.12850 / Duchstf/KANELE",
            "https://github.com/Duchstf/KANELE",
            "quantized spline LUT evaluation",
            "https://arxiv.org/abs/2512.12850 ; synthesis and calibrated precision remain unmeasured",
        ),
        (
            "OmnAI-Lab/spilled-energy",
            "https://github.com/OmnAI-Lab/spilled-energy",
            "energy-based hallucination diagnostics",
            "No equivalent trained detector or local speed comparison",
        ),
        (
            "srigas/jaxKAN",
            "https://github.com/srigas/jaxKAN",
            "JAX KAN fitting",
            "Charge compilation, transfers and durable-state parity",
        ),
        (
            "stergiosba/kanx",
            "https://github.com/stergiosba/kanx",
            "JAX spline evaluation",
            "Match basis and calibration",
        ),
        (
            "VlaDexa/burn-efficient-kan",
            "https://github.com/VlaDexa/burn-efficient-kan",
            "Rust Burn KAN evaluation",
            "Port calibration and serialization",
        ),
        (
            "AndresCdo/kan-rust",
            "https://github.com/AndresCdo/kan-rust",
            "Rust fixed-grid splines and persistence",
            "Match basis, gradients and checkpoint bytes",
        ),
        (
            "Extropic Z1/Z1T",
            "https://extropic.ai",
            "thermodynamic sampling hardware",
            "Vendor roadmap; no local TSU measurements",
        ),
        (
            "Extropic THRML",
            "https://github.com/extropic-ai/thrml",
            "JAX graph simulation",
            "Simulation provides no hardware speed measurement",
        ),
        (
            "Extropic Torx",
            "https://docs.torx.ai",
            "stochastic circuits",
            "Match sampling objective and host costs",
        ),
        (
            "Extropic Thermalizers",
            "https://arxiv.org/abs/2608.01615",
            "thermalizing stochastic programs",
            "Sampling differs from frozen calibrated scoring",
        ),
        (
            "Logical Intelligence Kona 1.0",
            "https://logicalintelligence.com/kona",
            "energy-based constraint reasoning",
            "Vendor evidence provides no equivalent local probability measurement",
        ),
        (
            "Logical Intelligence Aleph",
            "https://alephprover.logicalintelligence.com/docs",
            "Lean4 proof requests",
            "Proof checking does not compute native Wikipedia probabilities",
        ),
    ]
    return [
        dict(
            lead=n,
            source_url=url,
            verifier_operation=op,
            integration_gap=gap,
            checked_on="2026-12-09",
            citation_status="primary_source_observed",
            verification_method="primary source web read; operation mapping is inference",
            evidence_class="external_operation_mapping_only",
            local_speedup_claim=False,
            local_speedup=None,
        )
        for n, url, op, gap in leads
    ]


def qualify(raw: Path, deadline: float) -> tuple[list[Json], Json]:
    """Measure owned statements and every AST-discovered test consumer."""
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
    progress("ast_importers_after_" + str(consumers))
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
        ("mypy", mypy_argv()),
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
        data_reference=ref(raw / ".coverage"),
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


def health_run(raw: Path, timeout: float) -> Json:
    """Run the full Python suite once after gates, under a hard time limit."""
    receipt = command(
        "repository_health",
        [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
        raw,
        min(600.0, timeout),
    )
    lines = Path(receipt["stdout_reference"]["path"]).read_text(errors="replace").splitlines()
    errors = Path(receipt["stderr_reference"]["path"]).read_text(errors="replace").splitlines()
    return dict(
        ran=[receipt],
        passed=[receipt] if receipt["passed"] else [],
        failed=[] if receipt["passed"] else [receipt],
        failure_lines=[
            s
            for s in lines + errors
            if any(k in s for k in ("FAILED", "ERROR", "Error", "TIMEOUT"))
        ],
        timeouts=[receipt] if receipt["timed_out"] else [],
        wall_time_s=receipt["wall_time_s"],
        affects_gate=False,
    )


def publish(path: Path, value: Json) -> None:
    """Seal the exact artifact bytes without injecting unmeasured evidence."""
    value["reproducibility_checksum"] = canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    atomic_json(path, value)


def build(
    work: Json,
    runs: list[Json],
    adaptation: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    phases: list[Json],
    timestamps: Json,
    date: str,
    measurement: Json,
    raw: Path,
) -> Json:
    """Publish exact identity and measured inventory, keeping health out of gates."""
    readiness = scores(work, runs, adaptation, checks, coverage)
    verdict = (
        "blocked"
        if any(r["error"] for r in runs)
        else ("positive" if all(readiness.values()) else "disqualified")
    )
    rows = [r for run in runs for r in run["rows"]]
    costs = (
        cost_summaries(runs, adaptation)
        if rows and all(r["model_load_s"] is not None for r in runs)
        else dict(
            cold_model_load_timings_s=[],
            persistent_model_amortization_summary={},
            prep_reuse_ab_summary={},
            amdahl_ceiling_summary=[],
            adaptation_guard_overhead=adaptation,
        )
    )
    return dict(
        envelope(),
        run_date=date,
        root=work["root"],
        inference_substrate=SUBSTRATE,
        target_model=dict(
            envelope()["target_model"],
            **work["native_references"][0],
            physical_gpu=1,
            flash_attn=True,
            inference_weights_loaded=any(r.get("model_load_s") is not None for r in runs),
            inference_invoked=bool(rows),
        ),
        verdict_class=verdict,
        honest_verdict="complete_" + verdict + "_v844_wiki_complete_cost",
        **readiness,
        **reductions(work, runs),
        **costs,
        duration_s=timestamps["ended_monotonic_s"] - timestamps["started_monotonic_s"],
        task_timestamps=timestamps,
        task_clock_reference=ref(raw / "task_timestamps.json"),
        task_start_utc=timestamps["started_utc"],
        task_end_utc=timestamps["ended_utc"],
        phase_timings_s={p["phase"]: p for p in phases},
        subphase_timings_s=[
            dict(process=run.get("process"), phases=run["phase_timings_s"]) for run in runs
        ],
        phase_timing_basis="Runner-entry absolute monotonic clock, append-only disjoint closed spans with task and PID; fine worker subphases merged in order; uninstrumented gaps and final seal excluded; no disk mtimes",
        phase_timing_log_reference=ref(raw / "phase_timings.jsonl"),
        runner_identity=identity(),
        runner_selection=RUNNER,
        concurrent_model_count=1,
        gpu_telemetry=[t for run in runs for t in run.get("gpu_telemetry", [])],
        gpu_monitor_available=bool(runs)
        and all(r.get("gpu_monitor_available", False) for r in runs),
        process_count=len(runs),
        total_live_forwards=sum(r["forward_count"] for r in runs),
        test300_label_access_count=0,
        test300_span_access_count=0,
        evaluator_vault_opened=False,
        health_run=health,
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        external_hardware_rust_map=external_map(),
        benchmark_item_count=len(work["panel"]),
        rows=[
            dict(
                process=run.get("process"),
                status="completed" if run["error"] is None else "blocked",
                absolute_metric=run["forward_count"],
                forward_count=run["forward_count"],
                measured_items=len(run["rows"]),
            )
            for run in runs
        ],
        per_unit_rows=[{k: v for k, v in row.items() if k != "features"} for row in rows],
        measurement_reference=measurement,
        source_references=work["source_references"],
        native_references=work["native_references"],
        code_references=[ref(ROOT / p) for p in [*OWNED, TEST, SPEC]],
        current_work_receipts=[r.get("current_work_receipt", {}) for r in runs],
        qualified_runtime_config_pad1024=work["config"],
        sample_size_budget=dict(independent_items=100, fresh_processes=3, intended_forwards=600),
        methodology="First100 sealed Wikipedia TEST300 public requests; three fresh exclusive GPU1 pad1024 FP32 flash-attention processes. Two memory-cleared teacher-forced passes per item, zero generation or TEST annotations. Frozen Exp10012 static and Exp10013 online heads and CAL240 cuts. Paired preparation A/B in alternating order, inference arms uncached/reused/uncached, construction charged separately. Released TRAIN360 adaptation and causal diagnostic guards. Timings are measurements only; no TEST efficacy, paper reproduction or external local speedup claim.",
    )


def replay(path: Path) -> Json:
    """Authenticate bytes and recompute all native heads and aggregate claims."""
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
            and value["experiment_id"] == EXPERIMENT
            and value["task_id"] == TASK
            and value["milestone"] == MILESTONE
            and value["gate_policy"] == POLICY
            and type(value["random_seed"]) is int
            and value["random_seed"] == EXPERIMENT,
            "identity_drift",
        )
        for reference in [
            *value["source_references"],
            *value["code_references"],
            value["measurement_reference"],
            value["phase_timing_log_reference"],
            value["task_clock_reference"],
        ]:
            require(
                sha256_file(Path(reference["path"])) == reference["sha256"], "evidence_hash_drift"
            )
        phases = [
            json.loads(line)
            for line in Path(value["phase_timing_log_reference"]["path"]).read_text().splitlines()
        ]
        require(
            {p["phase"]: p for p in phases} == value["phase_timings_s"] and phase_valid(phases),
            "phase_journal_drift",
        )
        require(
            json.loads(Path(value["task_clock_reference"]["path"]).read_bytes()).items()
            >= value["task_timestamps"].items(),
            "clock_drift",
        )
        work = source(Path(value["root"]))
        evidence = dict(read(value["measurement_reference"]))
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
            phases,
            value["task_timestamps"],
            value["run_date"],
            value["measurement_reference"],
            Path(value["task_clock_reference"]["path"]).parent,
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


def main(
    argv: list[str] | None = None, started: float | None = None, utc_origin: str | None = None
) -> int:
    """Measure before 3300s, verify, run bounded health, and seal before 4800s."""
    began = time.monotonic() if started is None else started
    started_utc = datetime.now(UTC).isoformat() if utc_origin is None else utc_origin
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
    if args.worker:
        work = json.loads((args.worker / "work.json").read_bytes())
        return int(worker(work, args.worker, work["process"], began)["error"] is not None)
    if args.date != "20261209":
        parser.error("date must be 20261209")
    raw = args.output.parent / "raw" / NAME / str(time.time_ns())
    timestamps: Json = dict(
        started_utc=started_utc, started_monotonic_s=began, ended_utc=None, ended_monotonic_s=None
    )
    phases: list[Json] = []
    progress("authentication_before")
    record(raw, phases, "launch", began, time.monotonic())
    start = time.monotonic()
    work = source(ROOT)
    record(raw, phases, "input_load", start, time.monotonic())
    progress("authentication_after_measurement_before")
    runs = measure(work, raw / "live", began + 3300)
    for run in runs:
        for index, s in enumerate(run["phase_timings_s"]):
            record(
                raw,
                phases,
                f"gpu{run.get('process')}_{index:05}_{s['phase']}",
                s["start_monotonic_s"],
                s["end_monotonic_s"],
                s.get("pid"),
            )
    progress("measurement_after_adaptation_before")
    start = time.monotonic()
    adaptation = adapt(work, raw / "adaptation")
    record(raw, phases, "compute", start, time.monotonic())
    require(time.monotonic() < began + 3300, "measurement_process_safety_deadline")
    atomic_json(raw / "measurements.json", dict(runs=runs, adaptation=adaptation))
    measurement = ref(raw / "measurements.json")
    progress("shared_prep_ab_after_" + str(reductions(work, runs)["shared_prep_ab_max_abs_diff"]))
    progress("external_hardware_rust_map_after_entries=" + str(len(external_map())))
    start = time.monotonic()
    checks, coverage = qualify(raw / "checks", began + 4500)
    record(raw, phases, "owned_gates", start, time.monotonic())
    health: Json = dict(ran=[], failed=[], timeouts=[], affects_gate=False)
    candidate = raw / "candidate.json"
    timestamps.update(ended_utc=datetime.now(UTC).isoformat(), ended_monotonic_s=time.monotonic())
    timestamps.update(
        started_at_utc=timestamps["started_utc"],
        ended_at_utc=timestamps["ended_utc"],
        wall_time_s=timestamps["ended_monotonic_s"] - began,
    )
    atomic_json(raw / "task_timestamps.json", timestamps)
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
            raw,
        ),
    )
    start = time.monotonic()
    progress("artifact_gates_before")
    for name, arguments in [
        ("cold_replay", ["-I", str(ROOT / CLI), "--replay", str(candidate)]),
        ("verifier_check", ["scripts/adversarial_verify.py", "--json", str(candidate)]),
        ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]:
        receipt = command(name, [sys.executable, *arguments], raw / "qa", 180.0)
        if name != "verifier_check":
            record(
                raw,
                phases,
                "cold_replay" if name == "cold_replay" else "artifact_gates",
                start,
                time.monotonic(),
            )
            start = time.monotonic()
        if name == "verifier_check":
            report = json.loads(Path(receipt["stdout_reference"]["path"]).read_bytes())
            receipt["passed"] = bool(report["reports"]) and all(
                verifier_check(r, receipt["timed_out"], receipt["exit_code"])
                for r in report["reports"]
            )
            receipt["verifier_report"] = report
        checks.append(receipt)
    progress("artifact_gates_after_health_before")
    start = time.monotonic()
    health = health_run(raw / "health", min(300.0, max(0.01, began + 4500 - time.monotonic())))
    record(raw, phases, "health_run", start, time.monotonic())
    progress("health_after_publication_before")
    start = time.monotonic()
    record(raw, phases, "publication", start, time.monotonic())
    timestamps.update(ended_utc=datetime.now(UTC).isoformat(), ended_monotonic_s=time.monotonic())
    timestamps.update(
        started_at_utc=timestamps["started_utc"],
        ended_at_utc=timestamps["ended_utc"],
        wall_time_s=timestamps["ended_monotonic_s"] - began,
    )
    atomic_json(raw / "task_timestamps.json", timestamps)
    final = build(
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
        raw,
    )
    require(time.monotonic() < began + 4800, "publication_process_safety_deadline")
    publish(args.output, final)
    progress(final["honest_verdict"] + "_forwards=" + str(final["total_live_forwards"]))
    return int(final["cost_inventory_ready_score"] != 1)
