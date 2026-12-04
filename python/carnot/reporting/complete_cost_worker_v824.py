"""REQ-REPORT-9758-SERVICE-1: one lease, one model and complete per-call clocks.

Nested clocks exclude child intervals, so Amdahl fractions cannot double count
serialization, consensus retries or the frozen teacher-forced model forward.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import time
from typing import Any

import numpy as np

from carnot.gpu_lease_phase_journal import GpuLease
from carnot.memory import human_online_9099 as learner
from carnot.reporting import complete_cost_v824 as d
from carnot.reporting import lowdim_delayed_learning_v824 as low
from carnot.reporting import lowdim_delayed_shadows_v824 as shadows
from carnot.reporting import logits_shard_v822 as statistics_source
from carnot.reporting.complete_cost_worker_v822 import Meter
from carnot.reporting.current_work_receipt import build_current_work_receipt
from carnot.reporting.logit_runtime_9637 import prepare
from carnot.reporting.runtime_determinism_9748 import consensus
from carnot.reporting.runtime_determinism_worker_9748 import forward, telemetry
from carnot.verify.direct_atomic_state_8376 import sync_directory


def measure(work: d.Json, raw: Path, process: int) -> d.Json:
    """Keep failed and unmeasured slots visible and release native memory on errors."""
    import llama_cpp

    raw.mkdir(parents=True, exist_ok=True)
    started = time.monotonic_ns()
    events: list[d.Json] = []
    result: d.Json = dict(
        rows=[], error=None, gpu_telemetry=[], process=process, pid=os.getpid(), consensus_calls=[]
    )
    planned = [r for r in d.v822.slots(work) if r["process"] == process]
    model: Any = None
    lease: Any = None

    def operation(name: str, function: Any) -> Any:
        event = dict(
            call_id=str(len(events)),
            operation=name,
            scope="current",
            transport="owned_runtime",
            run_id=raw.name,
            owner_pid=os.getpid(),
        )
        events.append(dict(event, state="attempted", monotonic_ns=time.monotonic_ns()))
        d.progress(name + "_before")
        state = "failed"
        try:
            value = function()
            state = "completed"
            return value
        finally:
            events.append(dict(event, state=state, monotonic_ns=time.monotonic_ns()))
            d.progress(name + "_after")

    try:
        config = work["config"]
        actual = {
            k: v
            for k, v in os.environ.items()
            if k.startswith(("CUDA_", "GGML_CUDA_")) or k == "CUBLAS_WORKSPACE_CONFIG"
        }
        if actual != config["env_vars"] or not llama_cpp.llama_supports_gpu_offload():
            raise ValueError("qualified_environment_or_cuda")
        gpu = telemetry(config["cuda_device_index"])
        result["gpu_telemetry"].append(gpu)
        if gpu["free_mb"] < 18000:
            raise ValueError("insufficient_vram")
        lease = GpuLease.acquire(
            runtime_dir=os.environ.get("CARNOT_GPU_LEASE_RUNTIME_DIR", "/tmp/carnot-gpu-leases"),
            task_id=d.TASK,
            device_uuid=gpu["uuid"],
            expected_model=work["model"]["model_path"],
            vram_before_mb=gpu["used_mb"],
            ttl_s=3300,
        )
        result["lease_owner"] = lease.owner_receipt()
        lease.transition("admitted")
        lease.transition("loading")
        cold = Meter()
        model = cold.call(
            "model_load", operation, "model_load", lambda: llama_cpp.Llama(**config["llama_kwargs"])
        )
        if (
            model.metadata.get("general.architecture") != "qwen35"
            or int(model.token_eos()) != work["pad_token_id"]
        ):
            raise ValueError("architecture_or_pad_token_drift")
        gpu = telemetry(config["cuda_device_index"])
        result["gpu_telemetry"].append(gpu)
        lease.transition("resident", vram_mb=gpu["used_mb"])
        lease.transition("inferencing")
        result["rows"].append(
            dict(
                planned[0],
                status="completed",
                censor_reason=None,
                numerator=1,
                absolute_metric=1,
                complete_clock_s=sum(cold.clocks.values()),
                component_clocks_s=cold.clocks,
            )
        )
        lookup = {r["unit_id"]: r for r in work["panel"]}
        cached: d.Json = {}
        for index, slot in enumerate(planned[1:]):
            if time.monotonic() >= work["live_deadline"]:
                break
            meter = Meter()
            original = lookup[slot["original_unit_id"]]
            key = "/".join([original["unit_id"], slot["condition"], slot["arm"]])
            calls: d.Json = dict(passes=0, retries_caught=0)

            def service() -> d.Json:
                if slot["boundary"] == "warm_uncached":
                    prepared = meter.call("tokenization", prepare, model, original)
                    tokens = prepared["prefix_tokens"] + prepared["answer_tokens"][:-1]

                    def fn() -> Any:
                        return operation(
                            "forward",
                            lambda: forward(
                                model, tokens, config["pad_length"], work["pad_token_id"], llama_cpp
                            ),
                        )

                    def evaluate() -> Any:
                        if work["execution_mode"] == "consensus_3of7":
                            z, receipt = consensus(fn)
                            calls.update(
                                receipt,
                                retries_caught=sum(
                                    h != receipt["winner_sha256"] for h in receipt["raw_hashes"]
                                ),
                            )
                            return z
                        calls["passes"] = 1
                        return fn()

                    z = meter.call("cuda_forward_and_transfer", evaluate)
                    prefix = len(prepared["prefix_tokens"])
                    cached[key] = meter.call(
                        "float64_statistics",
                        statistics_source.statistics,
                        z[prefix - 1 : len(tokens)],
                        prepared["answer_tokens"],
                        prefix,
                        False,
                    )
                    result["consensus_calls"].append(
                        dict(calls, original_unit_id=original["unit_id"], arm=slot["arm"])
                    )
                stats = cached[key]
                answer = meter.call(
                    "score",
                    d.v822.predict,
                    stats["features"],
                    work["heads"][slot["condition"]][slot["arm"]],
                    stats["token_count"],
                )
                meter.call("serialization", d.canonical_hash, answer)
                return dict(answer)

            answer = meter.call("service_orchestration", service)
            expected = work["expected"][slot["condition"]][original["unit_id"] + "/" + slot["arm"]]
            matched = d.v822.matches(answer, expected)
            result["rows"].append(
                dict(
                    slot,
                    status="completed" if matched else "failed",
                    censor_reason=None,
                    exclusion_reason=None if matched else "scientific_output_mismatch",
                    numerator=int(matched),
                    absolute_metric=int(matched),
                    output=answer,
                    expected=expected,
                    consensus_telemetry=calls,
                    complete_clock_s=sum(meter.clocks.values()),
                    component_clocks_s=meter.clocks,
                    cpu_clocks_s=meter.cpu,
                )
            )
            if (index + 1) % 50 == 0:
                d.atomic_json(raw / "partial.json", result)
                d.progress(f"process_{process}_rows_{index + 1}/{len(planned) - 1}")
    except Exception as error:
        result["error"] = type(error).__name__ + ":" + str(error)
        d.progress("worker_error_" + result["error"])
    finally:
        d.progress("unload_before")
        if model is not None:
            model.close()
        if lease is not None:
            if lease.document["phase"] == "inferencing":
                lease.transition("unloading")
                lease.transition(
                    "validating",
                    vram_mb=telemetry(work["config"]["cuda_device_index"])["used_mb"],
                    exit_code=int(result["error"] is not None),
                    unload_observed=True,
                )
            lease.transition("terminal_complete")
            result["lease_release"] = lease.release()
            lease.close()
        done = {r["unit_id"]: r for r in result["rows"]}
        result["rows"] = [
            done.get(
                row["unit_id"],
                dict(row, censor_reason=result["error"] or "measurement_safety_budget"),
            )
            for row in planned
        ]
        summary_calls = result["consensus_calls"]
        result["consensus_telemetry"] = dict(
            call_count=len(summary_calls),
            total_raw_forwards=sum(c["passes"] for c in summary_calls),
            retries_caught=sum(c["retries_caught"] for c in summary_calls),
            raw_forwards_per_call=[c["passes"] for c in summary_calls],
        )
        result["current_work_receipt"] = build_current_work_receipt(
            run_id=raw.name,
            owner_pid=os.getpid(),
            events=events,
            inference_substrate="live_Qwen_GGUF_teacher_forced_forward_and_CPU_heads",
            inference_substrate_details=dict(generated_tokens=0),
            inference_substrate_class="model_load_no_generation"
            if any(e["operation"] == "model_load" for e in events)
            else "blocked_no_run",
            execution_venue="host",
            started_monotonic_ns=started,
            ended_monotonic_ns=time.monotonic_ns(),
        )
        d.atomic_json(raw / "events.json", dict(events=events))
        d.atomic_json(raw / "runtime.json", result)
        d.progress("unload_after")
    return result


def durable_updates(arrays: d.Json, raw: Path, arm: str) -> d.Json:
    """Include both durable stores and reopen them before claiming an update cost."""
    raw.mkdir(parents=True, exist_ok=True)
    meter, begun = Meter(), time.monotonic()
    theta = np.asarray(arrays["theta"], dtype=float)
    anchor, acc = theta.copy(), np.zeros_like(theta)
    cal, labels = np.asarray(arrays["cal"]), np.asarray(arrays["labels"])
    connection = sqlite3.connect(raw / "state.sqlite")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute("CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY, payload TEXT)")
    accepted = 0
    for index, (x, y) in enumerate(zip(arrays["x"], arrays["y"], strict=True)):
        proposal, next_acc = meter.call(
            "proposals", learner.step, theta, acc, anchor, x, int(y), False
        )
        prior = meter.call("CAL_guard", low.loss, cal @ theta, labels)
        candidate = meter.call("CAL_guard", low.loss, cal @ proposal, labels)
        if candidate <= prior:
            theta, acc = proposal, next_acc
            accepted += 1
        state = dict(theta=theta.tolist(), accumulator=acc.tolist(), update=index + 1)
        payload = meter.call("serialization", json.dumps, state, sort_keys=True)

        def commit() -> None:
            connection.execute("INSERT OR REPLACE INTO state VALUES (1, ?)", (payload,))
            connection.commit()

        meter.call("sqlite_commit", commit)
        meter.call("atomic_checkpoint", d.atomic_json, raw / "state.json", state)
        meter.call("directory_fsync", sync_directory, raw)
        if (index + 1) % 50 == 0:
            d.progress(f"durable_{arm}_updates_{index + 1}")
    connection.close()
    with sqlite3.connect(raw / "state.sqlite") as reopened:
        stored = json.loads(reopened.execute("SELECT payload FROM state WHERE id=1").fetchone()[0])
    exact = stored == json.loads((raw / "state.json").read_bytes()) == state
    return dict(
        arm=arm,
        parameter_count=len(theta),
        updates=len(arrays["y"]),
        accepted=accepted,
        readback_exact=exact,
        complete_clock_s=time.monotonic() - begun,
        component_clocks_s=meter.clocks,
        checkpoint_reference=d.ref(raw / "state.json"),
        sqlite_reference=d.ref(raw / "state.sqlite"),
        scope="TRAIN100 replay updates, current CAL50 loss guard; SQLite FULL and atomic file+directory fsync",
    )


def adapt(root: Path, raw: Path) -> d.Json:
    """Time real V824 operands while keeping TEST outcomes outside the benchmark."""
    d.progress("adaptation_source_and_fit_before")
    prepared = low.prepare(low.source(root))
    train, cal = prepared["roles"]["TRAIN100"], prepared["roles"]["CAL50"]
    rows = prepared["rows"]
    result = []
    for arm, design, theta in [
        ("lowdim_5", "raw", prepared["initial"]["adaptive_raw_energy"]),
        ("lowdim_2", "scale", prepared["initial"]["energy_scale_bias"]),
        ("spline_57", "spline", prepared["baseline_initial"]["adaptive_spline"]),
    ]:
        phi = np.asarray(prepared["designs"][design])
        arrays = dict(
            x=phi[train].tolist(),
            y=[prepared["known"][rows[i]["unit_id"]] for i in train],
            cal=phi[cal].tolist(),
            labels=prepared["guard_labels"],
            theta=theta,
        )
        d.progress(arm + "_benchmark_before")
        result.append(durable_updates(arrays, raw / arm, arm))
        d.progress(arm + "_benchmark_after")
    upstream = root / "results/experiment_9756_v824_lowdim_delayed_learning.json"
    reference = d.ref(upstream)
    evidence = d.read(reference)
    checkpoint = evidence["recovery_evidence"]["checkpoint_references"][0]
    state = d.read(checkpoint)["state"]
    begun = time.monotonic()
    d.progress("conformal_bundle_benchmark_before")
    monitors = shadows.summarize(state)
    elapsed = time.monotonic() - begun
    d.progress("conformal_bundle_benchmark_after")
    return dict(
        rows=result,
        guard_bundle=dict(
            complete_clock_s=elapsed,
            tracks=monitors["tracks"][:4],
            individual_incremental_cost_s=None,
            scope="unchanged eight-track joint descriptive proxy bundle, including the four required V824 tracks; no paper-algorithm or coverage certificate",
            local_speedup_claim=False,
        ),
        source_references=[*prepared["source_references"], reference, checkpoint],
    )
