"""REQ-REPORT-9733-V822: time real services under one exclusive GPU0 lease.

Inclusive service clocks and exclusive nested components have separate names.
This prevents guard scans or fsync work from being counted twice in Amdahl rows.
"""

from __future__ import annotations

from contextlib import ExitStack
import os
from pathlib import Path
import time
from typing import Any
from unittest.mock import patch

import numpy as np

from carnot.gpu_lease_phase_journal import GpuLease
from carnot.inference.bfs_pilot_runtime_8918 import gpu_state
from carnot.inference.sota_models import cached_current_model
from carnot.reporting import complete_cost_v822 as d
from carnot.reporting import delayed_learning_runner_v822 as adaptation
from carnot.reporting import delayed_learning_worker_v822 as durable
from carnot.reporting.current_work_receipt import build_current_work_receipt, sha256_file
from carnot.reporting.logit_runtime_9637 import prepare


class Meter:
    """Subtract nested calls so component fractions never reuse the same interval."""

    def __init__(self) -> None:
        self.clocks: d.Json = {}
        self.cpu: d.Json = {}
        self.stack: list[list[int]] = []

    def call(self, name: str, function: Any, *args: Any, **kwargs: Any) -> Any:
        start, cpu = time.monotonic_ns(), time.process_time_ns()
        frame = [0, 0]
        self.stack.append(frame)
        try:
            return function(*args, **kwargs)
        finally:
            elapsed, used = time.monotonic_ns() - start, time.process_time_ns() - cpu
            self.stack.pop()
            self.clocks[name] = self.clocks.get(name, 0.0) + (elapsed - frame[0]) / 1e9
            self.cpu[name] = self.cpu.get(name, 0.0) + (used - frame[1]) / 1e9
            if self.stack:
                self.stack[-1][0] += elapsed
                self.stack[-1][1] += used


def measure(work: d.Json, raw: Path, process: int) -> d.Json:
    """Attempt native work only after cache, exact bytes, CUDA and lease checks."""
    raw.mkdir(parents=True, exist_ok=True)
    started = time.monotonic_ns()
    result: d.Json = dict(
        rows=[], blocker=None, preconditions_checked=[], gpu_telemetry=[], process=process
    )
    events: list[d.Json] = []
    model: Any = None
    lease: Any = None
    planned = [r for r in d.slots(work) if r["process"] == process]

    def operation(kind: str, function: Any) -> Any:
        event = dict(
            call_id=str(len(events)),
            operation=kind,
            scope="current",
            transport="owned_runtime",
            run_id=raw.name,
            owner_pid=os.getpid(),
        )
        events.append(dict(event, state="attempted", monotonic_ns=time.monotonic_ns()))
        d.atomic_json(raw / "events.json", dict(events=events))
        d.progress(kind + "_before")
        state = "failed"
        try:
            value = function()
            state = "completed"
            return value
        finally:
            events.append(dict(event, state=state, monotonic_ns=time.monotonic_ns()))
            d.atomic_json(raw / "events.json", dict(events=events))
            d.progress(kind + "_after")

    try:
        cache = cached_current_model(gpu_index=0, preferred_quant="Q4_K_M")
        if (
            not cache
            or cache["hf_id"] != d.MODEL_SPECS[0]["hf_id"]
            or cache["model_path"] != work["model"]["model_path"]
        ):
            raise ValueError("cached_model_missing_or_changed")
        import llama_cpp

        d.progress("model_native_hashes_before")
        for reference in [
            dict(path=cache["model_path"], sha256=work["model"]["sha256"]),
            *work["native_libraries"],
        ]:
            if sha256_file(Path(reference["path"])) != reference["sha256"]:
                raise ValueError("model_or_native_bytes_drift")
        d.progress("model_native_hashes_after")
        config = work["config"]
        actual = {
            k: v
            for k, v in os.environ.items()
            if k.startswith(("GGML_CUDA_", "CUDA_")) or k == "CUBLAS_WORKSPACE_CONFIG"
        }
        if actual != config["env_vars"] or not llama_cpp.llama_supports_gpu_offload():
            raise ValueError("qualified_environment_or_cuda_unavailable")
        gpu = gpu_state()
        result["gpu_telemetry"].append(gpu)
        if gpu["index"] != 0 or gpu["free_mb"] < 18000:
            raise ValueError("gpu0_vram_unavailable")
        lease = GpuLease.acquire(
            runtime_dir=os.environ.get("CARNOT_GPU_LEASE_RUNTIME_DIR", "/tmp/carnot-gpu-leases"),
            task_id=d.TASK,
            device_uuid=gpu["uuid"],
            expected_model=cache["model_path"],
            vram_before_mb=gpu["used_mb"],
            ttl_s=3400,
        )
        result["preconditions_checked"].append(
            dict(
                resource="cache_native_cuda_gpu0_lease",
                available=True,
                receipt=dict(cache=cache, gpu=gpu, env=actual, lease=lease.owner_receipt()),
            )
        )
        lease.transition("admitted")
        lease.transition("loading")
        cold = Meter()
        model = cold.call(
            "model_load", operation, "model_load", lambda: llama_cpp.Llama(**config["llama_kwargs"])
        )
        gpu = gpu_state()
        result["gpu_telemetry"].append(gpu)
        if (
            model.metadata.get("general.architecture") != "qwen35"
            or int(model.token_eos()) != work["pad_token_id"]
            or gpu["used_mb"] < 14000
        ):
            raise ValueError("embedded_tokenizer_or_cuda_residency")
        lease.transition("resident", vram_mb=gpu["used_mb"])
        lease.transition("inferencing")
        result["rows"].append(
            dict(
                planned[0],
                status="completed",
                censor_reason=None,
                complete_clock_s=sum(cold.clocks.values()),
                component_clocks_s=cold.clocks,
                cpu_clocks_s=cold.cpu,
                absolute_metric=1,
                numerator=1,
            )
        )
        lookup = {r["unit_id"]: r for r in work["panel"]}
        features: d.Json = {}
        for index, slot in enumerate(planned[1:]):
            d.progress(f"process_{process}_service_{index}_{slot['boundary']}_before")
            if (time.monotonic_ns() - started) / 1e9 >= work.get("remaining_budget_s", 3300):
                break
            row, meter = dict(slot), Meter()
            original = lookup[slot["original_unit_id"]]
            key = original["unit_id"] + "/" + slot["condition"] + "/" + slot["arm"]
            head = work["heads"][slot["condition"]][slot["arm"]]

            def service() -> d.Json:
                if slot["boundary"] == "warm_uncached":
                    prepared = meter.call("tokenization", prepare, model, original)
                    tokens = prepared["prefix_tokens"] + prepared["answer_tokens"][:-1]
                    if not 1 <= len(tokens) <= config["pad_length"]:
                        raise ValueError("padded_token_length")

                    def forward() -> Any:
                        model.reset()
                        llama_cpp.llama_memory_clear(
                            llama_cpp.llama_get_memory(model._ctx.ctx), True
                        )
                        model.eval(
                            tokens + [work["pad_token_id"]] * (config["pad_length"] - len(tokens))
                        )
                        return meter.call(
                            "host_logit_copy",
                            lambda: np.asarray(
                                model.scores[: len(tokens)], dtype=np.float32
                            ).copy(),
                        )

                    z = meter.call("cuda_forward_and_transfer", operation, "forward", forward)
                    prefix = len(prepared["prefix_tokens"])
                    stats = meter.call(
                        "float64_statistics",
                        d.source.statistics,
                        z[prefix - 1 : len(tokens)],
                        prepared["answer_tokens"],
                        prefix,
                        False,
                    )
                    features[key] = stats
                stats = features[key]
                answer = meter.call(
                    "score", d.predict, stats["features"], head, stats["token_count"]
                )
                meter.call("serialization", d.canonical_hash, answer)
                return answer

            try:
                answer = meter.call("service_orchestration", service)
                expected = work["expected"][slot["condition"]][
                    original["unit_id"] + "/" + slot["arm"]
                ]
                matched = d.matches(answer, expected)
                row.update(
                    status="completed" if matched else "failed",
                    censor_reason=None,
                    exclusion_reason=None if matched else "scientific_output_mismatch",
                    absolute_metric=int(matched),
                    numerator=int(matched),
                    output=answer,
                    expected=expected,
                )
            except Exception as error:
                row.update(
                    status="failed",
                    censor_reason=None,
                    exclusion_reason=type(error).__name__ + ":" + str(error),
                )
            row.update(
                component_clocks_s=meter.clocks,
                cpu_clocks_s=meter.cpu,
                complete_clock_s=sum(meter.clocks.values()),
            )
            result["rows"].append(row)
            d.atomic_json(raw / "partial.json", result)
            d.progress(f"process_{process}_service_{index}_after")
    except Exception as error:
        result["blocker"] = type(error).__name__ + ":" + str(error)
        result["preconditions_checked"].append(
            dict(resource="native_precondition", available=False, receipt=result["blocker"])
        )
    finally:
        d.progress("unload_before")
        if model is not None:
            model.close()
        if lease is not None:
            if lease.document["phase"] == "inferencing":
                lease.transition("unloading")
                lease.transition(
                    "validating",
                    vram_mb=gpu_state()["used_mb"],
                    exit_code=int(result["blocker"] is not None),
                    unload_observed=True,
                )
            lease.transition("terminal_blocked" if result["blocker"] else "terminal_complete")
            result["lease_release"] = lease.release()
            lease.close()
        done = {r["unit_id"]: r for r in result["rows"]}
        result["rows"] = [
            done.get(
                r["unit_id"],
                dict(r, censor_reason=result["blocker"] or "measurement_safety_budget"),
            )
            for r in planned
        ]
        attempted = any(e["operation"] == "model_load" for e in events)
        result["current_work_receipt"] = build_current_work_receipt(
            run_id=raw.name,
            owner_pid=os.getpid(),
            events=events,
            inference_substrate="frozen_Qwen_teacher_forced_forward_and_cached_CPU_heads",
            inference_substrate_details=dict(generated_tokens=0),
            inference_substrate_class="model_load_no_generation" if attempted else "blocked_no_run",
            execution_venue="host",
            started_monotonic_ns=started,
            ended_monotonic_ns=time.monotonic_ns(),
        )
        d.atomic_json(raw / "runtime.json", result)
        d.progress("unload_after")
    return result


def adapt(work: d.Json, raw: Path) -> d.Json:
    """Time unchanged six-arm durable learning, including real recovery children.

    Named monitor tracks share one measured diagnostic bundle. Per-paper
    incremental costs remain unknown because the implementation shares work.
    """
    meter = Meter()
    learner = durable.learner
    mappings = [
        (learner, "initial", "initialization"),
        (learner, "step", "proposals"),
        (learner, "temperature_step", "proposals"),
        (learner, "guard", "CAL_guard_scans"),
        (learner, "feedback", "rejection_and_acknowledgment"),
        (learner, "predictions", "predictions_and_final_drain"),
        (learner, "commit", "atomic_write"),
        (learner.os, "fsync", "fsync"),
        (durable.json, "dump", "serialization"),
        (durable, "snapshot", "snapshots"),
        (adaptation, "child", "recovery_subprocess"),
        (adaptation.shadows, "diagnostics", "monitoring_bundle"),
        (adaptation.shadows, "replay", "noninterfering_escalation_eviction"),
    ]
    with ExitStack() as stack:
        for module, name, clock in mappings:
            function = getattr(module, name)

            def wrapper(*args: Any, _name: str = clock, _fn: Any = function, **kwargs: Any) -> Any:
                return meter.call(_name, _fn, *args, **kwargs)

            stack.enter_context(patch.object(module, name, wrapper))
        items = meter.call("initial_head_fit", adaptation.d.requests, work["adaptation_work"])
        if any(
            item["request"] != d.read(stream["request"])
            or item["labels"] != d.read(stream["labels"])["labels"]
            for item, stream in zip(items, work["adaptation"], strict=True)
        ):
            raise ValueError("initialization_output_mismatch")
        data = meter.call(
            "adaptation_orchestration", adaptation.execute, items, work["adaptation_work"], raw
        )
    return dict(
        component_clocks_s=meter.clocks,
        cpu_clocks_s=meter.cpu,
        complete_clock_s=sum(meter.clocks.values()),
        data=data,
        states_match_original=all(
            d.read(current["state"]) == d.read(original["state"])
            for current, original in zip(data["streams"], work["adaptation"], strict=True)
        ),
        scope="joint_six_arms_all_streams_including_rejected_updates_and_drain",
        monitoring_scope="joint descriptive-proxy bundle; individual incremental track cost unknown",
    )
