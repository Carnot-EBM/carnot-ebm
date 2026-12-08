"""REQ-REPORT-9981-EXACT/CPU: clear native memory before independent passes.

Each subprocess owns one model. GPU leases prevent cooperating jobs from sharing
its device; CPU subprocesses start without CUDA visibility or initialized state.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np

from carnot.gpu_lease_phase_journal import GpuLease
from carnot.reporting import pad1024_runtime_9981 as d
from carnot.reporting.current_work_receipt import atomic_json, build_current_work_receipt


def telemetry(device: int) -> d.Json:
    """Monitoring absence stays explicit instead of turning into made-up VRAM data."""
    try:
        values = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    str(device),
                    "--query-gpu=index,uuid,memory.used,memory.free,power.draw,temperature.gpu,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=15,
            )
            .strip()
            .split(",")
        )
        return dict(
            status="measured",
            monotonic_s=time.monotonic(),
            index=int(values[0]),
            uuid=values[1].strip(),
            used_mb=int(values[2]),
            free_mb=int(values[3]),
            power_w=float(values[4]),
            temperature_c=float(values[5]),
            utilization_gpu_pct=float(values[6]),
            task_id=d.TASK,
            experiment_id=9981,
            milestone="2026.12.842",
        )
    except (OSError, ValueError, IndexError, subprocess.SubprocessError) as error:
        return dict(status="unavailable", reason=str(error), monotonic_s=time.monotonic())


def forward(model: Any, tokens: list[int], pad_id: int, binding: Any) -> Any:
    """Clear both Python position counters and recurrent/KV buffers before padding."""
    if not 1 <= len(tokens) <= 1024:
        raise ValueError("invalid_padded_length")
    model.reset()
    binding.llama_memory_clear(binding.llama_get_memory(model._ctx.ctx), True)
    model.eval(tokens + [pad_id] * (1024 - len(tokens)))
    z = np.asarray(model.scores[: len(tokens)], dtype=np.float32).copy()
    if z.shape != (len(tokens), model.n_vocab()) or not np.isfinite(z).all():
        raise ValueError("nonfinite_or_incomplete_logits")
    return z


def worker(work: d.Json, job: d.Json, raw: Path) -> d.Json:
    """Retain actual invocation evidence even when a load or forward fails."""
    import llama_cpp

    raw.mkdir(parents=True, exist_ok=True)
    started = time.monotonic_ns()
    result: d.Json = dict(
        job=job,
        target_model=work["model"],
        gate_policy=d.POLICY,
        milestone="2026.12.842",
        task_id=d.TASK,
        experiment_id=9981,
        generated_tokens=0,
        label_access_count=0,
        error=None,
        records=[],
        gpu_telemetry=[],
        phase_timings_s=dict(queue_s=0.0, model_load_s=0.0, inference_s=0.0),
        oom_count=0,
        forward_timings_s=[],
    )
    events: list[d.Json] = []
    model: Any = None
    lease: Any = None
    cpu = job["kind"] == "cpu"
    kwargs = dict(work["config"]["llama_kwargs"])
    if cpu:
        kwargs.update(n_gpu_layers=0, flash_attn=False)

    def operation(name: str, fn: Any) -> Any:
        event = dict(
            call_id=str(len(events)),
            operation=name,
            scope="current",
            transport="owned_runtime",
            run_id=raw.name,
            owner_pid=os.getpid(),
        )
        events.append(dict(event, state="attempted", monotonic_ns=time.monotonic_ns()))
        atomic_json(raw / "events.json", dict(events=events))
        d.progress(f"{raw.name}_{name}_before")
        phase, state = time.monotonic(), "failed"
        try:
            value = fn()
            state = "completed"
            return value
        finally:
            elapsed = time.monotonic() - phase
            events.append(dict(event, state=state, monotonic_ns=time.monotonic_ns()))
            key = "model_load_s" if name == "model_load" else "inference_s"
            result["phase_timings_s"][key] += elapsed
            if name == "forward":
                result["forward_timings_s"].append(elapsed)
            atomic_json(raw / "events.json", dict(events=events))
            d.progress(f"{raw.name}_{name}_after")

    def call(tokens: list[int], pad_id: int) -> Any:
        z = operation("forward", lambda: forward(model, tokens, pad_id, llama_cpp))
        if lease is not None:
            sample = telemetry(1)
            result["gpu_telemetry"].append(sample)
            lease.heartbeat()
        return z

    def save(z: Any, name: str) -> d.Json:
        path = raw / (name + ".npy")
        np.save(path, z, allow_pickle=False)
        return d.ref(path)

    try:
        actual = {
            k: v
            for k, v in os.environ.items()
            if k.startswith(("CUDA_", "GGML_CUDA_")) or k == "CUBLAS_WORKSPACE_CONFIG"
        }
        expected = {"CUDA_VISIBLE_DEVICES": ""} if cpu else work["config"]["env_vars"]
        if actual != expected or (not cpu and not llama_cpp.llama_supports_gpu_offload()):
            raise ValueError("environment_or_cuda_unavailable")
        result.update(env_vars=actual, llama_kwargs=kwargs)
        if not cpu:
            sample = telemetry(1)
            result["gpu_telemetry"].append(sample)
            queue = time.monotonic()
            lease = GpuLease.acquire(
                runtime_dir=os.environ.get(
                    "CARNOT_GPU_LEASE_RUNTIME_DIR", "/tmp/carnot-gpu-leases"
                ),
                task_id=d.TASK,
                device_uuid=sample.get("uuid", "GPU-7971baff-9583-eaa6-2292-393f930a28f9"),
                expected_model=work["model"]["model_path"],
                vram_before_mb=int(sample.get("used_mb", 0)),
                ttl_s=3400,
            )
            result["phase_timings_s"]["queue_s"] = time.monotonic() - queue
            lease.transition("admitted")
            lease.transition("loading")
        model = operation("model_load", lambda: llama_cpp.Llama(**kwargs))
        if (
            model.metadata.get("general.architecture") != "qwen35"
            or int(model.token_eos()) != work["pad_token_id"]
        ):
            raise ValueError("architecture_or_tokenizer_drift")
        if lease is not None:
            sample = telemetry(1)
            result["gpu_telemetry"].append(sample)
            lease.transition("resident", vram_mb=sample.get("used_mb"))
            lease.transition("inferencing")
        if job["kind"] == "gpu" and job["process"] == 0:
            unit = work["units"][7]
            tokens = unit["prefix_tokens"] + unit["answer_tokens"]
            hashes: list[str] = []
            vectors: d.Json = {}
            for index in range(200):
                z = call(tokens, work["pad_token_id"])
                digest = d.vector_hash(z)
                hashes.append(digest)
                if digest not in vectors:
                    vectors[digest] = save(z, f"canary-{len(vectors)}")
                if (index + 1) % 25 == 0:
                    d.progress(f"canary_{index + 1}/200")
            result.update(canary_hashes=hashes, canary_vectors=vectors)
        order = list(reversed(d.MODES)) if job.get("process") == 1 else d.MODES
        result["order"] = "BA" if order[0] == "unconditional" else "AB"
        indices = [job["unit_index"]] if job["kind"] == "fresh" else list(range(6))
        for i in indices:
            for mode in [job["mode"]] if job["kind"] == "fresh" else order:
                unit = work["units"][i]
                conditional = mode == "conditional"
                tokens = (
                    unit["prefix_tokens"] + unit["answer_tokens"]
                    if conditional
                    else unit["answer_tokens"][:-1]
                )
                offset = len(unit["prefix_tokens"]) - 1 if conditional else 0
                z = call(tokens, work["pad_token_id"])[
                    offset : offset + len(unit["answer_tokens"]) - int(not conditional)
                ]
                row = dict(
                    unit_index=i,
                    mode=mode,
                    logits=save(z, f"unit-{i}-{mode}"),
                    vector_sha256=d.vector_hash(z),
                )
                result["records"].append(row)
        result["records"].sort(key=lambda row: (row["unit_index"], d.MODES.index(row["mode"])))
        if job["kind"] == "gpu" and job["process"] == 0:
            for row in result["records"]:
                i, mode = row["unit_index"], row["mode"]
                unit = work["units"][i]
                tokens = (
                    unit["prefix_tokens"] + unit["answer_tokens"]
                    if mode == "conditional"
                    else unit["answer_tokens"][:-1]
                )
                offset = len(unit["prefix_tokens"]) - 1 if mode == "conditional" else 0
                other = call(tokens, 0 if work["pad_token_id"] else 1)[
                    offset : offset + len(unit["answer_tokens"]) - int(mode == "unconditional")
                ]
                row["alternate_logits"] = save(other, f"pad-{i}-{mode}")
    except Exception as error:
        result["error"] = type(error).__name__ + ":" + str(error)
        result["oom_count"] = int(
            "out of memory" in str(error).lower() or "oom" in str(error).lower()
        )
        d.progress("worker_failure_" + result["error"])
    finally:
        d.progress(raw.name + "_unload_before")
        if model is not None:
            model.close()
        if lease is not None:
            if lease.document["phase"] == "inferencing":
                lease.transition("unloading")
                lease.transition(
                    "validating",
                    vram_mb=telemetry(1).get("used_mb"),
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
            inference_substrate="live_gpu_qwen38_27b_pad1024_determinism",
            inference_substrate_details=dict(generated_tokens=0),
            inference_substrate_class="model_load_no_generation",
            execution_venue="isolated_cpu" if cpu else "host_gpu1",
            started_monotonic_ns=started,
            ended_monotonic_ns=time.monotonic_ns(),
        )
        atomic_json(raw / "runtime.json", result)
        d.progress(raw.name + "_unload_after")
    return result
