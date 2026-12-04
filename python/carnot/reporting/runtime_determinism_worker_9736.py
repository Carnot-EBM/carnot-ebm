"""REQ-REPORT-9736-ISOLATION: each child owns one native model and physical lease."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Any

import numpy as np

from carnot.gpu_lease_phase_journal import GpuLease
from carnot.reporting import runtime_determinism_9736 as d
from carnot.reporting.current_work_receipt import build_current_work_receipt


def telemetry(device: int) -> d.Json:
    """Query physical indices because CUDA maps the selected device to logical zero."""
    names = [
        "index",
        "uuid",
        "used_mb",
        "free_mb",
        "temperature_c",
        "graphics_clock_mhz",
        "memory_clock_mhz",
    ]
    values = (
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(device),
                "--query-gpu=index,uuid,memory.used,memory.free,temperature.gpu,clocks.current.graphics,clocks.current.memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=15,
        )
        .strip()
        .split(",")
    )
    return dict(
        monotonic_s=time.monotonic(),
        **{
            k: v.strip()
            if k == "uuid"
            else int(float(v.strip()))
            if k in ["index", "used_mb", "free_mb"]
            else float(v.strip())
            for k, v in zip(names, values, strict=True)
        },
    )


def forward(model: Any, tokens: list[int], pad: int, pad_id: int, binding: Any) -> Any:
    """Clear native recurrent memory so each call measures the same initial state."""
    if not 1 <= len(tokens) <= pad:
        raise ValueError("invalid_padded_length")
    model.reset()
    binding.llama_memory_clear(binding.llama_get_memory(model._ctx.ctx), True)
    model.eval(tokens + [pad_id] * (pad - len(tokens)))
    z = np.asarray(model.scores[: len(tokens)], dtype=np.float32).copy()
    if z.shape != (len(tokens), model.n_vocab()) or not np.isfinite(z).all():
        raise ValueError("nonfinite_or_incomplete_logits")
    return z


def worker(work: d.Json, job: d.Json, raw: Path) -> d.Json:
    """Persist attempts before native calls, and unload before releasing ownership."""
    import llama_cpp

    raw.mkdir(parents=True, exist_ok=True)
    started = time.monotonic_ns()
    result: d.Json = dict(
        error=None,
        records=[],
        repeat_rows=[],
        cross_rows=[],
        pad_rows=[],
        gpu_telemetry=[],
        phase_timings_s={},
        oom_count=0,
    )
    events: list[d.Json] = []
    model: Any = None
    lease: Any = None
    stop = threading.Event()
    kind, rung, pad = job["kind"], job["rung"], job["pad_length"]
    kwargs = dict(rung["llama_kwargs"], n_batch=pad, n_ubatch=pad, n_ctx=2048)
    cpu = kind == "cpu"
    if cpu:
        kwargs["n_gpu_layers"] = 0

    def heartbeat() -> None:
        while not stop.wait(60):
            d.progress(kind + "_native_heartbeat")

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()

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
        d.atomic_json(raw / "events.json", dict(events=events))
        d.progress(kind + "_" + name + "_before")
        phase = time.monotonic()
        state = "failed"
        try:
            value = fn()
            state = "completed"
            return value
        finally:
            events.append(dict(event, state=state, monotonic_ns=time.monotonic_ns()))
            result["phase_timings_s"][name + "_s"] = (
                result["phase_timings_s"].get(name + "_s", 0) + time.monotonic() - phase
            )
            d.atomic_json(raw / "events.json", dict(events=events))
            d.progress(kind + "_" + name + "_after")

    def call(tokens: list[int], pad_id: int | None = None) -> Any:
        return operation(
            "forward",
            lambda: forward(
                model, tokens, pad, work["pad_token_id"] if pad_id is None else pad_id, llama_cpp
            ),
        )

    def save(z: Any, name: str) -> d.Json:
        path = raw / (name + ".npy")
        np.save(path, z, allow_pickle=False)
        return d.ref(path)

    def compare(a: Any, b: Any, name: str) -> d.Json:
        row = d.exact(a, b)
        row.update(vector_sha256="sha256:" + hashlib.sha256(b.tobytes()).hexdigest())
        if not row["passed"]:
            row["logits"] = save(b, name)
        return row

    def capture(i: int) -> Any:
        unit = work["units"][i]
        tokens = unit["prefix_tokens"] + unit["answer_tokens"][:-1]
        value = call(tokens)
        result["records"].append(
            dict(
                unit_index=i,
                unit_id=unit["unit_id"],
                logits=save(value, f"unit-{i}-{len(result['records'])}"),
            )
        )
        return value, tokens

    try:
        actual = {
            k: v
            for k, v in os.environ.items()
            if k.startswith(("CUDA_", "GGML_CUDA_")) or k == "CUBLAS_WORKSPACE_CONFIG"
        }
        expected = dict(CUDA_VISIBLE_DEVICES="") if cpu else rung["env_vars"]
        if actual != expected or (not cpu and not llama_cpp.llama_supports_gpu_offload()):
            raise ValueError("environment_or_cuda_unavailable")
        result.update(env_vars=actual, llama_kwargs=kwargs)
        if not cpu:
            sample = telemetry(rung["cuda_device_index"])
            result["gpu_telemetry"].append(sample)
            if sample["free_mb"] < 18000:
                raise ValueError("device_vram_unavailable")
            lease = GpuLease.acquire(
                runtime_dir=os.environ.get(
                    "CARNOT_GPU_LEASE_RUNTIME_DIR", "/tmp/carnot-gpu-leases"
                ),
                task_id=d.TASK,
                device_uuid=sample["uuid"],
                expected_model=work["model"]["model_path"],
                vram_before_mb=sample["used_mb"],
                ttl_s=3400,
            )
            lease.transition("admitted")
            lease.transition("loading")
        model = operation("model_load", lambda: llama_cpp.Llama(**kwargs))
        if (
            model.metadata.get("general.architecture") != "qwen35"
            or int(model.token_eos()) != work["pad_token_id"]
        ):
            raise ValueError("architecture_or_tokenizer_drift")
        if lease is not None:
            sample = telemetry(rung["cuda_device_index"])
            result["gpu_telemetry"].append(sample)
            lease.transition("resident", vram_mb=sample["used_mb"])
            lease.transition("inferencing")
        if kind in ["stress", "pad1024"]:
            unit = work["units"][7]
            tokens = unit["prefix_tokens"] + unit["answer_tokens"][:-1]
            baseline = call(tokens)
            baseline_ref = save(baseline, "canary-baseline")
            repeats = 200 if kind == "stress" else 50
            rows = [dict(repeat_index=0, **compare(baseline, baseline, "canary-0"))]
            for index in range(1, repeats):
                value = call(tokens)
                rows.append(dict(repeat_index=index, **compare(baseline, value, f"glitch-{index}")))
                if (index + 1) % 25 == 0:
                    result["gpu_telemetry"].append(telemetry(rung["cuda_device_index"]))
                    d.progress(f"{rung['rung_id']}_pad{pad}_{index + 1}/{repeats}")
            glitches = [v["repeat_index"] for v in rows if not v["passed"]]
            result["canary"] = dict(
                rung,
                llama_kwargs=kwargs,
                pad_length=pad,
                repeats_run=len(rows),
                glitch_count=len(glitches),
                glitch_indices=glitches,
                max_abs_logit_error=max(v["max_abs_logit_error"] for v in rows),
                baseline=baseline_ref,
                records=rows,
            )
            d.atomic_json(raw / "partial.json", result)
        for i in range(6 if cpu and pad == 256 or kind == "qualification" else 2):
            baseline, tokens = capture(i)
            if kind == "qualification":
                result["repeat_rows"].append(
                    dict(unit_index=i, **compare(baseline, call(tokens), f"repeat-{i}"))
                )
                call(work["units"][(i + 1) % 6]["prefix_tokens"])
                result["cross_rows"].append(
                    dict(unit_index=i, **compare(baseline, call(tokens), f"cross-{i}"))
                )
        if kind in ["qualification", "pad1024"]:
            for i in range(10) if kind == "qualification" else range(6, 10):
                baseline, tokens = capture(i)
                result["pad_rows"].append(
                    dict(
                        unit_index=i,
                        **compare(
                            baseline,
                            call(tokens, 0 if work["pad_token_id"] else 1),
                            f"alternate-pad-{i}",
                        ),
                    )
                )
        if not cpu:
            result["gpu_telemetry"].append(telemetry(rung["cuda_device_index"]))
    except Exception as error:
        result["error"] = type(error).__name__ + ":" + str(error)
        result["oom_count"] = int("memory" in str(error).lower() or "oom" in str(error).lower())
        d.progress("worker_failure_" + result["error"])
    finally:
        d.progress(kind + "_unload_before")
        if model is not None:
            model.close()
        if lease is not None:
            if lease.document["phase"] == "inferencing":
                lease.transition("unloading")
                lease.transition(
                    "validating",
                    vram_mb=telemetry(rung["cuda_device_index"])["used_mb"],
                    exit_code=int(result["error"] is not None),
                    unload_observed=True,
                )
            lease.transition("terminal_blocked" if result["error"] else "terminal_complete")
            result["lease_release"] = lease.release()
            lease.close()
        stop.set()
        thread.join()
        result["current_work_receipt"] = build_current_work_receipt(
            run_id=raw.name,
            owner_pid=os.getpid(),
            events=events,
            inference_substrate="live_GGUF_teacher_forced_logits",
            inference_substrate_details=dict(generated_tokens=0),
            inference_substrate_class="model_load_no_generation",
            execution_venue="isolated_cpu" if cpu else f"host_gpu{rung['cuda_device_index']}",
            started_monotonic_ns=started,
            ended_monotonic_ns=time.monotonic_ns(),
        )
        d.atomic_json(raw / "runtime.json", result)
        d.progress(kind + "_unload_after")
    return result
