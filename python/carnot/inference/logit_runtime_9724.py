"""REQ-REPORT-9724: clean serial native workers retain authenticated arrays.

CPU and ablation workers own one model each. Frozen canary and qualification
workers keep the established GPU lease and exact padded-forward discipline.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any
from unittest.mock import patch

import numpy as np

from carnot.inference import logit_runtime_9712 as frozen
from carnot.inference.logit_runtime_9700 import forward_padded
from carnot.reporting import logit_runtime_9724 as d
from carnot.reporting.current_work_receipt import build_current_work_receipt


def worker(work: d.Json, job: d.Json, raw: Path) -> d.Json:
    """Save attempts before model calls and release resources even after native failure."""
    if job["kind"] in ["canary", "qualification"]:
        with patch.object(frozen, "d", d):
            return dict(frozen.worker(work, job, raw))
    import llama_cpp

    raw.mkdir(parents=True, exist_ok=True)
    started = time.monotonic_ns()
    result: d.Json = dict(blocker=None, units=[], records=[], phase_timings_s={}, gpu_telemetry=[])
    events: list[d.Json] = []
    model: Any = None
    lease: Any = None
    stop = threading.Event()
    kind, rung = job["kind"], job["rung"]
    kwargs = dict(rung["llama_kwargs"])
    if kind == "cpu":
        kwargs.update(n_gpu_layers=0, n_batch=256, n_ubatch=256)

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
        began = time.monotonic()
        try:
            value = fn()
        except Exception:
            events.append(dict(event, state="failed", monotonic_ns=time.monotonic_ns()))
            raise
        finally:
            if name == "model_load":
                result["phase_timings_s"]["model_load_s"] = time.monotonic() - began
        events.append(dict(event, state="completed", monotonic_ns=time.monotonic_ns()))
        d.atomic_json(raw / "events.json", dict(events=events))
        d.progress(kind + "_" + name + "_after")
        return value

    try:
        actual = {
            k: os.environ[k]
            for k in os.environ
            if k.startswith(("GGML_CUDA_", "CUDA_")) or k == "CUBLAS_WORKSPACE_CONFIG"
        }
        expected = {"CUDA_VISIBLE_DEVICES": ""} if kind == "cpu" else rung["env_vars"]
        if actual != expected or shutil.disk_usage(raw).free < 2 * 1024**3:
            raise ValueError("environment_or_disk_precondition")
        result.update(env_vars=actual, llama_kwargs=kwargs, cpu_records=[])
        if kind != "cpu":
            sample = frozen.telemetry(0)
            result["gpu_telemetry"].append(sample)
            if sample["free_mb"] < 18000:
                raise ValueError("gpu0_unavailable")
            lease = frozen.GpuLease.acquire(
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
        if model.metadata.get("general.architecture") != "qwen35":
            raise ValueError("architecture_drift")
        if lease is not None:
            sample = frozen.telemetry(0)
            result["gpu_telemetry"].append(sample)
            lease.transition("resident", vram_mb=sample["used_mb"])
            lease.transition("inferencing")
        for i in range(6 if kind == "cpu" else 2):
            d.progress(f"{kind}_unit_{i}_before")
            p = d.prepare(model, work["pilot"][i])
            tokens = p["prefix_tokens"] + p["answer_tokens"][:-1]
            if (
                len(tokens) != work["expected_tokens"][i]
                or p["answer_tokens"] != work["answer_tokens"][i]
            ):
                raise ValueError("pilot_token_drift")
            z = operation("forward", lambda: forward_padded(model, tokens, binding=llama_cpp))
            path = raw / f"{kind}-{i}.npy"
            np.save(path, z, allow_pickle=False)
            ref = d.methods.ref(path)
            result["units"].append(
                dict(unit_id=work["pilot"][i]["unit_id"], prepared=p, baseline=ref)
            )
            result["cpu_records"].append(dict(unit_index=i, logits=ref))
            d.atomic_json(raw / "partial.json", result)
            d.progress(f"{kind}_unit_{i}_after")
    except Exception as error:
        result["blocker"] = type(error).__name__ + ":" + str(error)
        d.progress(kind + "_failed_" + result["blocker"])
    finally:
        d.progress(kind + "_unload_before")
        if model is not None:
            model.close()
        if lease is not None:
            if lease.document["phase"] == "inferencing":
                lease.transition("unloading")
                lease.transition(
                    "validating",
                    vram_mb=frozen.telemetry(0)["used_mb"],
                    exit_code=int(result["blocker"] is not None),
                    unload_observed=True,
                )
            lease.transition("terminal_blocked" if result["blocker"] else "terminal_complete")
            result["lease_release"] = lease.release()
            lease.close()
        stop.set()
        thread.join()
        loaded = any(e["operation"] == "model_load" and e["state"] == "completed" for e in events)
        result["current_work_receipt"] = build_current_work_receipt(
            run_id=raw.name,
            owner_pid=os.getpid(),
            events=events,
            inference_substrate="frozen_gguf_teacher_forced_forward",
            inference_substrate_details=dict(generated_tokens=0),
            inference_substrate_class="model_load_no_generation" if loaded else "blocked_no_run",
            execution_venue="isolated_cpu" if kind == "cpu" else "host_gpu0",
            started_monotonic_ns=started,
            ended_monotonic_ns=time.monotonic_ns(),
        )
        d.atomic_json(raw / "runtime.json", result)
        d.progress(kind + "_unload_after")
    return result
