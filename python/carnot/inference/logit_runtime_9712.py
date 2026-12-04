"""REQ-REPORT-9712-NUMERICS: one serial model per clean native worker process."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Any

import numpy as np

from carnot.gpu_lease_phase_journal import GpuLease
from carnot.inference.logit_runtime_9700 import forward_padded, reduce_cpu
from carnot.inference.qwen35_single_pass_parity_9687 import forward
from carnot.reporting import logit_runtime_9712 as d
from carnot.reporting.current_work_receipt import build_current_work_receipt


def telemetry(device: int) -> d.Json:
    """Identify the physical device even when CUDA remaps GPU1 to logical GPU0."""
    fields = ["index", "uuid", "used_mb", "free_mb"]
    data = (
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(device),
                "--query-gpu=index,uuid,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=15,
        )
        .strip()
        .split(", ")
    )
    return dict(
        status="available",
        monotonic_s=time.monotonic(),
        **{
            key: value if key == "uuid" else int(value)
            for key, value in zip(fields, data, strict=True)
        },
    )


def worker(work: d.Json, job: d.Json, raw: Path) -> d.Json:
    """Persist native attempts and close the model before releasing its hardware lease."""
    import llama_cpp

    raw.mkdir(parents=True, exist_ok=True)
    started = time.monotonic_ns()
    result: d.Json = dict(
        blocker=None,
        units=[],
        records=[],
        rows=[],
        boundary_rows=[],
        shard_budget_rows=[],
        phase_timings_s={},
        gpu_telemetry=[],
    )
    events: list[d.Json] = []
    model: Any = None
    lease: Any = None
    stop = threading.Event()
    kind = job["kind"]
    rung = job["rung"]
    kwargs = dict(rung["llama_kwargs"])
    if kind == "cpu":
        kwargs.update(n_gpu_layers=0, n_batch=256, n_ubatch=256)
    samples = result["gpu_telemetry"]

    def monitor() -> None:
        while not stop.wait(60):
            d.progress(kind + "_native_heartbeat")

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()

    def operation(name: str, fn: Any, *args: Any) -> Any:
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
            value = fn(*args)
        except Exception:
            events.append(dict(event, state="failed", monotonic_ns=time.monotonic_ns()))
            raise
        finally:
            if name == "model_load":
                result["phase_timings_s"]["model_load_s"] = (
                    result["phase_timings_s"].get("model_load_s", 0.0) + time.monotonic() - began
                )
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
        if actual != expected:
            raise ValueError("worker_environment_drift")
        result.update(env_vars=actual, llama_kwargs=kwargs)
        if kind != "cpu":
            samples.append(telemetry(rung["cuda_device_index"]))
            before = samples[-1]
            if before["free_mb"] < 18000 or shutil.disk_usage(raw).free < 2 * 1024**3:
                raise ValueError("resource_precondition")
            lease = GpuLease.acquire(
                runtime_dir=os.environ.get(
                    "CARNOT_GPU_LEASE_RUNTIME_DIR", "/tmp/carnot-gpu-leases"
                ),
                task_id=d.TASK,
                device_uuid=before["uuid"],
                expected_model=work["model"]["model_path"],
                vram_before_mb=before["used_mb"],
                ttl_s=3400,
            )
            result["lease"] = lease.owner_receipt()
            lease.transition("admitted")
            lease.transition("loading")
        model = operation("model_load", lambda: llama_cpp.Llama(**kwargs))
        if model.metadata.get("general.architecture") != "qwen35":
            raise ValueError("architecture_drift")
        if lease is not None:
            samples.append(telemetry(rung["cuda_device_index"]))
            lease.transition("resident", vram_mb=samples[-1]["used_mb"])
            lease.transition("inferencing")
            stderr = Path(os.readlink("/proc/self/fd/2")).read_text(errors="replace")
            result["offload_layers"] = [
                list(v) for v in re.findall(r"offloaded (\d+)/(\d+) layers", stderr)
            ]
            if result["offload_layers"][-1:] != [["66", "66"]]:
                raise ValueError("gpu_offload_failed")
        if kind == "canary":
            p = d.prepare(model, work["pilot"][0])
            tokens = p["prefix_tokens"] + (p["answer_tokens"] * 130)[:126]
            if len(tokens) != work["expected_tokens"][0] - len(p["answer_tokens"]) + 127:
                raise ValueError("boundary_token_drift")
            refs = []
            for i in range(20):
                d.progress(f"canary_repeat_{i + 1}/20_before")
                z = operation("forward", forward_padded, model, tokens, 256)
                path = raw / f"repeat-{i}.npy"
                np.save(path, z, allow_pickle=False)
                refs.append(d.methods.ref(path))
                result["canary_records"] = list(refs)
                d.atomic_json(raw / "partial.json", result)
                d.progress(f"canary_repeat_{i + 1}/20_after")
            result["canary"] = d.reduce_canary(rung, refs)
        elif kind == "cpu":
            result.update(units=job["units"], cpu_llama_kwargs=kwargs, cpu_records=[])
            for i in [0, 1]:
                p = result["units"][i]["prepared"]
                z = operation(
                    "forward", forward_padded, model, p["prefix_tokens"] + p["answer_tokens"][:-1]
                )
                path = raw / f"cpu-{i}.npy"
                np.save(path, z, allow_pickle=False)
                result["cpu_records"].append(dict(unit_index=i, logits=d.methods.ref(path)))
            result["cpu_reference_rows"] = reduce_cpu(work, result)
        else:

            def call(tokens: list[int]) -> Any:
                nonlocal model
                if len(tokens) == 1024 and kwargs["n_batch"] == 256:
                    d.progress("cap_batch1024_reload_before")
                    model.close()
                    model = None
                    model = operation(
                        "model_load",
                        lambda: llama_cpp.Llama(**dict(kwargs, n_batch=1024, n_ubatch=1024)),
                    )
                    d.progress("cap_batch1024_reload_after")
                value = operation("forward", forward, model, tokens, llama_cpp)
                samples.append(telemetry(rung["cuda_device_index"]))
                return value

            measured = d.exercise(model, work, raw, call)
            measured["phase_timings_s"].update(result["phase_timings_s"])
            result.update(measured)
            began = time.monotonic()
            d.progress("shard_budget_before")
            lengths = []
            for i, row in enumerate(work["roster"]):
                if i % 100 == 0:
                    d.progress(f"shard_lengths_{i}/900")
                p = d.prepare(model, row)
                lengths.append(
                    dict(
                        unit_id=row["unit_id"],
                        qid=row["qid"],
                        sibling=row["sibling"],
                        total_tokens=len(p["prefix_tokens"]) + len(p["answer_tokens"]) - 1,
                    )
                )
            d.atomic_json(raw / "lengths.json", lengths)
            result["length_reference"] = d.methods.ref(raw / "lengths.json")
            headroom = min(s["free_mb"] for s in samples) * 1024**2
            rows = [*result["rows"], *result["boundary_rows"]]
            cost = dict(
                load_s=result["phase_timings_s"].get("model_load_s", 0),
                worst_token_s=max((r["forward_s"] + r["reduction_s"]) / 256 for r in rows),
                serialization_s=max(r["serialization_s"] for r in rows),
                checkpoint_s=max(r["checkpoint_s"] for r in rows),
                bytes_per_answer=max(r["storage_bytes"] / len(r["token_ids"]) * 768 for r in rows),
                memory_headroom_bytes=headroom,
                free_disk_bytes=shutil.disk_usage(raw).free,
            )
            result.update(cost=cost, shard_budget_rows=d.budgets(lengths, cost))
            result["envelope"].update(
                remaining_headroom_bytes=headroom,
                peak_vram_used_mb=max(s["used_mb"] for s in samples),
                llama_kwargs=dict(kwargs, n_batch=1024, n_ubatch=1024),
            )
            result["phase_timings_s"]["shard_budget_s"] = time.monotonic() - began
            d.progress("shard_budget_after")
    except Exception as error:
        result["blocker"] = type(error).__name__ + ":" + str(error)
        d.progress("worker_failed_" + result["blocker"])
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
            execution_venue="isolated_cpu"
            if kind == "cpu"
            else f"host_gpu{rung['cuda_device_index']}",
            started_monotonic_ns=started,
            ended_monotonic_ns=time.monotonic_ns(),
        )
        d.atomic_json(raw / "runtime.json", result)
        d.progress(kind + "_unload_after")
    return result
