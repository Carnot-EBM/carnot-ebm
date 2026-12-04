"""REQ-REPORT-9661-ABLATIONS: isolated frozen forwards, without sampling."""

from __future__ import annotations

import inspect
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from carnot.gpu_lease_phase_journal import GpuLease
from carnot.inference.bfs_pilot_runtime_8918 import gpu_state
from carnot.reporting import logit_runtime_9637 as old
from carnot.reporting import qwen35_parity_diagnosis_9661 as d
from carnot.reporting.current_work_receipt import build_current_work_receipt


def plan(kind: str) -> list[d.Json]:
    """Enumerate both microbatch geometries without duplicate chunk128 conditions."""
    if kind == "cpu":
        return [dict(chunk_size=c, n_ubatch=128, flash_attn=False) for c in (1, 128)]
    return [
        dict(chunk_size=c, n_ubatch=u, flash_attn=f)
        for f in (False, True)
        for c in (1, 2, 16, 64, 128)
        for u in sorted({c, 128})
    ]


def forward(model: Any, value: d.Json, chunk: int, reset: str, binding: Any) -> Any:
    """Collect only preceding-token answer logits after the specified native reset."""
    d.progress(f"forward_before_chunk{chunk}_{reset}")
    model.reset()
    if reset == "legacy":
        model._ctx.kv_cache_clear()
    if reset == "memory_clear":
        binding.llama_memory_clear(binding.llama_get_memory(model._ctx.ctx), True)
    prefix, answer = value["prefix_tokens"], value["answer_tokens"]
    tokens = prefix + answer[:-1]
    last = time.monotonic()
    for start in range(0, len(tokens), chunk):
        model.eval(tokens[start : start + chunk])
        if time.monotonic() - last >= 60:
            d.progress(f"forward_heartbeat_{start}/{len(tokens)}")
            last = time.monotonic()
    z = np.asarray(model.scores[len(prefix) - 1 : len(tokens)], dtype=np.float64).copy()
    if not answer or z.shape[0] != len(answer) or not np.isfinite(z).all():
        raise ValueError("nonfinite_or_incomplete_logits")
    d.progress(f"forward_after_chunk{chunk}_{reset}")
    return z


def worker(work: d.Json, job: d.Json, raw: Path) -> d.Json:
    """Persist every native operation, including failed loads, under a GPU0 lease."""
    import llama_cpp

    started = time.monotonic_ns()
    raw.mkdir(parents=True, exist_ok=True)
    events: list[d.Json] = []
    result: d.Json = dict(records=[], blocker=None, job=job, generated_tokens=0)
    model: Any = None
    lease: Any = None

    def operation(kind: str, fn: Any, *args: Any) -> Any:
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
        try:
            value = fn(*args)
        except Exception:
            events.append(dict(event, state="failed", monotonic_ns=time.monotonic_ns()))
            raise
        events.append(dict(event, state="completed", monotonic_ns=time.monotonic_ns()))
        d.atomic_json(raw / "events.json", dict(events=events))
        d.progress(kind + "_after")
        return value

    try:
        result["binding_sources"] = {
            name: inspect.getsource(fn)
            for name, fn in [
                ("reset", llama_cpp.Llama.reset),
                ("legacy_clear", llama_cpp._internals.LlamaContext.kv_cache_clear),
            ]
        }
        result["native_libraries"] = [
            d.ref(p) for p in sorted(Path(llama_cpp.__file__).parent.rglob("*.so"))
        ]
        result["env_at_import"] = {
            k: os.environ.get(k) for k in ["CUDA_VISIBLE_DEVICES", "GGML_CUDA_DISABLE_GRAPHS"]
        }
        if job["kind"] == "gpu":
            gpu = gpu_state()
            lease = GpuLease.acquire(
                runtime_dir=os.environ.get(
                    "CARNOT_GPU_LEASE_RUNTIME_DIR", "/tmp/carnot-gpu-leases"
                ),
                task_id=d.TASK,
                device_uuid=gpu["uuid"],
                expected_model=work["model"]["model_path"],
                vram_before_mb=gpu["used_mb"],
                ttl_s=3400,
            )
            result["lease"] = lease.owner_receipt()
            lease.transition("admitted")
            lease.transition("loading")
        configurations = job.get("configurations", plan(job["kind"]))
        for index, config in enumerate(configurations):
            kwargs = dict(
                model_path=work["model"]["model_path"],
                n_ctx=2048,
                n_batch=128,
                n_ubatch=config["n_ubatch"],
                flash_attn=config["flash_attn"],
                n_gpu_layers=-1 if job["kind"] == "gpu" else 0,
                main_gpu=0,
                split_mode=llama_cpp.LLAMA_SPLIT_MODE_NONE,
                tensor_split=[1.0],
                logits_all=True,
                embedding=False,
                seed=d.SEED,
                verbose=True,
                n_threads=12,
                n_threads_batch=12,
            )
            model = operation("model_load", lambda: llama_cpp.Llama(**kwargs))
            if lease is not None and index == 0:
                resident = gpu_state()
                if resident["used_mb"] - gpu["used_mb"] < 1000:
                    raise ValueError("missing_gpu_residency")
                result["resident"] = resident
                lease.transition("resident", vram_mb=resident["used_mb"])
                lease.transition("inferencing")
            units = job.get("units", [0, 1] if job["kind"] == "gpu" else [0])

            def capture(unit: int, reset: str, control: str) -> None:
                prepared = old.prepare(model, work["pilot"][unit])
                if (
                    prepared["answer_tokens"] != work["answer_tokens"][unit]
                    or len(prepared["prefix_tokens"]) + len(prepared["answer_tokens"]) - 1
                    != work["expected_tokens"][unit]
                ):
                    raise ValueError("frozen_token_drift")
                z = operation(
                    "forward", forward, model, prepared, config["chunk_size"], reset, llama_cpp
                )
                key = f"{raw.name}_{index}_{unit}_{reset}_{control}"
                path = raw / (key + ".npy")
                np.save(path, z, allow_pickle=False)
                reducer = d.methods.Stream(z.shape[1], len(prepared["prefix_tokens"]))
                for offset in range(0, len(z), 128):
                    stop = min(offset + 128, len(z))
                    reducer.add(
                        z[offset:stop],
                        prepared["answer_tokens"][offset:stop],
                        list(
                            range(
                                len(prepared["prefix_tokens"]) + offset - 1,
                                len(prepared["prefix_tokens"]) + stop - 1,
                            )
                        ),
                    )
                result["records"].append(
                    dict(
                        id=key,
                        unit_index=unit,
                        chunk_size=config["chunk_size"],
                        reset_method=reset,
                        control=control,
                        kind=job["kind"],
                        phase="verification" if job.get("verification") else "ablation",
                        env_vars=job["env_vars"],
                        llama_kwargs=kwargs,
                        statistics=reducer.finish(),
                        logits=d.ref(path),
                        evaluated_tokens=work["expected_tokens"][unit],
                    )
                )
                d.atomic_json(raw / "partial.json", result)

            for unit in units:
                if unit != units[0]:
                    model.close()
                    model = operation("model_load", lambda: llama_cpp.Llama(**kwargs))
                capture(unit, "fresh", "baseline")
                if job["kind"] == "gpu":
                    for reset in ["legacy", "memory_clear"]:
                        capture(unit, reset, "repeat")
                        capture(
                            (unit + 1) % 6 if job.get("verification") else 1 - unit,
                            reset,
                            "contaminant",
                        )
                        capture(unit, reset, "cross_prompt")
            model.close()
            model = None
    except Exception as error:
        result["blocker"] = type(error).__name__ + ":" + str(error)
        d.progress("worker_blocked_" + result["blocker"])
    finally:
        d.progress("worker_cleanup_before")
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
        loaded = any(e["operation"] == "model_load" for e in events)
        result["current_work_receipt"] = build_current_work_receipt(
            run_id=raw.name,
            owner_pid=os.getpid(),
            events=events,
            inference_substrate="frozen_gguf_teacher_forced_forward",
            inference_substrate_details=dict(generated_tokens=0),
            inference_substrate_class="model_load_no_generation" if loaded else "blocked_no_run",
            execution_venue="host_gpu0" if job["kind"] == "gpu" else "host_cpu",
            started_monotonic_ns=started,
            ended_monotonic_ns=time.monotonic_ns(),
        )
        d.atomic_json(raw / "runtime.json", result)
        d.progress("worker_cleanup_after")
    return result
