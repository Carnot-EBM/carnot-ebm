"""REQ-REPORT-9687-CAUSAL: isolate each native kernel mode and its state."""

from __future__ import annotations

import os
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from carnot.gpu_lease_phase_journal import GpuLease
from carnot.inference.bfs_pilot_runtime_8918 import gpu_state
from carnot.reporting import qwen35_single_pass_parity_9687 as d
from carnot.reporting.current_work_receipt import build_current_work_receipt
from carnot.reporting.logit_runtime_9637 import prepare


def telemetry() -> d.Json:
    """Missing monitoring is explicit so an absent sample cannot become zero VRAM."""
    try:
        return dict(status="available", monotonic_s=time.monotonic(), **gpu_state())
    except (OSError, RuntimeError) as error:
        return dict(status="unavailable", reason=str(error))


def forward(model: Any, tokens: list[int], binding: Any, chunk: int = 1024) -> Any:
    """Clear the SSM state before one complete pass; split only the legacy control."""
    d.progress(f"forward_before_tokens{len(tokens)}_chunk{chunk}")
    if not tokens or len(tokens) > 1024:
        raise ValueError("invalid_forward_length")
    model.reset()
    binding.llama_memory_clear(binding.llama_get_memory(model._ctx.ctx), True)
    for start in range(0, len(tokens), chunk):
        model.eval(tokens[start : start + chunk])
    z = np.asarray(model.scores[: len(tokens)], dtype=np.float32).copy()
    if z.shape[0] != len(tokens) or not np.isfinite(z).all():
        raise ValueError("nonfinite_or_incomplete_logits")
    d.progress(f"forward_after_tokens{len(tokens)}_chunk{chunk}")
    return z


def swap_suffix(tokens: list[int], cutoff: int, donor: list[int]) -> list[int]:
    """Preserve the batch length while replacing every future token deterministically."""
    if not 0 < cutoff < len(tokens) or len(set(donor)) < 2:
        raise ValueError("invalid_suffix_swap")
    return tokens[:cutoff] + [
        next(t for t in donor[i % len(donor) :] + donor[: i % len(donor)] if t != token)
        for i, token in enumerate(tokens[cutoff:])
    ]


def worker(work: d.Json, job: d.Json, raw: Path) -> d.Json:
    """Own exactly one model, persist real calls, and release GPU0 after unloading."""
    import llama_cpp

    raw.mkdir(parents=True, exist_ok=True)
    started = time.monotonic_ns()
    events: list[d.Json] = []
    samples: list[d.Json] = []
    stop = threading.Event()
    model: Any = None
    lease: Any = None
    result: d.Json = dict(
        job=job,
        records=[],
        error=None,
        phase_timings_s=dict(model_load_s=0.0, inference_s=0.0, comparison_s=0.0),
    )

    def monitor() -> None:
        last = time.monotonic()
        while not stop.is_set():
            if job["kind"] == "gpu":
                samples.append(telemetry())
            if time.monotonic() - last >= 60:
                d.progress("native_heartbeat_" + job["kernel_mode"])
                last = time.monotonic()
            stop.wait(1)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()

    def operation(kind: str, fn: Any, *args: Any) -> Any:
        event = dict(
            call_id=str(len(events) + 1),
            operation=kind,
            scope="current",
            transport="owned_runtime",
            run_id=raw.name,
            owner_pid=os.getpid(),
        )
        events.append(dict(event, state="attempted", monotonic_ns=time.monotonic_ns()))
        d.atomic_json(raw / "events.json", dict(events=events))
        d.progress(kind + "_before_" + job["kernel_mode"])
        began = time.monotonic()
        try:
            value = fn(*args)
        except Exception:
            events.append(dict(event, state="failed", monotonic_ns=time.monotonic_ns()))
            raise
        finally:
            key = "model_load_s" if kind == "model_load" else "inference_s"
            result["phase_timings_s"][key] += time.monotonic() - began
        events.append(dict(event, state="completed", monotonic_ns=time.monotonic_ns()))
        d.atomic_json(raw / "events.json", dict(events=events))
        d.progress(kind + "_after_" + job["kernel_mode"])
        return value

    try:
        gpu = job["kind"] == "gpu"
        if gpu:
            before = gpu_state()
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
        kwargs = dict(
            model_path=work["model"]["model_path"],
            n_ctx=2048,
            n_batch=1024,
            n_ubatch=1024,
            flash_attn=False,
            logits_all=True,
            embedding=False,
            n_gpu_layers=-1 if gpu else 0,
            main_gpu=0,
            split_mode=llama_cpp.LLAMA_SPLIT_MODE_NONE,
            tensor_split=[1.0],
            seed=d.SEED,
            verbose=True,
            n_threads=12,
            n_threads_batch=12,
        )
        result["llama_kwargs"] = kwargs
        result["env_at_import"] = {k: os.environ.get(k) for k in d.ENV_KEYS}
        model = operation("model_load", lambda: llama_cpp.Llama(**kwargs))
        result["architecture"] = getattr(model, "metadata", {}).get("general.architecture")
        if lease is not None:
            lease.transition("resident", vram_mb=gpu_state()["used_mb"])
            lease.transition("inferencing")
        if result["architecture"] != "qwen35":
            raise ValueError("architecture_drift")

        def capture(unit: int, control: str, cutoff: int | None = None, chunk: int = 1024) -> None:
            prepared = prepare(model, work["pilot"][unit])
            tokens = prepared["prefix_tokens"] + prepared["answer_tokens"][:-1]
            if (
                len(tokens) != work["expected_tokens"][unit]
                or prepared["answer_tokens"] != work["answer_tokens"][unit]
            ):
                raise ValueError("frozen_token_drift")
            evaluated = tokens[:cutoff]
            if control == "same_length_swap":
                donor = prepare(model, work["pilot"][(unit + 1) % 6])
                evaluated = swap_suffix(
                    tokens, int(cutoff), donor["prefix_tokens"] + donor["answer_tokens"]
                )
            z = operation("forward", forward, model, evaluated, llama_cpp, chunk)
            if control == "contaminant":
                return
            key = f"{job['kernel_mode']}_{unit}_{control}"
            path = raw / (key + ".npy")
            np.save(path, z, allow_pickle=False)
            result["records"].append(
                dict(
                    id=key,
                    kernel_mode=job["kernel_mode"],
                    kind=job["kind"],
                    unit_index=unit,
                    control=control,
                    cutoff=cutoff,
                    chunk_size=chunk,
                    reset_method="memory_clear",
                    prefix_length=len(prepared["prefix_tokens"]),
                    tokens=evaluated,
                    answer_tokens=prepared["answer_tokens"],
                    logits=d.ref(path),
                    env_vars=job["env_vars"],
                    llama_kwargs=kwargs,
                )
            )
            d.atomic_json(raw / "partial.json", result)

        if job.get("envelope"):
            prepared = prepare(model, work["pilot"][5])
            pool = prepared["prefix_tokens"] + prepared["answer_tokens"]
            tokens = (pool * (1025 // len(pool) + 1))[:1025]
            z = operation("forward", forward, model, tokens[:1024], llama_cpp)
            path = raw / "envelope.npy"
            np.save(path, z, allow_pickle=False)
            began = time.monotonic()
            stats = d.statistics(z[256:], tokens[257:])
            result["phase_timings_s"]["comparison_s"] += time.monotonic() - began
            samples.append(telemetry())
            available = [s for s in samples if s["status"] == "available"]
            result["envelope"] = dict(
                passed=stats["status"] == "completed",
                finite_float64_reductions=True,
                oom_count=0,
                evaluated_tokens=1024,
                eval_calls=1,
                kernel_mode=job["kernel_mode"],
                token_sequence=tokens[:1024],
                logits=d.ref(path),
                statistics=stats,
                reduction_token_ids=tokens[257:],
                peak_vram_used_mb=max((s["used_mb"] for s in available), default=None),
                remaining_headroom_mb=min((s["free_mb"] for s in available), default=None),
                measurement="sampled_nvidia_smi_process_lifetime",
            )
        else:
            for unit in range(6) if gpu else [0, 1]:
                capture(unit, "baseline")
                if gpu:
                    capture(unit, "repeat")
                    capture((unit + 1) % 6, "contaminant")
                    capture(unit, "cross_prompt")
            if gpu:
                for unit, cutoff in [(1, 64), (4, 128), (5, 128)]:
                    capture(unit, "prefix", cutoff)
                    capture(unit, "same_length_swap", cutoff)
                capture(4, "legacy_chunk128", chunk=128)
    except Exception as error:
        result["error"] = type(error).__name__ + ":" + str(error)
        d.progress("native_failure_" + result["error"])
    finally:
        d.progress("unload_before_" + job["kernel_mode"])
        if model is not None:
            model.close()
        if lease is not None:
            if lease.document["phase"] == "inferencing":
                lease.transition("unloading")
                lease.transition(
                    "validating",
                    vram_mb=gpu_state()["used_mb"],
                    exit_code=int(result["error"] is not None),
                    unload_observed=True,
                )
            lease.transition("terminal_blocked" if result["error"] else "terminal_complete")
            result["lease_release"] = lease.release()
            lease.close()
        stop.set()
        thread.join()
        result["gpu_telemetry"] = dict(
            status="available" if samples else "unavailable", samples=samples
        )
        loaded = any(e["operation"] == "model_load" and e["state"] == "completed" for e in events)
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
        d.progress("unload_after_" + job["kernel_mode"])
    return result
