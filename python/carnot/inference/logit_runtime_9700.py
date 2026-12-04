"""REQ-REPORT-9700-NUMERICS: clear state and keep GPU and CPU residency serial.

The V819 resource and lease supervisor is reused without changing its source.
The fresh CPU reference starts only after that supervisor has unloaded GPU0.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time
from typing import Any
from unittest.mock import patch

import numpy as np

from carnot.inference import logit_runtime_9689 as supervisor
from carnot.inference.qwen35_single_pass_parity_9687 import forward as cap_forward
from carnot.reporting import logit_runtime_9700 as d
from carnot.reporting.current_work_receipt import build_current_work_receipt

GpuLease, preflight, gpu_state, telemetry = (
    supervisor.GpuLease,
    supervisor.preflight,
    supervisor.gpu_state,
    supervisor.telemetry,
)
shutil = supervisor.shutil


def forward_padded(
    model: Any,
    tokens: list[int],
    pad_length: int = 256,
    pad_token_id: int | None = None,
    *,
    binding: Any = None,
) -> Any:
    """Evaluate one constant batch after clearing both Python and native state."""
    if not 1 <= len(tokens) <= pad_length:
        raise ValueError("invalid_padded_length")
    if binding is None:
        import llama_cpp as binding
    pad = int(model.token_eos()) if pad_token_id is None else int(pad_token_id)
    model.reset()
    binding.llama_memory_clear(binding.llama_get_memory(model._ctx.ctx), True)
    model.eval(tokens + [pad] * (pad_length - len(tokens)))
    z = np.asarray(model.scores[: len(tokens)], dtype=np.float32).copy()
    if z.shape != (len(tokens), model.n_vocab()) or not np.isfinite(z).all():
        raise ValueError("nonfinite_or_incomplete_logits")
    return z


def forward(model: Any, tokens: list[int], binding: Any) -> Any:
    """Keep the cap forward distinct from the 256-token panel qualification."""
    if len(tokens) == 1024:
        return cap_forward(model, tokens, binding)
    return forward_padded(model, tokens, binding=binding)


def cpu_reference(work: d.Json, result: d.Json, raw: Path) -> None:
    """Measure new padded CPU arrays and retain historical unpadded diagnostics."""
    import llama_cpp

    model: Any = None
    stop = threading.Event()

    def heartbeat() -> None:
        while not stop.wait(60):
            d.progress("cpu_reference_heartbeat")

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    events = json.loads((raw / "events.json").read_bytes())["events"]
    started = result["current_work_receipt"]["started_monotonic_ns"]

    def operation(kind: str, fn: Any) -> Any:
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
        d.progress("cpu_" + kind + "_before")
        try:
            value = fn()
        except Exception:
            events.append(dict(event, state="failed", monotonic_ns=time.monotonic_ns()))
            raise
        events.append(dict(event, state="completed", monotonic_ns=time.monotonic_ns()))
        d.progress("cpu_" + kind + "_after")
        return value

    try:
        kwargs = dict(
            work["recommended_runtime_config"]["llama_kwargs"],
            n_gpu_layers=0,
            n_batch=256,
            n_ubatch=256,
        )
        result["cpu_llama_kwargs"] = kwargs
        model = operation("model_load", lambda: llama_cpp.Llama(**kwargs))
        refs = []
        for index in [0, 1]:
            unit = result["units"][index]
            p = unit["prepared"]
            tokens = p["prefix_tokens"] + p["answer_tokens"][:-1]
            z = operation("forward", lambda: forward_padded(model, tokens, binding=llama_cpp))
            path = raw / f"cpu-{index}.npy"
            np.save(path, z, allow_pickle=False)
            refs.append(dict(unit_index=index, logits=d.methods.ref(path)))
        result["cpu_records"] = refs
        result["cpu_reference_rows"] = reduce_cpu(work, result)
    finally:
        if model is not None:
            d.progress("cpu_unload_before")
            model.close()
            d.progress("cpu_unload_after")
        stop.set()
        thread.join()
        d.atomic_json(raw / "events.json", dict(events=events))
        result["current_work_receipt"] = build_current_work_receipt(
            run_id=raw.name,
            owner_pid=os.getpid(),
            events=events,
            inference_substrate="frozen_gguf_teacher_forced_forward",
            inference_substrate_details=dict(generated_tokens=0),
            inference_substrate_class="model_load_no_generation",
            execution_venue="host_gpu0_then_cpu",
            started_monotonic_ns=started,
            ended_monotonic_ns=time.monotonic_ns(),
        )


def reduce_cpu(work: d.Json, result: d.Json) -> list[d.Json]:
    """Reconstruct fresh alignment separately from the diagnostic old reference."""
    rows = []
    for record in result.get("cpu_records", []):
        index = record["unit_index"]
        unit = result["units"][index]
        p = len(unit["prepared"]["prefix_tokens"]) - 1
        answer = unit["prepared"]["answer_tokens"]
        gpu, cpu = d.load(unit["baseline"])[p:], d.load(record["logits"])[p:]
        measured = d.metrics(gpu, cpu, answer)
        old = next(r for r in work["unpadded_cpu_references"] if r["unit_index"] == index)
        diagnostic = d.metrics(gpu, d.load(old["logits"])[p:], answer)
        rows.append(
            dict(
                measured,
                unit_index=index,
                unit_id=unit["unit_id"],
                pad_length=256,
                cpu_llama_kwargs=result["cpu_llama_kwargs"],
                passed=d.cpu_aligned(measured),
                unpadded_exp9687_diagnostic=diagnostic,
            )
        )
    return rows


def worker(work: d.Json, raw: Path) -> d.Json:
    """Reuse GPU0 lease discipline and preserve a live null if CPU work fails."""
    budget_started: float | None = None
    exercise = d.exercise

    def measured_exercise(*args: Any) -> d.Json:
        nonlocal budget_started
        measured = exercise(*args)
        budget_started = time.monotonic()
        d.progress("shard_budget_before")
        return measured

    # The inherited supervisor receives only V820 reducers and native dispatch.
    with (
        patch.object(supervisor, "d", d),
        patch.object(supervisor, "forward", forward),
        patch.object(supervisor, "preflight", preflight),
        patch.object(supervisor, "gpu_state", gpu_state),
        patch.object(supervisor, "telemetry", telemetry),
        patch.object(d, "exercise", measured_exercise),
    ):
        result = supervisor.worker(work, raw)
    timings = result.setdefault("phase_timings_s", {})
    timings["model_load_s"] = result.get("load_s", 0.0)
    timings["shard_budget_s"] = 0.0 if budget_started is None else time.monotonic() - budget_started
    d.progress("shard_budget_after")
    began = time.monotonic()
    if result.get("blocker") is None:
        try:
            cpu_reference(work, result, raw)
        except Exception as error:
            result["blocker"] = "cpu_reference:" + type(error).__name__ + ":" + str(error)
            d.progress(result["blocker"])
    timings["cpu_reference_s"] = time.monotonic() - began
    result["concurrent_model_count"] = 1
    result["runtime_ok"] = d.runtime_valid(work, result)
    d.atomic_json(raw / "runtime.json", result)
    return result
