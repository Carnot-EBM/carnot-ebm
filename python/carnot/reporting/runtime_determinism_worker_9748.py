"""REQ-REPORT-9748-ALIGNMENT: isolate each native model and clear memory per pass.

A child process owns a single lease and model, so changing CUDA environment
variables never reuses an already initialized native backend.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np

from carnot.gpu_lease_phase_journal import GpuLease
from carnot.reporting import runtime_determinism_9748 as d
from carnot.reporting.current_work_receipt import build_current_work_receipt


def telemetry(device: int) -> d.Json:
    values = (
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
        .split(",")
    )
    return dict(
        monotonic_s=time.monotonic(),
        index=int(values[0]),
        uuid=values[1].strip(),
        used_mb=int(values[2]),
        free_mb=int(values[3]),
    )


def forward(model: Any, tokens: list[int], pad: int, pad_id: int, binding: Any) -> Any:
    """Reset Python counters and native recurrent memory before every independent pass."""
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
    """Journal actual attempts, retain exact evidence, and unload before releasing the lease."""
    import llama_cpp

    raw.mkdir(parents=True, exist_ok=True)
    started = time.monotonic_ns()
    result: d.Json = dict(
        error=None,
        records=[],
        pad_rows=[],
        gpu_telemetry=[],
        phase_timings_s={},
        oom_count=0,
        consensus_calls=[],
    )
    events: list[d.Json] = []
    model: Any = None
    lease: Any = None
    kind, rung, pad = job["kind"], job["rung"], job["pad_length"]
    cpu = kind == "cpu"
    kwargs = dict(rung["llama_kwargs"], n_batch=pad, n_ubatch=pad, n_ctx=2048)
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
        d.atomic_json(raw / "events.json", dict(events=events))
        d.progress(kind + "_" + name + "_before")
        phase, state = time.monotonic(), "failed"
        try:
            value = fn()
            state = "completed"
            return value
        finally:
            events.append(dict(event, state=state, monotonic_ns=time.monotonic_ns()))
            times = result["phase_timings_s"]
            times[name] = times.get(name, 0.0) + time.monotonic() - phase
            d.atomic_json(raw / "events.json", dict(events=events))
            d.progress(kind + "_" + name + "_after")

    def call(tokens: list[int], pad_id: int | None = None) -> Any:
        fn = lambda: operation(
            "forward",
            lambda: forward(
                model, tokens, pad, work["pad_token_id"] if pad_id is None else pad_id, llama_cpp
            ),
        )
        if not cpu and job.get("execution_mode") == "consensus_3of7":
            z, receipt = d.consensus(fn)
            result["consensus_calls"].append(receipt)
            return z
        return fn()

    def save(z: Any, name: str) -> d.Json:
        path = raw / (name + ".npy")
        np.save(path, z, allow_pickle=False)
        return d.ref(path)

    def capture(i: int) -> tuple[Any, list[int]]:
        unit = work["units"][i]
        tokens = unit["prefix_tokens"] + unit["answer_tokens"][:-1]
        z = call(tokens)
        result["records"].append(
            dict(
                unit_index=i,
                unit_id=unit["unit_id"],
                logits=save(z, f"unit-{i}"),
                vector_sha256=d.vector_hash(z),
            )
        )
        return z, tokens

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
            sample = telemetry(1)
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
            sample = telemetry(1)
            result["gpu_telemetry"].append(sample)
            lease.transition("resident", vram_mb=sample["used_mb"])
            lease.transition("inferencing")
        if kind in ["stress", "consensus", "pad1024"]:
            unit = work["units"][7]
            tokens = unit["prefix_tokens"] + unit["answer_tokens"][:-1]
            repeats = dict(stress=200, consensus=100, pad1024=30)[kind]
            hashes, vectors = [], {}
            for index in range(repeats):
                z = call(tokens)
                digest = d.vector_hash(z)
                hashes.append(digest)
                if digest not in vectors:
                    vectors[digest] = save(z, f"canary-distinct-{len(vectors)}")
                if (index + 1) % 20 == 0:
                    result["gpu_telemetry"].append(telemetry(1))
                    d.progress(f"{kind}_pad{pad}_{index + 1}/{repeats}")
            row = d.majority(hashes)
            canonical = row["canonical_sha256"]
            evidence = raw / "canary-vectors.json"
            d.atomic_json(evidence, dict(raw_hashes=hashes, vectors=vectors))
            row.update(canonical_vector=vectors[canonical], evidence=d.ref(evidence))
            if kind == "consensus":
                row["canonical_match"] = all(h == job["canonical_sha256"] for h in hashes)
            result["canary"] = row
            d.atomic_json(raw / "partial.json", result)
        indices = list(range(6 if kind in ["qualification", "cross"] or cpu and pad == 256 else 2))
        if kind in ["cross", "pad1024"]:
            indices.append(7)
        for i in indices:
            baseline, tokens = capture(i)
            if kind == "qualification" or kind == "pad1024":
                alternate = 0 if work["pad_token_id"] else 1
                result["pad_rows"].append(
                    dict(
                        unit_index=i,
                        pad_a=work["pad_token_id"],
                        pad_b=alternate,
                        **d.exact(baseline, call(tokens, alternate)),
                    )
                )
        if not cpu:
            result["gpu_telemetry"].append(telemetry(1))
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
                    vram_mb=telemetry(1)["used_mb"],
                    exit_code=int(result["error"] is not None),
                    unload_observed=True,
                )
            lease.transition("terminal_blocked" if result["error"] else "terminal_complete")
            result["lease_release"] = lease.release()
            lease.close()
        result["consensus_telemetry"] = d.consensus_summary(result["consensus_calls"])
        calls_path = raw / "consensus-calls.json"
        d.atomic_json(calls_path, dict(calls=result.pop("consensus_calls")))
        result["consensus_calls_reference"] = d.ref(calls_path)
        result["current_work_receipt"] = build_current_work_receipt(
            run_id=raw.name,
            owner_pid=os.getpid(),
            events=events,
            inference_substrate="live_GGUF_teacher_forced_logits",
            inference_substrate_details=dict(generated_tokens=0),
            inference_substrate_class="model_load_no_generation",
            execution_venue="isolated_cpu" if cpu else "host_gpu1",
            started_monotonic_ns=started,
            ended_monotonic_ns=time.monotonic_ns(),
        )
        d.atomic_json(raw / "runtime.json", result)
        d.progress(kind + "_unload_after")
    return result
