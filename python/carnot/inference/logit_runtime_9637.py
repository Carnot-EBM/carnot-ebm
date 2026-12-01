"""REQ-REPORT-9637-RUNTIME: isolate native work on leased GPU0, with no sampler."""

from __future__ import annotations

import os
from pathlib import Path
import re
import resource
import shutil
import time
from typing import Any
from unittest.mock import patch

import numpy as np

from carnot.gpu_lease_phase_journal import GpuLease, LeaseError
from carnot.inference.bfs_pilot_runtime_8918 import gpu_state, preflight
from carnot.inference.gguf_metadata import build_gguf_admission_record
from carnot.reporting import logit_runtime_9637 as d
from carnot.reporting.current_work_receipt import build_current_work_receipt


def worker(work: d.Json, raw: Path) -> d.Json:
    """Keep failed loads as attempts and persist absence without invented pilot costs."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    started = time.monotonic_ns()
    events: list[d.Json] = []
    result: d.Json = dict(
        rows=[],
        shard_budget_rows=[],
        runtime_reference={},
        preconditions_checked=[],
        gate_check_summary=[],
        blocker=None,
        generated_tokens=0,
    )
    model: Any = None
    lease: Any = None
    stage = "resources"

    def operation(kind: str, fn: Any, *args: Any) -> Any:
        call_id = str(len(events))
        event = dict(
            call_id=call_id,
            operation=kind,
            scope="current",
            transport="owned_runtime",
            run_id=raw.name,
            owner_pid=os.getpid(),
        )
        events.append(dict(event, state="attempted", monotonic_ns=time.monotonic_ns()))
        d.atomic_json(raw / "events.json", events)
        d.progress(kind + "_before")
        try:
            value = fn(*args)
        except (OSError, ValueError, RuntimeError, TimeoutError):
            events.append(dict(event, state="failed", monotonic_ns=time.monotonic_ns()))
            raise
        events.append(dict(event, state="completed", monotonic_ns=time.monotonic_ns()))
        d.atomic_json(raw / "events.json", events)
        d.progress(kind + "_after")
        return value

    try:
        import llama_cpp

        free = shutil.disk_usage(raw).free
        limit = resource.getrlimit(resource.RLIMIT_AS)[0]
        resources = dict(
            cpu_count=os.cpu_count(),
            address_space_limit=limit,
            free_disk_bytes=free,
            numpy_float64_bytes=np.dtype("float64").itemsize,
            meminfo=Path("/proc/meminfo").read_text(),
            process_limits=Path("/proc/self/limits").read_text(),
        )
        result["preconditions_checked"].append(
            dict(resource="cpu_memory_disk_imports", available=True, receipt=resources)
        )
        if free < 2 * 1024**3 or (limit != -1 and limit < 8 * 1024**3):
            raise ValueError("disk_or_address_space")
        stage = "cached_gpu0_runtime"
        pre = preflight(raw)
        spec, gpu = pre["model"], pre["gpu"]
        admission = build_gguf_admission_record(
            spec["model_path"],
            repository_id=d.MODEL_SPECS[0]["hf_id"],
            trusted_sha256=spec["sha256"],
            expected_architectures={"qwen35"},
        )
        meta = admission["content_metadata"]
        reference = dict(
            model=spec,
            admission=admission,
            native_libraries=[
                d.methods.ref(p) for p in sorted(Path(llama_cpp.__file__).parent.rglob("*.so"))
            ],
            tokenizer=meta["tokenizer_metadata"],
            prefix_bytes_hex=d.methods.protocol()["prefix_bytes_hex"],
            pilot=work["pilot"],
            protocol_hash=d.canonical_hash(work["protocol"]),
        )
        result["runtime_reference"] = reference
        if (
            not admission["admitted"]
            or meta["quantization"] != "Q4_K_M"
            or not reference["native_libraries"]
        ):
            raise ValueError("gguf_or_build_admission")
        if (
            spec["hf_id"] != d.MODEL_SPECS[0]["hf_id"]
            or not meta["tokenizer_metadata"]["token_count"]
        ):
            raise ValueError("model_or_embedded_tokenizer")
        result["preconditions_checked"].append(dict(resource=stage, available=True, receipt=pre))
        stage = "gpu0_lease"
        lease = GpuLease.acquire(
            runtime_dir=os.environ.get("CARNOT_GPU_LEASE_RUNTIME_DIR", "/tmp/carnot-gpu-leases"),
            task_id=d.TASK,
            device_uuid=gpu["uuid"],
            expected_model=spec["model_path"],
            vram_before_mb=gpu["used_mb"],
            ttl_s=3400,
        )
        result["lease"] = lease.owner_receipt()
        before = gpu_state()
        if before["index"] != 0 or before["uuid"] != gpu["uuid"] or before["free_mb"] < 20000:
            raise ValueError("gpu0_memory_or_identity")
        lease.transition("admitted")
        lease.transition("loading")
        stage = "model_load"
        began = time.monotonic()
        model = operation(
            "model_load",
            lambda: llama_cpp.Llama(
                model_path=spec["model_path"],
                n_ctx=2048,
                n_batch=128,
                n_ubatch=128,
                n_gpu_layers=-1,
                main_gpu=0,
                split_mode=llama_cpp.LLAMA_SPLIT_MODE_NONE,
                tensor_split=[1.0],
                logits_all=True,
                embedding=False,
                seed=d.SEED,
                verbose=True,
            ),
        )
        load_s = time.monotonic() - began
        stage = "cuda_offload_health"
        resident = gpu_state()
        stderr = Path(os.readlink("/proc/self/fd/2")).read_text(errors="replace")
        layers = re.findall(r"offloaded (\d+)/(\d+) layers", stderr)
        result.update(memory_before=before, memory_resident=resident, offload_layers=layers)
        if (
            not layers
            or int(layers[-1][0]) <= 0
            or layers[-1][0] != layers[-1][1]
            or resident["used_mb"] - before["used_mb"] < 1000
        ):
            raise ValueError("actual_cuda_offload_missing")
        lease.transition("resident", vram_mb=resident["used_mb"])
        lease.transition("inferencing")
        stage = "pilot_forwards"
        original = d.forward
        with patch.object(d, "forward", lambda *args: operation("forward", original, *args)):
            result["rows"] = d.exercise(model, work["pilot"], raw)
        controls = []
        prepared = d.prepare(model, work["pilot"][0])
        for count in (1, 127, 128, 129):
            value = dict(prepared, answer_tokens=[prepared["answer_tokens"][0]] * count)
            a = operation("forward", original, model, value, 1)
            b = operation("forward", original, model, value, 128)
            c = operation("forward", original, model, value, 128)
            controls.append(
                dict(
                    answer_tokens=count,
                    parity=bool(np.allclose(a["logits"], b["logits"], atol=1e-5, rtol=1e-4)),
                    context_reset=bool(np.array_equal(b["logits"], c["logits"])),
                    first_answer_position=b["statistics"]["token_statistics"][0][
                        "prediction_position"
                    ],
                )
            )
            d.progress(f"control_after_{count}")
        result["runtime_reference"]["boundary_controls"] = controls
        lengths = []
        for index, row in enumerate(work["roster"]):
            if index % 100 == 0:
                d.progress(f"lengths_{index}/900")
            tokens = d.prepare(model, row)
            lengths.append(
                dict(
                    unit_id=row["unit_id"],
                    qid=row["qid"],
                    sibling=row["sibling"],
                    total_tokens=len(tokens["prefix_tokens"]) + len(tokens["answer_tokens"]) - 1,
                    answer_tokens=len(tokens["answer_tokens"]),
                )
            )
        d.atomic_json(raw / "capped_lengths.json", lengths)
        result["length_reference"] = d.methods.ref(raw / "capped_lengths.json")
        rows = result["rows"]
        cost = dict(
            load_s=load_s,
            worst_token_s=max(
                (r["forward_s"] + r["reduction_s"]) / r["evaluated_tokens"] for r in rows
            ),
            serialization_s=max(r["serialization_s"] for r in rows),
            checkpoint_s=max(r["checkpoint_s"] for r in rows),
            bytes_per_answer=max(r["storage_bytes"] / len(r["token_ids"]) * 768 for r in rows),
            memory_headroom_bytes=gpu_state()["free_mb"] * 1024**2,
            free_disk_bytes=shutil.disk_usage(raw).free,
        )
        result["shard_budget_rows"] = d.budgets(lengths, cost)
        result["runtime_ok"] = all(r["passed"] for r in rows) and all(
            r["parity"] and r["context_reset"] for r in controls
        )
    except (
        ImportError,
        OSError,
        ValueError,
        RuntimeError,
        TimeoutError,
        KeyError,
        LeaseError,
    ) as error:
        result["blocker"] = stage + ":" + str(error)
        result["gate_check_summary"].append(d.check(raw, stage, "available", str(error)))
        result["preconditions_checked"].append(
            dict(resource=stage, available=False, receipt=str(error))
        )
        d.progress("blocked_" + stage)
    finally:
        d.progress("cleanup_before")
        if model is not None:
            model.close()
        if lease is not None:
            if lease.document["phase"] == "inferencing":
                lease.transition("unloading")
                lease.transition(
                    "validating", vram_mb=gpu_state()["used_mb"], exit_code=0, unload_observed=True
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
            execution_venue="host_gpu0",
            started_monotonic_ns=started,
            ended_monotonic_ns=time.monotonic_ns(),
        )
        result["duration_s"] = (time.monotonic_ns() - started) / 1e9
        result["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        d.atomic_json(raw / "runtime.json", result)
        d.progress("cleanup_after")
    return result
