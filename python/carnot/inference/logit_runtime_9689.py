"""REQ-REPORT-9689-AUTHORITY: lease GPU0 while supervising frozen native calls."""

from __future__ import annotations

import os
from pathlib import Path
import re
import resource
import shutil
import threading
import time
from typing import Any

from carnot.gpu_lease_phase_journal import GpuLease
from carnot.inference.bfs_pilot_runtime_8918 import gpu_state, preflight
from carnot.inference.qwen35_single_pass_parity_9687 import forward, telemetry
from carnot.reporting import logit_runtime_9689 as d
from carnot.reporting.current_work_receipt import build_current_work_receipt


def worker(work: d.Json, raw: Path) -> d.Json:
    """Persist attempts even on failure so a live null cannot become blocked_no_run."""
    started = time.monotonic_ns()
    events: list[d.Json] = []
    samples: list[d.Json] = []
    stop = threading.Event()
    result: d.Json = dict(
        rows=[],
        boundary_rows=[],
        units=[],
        records=[],
        shard_budget_rows=[],
        runtime_reference={},
        preconditions_checked=[],
        gate_check_summary=[],
        blocker=None,
        runtime_ok=False,
    )
    model: Any = None
    lease: Any = None
    stage = "resources"

    def monitor() -> None:
        while not stop.wait(60):
            samples.append(telemetry())
            d.progress("native_heartbeat_" + stage)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()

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
        import llama_cpp

        free = shutil.disk_usage(raw).free
        limit = resource.getrlimit(resource.RLIMIT_AS)[0]
        resources = dict(
            cpu_count=os.cpu_count(),
            address_space_limit=limit,
            free_disk_bytes=free,
            meminfo=Path("/proc/meminfo").read_text(),
            process_limits=Path("/proc/self/limits").read_text(),
        )
        if (
            free < 2 * 1024**3
            or not resources["cpu_count"]
            or (limit != -1 and limit < 8 * 1024**3)
        ):
            raise ValueError("disk_cpu_or_address_space")
        result["preconditions_checked"].append(
            dict(resource=stage, available=True, receipt=resources)
        )
        stage = "cached_gpu0_runtime"
        d.progress("preflight_before")
        pre = preflight(raw)
        d.progress("preflight_after")
        if (
            pre["model"]["model_path"] != work["model"]["model_path"]
            or pre["model"]["sha256"] != work["model"]["sha256"]
        ):
            raise ValueError("cached_model_drift")
        result["preconditions_checked"].extend(d.diagnosis.verify_runtime_bytes(work))
        result["runtime_reference"] = dict(
            model=pre["model"],
            native_libraries=work["native_libraries"],
            recommended_runtime_config=work["recommended_runtime_config"],
            protocol=work["protocol"],
        )
        gpu = pre["gpu"]
        if gpu["index"] != 0 or gpu["free_mb"] <= 0:
            raise ValueError("gpu0_memory_or_identity")
        stage = "gpu0_lease"
        lease = GpuLease.acquire(
            runtime_dir=os.environ.get("CARNOT_GPU_LEASE_RUNTIME_DIR", "/tmp/carnot-gpu-leases"),
            task_id=d.TASK,
            device_uuid=gpu["uuid"],
            expected_model=work["model"]["model_path"],
            vram_before_mb=gpu["used_mb"],
            ttl_s=3400,
        )
        result["lease"] = lease.owner_receipt()
        lease.transition("admitted")
        stage = "embedded_tokenizer"
        d.progress("vocab_load_before")
        vocab = llama_cpp.Llama(
            model_path=work["model"]["model_path"], vocab_only=True, n_gpu_layers=0, verbose=False
        )
        try:
            tokenized = [d.prepare(vocab, p) for p in work["pilot"]]
            if [p["answer_tokens"] for p in tokenized] != work["answer_tokens"]:
                raise ValueError("embedded_tokenizer_drift")
        finally:
            vocab.close()
        d.progress("vocab_load_after")
        config = work["recommended_runtime_config"]
        if {
            k: os.environ.get(k) for k in d.diagnosis.ENV_KEYS if os.environ.get(k) is not None
        } != config["env_vars"]:
            raise ValueError("runtime_env_drift")
        result["env_vars"] = config["env_vars"]
        result["llama_kwargs"] = config["llama_kwargs"]
        lease.transition("loading")
        stage = "model_load"
        began = time.monotonic()
        model = operation("model_load", lambda: llama_cpp.Llama(**config["llama_kwargs"]))
        result["load_s"] = time.monotonic() - began
        resident = gpu_state()
        stderr = Path(os.readlink("/proc/self/fd/2")).read_text(errors="replace")
        layers = re.findall(r"offloaded (\d+)/(\d+) layers", stderr)
        result["offload_layers"] = layers
        if (
            not layers
            or layers[-1] != ("66", "66")
            or resident["free_mb"] <= 0
            or model.metadata.get("general.architecture") != "qwen35"
        ):
            raise ValueError("cuda_offload_health")
        samples.append(dict(status="available", **resident))
        lease.transition("resident", vram_mb=resident["used_mb"])
        lease.transition("inferencing")
        stage = "pilot_forwards"
        result.update(
            d.exercise(
                model,
                work,
                raw,
                lambda tokens: operation("forward", forward, model, tokens, llama_cpp),
            )
        )
        lengths = []
        for index, row in enumerate(work["roster"]):
            if index % 100 == 0:
                d.progress(f"lengths_{index}/900")
            p = d.prepare(model, row)
            lengths.append(
                dict(
                    unit_id=row["unit_id"],
                    qid=row["qid"],
                    sibling=row["sibling"],
                    total_tokens=len(p["prefix_tokens"]) + len(p["answer_tokens"]) - 1,
                    answer_tokens=len(p["answer_tokens"]),
                )
            )
        d.atomic_json(raw / "lengths.json", lengths)
        result["length_reference"] = d.methods.ref(raw / "lengths.json")
        samples.append(telemetry())
        headroom = min(s["free_mb"] for s in samples if s["status"] == "available") * 1024**2
        rows = [*result["rows"], *result["boundary_rows"]]
        cost = dict(
            load_s=result["load_s"],
            worst_token_s=max(
                (r["forward_s"] + r["reduction_s"]) / r["evaluated_tokens"] for r in rows
            ),
            serialization_s=max(r["serialization_s"] for r in rows),
            checkpoint_s=max(r["checkpoint_s"] for r in rows),
            bytes_per_answer=max(r["storage_bytes"] / len(r["token_ids"]) * 768 for r in rows),
            memory_headroom_bytes=headroom,
            free_disk_bytes=shutil.disk_usage(raw).free,
            measured_raw_storage_bytes=sum(p.stat().st_size for p in raw.rglob("*") if p.is_file()),
        )
        result["cost"] = cost
        result["shard_budget_rows"] = d.budgets(lengths, cost)
        result["envelope"].update(
            remaining_headroom_bytes=headroom,
            peak_vram_used_mb=max(s["used_mb"] for s in samples if s["status"] == "available"),
        )
        result["runtime_ok"] = (
            all(r["passed"] for r in rows)
            and result["envelope"]["passed"]
            and headroom > 0
            and len(lengths) == 900
            and max(r["total_tokens"] for r in lengths) <= 1024
        )
    except Exception as error:
        result["blocker"] = stage + ":" + type(error).__name__ + ":" + str(error)
        result["gate_check_summary"].append(
            dict(check=stage, passed=False, observed=result["blocker"])
        )
        d.progress("failure_" + result["blocker"])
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
            execution_venue="host_gpu0",
            started_monotonic_ns=started,
            ended_monotonic_ns=time.monotonic_ns(),
        )
        result["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        result["gpu_telemetry"] = samples
        d.atomic_json(raw / "runtime.json", result)
        d.progress("unload_after")
    return result
