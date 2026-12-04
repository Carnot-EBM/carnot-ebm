"""REQ-REPORT-9726-V822: one leased GPU0 model scores the frozen answer slots.

The parent process supervises this worker with a process safety deadline and
60-second heartbeats. Every attempted native call is saved before it starts.
"""

from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any

from carnot.gpu_lease_phase_journal import GpuLease
from carnot.inference.bfs_pilot_runtime_8918 import gpu_state
from carnot.inference.logit_runtime_9700 import forward_padded
from carnot.inference.sota_models import cached_current_model
from carnot.reporting import logits_shard_v822 as d
from carnot.reporting.current_work_receipt import build_current_work_receipt
from carnot.reporting.logit_runtime_9637 import prepare


def collect(work: d.Json, raw: Path) -> d.Json:
    """Keep failed and unattempted records in their intended slots and release the lease."""
    raw.mkdir(parents=True, exist_ok=True)
    started = time.monotonic_ns()
    result: d.Json = dict(
        rows=[], blocker=None, preconditions_checked=[], phase_timings_s={}, gpu_telemetry=[]
    )
    events: list[d.Json] = []
    model: Any = None
    lease: Any = None

    def operation(kind: str, function: Any) -> Any:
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
            value = function()
        except Exception:
            events.append(dict(event, state="failed", monotonic_ns=time.monotonic_ns()))
            raise
        else:
            events.append(dict(event, state="completed", monotonic_ns=time.monotonic_ns()))
            return value
        finally:
            d.atomic_json(raw / "events.json", dict(events=events))
            d.progress(kind + "_after")

    try:
        result["rows"] = d.resume(work, raw)
        cache = cached_current_model(gpu_index=0, preferred_quant="Q4_K_M")
        if (
            not cache
            or cache["hf_id"] != d.MODEL_SPECS[0]["hf_id"]
            or cache["model_path"] != work["model"]["model_path"]
        ):
            raise ValueError("cached_model_missing_or_changed")
        import llama_cpp

        d.progress("model_and_native_hashes_before")
        for reference in [
            dict(path=cache["model_path"], sha256=work["model"]["sha256"]),
            *work["native_libraries"],
        ]:
            path = Path(reference["path"])
            if d.sha256_file(path) != reference["sha256"]:
                raise ValueError("model_or_llama_bytes_drift")
        d.progress("model_and_native_hashes_after")
        config = work["config"]
        actual = {
            k: v
            for k, v in os.environ.items()
            if k.startswith(("GGML_CUDA_", "CUDA_")) or k == "CUBLAS_WORKSPACE_CONFIG"
        }
        if actual != config["env_vars"] or not llama_cpp.llama_supports_gpu_offload():
            raise ValueError("qualified_environment_or_cuda_unavailable")
        gpu = gpu_state()
        result["gpu_telemetry"].append(gpu)
        if gpu["index"] != 0 or gpu["free_mb"] < 18000:
            raise ValueError("gpu0_vram_unavailable")
        result["preconditions_checked"].append(
            dict(
                resource="model_native_cuda_gpu0",
                available=True,
                receipt=dict(model=cache, gpu=gpu, env=actual),
            )
        )
        lease = GpuLease.acquire(
            runtime_dir=os.environ.get("CARNOT_GPU_LEASE_RUNTIME_DIR", "/tmp/carnot-gpu-leases"),
            task_id="exp9726-logits-a",
            device_uuid=gpu["uuid"],
            expected_model=cache["model_path"],
            vram_before_mb=gpu["used_mb"],
            ttl_s=3400,
        )
        result["lease"] = lease.owner_receipt()
        lease.transition("admitted")
        lease.transition("loading")
        began = time.monotonic()
        model = operation("model_load", lambda: llama_cpp.Llama(**config["llama_kwargs"]))
        result["phase_timings_s"]["model_load_s"] = time.monotonic() - began
        if model.metadata.get("general.architecture") != "qwen35":
            raise ValueError("architecture_drift")
        gpu = gpu_state()
        result["gpu_telemetry"].append(gpu)
        if gpu["used_mb"] < 14000:
            raise ValueError("cuda_offload_not_observed")
        result["preconditions_checked"].append(
            dict(
                resource="embedded_tokenizer_cuda_residency",
                available=True,
                receipt=dict(
                    vocabulary=model.n_vocab(), pad_token_id=int(model.token_eos()), gpu=gpu
                ),
            )
        )
        lease.transition("resident", vram_mb=gpu["used_mb"])
        lease.transition("inferencing")
        result["pad_token_id"] = int(model.token_eos())
        began = time.monotonic()
        retained = {r["unit_id"]: r for r in result["rows"]}
        result["rows"] = []
        for index, original in enumerate(work["roster"]):
            d.progress(f"answer_{index + 1}_{original['unit_id']}_before")
            row = dict(
                original,
                arm="frozen_qwen_teacher_forced",
                condition=config["mode"],
                seed=d.SEED,
                status="censored",
                exclusion_reason=None,
                censor_reason="measurement_not_attempted",
                absolute_metric=0,
                numerator=0,
                denominator=1,
                token_count=0,
                features=None,
            )
            for key in ["question", "answer_text"]:
                row.pop(key)
            if original["unit_id"] in retained:
                row = retained[original["unit_id"]]
            elif (time.monotonic_ns() - started) / 1e9 < 3300:
                try:
                    prepared = prepare(model, {k: original[k] for k in ["question", "answer_text"]})
                    tokens = prepared["prefix_tokens"] + prepared["answer_tokens"][:-1]
                    z = operation(
                        "forward",
                        lambda: forward_padded(
                            model, tokens, pad_length=config["pad_length"], binding=llama_cpp
                        ),
                    )
                    prefix = len(prepared["prefix_tokens"])
                    value = d.statistics(
                        z[prefix - 1 : len(tokens)],
                        prepared["answer_tokens"],
                        prefix,
                        original["qid"] in work["raw_qids"],
                    )
                    row.update(
                        status="completed",
                        censor_reason=None,
                        absolute_metric=1,
                        numerator=1,
                        token_count=value["token_count"],
                        features=value["features"],
                        prepared=prepared,
                        statistics_reference=d.save_statistics(
                            raw / "features", original["unit_id"], value
                        ),
                    )
                except Exception as error:
                    row.update(
                        status="failed",
                        censor_reason=None,
                        exclusion_reason=type(error).__name__ + ":" + str(error),
                    )
            result["rows"].append(row)
            d.atomic_json(
                raw / "checkpoint.json",
                dict(
                    binding=work["binding"],
                    rows=result["rows"],
                    completed_ids=[
                        r["unit_id"] for r in result["rows"] if r["status"] == "completed"
                    ],
                    completed_qids=sorted(
                        {
                            r["qid"]
                            for r in result["rows"]
                            if sum(x["qid"] == r["qid"] for x in result["rows"]) == 3
                        }
                    ),
                ),
            )
            d.progress(f"answer_{index + 1}_after")
            if (index + 1) % 10 == 0:
                result["gpu_telemetry"].append(gpu_state())
        result["phase_timings_s"]["forwards_and_reductions_s"] = time.monotonic() - began
    except Exception as error:
        result["blocker"] = type(error).__name__ + ":" + str(error)
        result["preconditions_checked"].append(
            dict(resource="native_precondition", available=False, receipt=result["blocker"])
        )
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
        seen = {r["unit_id"] for r in result["rows"]}
        for original in work["roster"]:
            if original["unit_id"] not in seen:
                result["rows"].append(
                    dict(
                        {k: original[k] for k in ["unit_id", "qid", "sibling", "role", "group_id"]},
                        status="censored",
                        censor_reason=result["blocker"],
                        exclusion_reason=None,
                        arm="frozen_qwen_teacher_forced",
                        condition="not_run",
                        seed=d.SEED,
                        absolute_metric=0,
                        numerator=0,
                        denominator=1,
                        token_count=0,
                        features=None,
                    )
                )
        attempted = any(e["operation"] == "model_load" for e in events)
        result["current_work_receipt"] = build_current_work_receipt(
            run_id=raw.name,
            owner_pid=os.getpid(),
            events=events,
            inference_substrate="frozen_qwen_teacher_forced_forwards_generated_tokens_0",
            inference_substrate_details=dict(generated_tokens=0),
            inference_substrate_class="model_load_no_generation" if attempted else "blocked_no_run",
            execution_venue="host",
            started_monotonic_ns=started,
            ended_monotonic_ns=time.monotonic_ns(),
        )
        d.atomic_json(raw / "runtime.json", result)
        d.progress("unload_after")
    return result
