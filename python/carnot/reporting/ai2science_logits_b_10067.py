"""Collect frozen ARC-Challenge logits and retain label-free localization ingredients.

REQ-V848-AI2SCIENCE-LOGITS-B-1/2/3/4/5/6: owned authentication, native work and publication gates.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import platform
import sys
import threading
import time
from typing import Any

from coverage import Coverage
import numpy as np

from carnot.gpu_lease_phase_journal import GpuLease
from carnot.reporting.ai2science_cohort_authority_10062 import PUBLIC_FIELDS
from carnot.reporting.current_work_receipt import (
    atomic_json as retained_atomic_json,
    build_current_work_receipt,
    canonical_hash,
    sha256_file,
    validate_current_work_receipt,
)
from carnot.reporting.acl_logits_a_9983 import features, trace
from carnot.reporting.mmlupro_logits_a_9954 import numeric_diff
from carnot.reporting.pad512_runtime_worker_9774 import forward
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.readme_logits_a_9903 import gpu_sample as retained_gpu_sample
from carnot.reporting.readme_logits_a_9903 import token_offsets
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_10067_v848_ai2science_logits_b"
TASK, MILESTONE, POLICY = "exp10067-ai2science-logits-b", "2026.12.848", "current_milestone_only_v1"
CLI, TEST = f"scripts/experiments/{NAME}.py", "tests/python/test_v848_ai2science_logits_b_10067.py"
OWNED = ["python/carnot/reporting/ai2science_logits_b_10067.py", CLI]
MODEL_HASH = "sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169"
PINS = {
    "results/experiment_10062_v848_ai2science_cohort_authority.json": "sha256:f04d7fe78f6c3868627f4a03781d383be7036a14b9aa014e5301c33f1ab42510",
    "results/experiment_9774_v826_pad512_runtime_determinism.json": "sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7",
    "results/experiment_10061_v848_contract.json": "sha256:981156f9a7ce2cfbe6d44e99138d75393331da567a544c1d8da59fc0df816f1a",
}
SHARD_PIN = "sha256:ded30ce435903c7593eb24bb68edad2064416245e2e0cd675ae4cb20e097e8be"
CONFIG_PIN = "sha256:3feb8b0d161d144fb5c8ffeb170ca541c57a9ff06f36bce8cdf4bd271881edf6"
REQUIRED = [
    "ast_importers",
    "owned_pytest",
    "ruff",
    "format",
    "mypy",
    "spec",
    "owned_statement_coverage",
    "cold_replay",
    "adversarial",
    "row_lint",
]
PHASES = (
    "launch",
    "input_load",
    "compute",
    "model_load",
    "inference",
    "spot_check",
    "verification",
    "forward_cond",
    "forward_uncond",
    "cpu_features",
    "raw_archive_and_spot_check",
    "checkpoint_resume",
    "owned_gates",
    "cold_replay",
    "artifact_gates",
    "health_run",
    "publication",
)
SUBSTRATE = "live_gpu1_frozen_gguf_pad512_dual_teacher_forcing"


def progress(message: str) -> None:
    """Flush boundaries so a slow native call stays observable."""
    print(f"[exp10067] phase={message} timestamp={datetime.now(UTC).isoformat()}", flush=True)


def envelope() -> Json:
    """Bind each owned JSON sidecar to the same frozen model and task."""
    return dict(
        experiment_id=10067,
        random_seed=10067,
        reproducibility_checksum=canonical_hash(dict(task_id=TASK, random_seed=10067)),
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        target_model=dict(
            hf_id="unsloth/Qwen3.8-27B-GGUF",
            sha256=MODEL_HASH,
            quantization="Q4_K_M",
            n_gpu_layers=-1,
            flash_attn=True,
        ),
        MODEL_SPECS=["unsloth/Qwen3.8-27B-GGUF"],
        generated_tokens=0,
        label_access_count=0,
        verifier_is_oracle=False,
        inference_substrate_class="model_load_no_generation",
    )


def seal(value: Json) -> Json:
    """Give every owned JSON record explicit methodology provenance."""
    result = envelope()
    result.update(value)
    result["reproducibility_checksum"] = canonical_hash(
        {k: v for k, v in result.items() if k != "reproducibility_checksum"}
    )
    return result


def atomic_json(path: Path, value: Json) -> None:
    retained_atomic_json(path, seal(value))


def input_binding(work: Json) -> str:
    """Bind content independently of its enclosing publication checksum."""
    return canonical_hash({k: v for k, v in work.items() if k != "reproducibility_checksum"})


def checkpoint(path: Path, work: Json, index: int, value: Json) -> None:
    """Commit an entire item as one durable JSONL record, then sync its directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pending")
    payload = seal(dict(value, checkpoint_index=index, input_binding=input_binding(work)))
    with temporary.open("w") as stream:
        stream.write(json.dumps(payload, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def load_checkpoint(path: Path, work: Json, index: int) -> Json:
    """Reject corrupt, foreign and reordered checkpoint records before resume."""
    value: Json = json.loads(path.read_bytes())
    unsigned = {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    if canonical_hash(unsigned) != value["reproducibility_checksum"]:
        raise ValueError("checkpoint_checksum_drift")
    if (
        value["checkpoint_index"] != index
        or value["input_binding"] != input_binding(work)
        or value["row"]["item_id"] != work["roster"][index]["item_id"]
        or value["row"]["selection_order"] != index + 450
        or value["random_seed"] != 10067
    ):
        raise ValueError("checkpoint_identity_drift")
    for pair in value["raw_pairs"]:
        for mode in ("conditional", "unconditional"):
            read(pair[mode])
    return value


def health_run(raw: Path, budget: float = 180) -> Json:
    """Keep the bounded historical checks and full suite independent of gates."""
    began = time.monotonic()
    py = str(ROOT / ".venv/bin/python")
    receipts = []
    plans = [
        (
            "historical_e2e",
            [
                py,
                "-m",
                "pytest",
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
                "tests/python/test_restricted_decision_audit_8210.py",
            ],
        ),
        ("repository_suite", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"]),
    ]
    for name, argv in plans:
        progress(name + "_before")
        remaining = max(1.0, budget - (time.monotonic() - began))
        receipts.append(
            command(name, argv, raw, min(120, remaining) if name == "historical_e2e" else remaining)
        )
        progress(name + "_after")
    failures = [
        line
        for r in receipts
        for key in ("stdout_reference", "stderr_reference")
        for line in Path(r[key]["path"]).read_text(errors="replace").splitlines()
        if line.startswith(("FAILED ", "ERROR ", "E "))
    ]
    return dict(
        ran=[r["argv"] for r in receipts],
        receipts=receipts,
        failure_details=failures,
        passed=[r["name"] for r in receipts if r["passed"]],
        failed=[r["name"] for r in receipts if not r["passed"] and not r["timed_out"]],
        timeouts=[r["name"] for r in receipts if r["timed_out"]],
        wall_time_s=time.monotonic() - began,
        cap_s=budget,
        affects_gate=False,
    )


def ref(path: Path) -> Json:
    return dict(path=str(path.resolve()), sha256=sha256_file(path))


def read(receipt: Json) -> Any:
    """Reject private evaluator paths before hashing or opening any bytes."""
    path = Path(receipt["path"]).resolve()
    if any(any(word in p.lower() for word in ("label", "evaluator", "vault")) for p in path.parts):
        raise ValueError("private_label_access_forbidden")
    if sha256_file(path) != receipt["sha256"]:
        raise ValueError("reference_hash_drift")
    return (
        np.load(path, allow_pickle=False)
        if path.suffix == ".npy"
        else json.loads(path.read_bytes())
    )


class Clock:
    """Append closed monotonic intervals; snapshots never revise earlier spans."""

    def __init__(
        self,
        path: Path,
        entry_clock: tuple[float, str] | None = None,
        entry_phase_timings: dict[str, float] | None = None,
    ) -> None:
        self.start, self.started_at = entry_clock or (
            time.monotonic(),
            datetime.now(UTC).isoformat(),
        )
        self.path, self.name, self.since = path, "launch", 0.0
        self.spans: list[Json] = []
        self.phase_timings_s = dict.fromkeys(PHASES, 0.0) | (entry_phase_timings or {})

    def phase(self, name: str) -> None:
        now = time.monotonic() - self.start
        span = dict(phase=self.name, start=self.since, end=now)
        self.spans.append(span)
        self.phase_timings_s[self.name] = (
            self.phase_timings_s.get(self.name, 0.0) + now - self.since
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as stream:
            stream.write(json.dumps(seal(span)) + "\n")
            stream.flush()
        self.name, self.since = name, now
        progress("phase=" + name)


def gpu_sample(name: str) -> Json:
    sample = retained_gpu_sample(name)
    sample.update(
        envelope(), runner_identity=identity(), monitor_available=sample["status"] == "observed"
    )
    return sample


def identity() -> Json:
    return dict(pid=os.getpid(), host=platform.node(), executable=sys.executable, cli=CLI)


def validate_roster(rows: list[Json]) -> None:
    """Reject private columns and changed answer alignment before any GPU work."""
    if len(rows) != 450 or len({r["item_id"] for r in rows}) != 450:
        raise ValueError("shard_identity_drift")
    for i, row in enumerate(rows, start=450):
        a, u, n = row["answer_start"], row["answer_start_uncond"], row["answer_token_count"]
        if (
            set(row) != PUBLIC_FIELDS
            or row["selection_order"] != i
            or row["static_role"] != ("CAL240" if i < 600 else "TEST300")
            or row["source_split"] != ("validation" if i < 600 else "test")
            or row["shard"] != "b"
            or not row["answer"].strip()
            or not row["question"].strip()
            or not 0 < a < a + n <= 512
            or not 0 < u < u + n <= 512
            or a + n != len(row["tokens_cond"])
            or u + n != len(row["tokens_uncond"])
            or a + n != row["total_tokens_cond"]
            or u + n != row["total_tokens_uncond"]
            or row["tokens_cond"][a:] != row["tokens_uncond"][u:]
        ):
            raise ValueError("public_projection_or_alignment_drift")


def prepare(model: Any, row: Json) -> list[int]:
    """Retokenize the authority's literal question/answer and answer-only prompts."""
    for mode, prefix, start in [
        ("cond", f"Question:\n{row['question']}\n\nAnswer:\n", row["answer_start"]),
        ("uncond", "Answer:\n", row["answer_start_uncond"]),
    ]:
        before = list(model.tokenize(prefix.encode(), add_bos=False, special=False))
        ids = list(model.tokenize((prefix + row["answer"]).encode(), add_bos=False, special=False))
        if before != ids[:start] or len(before) != start or ids != row["tokens_" + mode]:
            raise ValueError("literal_token_alignment_drift")
    return list(row["tokens_cond"][row["answer_start"] :])


def source(root: Path) -> Json:
    """Authenticate public inputs, contract and frozen runtime without evaluator access."""
    refs = [dict(path=str(root / name), sha256=digest) for name, digest in PINS.items()]
    authority, runtime, contract = [read(r) for r in refs]
    cfg = runtime["qualified_runtime_config_pad512"]
    public = authority["public_roster_reference"]
    shard = authority["shard_roster_references"]["b"]
    if (
        canonical_hash(cfg) != CONFIG_PIN
        or shard["sha256"] != SHARD_PIN
        or runtime["pad512_runtime_ready_score"] != 1
        or runtime["dual_pass_isolation_ready_score"] != 1
        or authority["ai2science_cohort_authority_ready_score"] != 1
        or authority["evaluator_vault_unopened"] is not True
        or contract["contract_ready_score"] != 1
        or contract["milestone"] != MILESTONE
    ):
        raise ValueError("unqualified_authority_or_runtime")
    all_rows = read(public)["rows"]
    if len(all_rows) != 900 or len({r["question_sha256"] for r in all_rows}) != 900:
        raise ValueError("public_roster_identity_drift")
    cfg = dict(cfg, llama_kwargs=dict(cfg["llama_kwargs"], n_ctx=512))
    rows = read(shard)["rows"]
    if rows != all_rows[450:900]:
        raise ValueError("shard_public_binding_drift")
    validate_roster(rows)
    native = [
        dict(path=cfg["llama_kwargs"]["model_path"], sha256=MODEL_HASH),
        *runtime["work"]["native_libraries"],
    ]
    if runtime["work"]["model"]["sha256"] != MODEL_HASH or any(
        sha256_file(Path(r["path"])) != r["sha256"] for r in native
    ):
        raise ValueError("model_native_hash_drift")
    return dict(
        envelope(),
        config=cfg,
        runtime_adjustments=dict(
            n_ctx=dict(authority=2048, selected=512, reason="task requires context 512")
        ),
        roster=rows,
        pad_token_id=runtime["work"]["pad_token_id"],
        device_uuid=next(g["uuid"] for g in runtime["gpu_telemetry"]["samples"] if g["index"] == 1),
        source_references=[*refs, public, shard, *native],
        code_references=[
            ref(ROOT / p)
            for p in [
                *OWNED,
                TEST,
                "python/carnot/reporting/acl_logits_a_9983.py",
                "python/carnot/reporting/pad512_runtime_worker_9774.py",
                "python/carnot/reporting/mmlupro_logits_a_9954.py",
                "python/carnot/reporting/readme_logits_a_9903.py",
                "openspec/capabilities/v848-ai2science-logits-b-10067/spec.md",
            ]
        ],
    )


def collect(work: Json, raw: Path, clock: Clock, budget_s: float = 3300) -> Json:
    """Run two passes per item. Release the model after failures."""
    import llama_cpp

    raw.mkdir(parents=True, exist_ok=True)
    began = time.monotonic_ns()
    result: Json = dict(
        envelope(),
        rows=[],
        token_traces=[],
        raw_pairs=[],
        spot_checks=[],
        error=None,
        gpu_telemetry=[],
        spot_check_max_abs_logit_error=None,
    )
    events: list[Json] = []
    result.update(
        collection_forwards_this_invocation=0,
        validation_forward_count=0,
        checkpoint_resume_summary={},
    )
    model: Any = None
    lease: Any = None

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
        atomic_json(raw / "events.json", dict(envelope(), events=events))
        state = "failed"
        progress(kind + "_before")
        try:
            value = fn()
            state = "completed"
            return value
        finally:
            events.append(dict(event, state=state, monotonic_ns=time.monotonic_ns()))
            atomic_json(raw / "events.json", dict(envelope(), events=events))
            progress(kind + "_after")

    try:
        indices = sorted(int(p.stem) for p in (raw / "checkpoints").glob("*.jsonl"))
        if indices != list(range(len(indices))):
            raise ValueError("checkpoint_noncontiguous")
        cfg = work["config"]
        actual = {
            k: v
            for k, v in os.environ.items()
            if k.startswith(("CUDA_", "GGML_CUDA_")) or k == "CUBLAS_WORKSPACE_CONFIG"
        }
        if actual != cfg["env_vars"] or not llama_cpp.llama_supports_gpu_offload():
            raise ValueError("qualified_environment_or_cuda_unavailable")
        gpu = gpu_sample("before_load")
        result["gpu_telemetry"].append(gpu)
        if gpu.get("uuid") != work["device_uuid"]:
            raise ValueError("verified_device_drift")
        progress("gpu_lease_acquisition_before")
        lease = GpuLease.acquire(
            runtime_dir=os.environ.get("CARNOT_GPU_LEASE_RUNTIME_DIR", "/tmp/carnot-gpu-leases"),
            task_id=TASK,
            device_uuid=gpu["uuid"],
            expected_model=cfg["llama_kwargs"]["model_path"],
            vram_before_mb=gpu["used_mb"],
            ttl_s=3400,
        )
        progress("gpu_lease_acquisition_after")
        lease.transition("admitted")
        lease.transition("loading")
        clock.phase("model_load")
        model = operation("model_load", lambda: llama_cpp.Llama(**cfg["llama_kwargs"]))
        if (
            model.metadata.get("general.architecture") != "qwen35"
            or model.token_eos() != work["pad_token_id"]
        ):
            raise ValueError("model_identity_drift")
        gpu = gpu_sample("after_load")
        result["gpu_telemetry"].append(gpu)
        lease.transition("resident", vram_mb=gpu["used_mb"])
        lease.transition("inferencing")
        resumed = 0
        for i, row in enumerate(work["roster"]):
            saved = raw / "checkpoints" / f"{i:03}.jsonl"
            if saved.exists():
                prior = load_checkpoint(saved, work, i)
                for key in ("rows", "token_traces", "raw_pairs", "spot_checks"):
                    result[key].extend(
                        prior[key]
                        if key in ("raw_pairs", "spot_checks")
                        else [prior["row" if key == "rows" else "token_trace"]]
                    )
                result["validation_forward_count"] += prior["validation_forward_count"]
                resumed += 1
                continue
            clock.phase("retokenization")
            tokens = prepare(model, row)
            offsets = token_offsets(model, tokens, row["answer"])
            arrays = []
            for mode, start in [
                ("cond", row["answer_start"]),
                ("uncond", row["answer_start_uncond"]),
            ]:
                if (time.monotonic_ns() - began) / 1e9 >= budget_s:
                    raise RuntimeError("measurement_deadline")
                clock.phase("inference")
                z = operation(
                    "forward",
                    lambda: forward(model, row["tokens_" + mode], work["pad_token_id"], llama_cpp),
                )
                result["collection_forwards_this_invocation"] += 1
                arrays.append(z[start - 1 : start + len(tokens)].copy())
                del z
                lease.heartbeat()
            clock.phase("cpu_features")
            c, u = arrays
            values = features(c, u, tokens)
            completed = dict(
                item_id=row["item_id"],
                selection_order=i + 450,
                status="completed",
                token_ids=tokens,
                features=values,
            )
            token_trace = trace(row, tokens, offsets, values)
            item_pairs: list[Json] = []
            item_checks: list[Json] = []
            validation_calls = 0
            if i % 10 == 0:
                clock.phase("spot_check")
                pair: Json = dict(item_id=row["item_id"], selection_order=i + 450)
                for mode, z in [("conditional", c), ("unconditional", u)]:
                    path = raw / f"{i:03}-{mode}.npy"
                    np.save(path, np.asarray(z, dtype=np.float32), allow_pickle=False)
                    pair[mode] = ref(path)
                    loaded = read(pair[mode])
                    error = float(np.max(np.abs(loaded - z)))
                    item_checks.append(
                        dict(
                            selection_order=i + 450,
                            mode=mode,
                            max_abs_logit_error=error,
                            passed=bool(np.array_equal(loaded, z)),
                        )
                    )
                item_pairs.append(pair)
                if i == 0:
                    progress("spot_check_verification_before")
                    for mode, start, expected in [
                        ("cond", row["answer_start"], c),
                        ("uncond", row["answer_start_uncond"], u),
                    ]:
                        clock.phase("spot_check")
                        if (time.monotonic_ns() - began) / 1e9 >= budget_s:
                            raise RuntimeError("measurement_deadline")
                        fresh = operation(
                            "forward",
                            lambda: forward(
                                model, row["tokens_" + mode], work["pad_token_id"], llama_cpp
                            ),
                        )
                        validation_calls += 1
                        error = float(
                            np.max(np.abs(expected - fresh[start - 1 : start + len(tokens)]))
                        )
                        item_checks.append(
                            dict(
                                selection_order=i + 450,
                                mode=mode,
                                basis="fresh_reforward",
                                max_abs_logit_error=error,
                                passed=error == 0.0,
                            )
                        )
                        if error != 0.0:
                            raise ValueError("fresh_forward_drift")
                        del fresh
                        lease.heartbeat()
            progress("item_complete=" + str(i + 1))
            clock.phase("checkpoint_resume")
            record = dict(
                row=completed,
                token_trace=token_trace,
                raw_pairs=item_pairs,
                spot_checks=item_checks,
                validation_forward_count=validation_calls,
            )
            checkpoint(saved, work, i, record)
            result["rows"].append(completed)
            result["token_traces"].append(token_trace)
            result["raw_pairs"].extend(item_pairs)
            result["spot_checks"].extend(item_checks)
            result["validation_forward_count"] += validation_calls
            if (i + 1) % 25 == 0:
                progress(f"items={i + 1}/450 forwards={2 * (i + 1)}/900")
            if i == 224:
                result["gpu_telemetry"].append(gpu_sample("mid_shard"))
        result["gpu_telemetry"].append(gpu_sample("after_shard"))
        clock.phase("verification")
        progress("checkpoint_resume_before")
        recovered = [
            load_checkpoint(raw / "checkpoints" / f"{i:03}.jsonl", work, i)
            for i in range(len(result["rows"]))
        ]
        difference = max(
            numeric_diff(result["rows"], [r["row"] for r in recovered]),
            numeric_diff(result["token_traces"], [r["token_trace"] for r in recovered]),
        )
        sidecar = raw / "checkpoint-references.json"
        atomic_json(
            sidecar,
            dict(
                references=[
                    ref(raw / "checkpoints" / f"{i:03}.jsonl") for i in range(len(recovered))
                ]
            ),
        )
        result["checkpoint_resume_summary"] = dict(
            verified=True,
            resumed_item_count=resumed,
            checkpoint_count=len(recovered),
            max_abs_diff=difference,
            basis="same authenticated reader as interrupted resume; exact numeric leaf comparison",
            sidecar_reference=ref(sidecar),
        )
        result["spot_check_max_abs_logit_error"] = max(
            r["max_abs_logit_error"] for r in result["spot_checks"]
        )
        progress(
            "spot_check_complete max_abs_logit_error="
            + str(result["spot_check_max_abs_logit_error"])
        )
        progress("atomic_resume_after max_abs_diff=" + str(difference))
    except Exception as error:
        result["error"] = type(error).__name__ + ":" + str(error)
        progress("collection_failure " + result["error"])
    finally:
        clock.phase("model_unload")
        progress("model_unload_before")
        if model is not None:
            model.close()
        if lease is not None:
            if lease.document["phase"] in ("resident", "inferencing"):
                lease.transition("unloading")
                gpu = gpu_sample("after_unload")
                result["gpu_telemetry"].append(gpu)
                lease.transition(
                    "validating",
                    vram_mb=gpu["used_mb"],
                    unload_observed=True,
                    exit_code=int(result["error"] is not None),
                )
            lease.transition("terminal_blocked" if result["error"] else "terminal_complete")
            result["lease_release"] = lease.release()
            lease.close()
        result["current_work_receipt"] = build_current_work_receipt(
            run_id=raw.name,
            owner_pid=os.getpid(),
            events=events,
            inference_substrate=SUBSTRATE,
            inference_substrate_class="model_load_no_generation",
            execution_venue="host",
            inference_substrate_details=dict(generated_tokens=0),
            started_monotonic_ns=began,
            ended_monotonic_ns=time.monotonic_ns(),
        )
        atomic_json(raw / "runtime.json", result)
        clock.phase("validation")
        progress("model_unload_after")
    return result


def ready(work: Json, runtime: Json, checks: list[Json], coverage: Json) -> int:
    receipt = runtime["current_work_receipt"]
    return int(
        not runtime["error"]
        and len(runtime["rows"]) == 450
        and [r["item_id"] for r in runtime["rows"]] == [r["item_id"] for r in work["roster"]]
        and all(r["status"] == "completed" for r in runtime["rows"])
        and len(runtime["token_traces"]) == 450
        and [p["selection_order"] for p in runtime["raw_pairs"]] == list(range(450, 900, 10))
        and len(runtime["spot_checks"]) == 92
        and all(s["passed"] for s in runtime["spot_checks"])
        and runtime["spot_check_max_abs_logit_error"] == 0.0
        and runtime["label_access_count"] == 0
        and runtime["collection_forwards_this_invocation"] == 900
        and runtime.get("lease_release", {}).get("released") is True
        and not validate_current_work_receipt(receipt)
        and receipt["invocation_counts"]["model_loads_completed"] == 1
        and runtime["validation_forward_count"] == 2
        and runtime["checkpoint_resume_summary"].get("max_abs_diff") == 0.0
        and runtime["checkpoint_resume_summary"].get("verified") is True
        and receipt["invocation_counts"].get("forward_calls_completed") == 902
        and set(REQUIRED) <= {r["name"] for r in checks}
        and all(r["passed"] for r in checks)
        and coverage["percent_covered"] == 100.0
        and coverage["excluded"] == 0
    )


def publish(path: Path, value: Json) -> None:
    value["reproducibility_checksum"] = canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    atomic_json(path, value)


def prefix_drift(traces: list[Json]) -> Json:
    """Retain cumulative prefix diagnostics without changing historical feature vectors."""
    rows = []
    for trace_row in traces:
        energy = np.asarray(trace_row["delta_E_tok_ctx_t"], dtype=np.float64)
        probability = np.asarray(trace_row["nll_cond_t"], dtype=np.float64) - np.asarray(
            trace_row["nll_uncond_t"], dtype=np.float64
        )
        scale = np.arange(1, len(energy) + 1, dtype=np.float64)
        rows.append(
            dict(
                item_id=trace_row["item_id"],
                prefix_energy_drift_t=(np.cumsum(energy) / scale - energy[0]).tolist(),
                prefix_probability_drift_t=(
                    np.cumsum(probability) / scale - probability[0]
                ).tolist(),
            )
        )
    return dict(
        rows=rows,
        diagnostic_only=True,
        citation="https://arxiv.org/abs/2606.03628",
        formula="cumulative_mean(signal[:t+1])-signal[0]",
        scope="SHARS-inspired frozen-logit prefix drift; no rejection sampling or regeneration",
    )


def build(
    work: Json,
    runtime: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    raw: Path,
    date: str,
    clock: Clock,
) -> Json:
    """Keep full vectors in hashed sidecars and compact task rows in the primary JSON."""
    for name, value in [
        ("work", work),
        ("runtime", runtime),
        ("features", dict(rows=runtime["rows"])),
        (
            "token-traces",
            dict(rows=runtime["token_traces"], offset_basis="half-open UTF-8 answer bytes"),
        ),
        ("raw-pairs", dict(rows=runtime["raw_pairs"])),
        ("prefix-drift", prefix_drift(runtime["token_traces"])),
    ]:
        atomic_json(
            raw / (name + ".json"),
            dict(envelope(), **{k: v for k, v in value.items() if k not in envelope()}),
        )
    timestamps = dict(
        envelope(),
        started_at_utc=clock.started_at,
        ended_at_utc=datetime.now(UTC).isoformat(),
        started_monotonic_s=clock.start,
        ended_monotonic_s=time.monotonic(),
        basis="CLOCK_MONOTONIC on runner host; UTC wall clock at entry and snapshot",
        runner_identity=identity(),
        wall_time_s=time.monotonic() - clock.start,
    )
    timestamps = seal(timestamps)
    atomic_json(raw / "task-clock.json", timestamps)
    score = ready(work, runtime, checks, coverage)
    no_model = (
        runtime["current_work_receipt"]["invocation_counts"].get("model_loads_completed", 0) == 0
    )
    verdict = "positive" if score else ("blocked" if no_model else "disqualified")
    rows = [
        dict(
            item_id=r["item_id"],
            selection_order=r["selection_order"],
            status=r["status"],
            token_count=len(r["token_ids"]),
            absolute_metric=float(r["status"] == "completed"),
        )
        for r in runtime["rows"]
    ]
    observed = any(s.get("monitor_available", False) for s in runtime["gpu_telemetry"])
    return seal(
        dict(
            envelope(),
            run_date=date,
            duration_s=time.monotonic() - clock.start,
            task_classification="compute_bound",
            inference_substrate="blocked_no_run" if no_model else SUBSTRATE,
            inference_substrate_class="blocked_no_run" if no_model else "model_load_no_generation",
            preconditions_checked=True,
            runner_identity=identity(),
            runner_selection="single_gpu_leased_gpu1",
            concurrent_model_count=1,
            phase_timing_basis="append-only disjoint closed CLOCK_MONOTONIC intervals since runner entry; measurements only",
            phase_timings_s={
                name: sum(r["end"] - r["start"] for r in clock.spans if r["phase"] == name)
                for name in dict.fromkeys([*PHASES, *(r["phase"] for r in clock.spans)])
            },
            phase_timing_log_reference=ref(clock.path),
            task_timestamps=timestamps,
            task_clock_reference=ref(raw / "task-clock.json"),
            task_started_at=clock.started_at,
            task_ended_at=timestamps["ended_at_utc"],
            gpu_telemetry=dict(
                task_id=TASK,
                experiment_id=10067,
                samples=runtime["gpu_telemetry"],
                gpu_monitor_available=observed,
                monitor_available=observed,
                concurrent_model_count=1,
                runner_selection="single_gpu_leased_gpu1",
            ),
            gpu_monitor_available=observed,
            health_run=dict(health, affects_gate=False),
            honest_verdict=("blocked_preconditions" if no_model else "complete_" + verdict)
            + "_v848_ai2science_logits_b",
            verdict_class=verdict,
            ai2science_logits_b_ready_score=score,
            shard_spec=dict(shard_id="b", start=450, end=900, item_count=450),
            evaluator_vault_opened=False,
            checkpoint_resume_reference=runtime["checkpoint_resume_summary"].get(
                "sidecar_reference"
            ),
            item_count=len(rows),
            run_spec=dict(
                collection_forwards=900,
                spot_forwards=2,
                actual_collection=runtime["collection_forwards_this_invocation"],
                actual_spot=runtime["validation_forward_count"],
            ),
            total_live_forwards=runtime["current_work_receipt"]["invocation_counts"].get(
                "forward_calls_completed", 0
            ),
            raw_pair_count=len(runtime["raw_pairs"]),
            checkpoint_resume_summary=runtime["checkpoint_resume_summary"],
            checkpoint_resume_max_abs_diff=runtime["checkpoint_resume_summary"].get("max_abs_diff"),
            spot_check_max_abs_logit_error=runtime["spot_check_max_abs_logit_error"],
            spot_check_basis="90 archive comparisons and two fresh GPU1 forwards on global item450; total902",
            shard_records_reference=ref(raw / "features.json"),
            token_traces_reference=ref(raw / "token-traces.json"),
            prefix_drift_reference=ref(raw / "prefix-drift.json"),
            sidecar_manifest_reference=ref(raw / "raw-pairs.json"),
            work_reference=ref(raw / "work.json"),
            runtime_reference=ref(raw / "runtime.json"),
            rows=rows,
            per_unit_rows=rows,
            owned_statement_coverage=coverage,
            gate_check_summary=checks,
            current_work_receipts=[runtime["current_work_receipt"]],
            measurement_error=runtime["error"],
            qualified_runtime_config_pad512=work["config"],
            methodology="Live GPU1 runs frozen GGUF dual teacher forcing with padding 512. "
            "The model produces logits without generated tokens. No evaluator labels are read. "
            "Each answer retains T+1 rows for spill diagnostics. "
            "Free energy, grounding, predictability, and top-k traces are diagnostic ingredients. "
            "They do not measure detection efficacy. Two fresh forwards test exact determinism. "
            "Readiness measures collection integrity. Hashed sidecars retain full evidence.",
        )
    )


def replay(path: Path) -> Json:
    """Authenticate all operands, recompute archived diagnostics and reject changed claims."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        if canonical_hash(value) != checksum:
            raise ValueError("artifact_checksum_drift")
        work, runtime, table, traces, manifest = [
            read(value[k])
            for k in [
                "work_reference",
                "runtime_reference",
                "shard_records_reference",
                "token_traces_reference",
                "sidecar_manifest_reference",
            ]
        ]
        for pin in [
            *work["source_references"],
            *work["code_references"],
            value["phase_timing_log_reference"],
            value["task_clock_reference"],
        ]:
            if sha256_file(Path(pin["path"])) != pin["sha256"]:
                raise ValueError("source_or_code_drift")
        if (
            table["rows"] != runtime["rows"]
            or traces["rows"] != runtime["token_traces"]
            or manifest["rows"] != runtime["raw_pairs"]
        ):
            raise ValueError("sidecar_drift")
        if (
            read(value["prefix_drift_reference"])["rows"]
            != prefix_drift(runtime["token_traces"])["rows"]
        ):
            raise ValueError("prefix_drift_sidecar_drift")
        for row, t, sealed in zip(runtime["rows"], traces["rows"], work["roster"], strict=True):
            offsets = t["answer_byte_offsets"]
            if (
                row["token_ids"] != sealed["tokens_cond"][sealed["answer_start"] :]
                or len(offsets) != len(row["token_ids"])
                or [0, *[e for _, e in offsets[:-1]]] != [s for s, _ in offsets]
                or any(e <= s for s, e in offsets)
                or offsets[-1][1] != len(sealed["answer"].encode())
                or trace(row, row["token_ids"], offsets, row["features"]) != t
            ):
                raise ValueError("trace_alignment_drift")
        for pair in manifest["rows"]:
            c, u = [read(pair[mode]) for mode in ["conditional", "unconditional"]]
            row = runtime["rows"][pair["selection_order"] - 450]
            if (
                c.dtype != np.float32
                or u.dtype != np.float32
                or features(c, u, row["token_ids"]) != row["features"]
            ):
                raise ValueError("raw_feature_drift")
        summary = runtime["checkpoint_resume_summary"]
        checkpoint_refs = read(summary["sidecar_reference"])["references"]
        if len(checkpoint_refs) != len(runtime["rows"]):
            raise ValueError("checkpoint_sidecar_count_drift")
        for i, receipt in enumerate(checkpoint_refs):
            read(receipt)
            if load_checkpoint(Path(receipt["path"]), work, i)["row"] != runtime["rows"][i]:
                raise ValueError("checkpoint_replay_drift")
        expected = ready(
            work, runtime, value["gate_check_summary"], value["owned_statement_coverage"]
        )
        no_model = (
            runtime["current_work_receipt"]["invocation_counts"].get("model_loads_completed", 0)
            == 0
        )
        verdict = "positive" if expected else ("blocked" if no_model else "disqualified")
        if (
            value["milestone"] != MILESTONE
            or value["task_id"] != TASK
            or value["experiment_id"] != 10067
            or value["ai2science_logits_b_ready_score"] != expected
            or value["verdict_class"] != verdict
            or value["honest_verdict"]
            != ("blocked_preconditions" if no_model else "complete_" + verdict)
            + "_v848_ai2science_logits_b"
            or value["gate_policy"] != POLICY
            or value["label_access_count"] != 0
            or value["random_seed"] != 10067
            or value["run_spec"]["actual_collection"]
            != runtime["collection_forwards_this_invocation"]
            or value["run_spec"]["actual_spot"] != runtime["validation_forward_count"]
            or value["item_count"] != len(runtime["rows"])
            or value["raw_pair_count"] != len(manifest["rows"])
            or value["total_live_forwards"]
            != runtime["current_work_receipt"]["invocation_counts"].get(
                "forward_calls_completed", 0
            )
            or value["task_timestamps"] != read(value["task_clock_reference"])
            or value["checkpoint_resume_summary"] != summary
            or type(value["experiment_id"]) is not int
            or type(value["random_seed"]) is not int
            or value["shard_spec"] != dict(shard_id="b", start=450, end=900, item_count=450)
            or any(
                k in value
                for k in (
                    "requested_live_forwards",
                    "slice_start",
                    "slice_end",
                    "shard_item_count",
                )
            )
        ):
            raise ValueError("readiness_reduction_drift")
        return dict(
            passed=True, archived_pairs_verified=len(manifest["rows"]), label_access_count=0
        )
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        return dict(passed=False, error=str(error))


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Measure only owned statements and all tests importing changed modules via AST."""
    raw.mkdir(parents=True, exist_ok=True)
    py = str(ROOT / ".venv/bin/python")
    progress("ast_importers_before")
    importers = code_importers(ROOT, OWNED, TEST)
    progress("ast_importers_after")
    tests = [TEST, *[p for p in importers if p.startswith("tests/")]]
    checks = [dict(name="ast_importers", passed=True, importers=importers, tests=tests)]
    files = [*OWNED, *tests]
    plans = [
        (
            "owned_pytest",
            [
                "env",
                "COVERAGE_FILE=" + str(raw / "coverage"),
                py,
                "-m",
                "coverage",
                "run",
                "--rcfile=/dev/null",
                "--include=" + ",".join(OWNED),
                "-m",
                "pytest",
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                *tests,
            ],
        ),
        ("ruff", [py, "-m", "ruff", "check", *files]),
        ("format", [py, "-m", "ruff", "format", "--check", *files]),
        (
            "mypy",
            [
                py,
                "-m",
                "mypy",
                "--config-file=/dev/null",
                "--strict",
                "--follow-imports=silent",
                "--ignore-missing-imports",
                *OWNED,
            ],
        ),
        ("spec", [py, "scripts/check_spec_coverage.py", *tests]),
    ]
    for name, argv in plans:
        progress(name + "_before")
        checks.append(
            command(name, argv, raw / "validation", 600 if name == "owned_pytest" else 360)
        )
        progress(name + "_after passed=" + str(checks[-1]["passed"]))
    progress("owned_statement_coverage_before")
    cov = Coverage(data_file=str(raw / "coverage"), config_file=False)
    cov.set_option("report:exclude_lines", [])
    cov.load()
    rows: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        rows.append(dict(path=path, statements=len(statements), excluded=excluded, missing=missing))
    total = sum(r["statements"] for r in rows)
    missing_total = sum(len(r["missing"]) for r in rows)
    coverage = dict(
        percent_covered=100 * (total - missing_total) / max(1, total),
        excluded=sum(len(r["excluded"]) for r in rows),
        per_file=rows,
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and not missing_total and not coverage["excluded"],
            observed=coverage,
        )
    )
    progress("owned_statement_coverage_after")
    return checks, coverage


def verifier_check(result: Json) -> Json:
    """Accept clean and info-only reports; reject warnings, crashes and missing evidence."""
    try:
        report = read(result["stdout_reference"])
        reports = report["reports"]

        result["passed"] = (
            not result["timed_out"]
            and result["exit_code"] in (0, 1)
            and len(reports) >= 1
            and all(
                bool(row.get("loaded"))
                and int(row.get("max_severity", 99)) <= 0
                and row.get(
                    "warning_count",
                    sum(f.get("severity") == "warning" for f in row.get("flags", [])),
                )
                == 0
                and row.get(
                    "critical_count",
                    sum(f.get("severity") == "critical" for f in row.get("flags", [])),
                )
                == 0
                and all(flag.get("severity") == "info" for flag in row.get("flags", []))
                for row in reports
            )
        )
        result["verifier_report"] = report
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        result["passed"] = False
    return result


def heartbeat(stop: threading.Event) -> None:
    while not stop.wait(45):
        progress("heartbeat native or validation call still active")


def main(
    argv: list[str] | None = None,
    *,
    entry_clock: tuple[float, str] | None = None,
    entry_phase_timings: dict[str, float] | None = None,
) -> int:
    """Own the entry clock, validate current code, collect once and publish bounded health."""
    clock = Clock(Path("/tmp/exp10067-unused-phase-path"), entry_clock, entry_phase_timings)
    progress("startup runner-entry monotonic clock initialized")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261210", choices=["20261210"])
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    if args.verify:
        outcome = replay(args.verify)
        print(json.dumps(outcome), flush=True)
        return int(not outcome["passed"])
    raw = args.raw or ROOT / "results/raw" / NAME / str(time.time_ns())
    raw.mkdir(parents=True, exist_ok=True)
    clock.path = raw / "phases.jsonl"
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop,), daemon=True)
    thread.start()
    try:
        clock.phase("input_load")
        progress("authentication_before")
        work = source(ROOT)
        progress("authentication_after")
        saved = dict(os.environ)
        for key in list(os.environ):
            if key.startswith(("CUDA_", "GGML_CUDA_")) or key == "CUBLAS_WORKSPACE_CONFIG":
                del os.environ[key]
        os.environ.update(work["config"]["env_vars"])
        try:
            clock.phase("compute")
            runtime = collect(
                work,
                raw / "worker",
                clock,
                budget_s=max(0, 3300 - (time.monotonic() - clock.start)),
            )
        finally:
            os.environ.clear()
            os.environ.update(saved)
        clock.phase("owned_gates")
        checks, coverage = qualify(raw / "checks")
        candidate = raw / "candidate.json"
        health: Json = dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
        )
        py = str(ROOT / ".venv/bin/python")
        plans = [
            (
                "cold_replay",
                [
                    "env",
                    "--unset=PYTHONPATH",
                    py,
                    "-I",
                    "-c",
                    "import os,runpy; os.chdir('/tmp'); runpy.run_path("
                    + repr(str(ROOT / CLI))
                    + ',run_name="__main__")',
                    "--verify",
                    str(candidate),
                ],
            ),
            ("adversarial", [py, "scripts/adversarial_verify.py", "--json", str(candidate)]),
            (
                "row_lint",
                [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
            ),
        ]
        for round_name in ["candidate_checks", "final_checks"]:
            for name, arguments in plans:
                clock.phase("cold_replay" if name == "cold_replay" else "artifact_gates")
                publish(
                    candidate, build(work, runtime, checks, coverage, health, raw, args.date, clock)
                )
                progress(name + "_before")
                result = command(name, arguments, raw / round_name, 180)
                checks[:] = [r for r in checks if r["name"] != name]
                checks.append(verifier_check(result) if name == "adversarial" else result)
                progress(name + "_after passed=" + str(checks[-1]["passed"]))
        clock.phase("health_run")
        progress("health_run_before")
        health = health_run(
            raw / "health", budget=max(1, min(180, 4500 - (time.monotonic() - clock.start)))
        )
        progress("health_run_after")
        clock.phase("publication")
        publish(args.output, build(work, runtime, checks, coverage, health, raw, args.date, clock))
        clock.phase("complete")
        artifact = build(work, runtime, checks, coverage, health, raw, args.date, clock)
        publish(args.output, artifact)
        progress(
            "FINAL "
            + artifact["honest_verdict"]
            + " items="
            + str(artifact["item_count"])
            + " forwards="
            + str(artifact["total_live_forwards"])
        )
        return int(not artifact["ai2science_logits_b_ready_score"])
    finally:
        stop.set()
        thread.join()
