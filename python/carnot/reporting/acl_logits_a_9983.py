"""Collect frozen ACL logits once and retain label-free localization ingredients.

REQ-ACL-9983-1/2/3/4/5/6: owned authentication, native work and publication gates.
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
from carnot.reporting.acl_cohort_authority_9966 import PUBLIC_FIELDS
from carnot.reporting.current_work_receipt import (
    atomic_json,
    build_current_work_receipt,
    canonical_hash,
    sha256_file,
    validate_current_work_receipt,
)
from carnot.reporting.mmlupro_logits_a_9954 import features as retained_features
from carnot.reporting.mmlupro_logits_a_9954 import trace as retained_trace
from carnot.reporting.pad1024_runtime_worker_9981 import forward
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.readme_logits_a_9903 import gpu_sample as retained_gpu_sample
from carnot.reporting.readme_logits_a_9903 import token_offsets
from carnot.reporting.v842_contract import health_run, verifier_check
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9983_v842_acl_logits_a"
TASK, MILESTONE, POLICY = "exp9983-acl-logits-a", "2026.12.842", "current_milestone_only_v1"
CLI, TEST = f"scripts/experiments/{NAME}.py", "tests/python/test_v842_acl_logits_a_9983.py"
OWNED = ["python/carnot/reporting/acl_logits_a_9983.py", CLI]
MODEL_HASH = "sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169"
PINS = {
    "results/experiment_9980_v842_acl_cohort_authority.json": "sha256:c6db9adff9d610e544fb20891fd3cc6cb377acd26e90e9408169bd93a8cc757f",
    "results/experiment_9981_v842_pad1024_runtime_determinism.json": "sha256:dce10001e92f01918b52566cf24611fdc34be3d2856e06ed985c5b1f7cd1a4ff",
}
SHARD_PIN = "sha256:99451b9a99341f0bf64214997207731f2d8e2cdc60840c1cba44c08bb4c4278f"
CONFIG_PIN = "sha256:f9a9b7d1e9d870bf9b917339d4e480640e86847a5ac769bd45818768b1cfa713"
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
SUBSTRATE = "live_gpu1_frozen_gguf_pad1024_dual_teacher_forcing"


def progress(message: str) -> None:
    """Flush boundaries so a slow native call stays observable."""
    print("[exp9983] " + message, flush=True)


def envelope() -> Json:
    """Bind each owned JSON sidecar to the same frozen model and task."""
    return dict(
        experiment_id=9983,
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


def ref(path: Path) -> Json:
    return dict(path=str(path.resolve()), sha256=sha256_file(path))


def read(receipt: Json) -> Any:
    """Reject private evaluator paths before hashing or opening any bytes."""
    path = Path(receipt["path"]).resolve()
    if any("label" in p.lower() or "evaluator" in p.lower() for p in path.parts):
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

    def __init__(self, path: Path) -> None:
        self.start, self.started_at = time.monotonic(), datetime.now(UTC).isoformat()
        self.path, self.name, self.since = path, "runner_entry", 0.0
        self.spans: list[Json] = []

    def phase(self, name: str) -> None:
        now = time.monotonic() - self.start
        span = dict(phase=self.name, start=self.since, end=now)
        self.spans.append(span)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as stream:
            stream.write(json.dumps(dict(envelope(), **span)) + "\n")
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
    """Require the exact public projection and matching sealed answer suffixes."""
    if len(rows) != 280 or len({r["item_id"] for r in rows}) != 280:
        raise ValueError("shard_identity_drift")
    for i, row in enumerate(rows):
        a, u, n = row["answer_start"], row["answer_start_uncond"], row["answer_token_count"]
        if (
            set(row) != PUBLIC_FIELDS
            or row["selection_order"] != i
            or row["static_role"] != "TRAIN300"
            or not row["answer"].strip()
            or not row["context"].strip()
            or not 0 < a < a + n <= 1024
            or not 0 < u < u + n <= 1024
            or a + n != len(row["tokens_cond"])
            or u + n != len(row["tokens_uncond"])
            or a + n != row["total_tokens_cond"]
            or u + n != row["total_tokens_uncond"]
            or row["tokens_cond"][a:] != row["tokens_uncond"][u:]
        ):
            raise ValueError("public_projection_or_alignment_drift")


def source(root: Path) -> Json:
    """Authenticate public inputs and the unchanged runtime before GPU admission."""
    refs = [dict(path=str(root / name), sha256=digest) for name, digest in PINS.items()]
    authority, runtime = [read(r) for r in refs]
    cfg, public = runtime["qualified_runtime_config_pad1024"], authority["public_roster_reference"]
    if (
        canonical_hash(cfg) != CONFIG_PIN
        or public["sha256"] != SHARD_PIN
        or runtime["pad1024_runtime_ready_score"] != 1
        or runtime["dual_pass_isolation_ready_score"] != 1
        or authority["acl_cohort_authority_ready_score"] != 1
    ):
        raise ValueError("unqualified_authority_or_runtime")
    all_rows = read(public)["rows"]
    if len(all_rows) != 840 or len({r["context_sha256"] for r in all_rows}) != 840:
        raise ValueError("public_roster_identity_drift")
    rows = all_rows[:280]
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
        roster=rows,
        pad_token_id=runtime["work"]["pad_token_id"],
        device_uuid=next(g["uuid"] for g in runtime["gpu_telemetry"]["samples"] if g["index"] == 1),
        source_references=[*refs, public, *native],
        code_references=[
            ref(ROOT / p)
            for p in [
                *OWNED,
                TEST,
                "python/carnot/reporting/pad1024_runtime_worker_9981.py",
                "python/carnot/reporting/mmlupro_logits_a_9954.py",
                "python/carnot/reporting/readme_logits_a_9903.py",
                "openspec/capabilities/v842-acl-logits-a-9983/spec.md",
            ]
        ],
    )


def prepare(model: Any, row: Json) -> list[int]:
    """Retokenize both literal prompts without touching annotation data."""
    for mode, prefix, start in [
        (
            "cond",
            f"Context:\n{row['context']}\n\nQuestion:\n{row['question']}\n\nAnswer:\n",
            row["answer_start"],
        ),
        ("uncond", f"Question:\n{row['question']}\n\nAnswer:\n", row["answer_start_uncond"]),
    ]:
        before = list(model.tokenize(prefix.encode(), add_bos=False, special=False))
        ids = list(model.tokenize((prefix + row["answer"]).encode(), add_bos=False, special=False))
        if before != ids[:start] or len(before) != start or ids != row["tokens_" + mode]:
            raise ValueError("literal_token_alignment_drift")
    return list(row["tokens_cond"][row["answer_start"] :])


def features(c: Any, u: Any, tokens: list[int]) -> Json:
    """Retain vocabulary diagnostics from the same frozen T+1 rows, without training."""
    result: Json = retained_features(c, u, tokens)
    p = result["token_potentials"]
    result["evidence_alignment"] = dict(
        diagnostic_only=True,
        paper="https://arxiv.org/abs/2608.15804",
        scope="Causal evidence-conditioned predictability proxy; no masked encoder or evidence attribution",
        formula="p(answer_token|context,question,answer_prefix); logp_cond-logp_uncond",
        predictability_t=np.exp(-np.asarray(p["conditional"]["nll_t"])).tolist(),
        log_predictability_gain_t=(-np.asarray(p["ctx"]["nll_t"])).tolist(),
    )
    guri: Json = dict(
        diagnostic_only=True,
        paper="https://arxiv.org/abs/2610.19996",
        scope="Top-k identity/probability and margin ingredients; no trained GURI score",
        k=min(10, np.shape(c)[1]),
        stability_basis="conditional versus unconditional at identical answer positions",
    )
    for mode, raw in [("conditional", c), ("unconditional", u)]:
        z = np.asarray(raw[:-1], dtype=np.float64)
        k = guri["k"]
        indices = np.argpartition(z, -k, axis=1)[:, -k:]
        top = np.take_along_axis(z, indices, axis=1)
        order = np.lexsort((indices, -top), axis=1)
        ids = np.take_along_axis(indices, order, axis=1)
        logits = np.take_along_axis(z, ids, axis=1)
        lse = -np.asarray(p[mode]["M_t"])
        guri[mode] = dict(
            topk_token_ids_t=ids.tolist(),
            topk_logits_t=logits.tolist(),
            topk_probabilities_t=np.exp(logits - lse[:, None]).tolist(),
            topk_margin_from_top1_t=(logits[:, :1] - logits).tolist(),
        )
    guri["topk_jaccard_t"] = [
        len(set(a) & set(b)) / len(set(a) | set(b))
        for a, b in zip(
            guri["conditional"]["topk_token_ids_t"],
            guri["unconditional"]["topk_token_ids_t"],
            strict=True,
        )
    ]
    guri["top1_top2_margin_abs_delta_t"] = np.abs(
        np.asarray(result["semantic_energy"]["conditional"]["top1_top2_margin_t"])
        - np.asarray(result["semantic_energy"]["unconditional"]["top1_top2_margin_t"])
    ).tolist()
    result["gray_box_stability"] = guri
    return result


def trace(row: Json, tokens: list[int], offsets: list[list[int]], values: Json) -> Json:
    value: Json = retained_trace(row, tokens, offsets, values)
    value.update(
        evidence_alignment=values["evidence_alignment"],
        gray_box_stability=values["gray_box_stability"],
        offset_basis="half-open UTF-8 answer bytes",
        contrastive_grounding_gain_t=values["concor"]["gain_t"],
    )
    return value


def collect(work: Json, raw: Path, clock: Clock, budget_s: float = 3300) -> Json:
    """Run exactly two passes per item and release the model even after native failure."""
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
        lease = GpuLease.acquire(
            runtime_dir=os.environ.get("CARNOT_GPU_LEASE_RUNTIME_DIR", "/tmp/carnot-gpu-leases"),
            task_id=TASK,
            device_uuid=gpu["uuid"],
            expected_model=cfg["llama_kwargs"]["model_path"],
            vram_before_mb=gpu["used_mb"],
            ttl_s=3400,
        )
        lease.transition("admitted")
        lease.transition("loading")
        clock.phase("model_load")
        model = operation("model_load", lambda: llama_cpp.Llama(**cfg["llama_kwargs"]))
        if (
            model.metadata.get("general.architecture") != "qwen35"
            or model.token_eos() != work["pad_token_id"]
        ):
            raise ValueError("model_identity_drift")
        gpu = gpu_sample("resident")
        result["gpu_telemetry"].append(gpu)
        lease.transition("resident", vram_mb=gpu["used_mb"])
        lease.transition("inferencing")
        for i, row in enumerate(work["roster"]):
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
                clock.phase("forward_" + mode)
                z = operation(
                    "forward",
                    lambda: forward(model, row["tokens_" + mode], work["pad_token_id"], llama_cpp),
                )
                arrays.append(z[start - 1 : start + len(tokens)].copy())
                del z
                lease.heartbeat()
            clock.phase("cpu_features")
            c, u = arrays
            values = features(c, u, tokens)
            completed = dict(
                item_id=row["item_id"],
                selection_order=i,
                status="completed",
                token_ids=tokens,
                features=values,
            )
            token_trace = trace(row, tokens, offsets, values)
            clock.phase("checkpoint")
            atomic_json(
                raw / "checkpoints" / f"{i:03}.json",
                dict(envelope(), row=completed, token_trace=token_trace),
            )
            result["rows"].append(completed)
            result["token_traces"].append(token_trace)
            if i % 10 == 0:
                clock.phase("raw_archive_and_spot_check")
                pair: Json = dict(item_id=row["item_id"], selection_order=i)
                for mode, z in [("conditional", c), ("unconditional", u)]:
                    path = raw / f"{i:03}-{mode}.npy"
                    np.save(path, np.asarray(z, dtype=np.float32), allow_pickle=False)
                    pair[mode] = ref(path)
                    loaded = read(pair[mode])
                    error = float(np.max(np.abs(loaded - z)))
                    result["spot_checks"].append(
                        dict(
                            selection_order=i,
                            mode=mode,
                            max_abs_logit_error=error,
                            passed=bool(np.array_equal(loaded, z)),
                        )
                    )
                result["raw_pairs"].append(pair)
            if (i + 1) % 20 == 0:
                progress(f"items={i + 1}/280 forwards={2 * (i + 1)}/560")
                result["gpu_telemetry"].append(gpu_sample("inference"))
        result["spot_check_max_abs_logit_error"] = max(
            r["max_abs_logit_error"] for r in result["spot_checks"]
        )
        progress(
            "spot_check_complete max_abs_logit_error="
            + str(result["spot_check_max_abs_logit_error"])
        )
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
        and len(runtime["rows"]) == 280
        and [r["item_id"] for r in runtime["rows"]] == [r["item_id"] for r in work["roster"]]
        and all(r["status"] == "completed" for r in runtime["rows"])
        and len(runtime["token_traces"]) == 280
        and [p["selection_order"] for p in runtime["raw_pairs"]] == list(range(0, 280, 10))
        and len(runtime["spot_checks"]) == 56
        and all(s["passed"] for s in runtime["spot_checks"])
        and runtime["spot_check_max_abs_logit_error"] == 0.0
        and runtime["label_access_count"] == 0
        and runtime.get("lease_release", {}).get("released") is True
        and not validate_current_work_receipt(receipt)
        and receipt["invocation_counts"]["model_loads_completed"] == 1
        and receipt["invocation_counts"].get("forward_calls_completed") == 560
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
    )
    atomic_json(raw / "task-clock.json", timestamps)
    score = ready(work, runtime, checks, coverage)
    verdict = "positive" if score else ("blocked" if runtime["error"] else "disqualified")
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
    return dict(
        envelope(),
        run_date=date,
        random_seed=8199687,
        duration_s=time.monotonic() - clock.start,
        task_classification="compute_bound",
        inference_substrate=SUBSTRATE,
        runner_identity=identity(),
        runner_selection="single_gpu_leased_gpu1",
        concurrent_model_count=1,
        phase_timing_basis="append-only disjoint closed CLOCK_MONOTONIC intervals since runner entry; measurements only",
        phase_timings_s=list(clock.spans),
        phase_timing_log_reference=ref(clock.path),
        task_timestamps=timestamps,
        task_clock_reference=ref(raw / "task-clock.json"),
        task_started_at=clock.started_at,
        task_ended_at=timestamps["ended_at_utc"],
        gpu_telemetry=dict(
            task_id=TASK,
            experiment_id=9983,
            samples=runtime["gpu_telemetry"],
            monitor_available=observed,
            concurrent_model_count=1,
            runner_selection="single_gpu_leased_gpu1",
        ),
        gpu_monitor_available=observed,
        health_run=dict(health, affects_gate=False),
        honest_verdict="complete_" + verdict + "_v842_acl_logits_a",
        verdict_class=verdict,
        acl_logits_a_ready_score=score,
        shard_id="A",
        shard_item_count=len(rows),
        item_count=len(rows),
        total_live_forwards=runtime["current_work_receipt"]["invocation_counts"].get(
            "forward_calls_completed", 0
        ),
        raw_npy_pair_count=len(runtime["raw_pairs"]),
        raw_pair_count=len(runtime["raw_pairs"]),
        spot_check_max_abs_logit_error=runtime["spot_check_max_abs_logit_error"],
        spot_check_basis="56 exact CPU save/load comparisons to live arrays; no determinism re-forward",
        shard_features_reference=ref(raw / "features.json"),
        token_traces_reference=ref(raw / "token-traces.json"),
        raw_npy_manifest_reference=ref(raw / "raw-pairs.json"),
        raw_pairs_manifest_reference=ref(raw / "raw-pairs.json"),
        work_reference=ref(raw / "work.json"),
        runtime_reference=ref(raw / "runtime.json"),
        rows=rows,
        per_unit_rows=rows,
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        current_work_receipts=[runtime["current_work_receipt"]],
        measurement_error=runtime["error"],
        qualified_runtime_config_pad1024=work["config"],
        methodology="Frozen qualified GPU1 pad1024 dual teacher forcing, no generation or annotations. "
        "T+1 rows provide spill normalizers without extra inference. Vocabulary free energy and margin "
        "are Semantic Energy ingredients, without semantic clustering or hidden-layer activations. "
        "Grounding gain is a label-free CONCOR ingredient, not a ground-truth candidate-pair CGM. "
        "Yamada/Arase causal predictability proxy and GURI top-k identities/probabilities/margins "
        "are diagnostic ingredients, without masked encoder, learned evidence alignment or trained GURI. "
        "Exp9981 provides runtime determinism qualification; this run spot-checks archive fidelity. "
        "Readiness measures collection integrity, not hallucination detection efficacy.",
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
                "shard_features_reference",
                "token_traces_reference",
                "raw_npy_manifest_reference",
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
            row = runtime["rows"][pair["selection_order"]]
            if (
                c.dtype != np.float32
                or u.dtype != np.float32
                or features(c, u, row["token_ids"]) != row["features"]
            ):
                raise ValueError("raw_feature_drift")
        expected = ready(
            work, runtime, value["gate_check_summary"], value["owned_statement_coverage"]
        )
        verdict = "positive" if expected else ("blocked" if runtime["error"] else "disqualified")
        if (
            value["milestone"] != MILESTONE
            or value["task_id"] != TASK
            or value["experiment_id"] != 9983
            or value["acl_logits_a_ready_score"] != expected
            or value["verdict_class"] != verdict
            or value["honest_verdict"] != "complete_" + verdict + "_v842_acl_logits_a"
            or value["gate_policy"] != POLICY
            or value["label_access_count"] != 0
            or value["shard_item_count"] != len(runtime["rows"])
            or value["raw_npy_pair_count"] != len(manifest["rows"])
            or value["total_live_forwards"]
            != runtime["current_work_receipt"]["invocation_counts"].get(
                "forward_calls_completed", 0
            )
            or value["task_timestamps"] != read(value["task_clock_reference"])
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
    importers = code_importers(ROOT, OWNED, TEST)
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
        checks.append(command(name, argv, raw / "validation", 300))
        progress(name + "_after passed=" + str(checks[-1]["passed"]))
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
    return checks, coverage


def heartbeat(stop: threading.Event) -> None:
    while not stop.wait(45):
        progress("heartbeat native or validation call still active")


def main(argv: list[str] | None = None) -> int:
    """Own the entry clock, validate current code, collect once and publish bounded health."""
    clock = Clock(Path("/tmp/exp9983-unused-phase-path"))
    progress("startup runner-entry monotonic clock initialized")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261208", choices=["20261208"])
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
        clock.phase("owned_gates")
        checks, coverage = qualify(raw / "checks")
        assert checks and all(r["passed"] for r in checks), "owned gates failed"
        clock.phase("authentication")
        progress("authentication_before")
        work = source(ROOT)
        progress("authentication_after")
        saved = dict(os.environ)
        for key in list(os.environ):
            if key.startswith(("CUDA_", "GGML_CUDA_")) or key == "CUBLAS_WORKSPACE_CONFIG":
                del os.environ[key]
        os.environ.update(work["config"]["env_vars"])
        try:
            runtime = collect(
                work,
                raw / "worker",
                clock,
                budget_s=max(0, 3300 - (time.monotonic() - clock.start)),
            )
        finally:
            os.environ.clear()
            os.environ.update(saved)
        candidate = raw / "candidate.json"
        health: Json = dict(ran=[], failed=[], timeouts=[], affects_gate=False)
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
                    "import runpy; runpy.run_path("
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
            publish(
                candidate, build(work, runtime, checks, coverage, health, raw, args.date, clock)
            )
            for name, arguments in plans:
                progress(name + "_before")
                result = command(name, arguments, raw / round_name, 180)
                checks[:] = [r for r in checks if r["name"] != name]
                checks.append(verifier_check(result) if name == "adversarial" else result)
                progress(name + "_after passed=" + str(checks[-1]["passed"]))
        clock.phase("health_run")
        progress("health_run_before")
        health = health_run(raw / "health", budget=300)
        progress("health_run_after")
        clock.phase("publication")
        clock.phase("complete")
        artifact = build(work, runtime, checks, coverage, health, raw, args.date, clock)
        publish(args.output, artifact)
        progress(
            "FINAL "
            + artifact["honest_verdict"]
            + " items="
            + str(artifact["shard_item_count"])
            + " forwards="
            + str(artifact["total_live_forwards"])
        )
        return 0
    finally:
        stop.set()
        thread.join()
