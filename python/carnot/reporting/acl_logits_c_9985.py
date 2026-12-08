"""Collect public ACL logits with a fixed forward budget and replayable evidence.

The qualified native forward owns state reset. This module owns admission,
archives, label-free diagnostics and the current milestone readiness decision.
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
from carnot.reporting.acl_cohort_authority_9966 import validate_public
from carnot.reporting.current_work_receipt import (
    atomic_json,
    build_current_work_receipt,
    canonical_hash,
    sha256_file,
    validate_current_work_receipt,
)
from carnot.reporting.mmlupro_logits_b_9955 import features as base_features
from carnot.reporting.mmlupro_logits_b_9955 import trace as base_trace
from carnot.reporting.pad1024_runtime_9981 import exact, vector_hash
from carnot.reporting.pad1024_runtime_runner_9981 import command
from carnot.reporting.pad1024_runtime_worker_9981 import forward, telemetry
from carnot.reporting.readme_logits_b_9904 import TEMPLATES, token_offsets
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME, TASK, MILESTONE = "experiment_9985_v842_acl_logits_c", "exp9985-acl-logits-c", "2026.12.842"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v842_acl_logits_c_9985.py"
OWNED = ["python/carnot/reporting/acl_logits_c_9985.py", CLI]
POLICY = "current_milestone_only_v1"
MODEL_HASH = "sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169"
PINS = {
    "results/experiment_9980_v842_acl_cohort_authority.json": "sha256:c6db9adff9d610e544fb20891fd3cc6cb377acd26e90e9408169bd93a8cc757f",
    "results/experiment_9981_v842_pad1024_runtime_determinism.json": "sha256:dce10001e92f01918b52566cf24611fdc34be3d2856e06ed985c5b1f7cd1a4ff",
}
ROSTER_PIN = "sha256:99451b9a99341f0bf64214997207731f2d8e2cdc60840c1cba44c08bb4c4278f"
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


def progress(message: str) -> None:
    """Flush boundaries so native calls remain distinguishable from a stalled runner."""
    print("[exp9985] " + message, flush=True)


def envelope() -> Json:
    """Bind every data sidecar to the frozen model and this task."""
    return dict(
        experiment_id=9985,
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        target_model=dict(
            hf_id="unsloth/Qwen3.8-27B-GGUF",
            sha256=MODEL_HASH,
            quantization="Q4_K_M",
            physical_gpu=1,
        ),
        MODEL_SPECS=["unsloth/Qwen3.8-27B-GGUF"],
        generated_tokens=0,
        label_access_count=0,
        verifier_is_oracle=False,
        inference_substrate_class="model_load_no_generation",
    )


class Clock:
    """Append closed, disjoint intervals without changing previous measurements."""

    def __init__(
        self, path: Path, entry: float | None = None, started_at: str | None = None
    ) -> None:
        self.start = time.monotonic() if entry is None else entry
        self.started_at = started_at or datetime.now(UTC).isoformat()
        self.path, self.name, self.since = path, "startup", 0.0
        self.spans: list[Json] = []

    def phase(self, name: str) -> None:
        now = time.monotonic() - self.start
        span = dict(phase=self.name, start=self.since, end=now)
        self.spans.append(span)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as stream:
            stream.write(json.dumps(dict(envelope(), **span)) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self.name, self.since = name, now
        progress("phase=" + name)


def ref(path: Path) -> Json:
    return dict(path=str(path.resolve()), sha256=sha256_file(path))


def read(receipt: Json) -> Any:
    """Reject private paths before even hashing their bytes, including symlinks."""
    path = Path(receipt["path"])
    if any(
        "label" in p.lower() or "vault" in p.lower() for p in (*path.parts, *path.resolve().parts)
    ):
        raise ValueError("label_or_vault_access_forbidden")
    if sha256_file(path) != receipt["sha256"]:
        raise ValueError("reference_hash_drift")
    return (
        np.load(path, allow_pickle=False)
        if path.suffix == ".npy"
        else json.loads(path.read_bytes())
    )


def source(root: Path) -> Json:
    """Authenticate public authority, exact runtime and native bytes before admission."""
    refs = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    authority, runtime = [read(r) for r in refs]
    cfg = runtime["qualified_runtime_config_pad1024"]
    public = authority["public_roster_reference"]
    if (
        canonical_hash(cfg) != CONFIG_PIN
        or public["sha256"] != ROSTER_PIN
        or authority["acl_cohort_authority_ready_score"] != 1
        or runtime["pad1024_runtime_ready_score"] != 1
        or runtime["dual_pass_isolation_ready_score"] != 1
    ):
        raise ValueError("unqualified_authority_or_runtime")
    rows = read(public)["rows"]
    validate_public(rows)
    native = [
        dict(path=cfg["llama_kwargs"]["model_path"], sha256=MODEL_HASH),
        *runtime["work"]["native_libraries"],
    ]
    if any(sha256_file(Path(r["path"])) != r["sha256"] for r in native):
        raise ValueError("model_or_native_hash_drift")
    work = dict(
        envelope(),
        config=cfg,
        roster=rows[560:840],
        pad_token_id=runtime["work"]["pad_token_id"],
        device_uuid=next(g["uuid"] for g in runtime["gpu_telemetry"]["samples"] if g["index"] == 1),
        source_references=[*refs, public, *native],
        code_references=[
            ref(ROOT / p)
            for p in [
                *OWNED,
                TEST,
                "openspec/capabilities/v842-acl-logits-c-9985/spec.md",
                "python/carnot/reporting/pad1024_runtime_worker_9981.py",
                "python/carnot/reporting/mmlupro_logits_b_9955.py",
                "python/carnot/reporting/readme_logits_b_9904.py",
            ]
        ],
    )
    return work


def prepare(model: Any, row: Json) -> list[int]:
    """Retokenize prompts so sealed answer slices cannot silently shift."""
    for mode, suffix in [("conditional", "cond"), ("unconditional", "uncond")]:
        template = str(TEMPLATES[mode])
        prompt = template.format(**dict(row, answer=row["answer"]))
        prefix = prompt[: -len(row["answer"])]
        ids = list(model.tokenize(prompt.encode(), add_bos=False, special=False))
        before = list(model.tokenize(prefix.encode(), add_bos=False, special=False))
        start = row["answer_start" if suffix == "cond" else "answer_start_uncond"]
        if ids != row["tokens_" + suffix] or ids[: len(before)] != before or len(before) != start:
            raise ValueError("literal_token_alignment_drift")
    tokens = list(row["tokens_cond"][row["answer_start"] :])
    if tokens != row["tokens_uncond"][row["answer_start_uncond"] :]:
        raise ValueError("conditional_unconditional_answer_drift")
    return tokens


def features(c: Any, u: Any, tokens: list[int]) -> Json:
    """Retain logit diagnostics; trained alignment and detector outputs are not inferred."""
    result = base_features(c, u, tokens)
    topk: Json = {}
    for mode, raw in [("conditional", c), ("unconditional", u)]:
        z = np.asarray(raw[:-1], dtype=np.float64)
        k = min(5, z.shape[1])
        ids = np.sort(np.argpartition(-z, k - 1, axis=1)[:, :k], axis=1)
        ids = np.take_along_axis(
            ids, np.argsort(-np.take_along_axis(z, ids, axis=1), axis=1, kind="stable"), axis=1
        )
        scores = np.take_along_axis(z, ids, axis=1)
        normalizer = -np.asarray(result["semantic_energy"][mode]["free_energy_t"])
        topk[mode] = dict(
            token_ids=ids.tolist(),
            logits=scores.tolist(),
            probabilities=np.exp(scores - normalizer[:, None]).tolist(),
            top1_top2_margin_t=(scores[:, 0] - scores[:, 1]).tolist(),
        )
    topk["overlap_fraction_t"] = [
        len(set(a) & set(b)) / len(a)
        for a, b in zip(
            topk["conditional"]["token_ids"], topk["unconditional"]["token_ids"], strict=True
        )
    ]
    topk["margin_change_t"] = (
        np.asarray(topk["conditional"]["top1_top2_margin_t"])
        - np.asarray(topk["unconditional"]["top1_top2_margin_t"])
    ).tolist()
    candidate = np.asarray(tokens)
    competitors = np.asarray(c[:-1], dtype=np.float64).copy()
    index = np.arange(len(tokens))
    competitors[index, candidate] = -np.inf
    rival = competitors.argmax(axis=1)
    c64, u64 = np.asarray(c, dtype=np.float64), np.asarray(u, dtype=np.float64)
    margin = (c64[index, candidate] - c64[index, rival]) - (
        u64[index, candidate] - u64[index, rival]
    )
    result.update(
        topk=topk,
        concor_candidate_margin=dict(
            competitor_token_ids=rival.tolist(),
            margin_t=margin.astype(np.float64).tolist(),
            diagnostic_only=True,
            formula="(c_answer-c_competitor)-(u_answer-u_competitor); competitor=argmax_c_except_answer",
        ),
        input_evidence_predictability=dict(
            conditional_probability_t=np.exp(
                -np.asarray(result["token_potentials"]["conditional"]["nll_t"])
            ).tolist(),
            context_log_probability_gain_t=result["concor"]["gain_t"],
            learned_source_alignment_measured=False,
            diagnostic_only=True,
        ),
    )
    return result


def trace(row: Json, tokens: list[int], offsets: list[list[int]], values: Json) -> Json:
    return dict(
        base_trace(row, tokens, offsets, values),
        topk=values["topk"],
        concor_candidate_margin=values["concor_candidate_margin"],
        input_evidence_predictability=values["input_evidence_predictability"],
    )


def empty_runtime(error: str | None = None) -> Json:
    return dict(
        envelope(),
        rows=[],
        token_traces=[],
        raw_pairs=[],
        spot_checks=[],
        error=error,
        gpu_telemetry=[],
        spot_check_max_abs_logit_error=None,
    )


def collect(work: Json, raw: Path, clock: Clock) -> Json:
    """Preserve partial work and always release the sole model and exclusive lease."""
    import llama_cpp

    raw.mkdir(parents=True, exist_ok=True)
    began = time.monotonic_ns()
    result = empty_runtime()
    events: list[Json] = []
    model: Any = None
    lease: Any = None

    def sample(name: str) -> Json:
        value = dict(
            telemetry(1),
            **envelope(),
            phase=name,
            runner_identity=dict(pid=os.getpid(), host=platform.node()),
            concurrent_model_count=1,
            runner_selection="single_gpu_leased_gpu1",
        )
        result["gpu_telemetry"].append(value)
        return value

    def operation(name: str, fn: Any, phase: str | None = None) -> Any:
        if time.monotonic() - clock.start >= 3300:
            raise RuntimeError("measurement_deadline")
        clock.phase(phase or name)
        event = dict(
            call_id=str(len(events)),
            operation=name,
            scope="current",
            transport="owned_runtime",
            run_id=raw.name,
            owner_pid=os.getpid(),
        )
        events.append(dict(event, state="attempted", monotonic_ns=time.monotonic_ns()))
        atomic_json(raw / "events.json", dict(envelope(), events=events))
        progress(name + "_before")
        state = "failed"
        try:
            value = fn()
            state = "completed"
            return value
        finally:
            events.append(dict(event, state=state, monotonic_ns=time.monotonic_ns()))
            atomic_json(raw / "events.json", dict(envelope(), events=events))
            progress(name + "_after")

    try:
        cfg = work["config"]
        actual = {
            k: v
            for k, v in os.environ.items()
            if k.startswith(("CUDA_", "GGML_CUDA_")) or k == "CUBLAS_WORKSPACE_CONFIG"
        }
        if actual != cfg["env_vars"] or not llama_cpp.llama_supports_gpu_offload():
            raise ValueError("qualified_environment_or_cuda_unavailable")
        gpu = sample("before_load")
        if gpu.get("uuid") != work["device_uuid"]:
            raise ValueError("verified_device_drift")
        clock.phase("lease_admission")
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
        model = operation("model_load", lambda: llama_cpp.Llama(**cfg["llama_kwargs"]))
        if (
            model.metadata.get("general.architecture") != "qwen35"
            or model.token_eos() != work["pad_token_id"]
        ):
            raise ValueError("model_identity_drift")
        lease.transition("resident", vram_mb=sample("resident")["used_mb"])
        lease.transition("inferencing")
        for index, row in enumerate(work["roster"]):
            clock.phase("tokenization")
            tokens = prepare(model, row)
            offsets = token_offsets(model, tokens, row["answer"])
            arrays = []
            for mode, start in [
                ("cond", row["answer_start"]),
                ("uncond", row["answer_start_uncond"]),
            ]:
                z = operation(
                    "forward",
                    lambda: forward(model, row["tokens_" + mode], work["pad_token_id"], llama_cpp),
                    "forward_" + mode,
                )
                arrays.append(z[start - 1 : start + len(tokens)].copy())
                lease.heartbeat()
            c, u = arrays
            clock.phase("feature_reduction")
            values = features(c, u, tokens)
            completed = dict(
                envelope(),
                item_id=row["item_id"],
                selection_order=row["selection_order"],
                status="completed",
                token_ids=tokens,
                features=values,
                conditional_sha256=vector_hash(c),
                unconditional_sha256=vector_hash(u),
            )
            result["rows"].append(completed)
            result["token_traces"].append(trace(row, tokens, offsets, values))
            clock.phase("checkpoint_persistence")
            atomic_json(raw / "checkpoints" / f"{index:03}.json", completed)
            if index % 10 == 0:
                clock.phase("raw_archive_spot_check")
                archive = dict(
                    envelope(), item_id=row["item_id"], selection_order=row["selection_order"]
                )
                for mode, z in [("conditional", c), ("unconditional", u)]:
                    path = raw / f"step-{index:03}-{mode}.npy"
                    np.save(path, np.asarray(z, dtype=np.float32), allow_pickle=False)
                    archive[mode] = ref(path)
                    result["spot_checks"].append(
                        dict(
                            selection_order=row["selection_order"],
                            mode=mode,
                            **exact(z, read(archive[mode])),
                        )
                    )
                result["raw_pairs"].append(archive)
                progress(f"spot_check_complete order={row['selection_order']}")
            if (index + 1) % 20 == 0:
                progress(f"items={index + 1}/280 live_forwards={2 * (index + 1)}/560")
                sample("inference")
        result["spot_check_max_abs_logit_error"] = max(
            r["max_abs_logit_error"] for r in result["spot_checks"]
        )
        progress("spot_checks_after error=" + str(result["spot_check_max_abs_logit_error"]))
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
                lease.transition(
                    "validating",
                    vram_mb=sample("after_unload").get("used_mb"),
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
            inference_substrate="live_gpu1_qwen38_27b_pad1024_dual_pass",
            inference_substrate_class="model_load_no_generation",
            execution_venue="host",
            inference_substrate_details=dict(generated_tokens=0),
            started_monotonic_ns=began,
            ended_monotonic_ns=time.monotonic_ns(),
        )
        atomic_json(raw / "runtime.json", result)
        progress("model_unload_after")
    return result


def verifier_check(report: Json, timed_out: bool, exit_code: int) -> bool:
    """Clean and informational reports pass only when every safety field agrees."""
    return bool(
        not timed_out
        and report.get("loaded") is True
        and report.get("max_severity", 2) <= 0
        and report.get("warning_count", 1) == 0
        and report.get("critical_count", 1) == 0
        and all(f.get("severity") == "info" for f in report.get("flags", []))
        and exit_code in (0, 1)
    )


def ready(work: Json, runtime: Json, checks: list[Json], coverage: Json) -> int:
    """Reduce only owned gates and measured integrity; health does not enter this API."""
    receipt = runtime.get("current_work_receipt", {})
    return int(
        not runtime["error"]
        and len(runtime["rows"]) == 280
        and [r["item_id"] for r in runtime["rows"]] == [r["item_id"] for r in work["roster"]]
        and all(r["status"] == "completed" for r in runtime["rows"])
        and [r["selection_order"] for r in runtime["raw_pairs"]] == list(range(560, 840, 10))
        and len(runtime["token_traces"]) == 280
        and len(runtime["spot_checks"]) == 56
        and all(r["passed"] for r in runtime["spot_checks"])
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


def publish(path: Path, artifact: Json) -> None:
    artifact["reproducibility_checksum"] = canonical_hash(
        {k: v for k, v in artifact.items() if k != "reproducibility_checksum"}
    )
    atomic_json(path, artifact)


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
    """Keep bulky evidence in hashed sidecars and disclose limitations in the primary."""
    for name, value in [
        ("work", work),
        ("runtime", runtime),
        ("features", dict(envelope(), rows=runtime["rows"])),
        ("raw-pairs", dict(envelope(), rows=runtime["raw_pairs"])),
        (
            "token-traces",
            dict(
                envelope(),
                rows=runtime["token_traces"],
                offset_basis="half-open UTF-8 answer bytes",
            ),
        ),
    ]:
        atomic_json(raw / (name + ".json"), value)
    score = ready(work, runtime, checks, coverage)
    verdict = (
        "positive" if score else "blocked" if runtime.get("upstream_blocked") else "disqualified"
    )
    rows = [
        dict(
            item_id=r["item_id"],
            selection_order=r["selection_order"],
            status=r["status"],
            token_count=len(r["token_ids"]),
            absolute_metric=1.0,
        )
        for r in runtime["rows"]
    ]
    observed = any(s.get("status") == "measured" for s in runtime["gpu_telemetry"])
    clock.phase(clock.name)
    end = datetime.now(UTC).isoformat()
    return dict(
        envelope(),
        run_date=date,
        verdict_class=verdict,
        honest_verdict="complete_positive_v842_acl_logits_c"
        if score
        else verdict + "_v842_acl_logits_c",
        acl_logits_c_ready_score=score,
        health_run=health,
        rows=rows,
        per_unit_rows=rows,
        runner_identity=dict(
            pid=os.getpid(), host=platform.node(), executable=sys.executable, cli=CLI
        ),
        runner_selection="single_gpu_leased_gpu1",
        concurrent_model_count=1,
        phase_timing_basis="append-only disjoint monotonic seconds since runner entry; no filesystem timestamps",
        phase_timings_s=list(clock.spans),
        task_clock_reference=ref(clock.path),
        task_timestamps=dict(
            started_utc=clock.started_at, ended_utc=end, wall_time_s=time.monotonic() - clock.start
        ),
        duration_s=time.monotonic() - clock.start,
        gpu_telemetry=dict(
            task_id=TASK,
            experiment_id=9985,
            samples=runtime["gpu_telemetry"],
            monitor_available=observed,
            concurrent_model_count=1,
            runner_selection="single_gpu_leased_gpu1",
        ),
        gpu_monitor_available=observed,
        shard_id="C",
        shard_item_count=len(rows),
        item_count=len(rows),
        total_live_forwards=runtime.get("current_work_receipt", {})
        .get("invocation_counts", {})
        .get("forward_calls_completed", 0),
        raw_npy_pair_count=len(runtime["raw_pairs"]),
        spot_check_max_abs_logit_error=runtime["spot_check_max_abs_logit_error"],
        spot_check_scope="float32 archive round-trip versus in-memory logits; zero extra GPU passes; determinism qualified by Exp9981",
        shard_features_reference=ref(raw / "features.json"),
        token_traces_reference=ref(raw / "token-traces.json"),
        raw_npy_manifest_reference=ref(raw / "raw-pairs.json"),
        work_reference=ref(raw / "work.json"),
        runtime_reference=ref(raw / "runtime.json"),
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        measurement_error=runtime["error"],
        current_work_receipts=[runtime["current_work_receipt"]]
        if "current_work_receipt" in runtime
        else [],
        qualified_runtime_config_pad1024=work.get("config"),
        random_seed=8199687,
        task_classification="compute_bound",
        inference_substrate="live_gpu1_qwen38_27b_pad1024_dual_pass",
        methodology="Exactly two teacher-forced padded passes per item, no generation or evaluator access. "
        "Free energy and margin are vocabulary-logit diagnostics, not semantic clustering or hidden activations. "
        "Input predictability is a logit proxy, not Yamada-Arase learned evidence alignment. "
        "GURI-inspired top-k identity/margin traces are detector inputs, not a trained GURI score. "
        "CONCOR-style margin uses the conditional strongest non-answer competitor, not labeled candidate pairs. "
        "Readiness establishes collection integrity, not downstream verification or localization accuracy.",
    )


def replay(path: Path) -> Json:
    """Authenticate custody and recompute archived features without native inference."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        if canonical_hash(value) != checksum:
            raise ValueError("artifact_checksum_drift")
        work, runtime, table, manifest, traces = [
            read(value[k])
            for k in [
                "work_reference",
                "runtime_reference",
                "shard_features_reference",
                "raw_npy_manifest_reference",
                "token_traces_reference",
            ]
        ]
        for receipt in [
            *work.get("source_references", []),
            *work.get("code_references", []),
            value["task_clock_reference"],
        ]:
            if sha256_file(Path(receipt["path"])) != receipt["sha256"]:
                raise ValueError("source_or_code_drift")
        if (
            table["rows"] != runtime["rows"]
            or manifest["rows"] != runtime["raw_pairs"]
            or traces["rows"] != runtime["token_traces"]
        ):
            raise ValueError("sidecar_drift")
        for row, t, sealed in zip(runtime["rows"], traces["rows"], work["roster"], strict=True):
            offsets = t["answer_byte_offsets"]
            if (
                len(offsets) != len(row["token_ids"])
                or not offsets
                or row["token_ids"] != sealed["tokens_cond"][sealed["answer_start"] :]
                or [0, *[e for _, e in offsets[:-1]]] != [s for s, _ in offsets]
                or any(e <= s for s, e in offsets)
                or offsets[-1][1] != len(sealed["answer"].encode())
                or trace(row, row["token_ids"], offsets, row["features"]) != t
            ):
                raise ValueError("trace_drift")
        for pair in manifest["rows"]:
            c, u = [read(pair[mode]) for mode in ("conditional", "unconditional")]
            row = runtime["rows"][pair["selection_order"] - 560]
            if (
                c.dtype != np.float32
                or u.dtype != np.float32
                or features(c, u, row["token_ids"]) != row["features"]
                or vector_hash(c) != row["conditional_sha256"]
                or vector_hash(u) != row["unconditional_sha256"]
            ):
                raise ValueError("raw_feature_drift")
        score = ready(work, runtime, value["gate_check_summary"], value["owned_statement_coverage"])
        verdict = (
            "positive"
            if score
            else "blocked"
            if runtime.get("upstream_blocked")
            else "disqualified"
        )
        expected = dict(
            envelope(),
            acl_logits_c_ready_score=score,
            verdict_class=verdict,
            total_live_forwards=runtime.get("current_work_receipt", {})
            .get("invocation_counts", {})
            .get("forward_calls_completed", 0),
            shard_item_count=len(runtime["rows"]),
            raw_npy_pair_count=len(runtime["raw_pairs"]),
        )
        if any(value.get(k) != v for k, v in expected.items()):
            raise ValueError("readiness_or_identity_drift")
        return dict(
            passed=True, archived_pairs_verified=len(manifest["rows"]), label_access_count=0
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Measure only owned statements and every existing test importing owned code."""
    raw.mkdir(parents=True, exist_ok=True)
    py = str(ROOT / ".venv/bin/python")
    progress("ast_importers_before")
    importers = code_importers(ROOT, OWNED, TEST)
    tests = [TEST, *(p for p in importers if p.startswith("tests/"))]
    checks = [
        dict(
            name="ast_importers", passed=True, importers=importers, tests=tests, method="python_AST"
        )
    ]
    progress("ast_importers_after")
    files = [*OWNED, *tests]
    commands = [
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
    for name, argv in commands:
        progress(name + "_before")
        checks.append(command(name, argv, raw / "validation", 240))
        progress(name + "_after passed=" + str(checks[-1]["passed"]))
    cov = Coverage(data_file=str(raw / "coverage"), config_file=False)
    cov.load()
    rows: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        rows.append(dict(path=path, statements=len(statements), excluded=excluded, missing=missing))
    total, missing_count = sum(r["statements"] for r in rows), sum(len(r["missing"]) for r in rows)
    coverage = dict(
        percent_covered=100 * (total - missing_count) / total if total else 0.0,
        excluded=sum(len(r["excluded"]) for r in rows),
        per_file=rows,
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and not missing_count and not coverage["excluded"],
            observed=coverage,
        )
    )
    progress("owned_statement_coverage_after " + str(coverage["percent_covered"]))
    return checks, coverage


def health_run(raw: Path) -> Json:
    """Run repository health once after all gates, retaining full failure output."""
    progress("repository_health_before")
    receipt = command(
        "repository_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], raw, 600
    )
    failures = [
        line
        for key in ("stdout_reference", "stderr_reference")
        for line in Path(receipt[key]["path"]).read_text(errors="replace").splitlines()
        if line.startswith(("FAILED ", "ERROR ", "E "))
    ]
    progress("repository_health_after")
    return dict(
        ran=[receipt["argv"]],
        passed=[receipt["name"]] if receipt["passed"] else [],
        failed=[] if receipt["passed"] else [receipt["name"]],
        timeouts=[receipt["name"]] if receipt["timed_out"] else [],
        failure_details=failures,
        receipts=[receipt],
        affects_gate=False,
    )


def heartbeat(stop: threading.Event) -> None:
    while not stop.wait(45):
        progress("heartbeat native or validation call active")


def main(
    argv: list[str] | None = None, *, entry: float | None = None, started_at: str | None = None
) -> int:
    """Authenticate, collect, qualify, verify and publish one current-work artifact."""
    clock = Clock(Path("/tmp/exp9985-unused-clock"), entry, started_at)
    progress("runner_entry")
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
    clock.path = raw / "phase_clock.jsonl"
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop,), daemon=True)
    thread.start()
    try:
        clock.phase("owned_qualification")
        checks, coverage = qualify(raw / "checks")
        work: Json = dict(envelope(), roster=[], source_references=[], code_references=[])
        runtime = empty_runtime("owned_gates_failed")
        if checks and all(r["passed"] for r in checks):
            clock.phase("source_authentication")
            progress("authentication_before")
            try:
                work = source(ROOT)
                progress("authentication_after")
                saved = dict(os.environ)
                for key in list(os.environ):
                    if key.startswith(("CUDA_", "GGML_CUDA_")) or key == "CUBLAS_WORKSPACE_CONFIG":
                        del os.environ[key]
                os.environ.update(work["config"]["env_vars"])
                try:
                    runtime = collect(work, raw / "worker", clock)
                finally:
                    os.environ.clear()
                    os.environ.update(saved)
            except (OSError, ValueError, KeyError) as error:
                runtime = dict(empty_runtime(str(error)), upstream_blocked=True)
                progress("upstream_blocked " + str(error))
        clock.phase("artifact_validation")
        candidate = raw / "candidate.json"
        health: Json = dict(ran=[], failed=[], timeouts=[], affects_gate=False)
        py = str(ROOT / ".venv/bin/python")
        validations = [
            (
                "cold_replay",
                ["env", "--unset=PYTHONPATH", py, str(ROOT / CLI), "--verify", str(candidate)],
            ),
            ("adversarial", [py, "scripts/adversarial_verify.py", str(candidate), "--json"]),
            (
                "row_lint",
                [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
            ),
        ]
        for round_name in ("qa", "final-qa"):
            publish(
                candidate, build(work, runtime, checks, coverage, health, raw, args.date, clock)
            )
            for name, arguments in validations:
                progress(name + "_before")
                result = command(name, arguments, raw / round_name, 180)
                if name == "adversarial":
                    try:
                        reports = json.loads(Path(result["stdout_reference"]["path"]).read_bytes())[
                            "reports"
                        ]
                        for report in reports:
                            for severity in ("warning", "critical"):
                                report[severity + "_count"] = sum(
                                    f.get("severity") == severity for f in report["flags"]
                                )
                        result["passed"] = bool(reports) and all(
                            verifier_check(r, result["timed_out"], result["exit_code"])
                            for r in reports
                        )
                    except (OSError, ValueError, KeyError, TypeError):
                        result["passed"] = False
                checks[:] = [r for r in checks if r["name"] != name]
                checks.append(result)
                progress(name + "_after passed=" + str(result["passed"]))
        progress("owned_gates_after health_run_before")
        clock.phase("repository_health")
        health = health_run(raw / "health")
        clock.phase("publication")
        value = build(work, runtime, checks, coverage, health, raw, args.date, clock)
        publish(args.output, value)
        progress(
            "FINAL "
            + value["honest_verdict"]
            + " items="
            + str(value["shard_item_count"])
            + " live_forwards="
            + str(value["total_live_forwards"])
        )
        return 0
    finally:
        stop.set()
        thread.join()
