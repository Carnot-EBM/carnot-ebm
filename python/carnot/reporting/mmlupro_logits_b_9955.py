"""Collect label-free MMLU-Pro logits with replayable task-owned evidence.

The retained native forward and feature routines preserve the qualified runtime;
this runner owns the lease, clock, archives and publication decisions.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from copy import deepcopy
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time
from typing import Any

from coverage import Coverage
import numpy as np

from carnot.gpu_lease_phase_journal import GpuLease
from carnot.reporting import fever_logits_a_9831 as b
from carnot.reporting import pad512_runtime_9774 as d
from carnot.reporting import tool_logits_a_9916 as reference
from carnot.reporting.current_work_receipt import (
    atomic_json,
    build_current_work_receipt,
    canonical_hash,
    sha256_file,
    validate_current_work_receipt,
)
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.pad512_runtime_worker_9774 import forward
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9955_v840_mmlupro_logits_b"
TASK = "exp9955-mmlupro-logits-b"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v840_mmlupro_logits_b_9955.py"
OWNED = ["python/carnot/reporting/mmlupro_logits_b_9955.py", CLI]
POLICY = "current_milestone_only_v1"
SUBSTRATE = "live_gpu_gguf_qwen38_27b_pad512_dual_pass"
MODEL_HASH = reference.MODEL_HASH
CONFIG_PIN = "sha256:3feb8b0d161d144fb5c8ffeb170ca541c57a9ff06f36bce8cdf4bd271881edf6"
PINS = {
    "results/experiment_9774_v826_pad512_runtime_determinism.json": "sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7",
    "results/experiment_9940_v839_mmlupro_cohort_authority.json": "sha256:0d079174c6e4559be2fcb7deb499ef1c956e33a845245613952926142c72cd4a",
}
DIAGNOSTIC = dict(
    path=str(ROOT / "results/experiment_9943_v839_mmlupro_logits_b.json"),
    sha256="sha256:5af6605d505697a13a346604d6c9cd3c7e7bf4a644ee48967ff09ee86dd7176c",
)
SHARD_PIN = "sha256:da3eaf3e6a24e2592655432726542082fd3dca9477c7e6dc175b045d3a19896b"
ROW_FIELDS = set(
    [
        "item_id",
        "role",
        "shard_id",
        "question_id",
        "domain",
        "src_family",
        "conditional_prompt",
        "unconditional_prompt",
        "answer_text",
        "token_counts",
        "answer_token_span",
        "answer_char_len",
        "question_char_len",
    ]
)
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
    "diagnostic_parity",
]
PHASES = ["setup", "preparation", "model_load", "inference", "validation", "publication"]


def progress(message: str) -> None:
    """Flush native-call boundaries so a slow call is distinguishable from a stall."""
    print("[exp9955] " + message, flush=True)


class Clock:
    """Append only closed intervals; snapshots never revise an earlier interval."""

    def __init__(self, path: Path) -> None:
        self.start = time.monotonic()
        self.started_at = datetime.now(UTC).isoformat()
        self.path = path
        self.spans: list[Json] = []
        self.name, self.since = "setup", 0.0

    def phase(self, name: str) -> None:
        now = time.monotonic() - self.start
        span = dict(phase=self.name, start=self.since, end=now)
        self.spans.append(span)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as stream:
            stream.write(json.dumps(span) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self.name, self.since = name, now
        progress("phase=" + name)

    def snapshot(self) -> list[Json]:
        return list(self.spans)


def ref(path: Path) -> Json:
    return dict(path=str(path.resolve()), sha256=sha256_file(path))


def read(receipt: Json) -> Any:
    """Reject direct and symlinked label paths before even hashing their bytes."""
    if any("label" in p.lower() for p in Path(receipt["path"]).resolve().parts):
        raise ValueError("label_access_forbidden")
    if sha256_file(Path(receipt["path"])) != receipt["sha256"]:
        raise ValueError("reference_hash_drift")
    return b.read(receipt)


def gpu_sample(name: str) -> Json:
    sample = reference.gpu_sample(name)
    sample.update(
        experiment_id=9955,
        task_id=TASK,
        runner_identity=identity(),
        monotonic_s=time.monotonic(),
        monotonic_basis="absolute time.monotonic seconds",
    )
    return sample


def identity() -> Json:
    return dict(pid=os.getpid(), host=platform.node(), executable=sys.executable, cli=CLI)


def validate_roster(rows: list[Json]) -> None:
    """Admit the exact sealed public Shard B projection before loading weights."""
    if (
        len(rows) != 300
        or len({r["item_id"] for r in rows}) != 300
        or len({r["question_id"] for r in rows}) != 300
    ):
        raise ValueError("shard_identity_drift")
    for index, row in enumerate(rows, start=300):
        if set(row) != ROW_FIELDS:
            raise ValueError("public_roster_fields_drift")
        a, e = row["answer_token_span"]["conditional"]
        u, v = row["answer_token_span"]["unconditional"]
        if (
            row["shard_id"] != "B"
            or row["role"] != ("TRAIN360" if index < 360 else "CAL240")
            or not row["answer_text"].strip()
            or not 0 < a < e == row["token_counts"]["conditional"] <= 500
            or not 0 < u < v == row["token_counts"]["unconditional"] <= 500
            or e - a != v - u
            or e - a != row["token_counts"]["answer"]
            or any(
                not row[mode + "_prompt"].endswith(row["answer_text"])
                for mode in ["conditional", "unconditional"]
            )
        ):
            raise ValueError("public_roster_alignment_drift")


def source(root: Path) -> Json:
    refs = [dict(path=str(root / name), sha256=digest) for name, digest in PINS.items()]
    runtime, authority = [read(r) for r in refs]
    cfg = runtime["qualified_runtime_config_pad512"]
    if (
        canonical_hash(cfg) != CONFIG_PIN
        or runtime["pad512_runtime_ready_score"] != 1
        or runtime["dual_pass_isolation_ready_score"] != 1
        or authority["mmlupro_cohort_authority_ready_score"] != 1
        or authority["public_roster_contains_no_labels"] is not True
        or authority["public_roster_reference"]["sha256"] != SHARD_PIN
    ):
        raise ValueError("unqualified_authority_or_config")
    shard = authority["public_roster_reference"]
    public = read(shard)["rows"]
    if (
        len(public) != 900
        or len({r["item_id"] for r in public}) != 900
        or len({r["question_id"] for r in public}) != 900
    ):
        raise ValueError("public_roster_identity_drift")
    rows = public[300:600]
    validate_roster(rows)
    rows = deepcopy(rows)
    for index, row in enumerate(rows, start=300):
        row["selection_order"] = index
        row["answer_start"], row["answer_end"] = row["answer_token_span"]["conditional"]
        row["answer_start_uncond"], row["answer_end_uncond"] = row["answer_token_span"][
            "unconditional"
        ]
    retained_n_ctx = cfg["llama_kwargs"]["n_ctx"]
    cfg = deepcopy(cfg)
    cfg["llama_kwargs"]["n_ctx"] = 512
    native = [
        dict(path=cfg["llama_kwargs"]["model_path"], sha256=MODEL_HASH),
        *runtime["work"]["native_libraries"],
    ]
    if runtime["work"]["model"]["sha256"] != MODEL_HASH or any(
        sha256_file(Path(r["path"])) != r["sha256"] for r in native
    ):
        raise ValueError("model_native_hash_drift")
    diagnostic = read(DIAGNOSTIC)
    if (
        diagnostic["experiment_id"] != 9943
        or diagnostic["shard_id"] != "B"
        or diagnostic["item_count"] != 300
        or diagnostic["spot_check_max_abs_logit_error"] != 0.0
        or diagnostic["label_access_count"] != 0
    ):
        raise ValueError("diagnostic_identity_drift")
    work = dict(
        diagnostic_features_reference=diagnostic["shard_features_reference"],
        diagnostic_traces_reference=diagnostic["token_traces_reference"],
        config=cfg,
        retained_n_ctx=retained_n_ctx,
        n_ctx_override_reason="explicit task requirement: n_ctx=512; retained Exp9774 records 2048",
        roster=rows,
        pad_token_id=runtime["work"]["pad_token_id"],
        device_uuid=next(g["uuid"] for g in runtime["gpu_telemetry"]["samples"] if g["index"] == 1),
        source_references=[
            *refs,
            shard,
            *native,
            DIAGNOSTIC,
            diagnostic["shard_features_reference"],
            diagnostic["token_traces_reference"],
        ],
        code_references=[
            ref(ROOT / p)
            for p in [
                *OWNED,
                TEST,
                "python/carnot/reporting/tool_logits_a_9916.py",
                "python/carnot/reporting/pad512_runtime_9774.py",
                "python/carnot/reporting/pad512_runtime_runner_9774.py",
                "python/carnot/reporting/current_work_receipt.py",
                "python/carnot/gpu_lease_phase_journal.py",
                "python/carnot/reporting/fever_logits_a_9831.py",
                "python/carnot/reporting/pad512_runtime_worker_9774.py",
                "openspec/capabilities/v840-mmlupro-logits-b-9955/spec.md",
            ]
        ],
    )
    work["binding"] = canonical_hash(work)
    return work


def prepare(model: Any, row: Json) -> list[int]:
    """Bind live token IDs to the sealed prompt spans without accessing labels."""
    prepared = {}
    for mode, suffix in [("conditional", ""), ("unconditional", "_uncond")]:
        prompt = row[mode + "_prompt"]
        prefix = prompt[: -len(row["answer_text"])]
        tokens = list(model.tokenize(prompt.encode(), add_bos=False, special=False))
        before = list(model.tokenize(prefix.encode(), add_bos=False, special=False))
        key = "tokens_cond" if not suffix else "tokens_uncond"
        if (
            tokens[: len(before)] != before
            or len(before) != row["answer_start" + suffix]
            or len(tokens) != row["answer_end" + suffix]
        ):
            raise ValueError("literal_token_alignment_drift")
        prepared[key] = tokens
    answer = prepared["tokens_cond"][row["answer_start"] : row["answer_end"]]
    if answer != prepared["tokens_uncond"][row["answer_start_uncond"] : row["answer_end_uncond"]]:
        raise ValueError("conditional_unconditional_answer_drift")
    row.update(prepared)
    return list(answer)


def features(c: Any, u: Any, tokens: list[int]) -> Json:
    result = reference.features(c, u, tokens)
    semantic = {}
    for mode, raw in [("conditional", c), ("unconditional", u)]:
        z = np.asarray(raw[:-1], dtype=np.float64)
        top = np.partition(z, -2, axis=1)[:, -2:]
        margins = top[:, 1] - top[:, 0]
        energy = result["token_potentials"][mode]["M_t"]
        semantic[mode] = dict(
            free_energy_t=energy,
            top1_top2_margin_t=margins.tolist(),
            penultimate_free_energy=energy[-1],
            penultimate_top1_top2_margin=float(margins[-1]),
        )
    result["semantic_energy"] = semantic
    result.update(
        legacy_raw_energy=result["raw_energy"],
        energy_donor=result["localized_contrastive_energy"],
        localized_energy_summary_11=result["localized_contrastive_energy"][:11],
    )
    return result


def trace(row: Json, tokens: list[int], offsets: list[list[int]], values: Json) -> Json:
    value = reference.token_trace(row, tokens, offsets, values)
    p = values["token_potentials"]["unconditional"]
    value.update(
        free_energy_cond_t=values["semantic_energy"]["conditional"]["free_energy_t"],
        free_energy_uncond_t=values["semantic_energy"]["unconditional"]["free_energy_t"],
        top1_top2_margin_cond_t=values["semantic_energy"]["conditional"]["top1_top2_margin_t"],
        top1_top2_margin_uncond_t=values["semantic_energy"]["unconditional"]["top1_top2_margin_t"],
        spilled_energy_cond_t=values["token_potentials"]["conditional"]["D_t"],
        spilled_energy_uncond_t=values["token_potentials"]["unconditional"]["D_t"],
        nll_uncond_t=p["nll_t"],
        entropy_uncond_t=p["entropy_t"],
    )
    return value


def max_diff(actual: Any, expected: Any) -> float:
    """Compare complete nested feature schemas without hiding shape or nonfinite drift."""
    if isinstance(actual, dict):
        if not isinstance(expected, dict) or actual.keys() != expected.keys():
            raise ValueError("diagnostic_structure_drift")
        return max((max_diff(actual[k], expected[k]) for k in actual), default=0.0)
    if isinstance(actual, list):
        if not isinstance(expected, list) or len(actual) != len(expected):
            raise ValueError("diagnostic_structure_drift")
        return max((max_diff(a, e) for a, e in zip(actual, expected, strict=True)), default=0.0)
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        if not np.isfinite(actual) or not np.isfinite(expected):
            raise ValueError("diagnostic_nonfinite")
        return abs(float(actual) - float(expected))
    if actual != expected:
        raise ValueError("diagnostic_identity_drift")
    return 0.0


def cross_run(work: Json, runtime: Json) -> Json:
    """Treat disqualified Exp9943 as diagnostic numerical evidence only."""
    progress("cross_run_vs_exp9943_before")
    try:
        previous = read(work["diagnostic_features_reference"])["rows"]
        traces = read(work["diagnostic_traces_reference"])["rows"]
        if len(runtime["rows"]) != 300 or len(runtime["token_traces"]) != 300:
            raise ValueError("diagnostic_item_count_drift")
        current = [
            {k: row[k] for k in ["item_id", "selection_order", "token_ids", "features"]}
            for row in runtime["rows"]
        ]
        expected = [
            {k: row[k] for k in ["item_id", "selection_order", "token_ids", "features"]}
            for row in previous
        ]
        difference = max(max_diff(current, expected), max_diff(runtime["token_traces"], traces))
        result: Json = dict(
            passed=difference <= 1e-12, max_abs_diff=difference, item_count=len(current)
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        result = dict(passed=False, max_abs_diff=None, error=str(error))
    progress("cross_run_vs_exp9943_after " + str(result))
    return result


def collect(work: Json, raw: Path, clock: Clock, budget_s: float = 3300) -> Json:
    """Retain partial work and release the sole model even when native work fails."""
    import llama_cpp

    raw.mkdir(parents=True, exist_ok=True)
    began = time.monotonic_ns()
    result: Json = dict(
        rows=[],
        token_traces=[],
        raw_pairs=[],
        spot_checks=[],
        error=None,
        gpu_telemetry=[],
        label_access_count=0,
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
        atomic_json(raw / "events.json", dict(events=events))
        state = "failed"
        try:
            value = fn()
            state = "completed"
            return value
        finally:
            events.append(dict(event, state=state, monotonic_ns=time.monotonic_ns()))
            atomic_json(raw / "events.json", dict(events=events))

    def pair(row: Json) -> tuple[Any, Any, list[int], list[list[int]]]:
        clock.phase("preparation")
        tokens = prepare(model, row)
        offsets = reference.token_offsets(model, tokens, row["answer_text"])
        clock.phase("inference")
        arrays = []
        for mode, start in [("cond", row["answer_start"]), ("uncond", row["answer_start_uncond"])]:
            if (time.monotonic_ns() - began) / 1e9 >= budget_s:
                raise RuntimeError("measurement_deadline")
            z = operation(
                "forward",
                lambda: forward(model, row["tokens_" + mode], work["pad_token_id"], llama_cpp),
            )
            arrays.append(z[start - 1 : start + len(tokens)].copy())
            lease.heartbeat()
        return arrays[0], arrays[1], tokens, offsets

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
        progress("model_load_before")
        model = operation("model_load", lambda: llama_cpp.Llama(**cfg["llama_kwargs"]))
        progress("model_load_after")
        if (
            model.metadata.get("general.architecture") != "qwen35"
            or model.token_eos() != work["pad_token_id"]
        ):
            raise ValueError("model_identity_drift")
        gpu = gpu_sample("resident")
        result["gpu_telemetry"].append(gpu)
        lease.transition("resident", vram_mb=gpu["used_mb"])
        lease.transition("inferencing")
        progress("inference_before")
        for index, row in enumerate(work["roster"]):
            c, u, tokens, offsets = pair(row)
            clock.phase("preparation")
            values = features(c, u, tokens)
            completed = dict(
                item_id=row["item_id"],
                selection_order=row["selection_order"],
                status="completed",
                token_ids=tokens,
                features=values,
                conditional_sha256=d.vector_hash(c),
                unconditional_sha256=d.vector_hash(u),
            )
            result["rows"].append(completed)
            result["token_traces"].append(trace(row, tokens, offsets, values))
            atomic_json(raw / "checkpoints" / f"{index:03}.json", completed)
            if index % 10 == 0:
                archive: Json = dict(item_id=row["item_id"], selection_order=row["selection_order"])
                for mode, z in [("conditional", c), ("unconditional", u)]:
                    path = raw / f"step-{index:03}-{mode}.npy"
                    np.save(path, np.asarray(z, dtype=np.float32), allow_pickle=False)
                    archive[mode] = ref(path)
                result["raw_pairs"].append(archive)
            if (index + 1) % 25 == 0:
                progress(f"items={index + 1}/300 collection_forwards={2 * (index + 1)}/600")
                result["gpu_telemetry"].append(gpu_sample("inference"))
        progress("inference_after spot_check_reforward_before")
        c, u, _, _ = pair(work["roster"][0])
        clock.phase("validation")
        for mode, z in [("conditional", c), ("unconditional", u)]:
            comparison = d.exact(read(result["raw_pairs"][0][mode]), z)
            result["spot_checks"].append(dict(mode=mode, **comparison))
        result["spot_check_max_abs_logit_error"] = max(
            r["max_abs_logit_error"] for r in result["spot_checks"]
        )
        result["gpu_telemetry"].append(gpu_sample("after_inference"))
        progress(
            "spot_check_reforward_after error=" + str(result["spot_check_max_abs_logit_error"])
        )
    except Exception as error:
        result["error"] = type(error).__name__ + ":" + str(error)
        progress("collection_failure " + result["error"])
    finally:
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
        clock.phase("validation")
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
        result["cross_run_vs_exp9943"] = cross_run(work, result)
        atomic_json(raw / "runtime.json", result)
        progress("model_unload_after")
    return result


def ready(work: Json, runtime: Json, checks: list[Json], coverage: Json) -> int:
    receipt = runtime["current_work_receipt"]
    return int(
        not runtime["error"]
        and len(runtime["rows"]) == 300
        and [r["item_id"] for r in runtime["rows"]] == [r["item_id"] for r in work["roster"]]
        and all(r["status"] == "completed" for r in runtime["rows"])
        and [r["selection_order"] for r in runtime["raw_pairs"]] == list(range(300, 600, 10))
        and len(runtime["token_traces"]) == 300
        and len(runtime["spot_checks"]) == 2
        and all(r["passed"] for r in runtime["spot_checks"])
        and runtime["spot_check_max_abs_logit_error"] == 0.0
        and runtime["label_access_count"] == 0
        and runtime["cross_run_vs_exp9943"]["passed"]
        and runtime["cross_run_vs_exp9943"]["max_abs_diff"] <= 1e-12
        and runtime.get("lease_release", {}).get("released") is True
        and not validate_current_work_receipt(receipt)
        and receipt["invocation_counts"]["model_loads_completed"] == 1
        and receipt["invocation_counts"].get("forward_calls_completed") == 602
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
    """Keep exact vectors in hashed sidecars and reduce readiness from owned gates."""
    work["binding"] = canonical_hash({k: v for k, v in work.items() if k != "binding"})
    for name, value in [
        ("work", work),
        ("runtime", runtime),
        (
            "features",
            dict(
                rows=runtime["rows"],
                feature_names=dict(
                    localized_contrastive_energy=b.ENERGY,
                    probability_length_rich=b.PROBABILITY,
                    legacy_raw_energy=b.RAW,
                    energy_donor=b.ENERGY,
                    localized_energy_summary_11=b.ENERGY[:11],
                ),
            ),
        ),
        ("raw-pairs", dict(rows=runtime["raw_pairs"])),
        (
            "token-traces",
            dict(rows=runtime["token_traces"], offset_basis="half-open UTF-8 answer bytes"),
        ),
    ]:
        atomic_json(raw / (name + ".json"), value)
    progress("raw_pairs_and_traces_saved")
    score = ready(work, runtime, checks, coverage)
    verdict = "positive" if score else "disqualified"
    clock.phase(clock.name)
    spans = clock.snapshot()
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
    observed = any(s["monitor_available"] for s in runtime["gpu_telemetry"])
    return dict(
        experiment_id=9955,
        task_id=TASK,
        milestone="2026.12.840",
        run_date=date,
        duration_s=time.monotonic() - clock.start,
        gate_policy=POLICY,
        inference_substrate=SUBSTRATE,
        inference_substrate_class="model_load_no_generation",
        MODEL_SPECS=["unsloth/Qwen3.8-27B-GGUF"],
        target_model=dict(
            hf_id="unsloth/Qwen3.8-27B-GGUF",
            sha256=MODEL_HASH,
            n_gpu_layers=-1,
            flash_attn=True,
            quantization="Q4_K_M",
            inference_weights_loaded=bool(runtime["rows"]),
            inference_invoked=bool(runtime["rows"]),
        ),
        generated_tokens=0,
        verifier_is_oracle=False,
        random_seed=9955,
        task_classification="compute_bound",
        runner_identity=identity(),
        task_started_at=clock.started_at,
        task_started_monotonic_s=clock.start,
        task_ended_at=datetime.now(UTC).isoformat(),
        phase_timings_s=spans,
        phase_durations_s={
            name: sum(r["end"] - r["start"] for r in spans if r["phase"] == name) for name in PHASES
        },
        phase_timing_basis="append-only disjoint monotonic spans since runner entry; no filesystem timestamps",
        phase_timing_log_reference=ref(clock.path),
        gpu_telemetry=dict(
            task_id=TASK,
            experiment_id=9955,
            samples=runtime["gpu_telemetry"],
            monitor_available=observed,
            concurrent_model_count=1,
            runner_selection="single_gpu_leased_gpu1",
        ),
        gpu_monitor_available=observed,
        concurrent_model_count=1,
        runner_selection="single_gpu_leased_gpu1",
        health_run=health,
        honest_verdict="complete_" + verdict + "_v840_mmlupro_logits_b",
        verdict_class=verdict,
        mmlupro_logits_b_ready_score=score,
        shard_id="B",
        item_count=len(rows),
        total_live_forwards=2 * len(rows),
        collection_forward_count=2 * len(rows),
        overall_live_forwards=runtime["current_work_receipt"]["invocation_counts"].get(
            "forward_calls_completed", 0
        ),
        total_live_forwards_scope="collection only; two spot validation forwards recorded separately",
        spot_check_forward_count=len(runtime["spot_checks"]),
        raw_pair_count=len(runtime["raw_pairs"]),
        spot_check_max_abs_logit_error=runtime["spot_check_max_abs_logit_error"],
        cross_run_vs_exp9943_max_abs_diff=runtime["cross_run_vs_exp9943"]["max_abs_diff"],
        cross_run_vs_exp9943=runtime["cross_run_vs_exp9943"],
        diagnostic_exp9943_reference=DIAGNOSTIC,
        label_access_count=0,
        shard_features_reference=ref(raw / "features.json"),
        raw_pairs_manifest_reference=ref(raw / "raw-pairs.json"),
        token_traces_reference=ref(raw / "token-traces.json"),
        work_reference=ref(raw / "work.json"),
        runtime_reference=ref(raw / "runtime.json"),
        rows=rows,
        per_unit_rows=rows,
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        verifier_check=next((r for r in checks if r["name"] == "adversarial"), {}),
        current_work_receipts=[runtime["current_work_receipt"]],
        measurement_error=runtime["error"],
        qualified_runtime_config_pad512=work["config"],
        runtime_n_ctx_override=dict(
            retained=work["retained_n_ctx"], actual=512, reason=work["n_ctx_override_reason"]
        ),
        methodology="Frozen GGUF on exclusively leased GPU1; one model load, native memory_clear, "
        "L_pad=512 conditional question+candidate answer and unconditional candidate answer teacher forcing; "
        "600 collection forwards plus two first-pair deterministic re-forwards, zero generation or label access. "
        "V837 exact float64 feature schema (16 energy, 14 probability, 4 legacy); first eleven energy entries "
        "also exposed as localized_energy_summary_11. energy_donor is the label-free donor input vector; "
        "donor label permutation belongs to later training. Answer-token traces use T+1 same-pass rows "
        "for next-normalizer spill and both entropy/NLL series, with no trace-only forwards. Pre-softmax vocabulary free energy and top1/top2 margin traces plus penultimate answer-predicting row summaries; no hidden-layer activation or semantic clustering is claimed. arXiv:2508.14496 and arXiv:2602.18671. "
        "Diagnostic Exp9943 feature and trace parity <=1e-12; thirty float32 pairs, per-item checkpoints, hashed sidecars and CPU cold replay. "
        "Readiness measures collection integrity, not scientific efficacy.",
    )


def replay(path: Path) -> Json:
    """Authenticate sources and recompute raw features without loading weights or labels."""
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
                "raw_pairs_manifest_reference",
                "token_traces_reference",
            ]
        ]
        if canonical_hash({k: v for k, v in work.items() if k != "binding"}) != work["binding"]:
            raise ValueError("work_binding_drift")
        for receipt in [
            *work["source_references"],
            *work["code_references"],
            value["phase_timing_log_reference"],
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
                row["token_ids"]
                != sealed["tokens_cond"][sealed["answer_start"] : sealed["answer_end"]]
                or len(offsets) != len(row["token_ids"])
                or [0, *[e for _, e in offsets[:-1]]] != [s for s, _ in offsets]
                or any(e <= s for s, e in offsets)
                or offsets[-1][1] != len(sealed["answer_text"].encode())
                or trace(row, row["token_ids"], offsets, row["features"]) != t
            ):
                raise ValueError("trace_drift")
        for pair in manifest["rows"]:
            c, u = [read(pair[mode]) for mode in ["conditional", "unconditional"]]
            row = runtime["rows"][pair["selection_order"] - 300]
            if (
                c.dtype != np.float32
                or u.dtype != np.float32
                or features(c, u, row["token_ids"]) != row["features"]
                or d.vector_hash(c) != row["conditional_sha256"]
                or d.vector_hash(u) != row["unconditional_sha256"]
            ):
                raise ValueError("raw_feature_drift")
        parity = cross_run(work, runtime)
        if (
            parity != runtime["cross_run_vs_exp9943"]
            or value["cross_run_vs_exp9943_max_abs_diff"] != parity["max_abs_diff"]
        ):
            raise ValueError("diagnostic_parity_drift")
        expected = ready(
            work, runtime, value["gate_check_summary"], value["owned_statement_coverage"]
        )
        verdict = "positive" if expected else "disqualified"
        if (
            value["milestone"] != "2026.12.840"
            or value["task_id"] != TASK
            or type(value["experiment_id"]) is not int
            or value["experiment_id"] != 9955
            or value["mmlupro_logits_b_ready_score"] != expected
            or value["verdict_class"] != verdict
            or value["honest_verdict"] != "complete_" + verdict + "_v840_mmlupro_logits_b"
            or value["item_count"] != len(runtime["rows"])
            or value["total_live_forwards"] != 2 * len(runtime["rows"])
            or value["label_access_count"] != 0
            or value["gate_policy"] != POLICY
            or value["raw_pair_count"] != len(runtime["raw_pairs"])
            or value["gpu_telemetry"]["samples"] != runtime["gpu_telemetry"]
        ):
            raise ValueError("readiness_reduction_drift")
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
    checks = [dict(name="ast_importers", passed=True, importers=importers, tests=tests)]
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
        checks.append(command(name, argv, raw / "validation", 300))
        progress(name + "_after")
    progress("owned_statement_coverage_before")
    cov = Coverage(data_file=str(raw / "coverage"), config_file=False)
    cov.load()
    rows: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        rows.append(dict(path=path, statements=len(statements), excluded=excluded, missing=missing))
    total = sum(r["statements"] for r in rows)
    missing_total = sum(len(r["missing"]) for r in rows)
    coverage = dict(
        percent_covered=100 * (total - missing_total) / total if total else 0.0,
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
    """Accept clean and info-only reports while failing closed on unsafe verification."""
    try:
        report = json.loads(Path(result["stdout_reference"]["path"]).read_bytes())
        reports = report["reports"]
        result["passed"] = bool(
            not result["timed_out"]
            and result["exit_code"] in (0, 1)
            and len(reports) >= 1
            and all(
                bool(r.get("loaded"))
                and int(r.get("max_severity", 99)) <= 0
                and all(f.get("severity") == "info" for f in r.get("flags", []))
                for r in reports
            )
        )
        result["verifier_report"] = report
        result["max_severity"] = max(int(r.get("max_severity", 99)) for r in reports)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        result["passed"] = False
    return result


health_run = reference.health_run


def heartbeat(stop: threading.Event) -> None:
    while not stop.wait(45):
        progress("heartbeat native or validation call still active")


def main(argv: list[str] | None = None) -> int:
    """Own the clock from entry and finish all gates before canonical publication."""
    clock = Clock(Path("/tmp/exp9955-unused-phase-path"))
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
        clock.phase("validation")
        checks, coverage = qualify(raw / "checks")
        assert checks and all(r["passed"] for r in checks), "owned gates failed"
        clock.phase("preparation")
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
        checks.append(dict(name="diagnostic_parity", **runtime["cross_run_vs_exp9943"]))
        candidate = raw / "candidate.json"
        health: Json = dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
        )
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
        for round_name in ["qa", "final-qa"]:
            publish(
                candidate, build(work, runtime, checks, coverage, health, raw, args.date, clock)
            )
            for name, arguments in validations:
                progress(name + "_before")
                result = command(name, arguments, raw / round_name, 180)
                checks[:] = [r for r in checks if r["name"] != name]
                checks.append(verifier_check(result) if name == "adversarial" else result)
                progress(name + "_after passed=" + str(checks[-1]["passed"]))
        progress("owned_gates_after health_run_before")
        health = health_run(raw / "health")
        progress("health_run_after")
        clock.phase("publication")
        value = build(work, runtime, checks, coverage, health, raw, args.date, clock)
        publish(args.output, value)
        progress(
            "FINAL "
            + value["honest_verdict"]
            + " items="
            + str(value["item_count"])
            + " collection_forwards="
            + str(value["total_live_forwards"])
            + " overall_forwards="
            + str(value["overall_live_forwards"])
        )
        return 0
    finally:
        stop.set()
        thread.join()
