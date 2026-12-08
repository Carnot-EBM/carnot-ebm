"""Collect label-free MMLU-Pro logits with replayable task-owned evidence.

The retained native forward and feature routines preserve the qualified runtime;
this runner owns the lease, clock, archives and publication decisions.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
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
from carnot.reporting import tool_logits_c_9918 as reference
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
NAME = "experiment_9956_v840_mmlupro_logits_c"
TASK = "exp9956-mmlupro-logits-c"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v840_mmlupro_logits_c_9956.py"
OWNED = ["python/carnot/reporting/mmlupro_logits_c_9956.py", CLI]
POLICY = "current_milestone_only_v1"
SUBSTRATE = "live_gpu_gguf_qwen38_27b_pad512_dual_pass"
MODEL_HASH = reference.MODEL_HASH
CONFIG_PIN = "sha256:3feb8b0d161d144fb5c8ffeb170ca541c57a9ff06f36bce8cdf4bd271881edf6"
PINS = {
    "results/experiment_9774_v826_pad512_runtime_determinism.json": "sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7",
    "results/experiment_9940_v839_mmlupro_cohort_authority.json": "sha256:0d079174c6e4559be2fcb7deb499ef1c956e33a845245613952926142c72cd4a",
}
DIAGNOSTIC_PATH = "results/experiment_9944_v839_mmlupro_logits_c.json"
DIAGNOSTIC_PIN = "sha256:cb8fe45c1c7b948e81c12b629c2241b4496e0a18b68385d7cfb0685dc538f0a7"
SHARD_PIN = "sha256:da3eaf3e6a24e2592655432726542082fd3dca9477c7e6dc175b045d3a19896b"
PUBLIC_FIELDS = set(
    [
        "answer_char_len",
        "answer_text",
        "answer_token_span",
        "conditional_prompt",
        "domain",
        "item_id",
        "question_char_len",
        "question_id",
        "role",
        "shard_id",
        "src_family",
        "token_counts",
        "unconditional_prompt",
    ]
)
ROW_FIELDS = PUBLIC_FIELDS | set(
    [
        "selection_order",
        "claim",
        "evidence",
        "cid",
        "static_role",
        "shard",
        "answer_start",
        "answer_end",
        "answer_start_uncond",
        "answer_end_uncond",
        "answer_token_count",
        "total_tokens_cond",
        "total_tokens_uncond",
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
]
PHASES = ["setup", "preparation", "model_load", "inference", "validation", "publication"]


def progress(message: str) -> None:
    """Flush native-call boundaries so a slow call is distinguishable from a stall."""
    print("[exp9956] " + message, flush=True)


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
        return [
            *self.spans,
            dict(phase=self.name, start=self.since, end=time.monotonic() - self.start),
        ]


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
        experiment_id=9956,
        task_id=TASK,
        runner_identity=identity(),
        monotonic_s=time.monotonic(),
        monotonic_basis="absolute time.monotonic seconds",
    )
    return sample


def identity() -> Json:
    return dict(pid=os.getpid(), host=platform.node(), executable=sys.executable, cli=CLI)


def normalize(public: list[Json]) -> list[Json]:
    """Preserve the public projection and expose its answer spans to native scoring."""
    if len(public) != 900 or len({r["item_id"] for r in public}) != 900:
        raise ValueError("public_roster_identity_drift")
    rows = []
    for i, r in enumerate(public):
        if set(r) != PUBLIC_FIELDS:
            raise ValueError("public_projection_drift")
        a, e = r["answer_token_span"]["conditional"]
        u, v = r["answer_token_span"]["unconditional"]
        rows.append(
            dict(
                r,
                selection_order=i,
                claim=r["answer_text"],
                evidence=r["conditional_prompt"][: -len(r["answer_text"])],
                cid=r["question_id"],
                static_role=r["role"],
                shard=r["shard_id"],
                answer_start=a,
                answer_end=e,
                answer_start_uncond=u,
                answer_end_uncond=v,
                answer_token_count=r["token_counts"]["answer"],
                total_tokens_cond=r["token_counts"]["conditional"],
                total_tokens_uncond=r["token_counts"]["unconditional"],
            )
        )
    return rows


def validate_roster(rows: list[Json]) -> None:
    """Only sealed Shard C answers with aligned positive spans reach inference."""
    if (
        len(rows) != 300
        or len({r["item_id"] for r in rows}) != 300
        or len({r["cid"] for r in rows}) != 300
        or [r["selection_order"] for r in rows] != list(range(600, 900))
    ):
        raise ValueError("shard_identity_drift")
    for row in rows:
        a, e, u, v = [
            row[k]
            for k in ("answer_start", "answer_end", "answer_start_uncond", "answer_end_uncond")
        ]
        if (
            set(row) != ROW_FIELDS
            or row["shard"] != "C"
            or row["static_role"] != "TEST300"
            or not row["claim"].strip()
            or not row["evidence"].strip()
            or not 0 < a < e == row["total_tokens_cond"] <= 500
            or not 0 < u < v == row["total_tokens_uncond"] <= 500
            or e - a != v - u
            or e - a != row["answer_token_count"]
            or any(
                not row[m + "_prompt"].endswith(row["claim"])
                for m in ("conditional", "unconditional")
            )
        ):
            raise ValueError("public_roster_alignment_drift")


def source(root: Path) -> Json:
    refs = [dict(path=str(root / name), sha256=digest) for name, digest in PINS.items()]
    progress("reference_reads_before")
    runtime, authority = [read(r) for r in refs]
    progress("reference_reads_after")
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
    rows = normalize(read(shard)["rows"])[600:900]
    cfg = json.loads(json.dumps(cfg))
    overrides = dict(n_ctx=dict(retained=cfg["llama_kwargs"]["n_ctx"], requested=512))
    cfg["llama_kwargs"]["n_ctx"] = 512
    validate_roster(rows)
    native = [
        dict(path=cfg["llama_kwargs"]["model_path"], sha256=MODEL_HASH),
        *runtime["work"]["native_libraries"],
    ]
    if runtime["work"]["model"]["sha256"] != MODEL_HASH or any(
        sha256_file(Path(r["path"])) != r["sha256"] for r in native
    ):
        raise ValueError("model_native_hash_drift")
    diagnostic_ref = dict(path=str(root / DIAGNOSTIC_PATH), sha256=DIAGNOSTIC_PIN)
    diagnostic = read(diagnostic_ref)
    if diagnostic["experiment_id"] != 9944 or diagnostic["milestone"] != "2026.12.839":
        raise ValueError("diagnostic_identity_drift")
    diagnostic_features = diagnostic["shard_features_reference"]
    diagnostic_traces = diagnostic["token_traces_reference"]
    read(diagnostic_features)
    read(diagnostic_traces)
    work = dict(
        diagnostic_features_reference=diagnostic_features,
        diagnostic_traces_reference=diagnostic_traces,
        config=cfg,
        runtime_overrides=overrides,
        roster=rows,
        pad_token_id=runtime["work"]["pad_token_id"],
        device_uuid=next(g["uuid"] for g in runtime["gpu_telemetry"]["samples"] if g["index"] == 1),
        source_references=[
            *refs,
            shard,
            *native,
            diagnostic_ref,
            diagnostic_features,
            diagnostic_traces,
        ],
        code_references=[
            ref(ROOT / p)
            for p in [
                *OWNED,
                TEST,
                "python/carnot/reporting/tool_logits_c_9918.py",
                "python/carnot/reporting/fever_logits_a_9831.py",
                "python/carnot/reporting/pad512_runtime_worker_9774.py",
                "openspec/capabilities/v840-mmlupro-logits-c-9956/spec.md",
            ]
        ],
    )
    work["binding"] = canonical_hash(work)
    return work


def prepare(model: Any, row: Json) -> list[int]:
    for mode, suffix in [("conditional", ""), ("unconditional", "_uncond")]:
        prompt = row[mode + "_prompt"]
        prefix = prompt[: -len(row["claim"])]
        tokens = list(model.tokenize(prompt.encode(), add_bos=False, special=False))
        before = list(model.tokenize(prefix.encode(), add_bos=False, special=False))
        if (
            len(tokens) != row["answer_end" + suffix]
            or tokens[: len(before)] != before
            or len(before) != row["answer_start" + suffix]
        ):
            raise ValueError("literal_token_alignment_drift")
        answer = tokens[len(before) :]
        if mode == "conditional":
            conditional_answer = answer
        elif answer != conditional_answer:
            raise ValueError("literal_answer_alignment_drift")
    return conditional_answer


def features(c: Any, u: Any, tokens: list[int]) -> Json:
    result = reference.features(c, u, tokens)
    result.update(
        legacy_raw_energy=result["raw_energy"],
        energy_donor=result["localized_contrastive_energy"],
        localized_energy_summary_11=result["localized_contrastive_energy"][:11],
    )
    result["diagnostics"] = {}
    for mode, raw in [("conditional", c), ("unconditional", u)]:
        z = np.asarray(raw, dtype=np.float64)[:-1]
        top = np.partition(z, -2, axis=1)[:, -2:]
        free = result["token_potentials"][mode]["M_t"]
        result["diagnostics"][mode] = dict(
            free_energy_t=free,
            top1_top2_margin_t=(top[:, 1] - top[:, 0]).tolist(),
            penultimate_logit_free_energy=free[-1],
            logit_source="final vocabulary projection before softmax; no hidden-layer activations",
        )
    return result


def trace(row: Json, tokens: list[int], offsets: list[list[int]], values: Json) -> Json:
    value = reference.token_trace(row, tokens, offsets, values)
    p = values["token_potentials"]["unconditional"]
    value.update(
        semantic_energy_diagnostics=values["diagnostics"],
        spilled_energy_cond_t=values["token_potentials"]["conditional"]["D_t"],
        spilled_energy_uncond_t=values["token_potentials"]["unconditional"]["D_t"],
        answer_token_ids=tokens,
        claim_token_ids=tokens,
        claim_byte_offsets=offsets,
        nll_uncond_t=p["nll_t"],
        entropy_uncond_t=p["entropy_t"],
    )
    return value


def max_abs_diff(left: Any, right: Any) -> float:
    """Compare complete diagnostic structures, rejecting shape and nonfinite drift."""
    if type(left) in (int, float) and type(right) in (int, float):
        if not np.isfinite(left) or not np.isfinite(right):
            raise ValueError("diagnostic_nonfinite")
        return abs(float(left) - float(right))
    if isinstance(left, dict) and isinstance(right, dict) and left.keys() == right.keys():
        return max((max_abs_diff(left[k], right[k]) for k in left), default=0.0)
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        return max((max_abs_diff(a, b) for a, b in zip(left, right, strict=True)), default=0.0)
    if type(left) is not type(right) or left != right:
        raise ValueError("diagnostic_structure_drift")
    return 0.0


def cross_run(work: Json, runtime: Json) -> float:
    """Compare all current answer-token features and traces with pinned Exp9944."""
    progress("cross_run_vs_exp9944_before")
    keys = ("item_id", "selection_order", "token_ids", "features")
    current = [{k: r[k] for k in keys} for r in runtime["rows"]]
    diagnostic = [
        {k: r[k] for k in keys} for r in read(work["diagnostic_features_reference"])["rows"]
    ]
    difference = max(
        max_abs_diff(current, diagnostic),
        max_abs_diff(runtime["token_traces"], read(work["diagnostic_traces_reference"])["rows"]),
    )
    progress("cross_run_vs_exp9944_after max_abs_diff=" + str(difference))
    return difference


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
        cross_run_vs_exp9944_max_abs_diff=None,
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
        offsets = reference.token_offsets(model, tokens, row["claim"])
        clock.phase("inference")
        arrays = []
        for mode, start in [("cond", row["answer_start"]), ("uncond", row["answer_start_uncond"])]:
            if (time.monotonic_ns() - began) / 1e9 >= budget_s:
                raise RuntimeError("measurement_deadline")
            z = operation(
                "forward",
                lambda: forward(
                    model,
                    list(
                        model.tokenize(
                            row[
                                ("conditional" if mode == "cond" else "unconditional") + "_prompt"
                            ].encode(),
                            add_bos=False,
                            special=False,
                        )
                    ),
                    work["pad_token_id"],
                    llama_cpp,
                ),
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
        atomic_json(raw / "token-traces.json", dict(rows=result["token_traces"]))
        progress("raw_pairs_and_traces_saved pairs=30 traces=300")
        progress("inference_after spot_check_reforward_before")
        c, u, _, _ = pair(work["roster"][0])
        clock.phase("validation")
        for mode, z in [("conditional", c), ("unconditional", u)]:
            comparison = d.exact(read(result["raw_pairs"][0][mode]), z)
            result["spot_checks"].append(dict(mode=mode, **comparison))
        result["spot_check_max_abs_logit_error"] = max(
            r["max_abs_logit_error"] for r in result["spot_checks"]
        )
        result["cross_run_vs_exp9944_max_abs_diff"] = cross_run(work, result)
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
        and [r["selection_order"] for r in runtime["raw_pairs"]] == list(range(600, 900, 10))
        and len(runtime["token_traces"]) == 300
        and len(runtime["spot_checks"]) == 2
        and all(r["passed"] for r in runtime["spot_checks"])
        and runtime["spot_check_max_abs_logit_error"] == 0.0
        and isinstance(runtime.get("cross_run_vs_exp9944_max_abs_diff"), (int, float))
        and 0 <= runtime["cross_run_vs_exp9944_max_abs_diff"] <= 1e-12
        and runtime["label_access_count"] == 0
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
            dict(rows=runtime["token_traces"], offset_basis="half-open UTF-8 claim bytes"),
        ),
    ]:
        atomic_json(raw / (name + ".json"), value)
    score = ready(work, runtime, checks, coverage)
    verdict = "positive" if score else "disqualified"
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
        experiment_id=9956,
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
        random_seed=9956,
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
            experiment_id=9956,
            samples=runtime["gpu_telemetry"],
            monitor_available=observed,
            concurrent_model_count=1,
            runner_selection="single_gpu_leased_gpu1",
        ),
        gpu_monitor_available=observed,
        concurrent_model_count=1,
        runner_selection="single_gpu_leased_gpu1",
        health_run=health,
        honest_verdict="complete_" + verdict + "_v840_mmlupro_logits_c",
        verdict_class=verdict,
        mmlupro_logits_c_ready_score=score,
        shard_id="C",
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
        cross_run_vs_exp9944_max_abs_diff=runtime["cross_run_vs_exp9944_max_abs_diff"],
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
        runtime_overrides=work["runtime_overrides"],
        methodology="Frozen GGUF on exclusively leased GPU1; one model load, native memory_clear, "
        "L_pad=512 conditional question+candidate answer and unconditional candidate-only teacher forcing; "
        "600 collection forwards plus two first-pair deterministic re-forwards, zero generation or label access. "
        "V837 exact float64 feature schema (16 energy, 14 probability, 4 legacy); first eleven energy entries "
        "also exposed as localized_energy_summary_11. energy_donor is the label-free donor input vector; "
        "donor label permutation belongs to later training. Answer-token free-energy -logsumexp(z), top1/top2 margins and spill/entropy traces use T+1 same-pass rows "
        "for next-normalizer spill and both entropy/NLL series, with no trace-only forwards. Pre-softmax vocabulary logits are archived; no sampled semantic clustering or hidden-layer extraction is claimed. Sources: https://arxiv.org/abs/2508.14496 and https://arxiv.org/abs/2602.18671. "
        "Thirty float32 pairs, per-item checkpoints, hashed sidecars and CPU cold replay. "
        "All 300 feature and trace rows are compared with pinned diagnostic Exp9944 at <=1e-12. "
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
            offsets = t["claim_byte_offsets"]
            if (
                row["token_ids"] != row["token_ids"][: sealed["answer_token_count"]]
                or len(offsets) != len(row["token_ids"])
                or [0, *[e for _, e in offsets[:-1]]] != [s for s, _ in offsets]
                or any(e <= s for s, e in offsets)
                or offsets[-1][1] != len(sealed["claim"].encode())
                or trace(row, row["token_ids"], offsets, row["features"]) != t
            ):
                raise ValueError("trace_drift")
        for pair in manifest["rows"]:
            c, u = [read(pair[mode]) for mode in ["conditional", "unconditional"]]
            row = runtime["rows"][pair["selection_order"] - 600]
            if (
                c.dtype != np.float32
                or u.dtype != np.float32
                or features(c, u, row["token_ids"]) != row["features"]
                or d.vector_hash(c) != row["conditional_sha256"]
                or d.vector_hash(u) != row["unconditional_sha256"]
            ):
                raise ValueError("raw_feature_drift")
        if (
            cross_run(work, runtime) != runtime["cross_run_vs_exp9944_max_abs_diff"]
            or value["cross_run_vs_exp9944_max_abs_diff"]
            != runtime["cross_run_vs_exp9944_max_abs_diff"]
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
            or value["experiment_id"] != 9956
            or value["mmlupro_logits_c_ready_score"] != expected
            or value["verdict_class"] != verdict
            or value["honest_verdict"] != "complete_" + verdict + "_v840_mmlupro_logits_c"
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
    """Accept clean and info-only V840 reports; reject missing or unsafe evidence."""
    try:
        report = json.loads(Path(result["stdout_reference"]["path"]).read_bytes())
        reports = report["reports"]
        result["verifier_report"] = report
        result["max_severity"] = max((int(r.get("max_severity", 99)) for r in reports), default=99)
        result["passed"] = (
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
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
        result["passed"] = False
    return result


health_run = reference.health_run


def heartbeat(stop: threading.Event) -> None:
    while not stop.wait(45):
        progress("heartbeat native or validation call still active")


def main(argv: list[str] | None = None) -> int:
    """Own the clock from entry and finish all gates before canonical publication."""
    clock = Clock(Path("/tmp/exp9956-unused-phase-path"))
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
