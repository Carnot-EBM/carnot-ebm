"""REQ-V853-MMLU-B-1..6: collect public answer logits under the qualified C2 runtime."""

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
from unittest.mock import patch

import numpy as np

from carnot.gpu_lease_phase_journal import GpuLease
from carnot.reporting import codeagent_cost_and_factorial_shift_10043 as gates
from carnot.reporting.codeagent_cost_and_factorial_shift_10043 import qualify as scoped_qualify
from carnot.reporting.current_work_receipt import (
    atomic_json as write_json,
    build_current_work_receipt,
    canonical_hash,
    sha256_file,
    validate_current_work_receipt,
)
from carnot.reporting.ai2science_logits_a_10066 import read, ref
from carnot.reporting.acl_logits_a_9983 import (
    features as retained_features,
    trace as retained_trace,
)
from carnot.reporting.halueval_admission_9788 import require
from carnot.reporting.mmlupro_logits_a_9954 import numeric_diff
from carnot.reporting.pad1024_runtime_worker_9981 import telemetry as gpu_sample
from carnot.reporting.pad512_runtime_runner_9774 import command as run_command
from carnot.reporting.mmlu_cohort_authority_10118 import PUBLIC_FIELDS
from carnot.reporting.readme_logits_a_9903 import token_offsets
from carnot.reporting.wiki_complete_cost_10015 import health_run, verifier_check

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = 10133, "exp10133-mmlu-logits-b", "2026.12.853"
NAME = "experiment_10133_v853_mmlu_logits_b"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v853_mmlu_logits_b_10133.py"
SPEC = "openspec/capabilities/v853-mmlu-logits-b-10133/spec.md"
OWNED = ["python/carnot/reporting/mmlu_logits_b_10133.py", CLI]
POLICY = "current_milestone_only_v1"
SUBSTRATE = "live_gpu1_frozen_gguf_chunked1024_dual_teacher_forcing"
MODEL_HASH = "sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169"
PINS = {
    "results/experiment_10118_v852_mmlu_cohort_authority.json": "sha256:25134d4b92c026dc6009086be664c5dad98c0c5b50ae0274ebd9af685d06d418",
    "results/experiment_10078_v849_zero_shift_chunked1024_runtime.json": "sha256:e65650af6f3311284f2046f54c47fc395d50eb50ee1bfcb1b3c682ac6026dba2",
}
DIAGNOSTIC = dict(
    path=str(ROOT / "results/experiment_10123_v852_mmlu_logits_b.json"),
    sha256="sha256:b89d27f2c6597d185a068f851036341c728778a58c3e256e0e77ffa59822580f",
)
REQUIRED = {
    "ast_importers",
    "owned_pytest",
    "owned_statement_coverage",
    "ruff",
    "format",
    "mypy",
    "spec",
    "cold_replay",
    "verifier_check",
    "row_lint",
}


def progress(phase: str) -> None:
    """Expose native and file boundaries to the process supervisor."""
    print(f"[exp10133] phase={phase} utc={datetime.now(UTC).isoformat()}", flush=True)


def envelope() -> Json:
    """Keep task and model identities consistent in all owned evidence."""
    return dict(
        experiment_id=EXPERIMENT,
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        random_seed=EXPERIMENT,
        generated_tokens=0,
        label_access_count=0,
        evaluator_vault_opened=False,
        evaluator_vault_unopened=True,
        verifier_is_oracle=False,
        MODEL_SPECS=["unsloth/Qwen3.8-27B-GGUF"],
        target_model=dict(hf_id="unsloth/Qwen3.8-27B-GGUF", sha256=MODEL_HASH),
        inference_substrate_class="model_load_no_generation",
    )


def stamp(value: Json) -> Json:
    """Hash semantic contents so replay detects edits to any field."""
    result = envelope() | value
    result["reproducibility_checksum"] = canonical_hash(
        {k: v for k, v in result.items() if k != "reproducibility_checksum"}
    )
    return result


def publish(path: Path, value: Json) -> None:
    """Keep primary artifacts small while sidecars retain full measurements."""
    value.update(stamp(value))
    require(
        len(json.dumps(value, indent=2, sort_keys=True).encode()) < 10_000_000, "primary_size_limit"
    )
    write_json(path, value)


def validate_roster(rows: list[Json]) -> None:
    """Reject labels and changed answer positions before the GPU is admitted."""
    require(len(rows) == 300 and len({r["item_id"] for r in rows}) == 300, "shard_identity")
    for i, row in enumerate(rows):
        a, u, n = row["answer_start"], row["answer_start_uncond"], row["answer_token_count"]
        require(
            set(row) == PUBLIC_FIELDS
            and row["selection_order"] == i + 300
            and row["shard"] == "b"
            and row["static_role"] == ("TRAIN360" if i < 60 else "CAL240")
            and bool(row["answer"].strip())
            and bool(row["question"].strip())
            and 0 < a < a + n <= 1024
            and 0 < u < u + n <= 1024
            and a + n == len(row["tokens_cond"]) == row["total_tokens_cond"]
            and u + n == len(row["tokens_uncond"]) == row["total_tokens_uncond"]
            and row["tokens_cond"][a:] == row["tokens_uncond"][u:],
            "public_alignment",
        )


def source(root: Path) -> Json:
    """Read only pinned public rosters and runtime evidence; leave the vault closed."""
    progress("source_before")
    refs = [dict(path=str(root / name), sha256=digest) for name, digest in PINS.items()]
    authority, runtime = [read(r) for r in refs]
    cfg = runtime["qualified_runtime_config"]
    kw = cfg["llama_kwargs"]
    require(
        authority["mmlu_cohort_authority_ready_score"] == 1
        and authority["evaluator_vault_unopened"] is True
        and runtime["zero_shift_chunked1024_runtime_ready_score"] == 1
        and cfg["pad_length"] == 1024
        and cfg["reset_method"] == "memory_clear"
        and kw["n_batch"] == kw["n_ubatch"] == 512
        and kw["n_ctx"] == 2048
        and kw["flash_attn"] is True
        and kw["logits_all"] is True
        and kw["n_gpu_layers"] == -1
        and cfg["env_vars"]["CUDA_VISIBLE_DEVICES"] == "1",
        "unqualified_runtime_or_authority",
    )
    require(
        cfg["env_vars"]
        == dict(
            CUDA_VISIBLE_DEVICES="1",
            GGML_CUDA_DISABLE_GRAPHS="1",
            GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F="1",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
        ),
        "qualified_cuda_environment",
    )
    public_ref, shard_ref = (
        authority["public_roster_reference"],
        authority["shard_roster_references"]["b"],
    )
    public = read(public_ref)["rows"]
    rows = read(shard_ref)["rows"]
    require(
        len(public) == 900
        and len({r["item_id"] for r in public}) == 900
        and rows == public[300:600],
        "public_shard_binding",
    )
    validate_roster(rows)
    read(DIAGNOSTIC)
    upstream = read(runtime["work_reference"])
    native = upstream["native_references"]
    require(
        native[0]["sha256"] == MODEL_HASH and native[0]["path"] == kw["model_path"],
        "model_identity",
    )
    for r in native:
        progress("native_hash_" + Path(r["path"]).name)
        require(sha256_file(Path(r["path"])) == r["sha256"], "native_hash_drift")
    progress("source_after")
    return dict(
        envelope(),
        roster=rows,
        diagnostic_reference=DIAGNOSTIC,
        config=cfg,
        pad_token_id=upstream["pad_token_id"],
        shard_spec=dict(
            slice_start=300,
            slice_end=600,
            item_count=300,
            planned_forwards=602,
            collection_forwards=600,
            spot_check_forwards=2,
            raw_pair_count=30,
        ),
        source_references=[*refs, public_ref, shard_ref, runtime["work_reference"]],
        native_references=native,
        code_references=[ref(ROOT / p) for p in [*OWNED, TEST, SPEC]],
    )


def prepare(model: Any, row: Json) -> list[int]:
    """Check literal prompt tokenization so token scores match sealed answer bytes."""
    for mode, prefix, start in [
        ("cond", "Question:\n" + row["question"] + "\n\nAnswer:\n", row["answer_start"]),
        ("uncond", "Answer:\n", row["answer_start_uncond"]),
    ]:
        before = list(model.tokenize(prefix.encode(), add_bos=False, special=False))
        ids = list(model.tokenize((prefix + row["answer"]).encode(), add_bos=False, special=False))
        require(
            before == ids[:start] and len(before) == start and ids == row["tokens_" + mode],
            "literal_token_alignment",
        )
    return list(row["tokens_cond"][row["answer_start"] :])


def features(c: Any, u: Any, tokens: list[int]) -> Json:
    """Derive adjacent rank gaps from retained logits without another model call."""
    require(
        np.shape(c) == np.shape(u)
        and len(np.shape(c)) == 2
        and np.shape(c)[0] == len(tokens) + 1
        and np.shape(c)[1] >= 5
        and bool(np.isfinite(c).all())
        and bool(np.isfinite(u).all()),
        "rank_gap_shape",
    )
    result: Json = retained_features(c, u, tokens)
    for mode in ("conditional", "unconditional"):
        top = np.asarray(result["gray_box_stability"][mode]["topk_logits_t"], dtype=np.float64)[
            :, :5
        ]
        lse = -np.asarray(result["token_potentials"][mode]["M_t"], dtype=np.float64)
        result[mode + "_top5_log_probs_t"] = (top - lse[:, None]).tolist()
        # The common normalizer cancels in each adjacent log probability difference.
        result[mode + "_rank_gaps_t"] = (top[:, :-1] - top[:, 1:]).tolist()
    result.update(rank_gap_top_k=5, rank_gap_reference="https://arxiv.org/abs/2612.12950")
    result.update(temperature_features(c, u))
    return result


def temperature_features(c: Any, u: Any) -> Json:
    """Compute logit partition proxies from the same answer rows at three temperatures."""
    temperatures = [0.5, 1.0, 2.0]
    hallu: Json = dict(
        temperatures=temperatures,
        paper="https://arxiv.org/abs/2509.10753",
        diagnostic_only=True,
        extra_forward_calls=0,
        scope="Fixed teacher-forced path temperature stability proxy; no sampled paths.",
    )
    fes: Json = dict(
        temperatures=temperatures,
        paper="https://arxiv.org/abs/2606.19404",
        diagnostic_only=True,
        attention_spectra_used=False,
        scope="Logit Hamiltonian proxy. Attention Laplacians and spectral form factors are unavailable.",
        formulas="E=-logit; p=softmax(logit/T); F=-T*logZ; U=mean_p(E); C=var_p(E)/T^2; H=-sum(p*logp)",
    )
    for mode, raw in [("conditional", c), ("unconditional", u)]:
        z = np.asarray(raw[:-1], dtype=np.float64)
        measures = []
        for temperature in temperatures:
            scaled = z / temperature
            peak = scaled.max(axis=1, keepdims=True)
            shifted = scaled - peak
            weights = np.exp(shifted)
            logsum = np.log(weights.sum(axis=1, keepdims=True))
            logp = shifted - logsum
            p = np.exp(logp)
            logz = (peak + logsum)[:, 0]
            energy = -(p * z).sum(axis=1)
            variance = (p * (-z - energy[:, None]) ** 2).sum(axis=1)
            measures.append(
                dict(
                    temperature=temperature,
                    log_partition_t=logz.tolist(),
                    free_energy_t=(-temperature * logz).tolist(),
                    internal_energy_t=energy.tolist(),
                    entropy_t=(-(p * logp).sum(axis=1)).tolist(),
                    heat_capacity_t=(variance / temperature**2).tolist(),
                )
            )
        fes[mode] = measures
        hallu[mode] = dict(
            energy_range_t=np.ptp([r["internal_energy_t"] for r in measures], axis=0).tolist(),
            entropy_range_t=np.ptp([r["entropy_t"] for r in measures], axis=0).tolist(),
            energy_mean_by_temperature=[float(np.mean(r["internal_energy_t"])) for r in measures],
            entropy_mean_by_temperature=[float(np.mean(r["entropy_t"])) for r in measures],
        )
    return dict(hallufield=hallu, fes_logit_partition=fes)


def trace(row: Json, tokens: list[int], offsets: list[list[int]], values: Json) -> Json:
    """Keep explicit token scores so later attribution needs no additional model calls."""
    require(
        len(tokens) == len(offsets) == row["answer_token_count"]
        and offsets[0][0] == 0
        and offsets[-1][1] == len(row["answer"].encode("utf-8"))
        and all(a < b for a, b in offsets)
        and all(a[1] == b[0] for a, b in zip(offsets, offsets[1:])),
        "trace_byte_alignment",
    )
    result: Json = retained_trace(row, tokens, offsets, values)
    for mode in ("conditional", "unconditional"):
        p = values["token_potentials"][mode]
        result[mode + "_log_probs_t"] = [-v for v in p["nll_t"]]
        result[mode + "_entropy_t"] = p["entropy_t"]
        result[mode + "_top5_log_probs_t"] = values[mode + "_top5_log_probs_t"]
        result[mode + "_rank_gaps_t"] = values[mode + "_rank_gaps_t"]
        result[mode + "_top1_top2_margin_t"] = values["semantic_energy"][mode]["top1_top2_margin_t"]
    result.update(
        input_side_predictability=values["evidence_alignment"],
        token_contrastive_energy_t=values["token_potentials"]["ctx"]["E_tok_t"],
        rank_gap_top_k=5,
        rank_gap_reference="https://arxiv.org/abs/2612.12950",
        rank_gap_definition="g_r=logp_(r)-logp_(r+1), r=1..4",
        attribution_target="https://arxiv.org/abs/2612.12950",
        attribution_computed=False,
        hallufield=values["hallufield"],
        fes_logit_partition=values["fes_logit_partition"],
    )
    return result


def forward(model: Any, row: Json, mode: str, work: Json, native: Any) -> Any:
    """Use C2 chunked evaluation and clear recurrent state before each independent pass."""
    tokens = row["tokens_" + mode]
    model.reset()
    native.llama_memory_clear(native.llama_get_memory(model._ctx.ctx), True)
    model.eval(tokens + [work["pad_token_id"]] * (1024 - len(tokens)))
    z = np.asarray(model.scores[: len(tokens)], dtype=np.float32)
    require(
        z.shape == (len(tokens), model.n_vocab())
        and bool(np.isfinite(z).all())
        and bool(np.all(np.ptp(z, axis=1) > 0)),
        "invalid_logits",
    )
    start = row["answer_start" + ("_uncond" if mode == "uncond" else "")]
    return z[start - 1 :].copy()


def checkpoint(path: Path, work: Json, index: int, value: Json) -> None:
    """Commit one full item before resume can treat it as complete."""
    write_json(
        path,
        stamp(
            value
            | dict(
                checkpoint_index=index,
                input_binding=canonical_hash(
                    {k: v for k, v in work.items() if k != "reproducibility_checksum"}
                ),
            )
        ),
    )
    descriptor = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def load_checkpoint(path: Path, work: Json, index: int) -> Json:
    """Reject stale, corrupt and reordered records with the same reader used for resume."""
    value: Json = json.loads(path.read_bytes())
    require(value == stamp(value), "checkpoint_checksum")
    require(
        value["checkpoint_index"] == index
        and value["input_binding"]
        == canonical_hash({k: v for k, v in work.items() if k != "reproducibility_checksum"})
        and value["row"]["selection_order"] == index + 300
        and value["row"]["item_id"] == work["roster"][index]["item_id"],
        "checkpoint_identity",
    )
    for pair in value["raw_pairs"]:
        for mode in ("conditional", "unconditional"):
            read(pair[mode])
    return value


def empty_runtime() -> Json:
    """Represent a run with no completed work without inventing measurements."""
    return dict(
        error=None,
        rows=[],
        token_traces=[],
        raw_pairs=[],
        spot_checks=[],
        total_live_forwards=0,
        resumed_item_count=0,
        gpu_telemetry=[],
        events=[],
        spot_check_max_abs_logit_error=None,
        checkpoint_resume_max_abs_diff=None,
        diagnostic_exp10123_parity_max_abs_diff=None,
        phase_timings_s={},
        checkpoint_references=[],
        lease_release={},
    )


def collect(work: Json, raw: Path, deadline: float) -> Json:
    """Collect complete items, then verify the atomic reader before releasing the model."""
    import llama_cpp

    raw.mkdir(parents=True, exist_ok=True)
    result = empty_runtime()
    events: list[Json] = []
    model: Any = None
    lease: Any = None
    began = time.monotonic_ns()
    write_json(raw / "work.json", work)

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
        write_json(raw / "events.json", stamp(dict(events=events)))
        start, state = time.monotonic(), "failed"
        progress(kind + "_before")
        try:
            value = fn()
            state = "completed"
            if kind == "forward":
                result["total_live_forwards"] += 1
            return value
        finally:
            result["phase_timings_s"][kind] = (
                result["phase_timings_s"].get(kind, 0) + time.monotonic() - start
            )
            events.append(dict(event, state=state, monotonic_ns=time.monotonic_ns()))
            write_json(raw / "events.json", stamp(dict(events=events)))
            progress(kind + "_after")

    def sample(stage: str) -> Json:
        row = dict(
            gpu_sample(1),
            milestone=MILESTONE,
            task_id=TASK,
            experiment_id=EXPERIMENT,
            stage=stage,
            pid=os.getpid(),
        )
        result["gpu_telemetry"].append(row)
        require(row["status"] == "measured" and row["index"] == 1, "gpu1_telemetry")
        return row

    def evaluate(row: Json, mode: str) -> Any:
        require(time.monotonic() < deadline, "measurement_deadline")
        value = operation("forward", lambda: forward(model, row, mode, work, llama_cpp))
        lease.heartbeat()
        return value

    try:
        indices = sorted(int(p.stem) for p in (raw / "checkpoints").glob("*.json"))
        require(indices == list(range(len(indices))), "checkpoint_gap")
        require(
            all(os.environ.get(k) == v for k, v in work["config"]["env_vars"].items())
            and llama_cpp.llama_supports_gpu_offload(),
            "qualified_environment",
        )
        gpu = sample("before_load")
        progress("lease_before")
        lease = GpuLease.acquire(
            runtime_dir=os.environ.get("CARNOT_GPU_LEASE_RUNTIME_DIR", "/tmp/carnot-gpu-leases"),
            task_id=TASK,
            device_uuid=gpu["uuid"],
            expected_model=work["config"]["llama_kwargs"]["model_path"],
            vram_before_mb=gpu["used_mb"],
            ttl_s=3340,
        )
        lease.transition("admitted")
        lease.transition("loading")
        progress("lease_after")
        require(time.monotonic() < deadline, "measurement_deadline")
        model = operation("model_load", lambda: llama_cpp.Llama(**work["config"]["llama_kwargs"]))
        require(
            model.metadata.get("general.architecture") == "qwen35"
            and model.token_eos() == work["pad_token_id"],
            "model_identity",
        )
        lease.transition("resident", vram_mb=sample("resident")["used_mb"])
        lease.transition("inferencing")
        progress("forward_loop_before")
        for i, row in enumerate(work["roster"]):
            path = raw / "checkpoints" / f"{i:03}.json"
            if path.exists():
                record = load_checkpoint(path, work, i)
                result["resumed_item_count"] += 1
            else:
                tokens = prepare(model, row)
                offsets = token_offsets(model, tokens, row["answer"])
                c, u = evaluate(row, "cond"), evaluate(row, "uncond")
                start = time.monotonic()
                progress("features_before")
                values = features(c, u, tokens)
                result["phase_timings_s"]["features"] = (
                    result["phase_timings_s"].get("features", 0) + time.monotonic() - start
                )
                record = dict(
                    row=dict(
                        item_id=row["item_id"],
                        selection_order=i + 300,
                        status="completed",
                        token_ids=tokens,
                        features=values,
                    ),
                    token_trace=trace(row, tokens, offsets, values),
                    raw_pairs=[],
                    spot_checks=[],
                )
                progress("features_after_archive_before")
                if i % 10 == 0:
                    pair = dict(item_id=row["item_id"], selection_order=i + 300)
                    for mode, z in [("conditional", c), ("unconditional", u)]:
                        destination = raw / f"{i:03}-{mode}.npy"
                        np.save(destination, z.astype(np.float32), allow_pickle=False)
                        pair[mode] = ref(destination)
                        require(np.array_equal(read(pair[mode]), z), "archive_drift")
                    record["raw_pairs"].append(pair)
                if i == 0:
                    progress("spot_check_before")
                    for mode, expected in [("cond", c), ("uncond", u)]:
                        fresh = evaluate(row, mode)
                        error = float(np.max(np.abs(expected - fresh)))
                        record["spot_checks"].append(dict(mode=mode, max_abs_logit_error=error))
                        require(error == 0.0, "spot_check_drift")
                    progress("spot_check_after")
                progress("archive_after_checkpoint_before")
                checkpoint(path, work, i, record)
                progress("checkpoint_after")
            result["rows"].append(record["row"])
            result["token_traces"].append(record["token_trace"])
            result["raw_pairs"].extend(record["raw_pairs"])
            result["spot_checks"].extend(record["spot_checks"])
            result["checkpoint_references"].append(ref(path))
            if (i + 1) % 15 == 0:
                sample(f"items_{i + 1}")
                progress(f"items_{i + 1}_of_300")
        progress("forward_loop_after_resume_before")
        recovered = [
            load_checkpoint(Path(r["path"]), work, i)
            for i, r in enumerate(result["checkpoint_references"])
        ]
        result["checkpoint_resume_max_abs_diff"] = max(
            numeric_diff(result["rows"], [r["row"] for r in recovered]),
            numeric_diff(result["token_traces"], [r["token_trace"] for r in recovered]),
        )
        result["spot_check_max_abs_logit_error"] = max(
            r["max_abs_logit_error"] for r in result["spot_checks"]
        )
        result["diagnostic_exp10123_parity_max_abs_diff"] = diagnostic_parity(
            result, work["diagnostic_reference"]
        )
        require(
            result["diagnostic_exp10123_parity_max_abs_diff"] <= 1e-12, "diagnostic_parity_drift"
        )
        progress("resume_after")
    except Exception as error:
        result["error"] = type(error).__name__ + ":" + str(error)
        progress("collection_error_" + result["error"])
    finally:
        progress("model_unload_before")
        if model is not None:
            model.close()
        if lease is not None:
            if lease.document["phase"] in ("resident", "inferencing"):
                lease.transition("unloading")
                lease.transition(
                    "validating",
                    vram_mb=sample("after_unload")["used_mb"],
                    unload_observed=True,
                    exit_code=int(result["error"] is not None),
                )
            lease.transition("terminal_blocked" if result["error"] else "terminal_complete")
            result["lease_release"] = lease.release()
            lease.close()
        result["events"] = events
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
        write_json(raw / "runtime.json", stamp(result))
        progress("model_unload_after")
    return result


def diagnostic_parity(runtime: Json, reference: Json) -> float:
    """Compare all retained numbers without inheriting the diagnostic verdict."""
    progress("diagnostic_parity_before")
    diagnostic = read(reference)
    difference = max(
        numeric_diff(runtime["rows"], read(diagnostic["shard_output_reference"])["rows"]),
        numeric_diff(runtime["token_traces"], read(diagnostic["token_trace_reference"])["rows"]),
    )
    pairs = read(diagnostic["raw_npy_manifest_reference"])["rows"]
    require(len(runtime["raw_pairs"]) == len(pairs) == 30, "diagnostic_pair_count")
    for current, old in zip(runtime["raw_pairs"], pairs, strict=True):
        require(
            current["item_id"] == old["item_id"]
            and current["selection_order"] == old["selection_order"],
            "diagnostic_raw_identity",
        )
        for mode in ("conditional", "unconditional"):
            a, b = read(current[mode]), read(old[mode])
            require(
                a.shape == b.shape
                and a.dtype == b.dtype == np.float32
                and bool(np.isfinite(a).all())
                and bool(np.isfinite(b).all()),
                "diagnostic_raw_shape",
            )
            difference = max(difference, float(np.max(np.abs(a.astype(np.float64) - b))))
    progress("diagnostic_parity_after_max_abs_diff=" + str(difference))
    return difference


def ready(work: Json, runtime: Json, checks: list[Json], coverage: Json) -> int:
    """Require measured evidence and every owned gate; health results do not enter this test."""
    receipt = runtime.get("current_work_receipt", {})
    counts = receipt.get("invocation_counts", {})
    return int(
        not runtime["error"]
        and len(runtime["rows"]) == len(runtime["token_traces"]) == 300
        and [r["item_id"] for r in runtime["rows"]] == [r["item_id"] for r in work["roster"]]
        and [r["selection_order"] for r in runtime["raw_pairs"]] == list(range(300, 600, 10))
        and runtime["total_live_forwards"] == counts.get("forward_calls_completed") == 602
        and counts.get("model_loads_completed") == 1
        and not validate_current_work_receipt(receipt)
        and len(runtime["spot_checks"]) == 2
        and runtime["spot_check_max_abs_logit_error"] == 0.0
        and runtime["checkpoint_resume_max_abs_diff"] == 0.0
        and runtime["diagnostic_exp10123_parity_max_abs_diff"] is not None
        and runtime["diagnostic_exp10123_parity_max_abs_diff"] <= 1e-12
        and runtime["lease_release"].get("released") is True
        and bool(runtime["gpu_telemetry"])
        and all(
            r["milestone"] == MILESTONE
            and r["task_id"] == TASK
            and r["experiment_id"] == EXPERIMENT
            for r in runtime["gpu_telemetry"]
        )
        and REQUIRED <= {r["name"] for r in checks}
        and all(r["passed"] for r in checks)
        and coverage["percent_covered"] == 100.0
        and coverage["excluded"] == 0
    )


def build(
    work: Json,
    runtime: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    clock: Json,
    raw: Path,
) -> Json:
    """Keep full feature vectors in hashed sidecars so the primary file stays small."""
    references = {}
    for name, data in [
        ("work", work),
        ("runtime", runtime),
        ("features", dict(rows=runtime["rows"])),
        ("token-traces", dict(rows=runtime["token_traces"])),
        ("raw-manifest", dict(rows=runtime["raw_pairs"])),
    ]:
        path = raw / (name + ".json")
        write_json(path, stamp(data))
        references[name] = ref(path)
    timestamps = dict(
        started_at_utc=clock["utc"],
        ended_at_utc=datetime.now(UTC).isoformat(),
        started_monotonic_s=clock["start"],
        ended_monotonic_s=time.monotonic(),
        basis="CLOCK_MONOTONIC on runner host; UTC wall clock at entry and snapshot",
    )
    write_json(raw / "clock.json", stamp(timestamps))
    score = ready(work, runtime, checks, coverage)
    failed_checks = [c["name"] for c in checks if not c["passed"]]
    no_model = (
        not runtime.get("current_work_receipt", {})
        .get("invocation_counts", {})
        .get("model_loads_completed", 0)
    )
    verdict = "positive" if score else ("blocked" if no_model else "disqualified")
    rows = [
        dict(
            item_id=r["item_id"],
            selection_order=r["selection_order"],
            status=r["status"],
            token_count=len(r["token_ids"]),
            conditional_rank_gap_mean=float(np.mean(r["features"]["conditional_rank_gaps_t"])),
        )
        for r in runtime["rows"]
    ]
    return stamp(
        dict(
            run_date="20261212",
            task_classification="compute_bound",
            honest_verdict=("blocked_precondition_" if no_model else "complete_" + verdict + "_")
            + "v853_mmlu_logits_b",
            verdict_class=verdict,
            inference_substrate="blocked_no_run" if no_model else SUBSTRATE,
            inference_substrate_class="blocked_no_run" if no_model else "model_load_no_generation",
            duration_s=time.monotonic() - clock["start"],
            preconditions_checked=True,
            methodology="Authenticated public prompts; C2 memory clear and 1024 padded inputs in 512 token batches. "
            "Two teacher-forced passes per answer. Exact fresh forwards, float32 archives and atomic checkpoint replay. "
            "No evaluation labels, generation, training or scientific efficacy claim.",
            shard_spec=work.get(
                "shard_spec",
                dict(
                    slice_start=300,
                    slice_end=600,
                    item_count=300,
                    planned_forwards=602,
                    collection_forwards=600,
                    spot_check_forwards=2,
                    raw_pair_count=30,
                ),
            ),
            rank_gap_top_k=5,
            total_live_forwards=runtime["total_live_forwards"],
            diagnostic_exp10123_parity_max_abs_diff=runtime[
                "diagnostic_exp10123_parity_max_abs_diff"
            ],
            spot_check_max_abs_logit_error=dict(
                measured=runtime["spot_check_max_abs_logit_error"],
                comparison="Fresh C2 canary logits versus retained float32 logits.",
                evidence_reference=references["runtime"],
            ),
            checkpoint_resume_max_abs_diff=runtime["checkpoint_resume_max_abs_diff"],
            current_work_receipt=runtime.get("current_work_receipt"),
            gpu_monitor_available=bool(runtime["gpu_telemetry"]),
            concurrent_model_count=1,
            runner_selection="single_gpu_leased_gpu1",
            gpu_telemetry=runtime["gpu_telemetry"],
            runner_identity=dict(
                pid=os.getpid(), host=platform.node(), executable=sys.executable, cli=CLI
            ),
            phase_timings_s=clock["phases"] | runtime["phase_timings_s"],
            task_timestamps=timestamps,
            task_clock_reference=ref(raw / "clock.json"),
            health_run=dict(health, affects_gate=False),
            mmlu_logits_b_ready_score=float(score),
            shard_output_reference=references["features"],
            token_trace_reference=references["token-traces"],
            raw_npy_manifest_reference=references["raw-manifest"],
            work_reference=references["work"],
            runtime_reference=references["runtime"],
            rows=rows,
            per_unit_rows=rows,
            owned_statement_coverage=coverage,
            gate_check_summary=checks,
            blocker=runtime["error"]
            or ("gate_failed:" + ",".join(failed_checks) if failed_checks else None),
        )
    )


def replay(path: Path) -> Json:
    """Authenticate public evidence and rebuild summaries without loading the model."""
    try:
        value: Json = json.loads(path.read_bytes())
        require(value == stamp(value), "artifact_checksum")
        require(
            value["experiment_id"] == EXPERIMENT
            and value["task_id"] == TASK
            and value["milestone"] == MILESTONE
            and type(value["random_seed"]) is int
            and value["random_seed"] == EXPERIMENT
            and value["gate_policy"] == POLICY
            and value["generated_tokens"] == value["label_access_count"] == 0
            and value["evaluator_vault_opened"] is False,
            "artifact_identity",
        )
        work, runtime = read(value["work_reference"]), read(value["runtime_reference"])
        require(
            read(value["shard_output_reference"])["rows"] == runtime["rows"]
            and read(value["token_trace_reference"])["rows"] == runtime["token_traces"]
            and read(value["raw_npy_manifest_reference"])["rows"] == runtime["raw_pairs"],
            "sidecar_reduction",
        )
        require(
            read(value["task_clock_reference"])["started_at_utc"]
            == value["task_timestamps"]["started_at_utc"],
            "clock_drift",
        )
        for r in work.get("source_references", []):
            read(r)
        for r in work.get("code_references", []) + work.get("native_references", []):
            require(sha256_file(Path(r["path"])) == r["sha256"], "reference_hash_drift")
        for i, r in enumerate(runtime["checkpoint_references"]):
            read(r)
            record = load_checkpoint(Path(r["path"]), work, i)
            require(
                record["row"] == runtime["rows"][i]
                and record["token_trace"] == runtime["token_traces"][i]
                and record["token_trace"]
                == trace(
                    work["roster"][i],
                    record["row"]["token_ids"],
                    record["token_trace"]["answer_byte_offsets"],
                    record["row"]["features"],
                ),
                "checkpoint_reduction",
            )
        for pair in runtime["raw_pairs"]:
            index = pair["selection_order"] - 300
            c, u = read(pair["conditional"]), read(pair["unconditional"])
            require(c.dtype == u.dtype == np.float32, "archive_dtype")
            require(
                features(c, u, runtime["rows"][index]["token_ids"])
                == runtime["rows"][index]["features"],
                "archive_features",
            )
        if runtime["diagnostic_exp10123_parity_max_abs_diff"] is not None:
            require(
                diagnostic_parity(runtime, work["diagnostic_reference"])
                == runtime["diagnostic_exp10123_parity_max_abs_diff"],
                "diagnostic_parity_reduction",
            )
        expected = ready(
            work, runtime, value["gate_check_summary"], value["owned_statement_coverage"]
        )
        no_model = (
            not runtime.get("current_work_receipt", {})
            .get("invocation_counts", {})
            .get("model_loads_completed", 0)
        )
        verdict = "positive" if expected else ("blocked" if no_model else "disqualified")
        compact = [
            dict(
                item_id=r["item_id"],
                selection_order=r["selection_order"],
                status=r["status"],
                token_count=len(r["token_ids"]),
                conditional_rank_gap_mean=float(np.mean(r["features"]["conditional_rank_gaps_t"])),
            )
            for r in runtime["rows"]
        ]
        require(
            value["rows"] == value["per_unit_rows"] == compact
            and value["total_live_forwards"] == runtime["total_live_forwards"]
            and value["diagnostic_exp10123_parity_max_abs_diff"]
            == runtime["diagnostic_exp10123_parity_max_abs_diff"]
            and value["spot_check_max_abs_logit_error"]["measured"]
            == runtime["spot_check_max_abs_logit_error"]
            and value["checkpoint_resume_max_abs_diff"] == runtime["checkpoint_resume_max_abs_diff"]
            and value["gpu_telemetry"] == runtime["gpu_telemetry"]
            and all(
                r["milestone"] == MILESTONE
                and r["task_id"] == TASK
                and r["experiment_id"] == EXPERIMENT
                for r in value["gpu_telemetry"]
            )
            and value["mmlu_logits_b_ready_score"] == expected
            and value["verdict_class"] == verdict,
            "artifact_reduction",
        )
        return dict(passed=True, model_load_count=0, gate_policy=POLICY)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def command(name: str, argv: list[str], raw: Path, timeout: float) -> Json:
    """Bound children and force strict typing on only the owned implementation."""
    progress(name + "_before")
    if name == "mypy":
        argv = [
            sys.executable,
            "-m",
            "mypy",
            "--config-file=/dev/null",
            "--strict",
            "--no-implicit-reexport",
            "--follow-imports=silent",
            "--ignore-missing-imports",
            *OWNED,
        ]
    result: Json = run_command(name, argv, raw, timeout)
    progress(name + "_after")
    return result


def qualify(raw: Path, deadline: float) -> tuple[list[Json], Json]:
    """Use the established gate runner with this task's files and AST consumers only."""

    def bounded_command(name: str, argv: list[str], raw: Path, timeout: float) -> Json:
        if name == "owned_pytest":
            timeout = min(600.0, max(0.01, deadline - time.monotonic()))
        return command(name, argv, raw, timeout)

    with patch.multiple(
        gates,
        ROOT=ROOT,
        OWNED=OWNED,
        TEST=TEST,
        SPEC=SPEC,
        command=bounded_command,
        progress=progress,
    ):
        return scoped_qualify(raw, deadline)


def measure(work: Json, raw: Path, deadline: float) -> Json:
    """Start one isolated GPU1 child and retain partial evidence after a safety timeout."""
    work["deadline"] = deadline
    write_json(raw / "work.json", work)
    keys = sorted(
        {"CUBLAS_WORKSPACE_CONFIG"}
        | {k for k in os.environ if k.startswith(("CUDA_", "GGML_CUDA_"))}
    )
    receipt = command(
        "collection",
        [
            "env",
            *["--unset=" + k for k in keys],
            *[k + "=" + v for k, v in work["config"]["env_vars"].items()],
            sys.executable,
            "-u",
            str(ROOT / CLI),
            "--worker",
            str(raw),
        ],
        raw,
        max(0.01, deadline - time.monotonic()),
    )
    path = raw / "runtime.json"
    result = json.loads(path.read_bytes()) if path.exists() else empty_runtime()
    if not receipt["passed"]:
        result["error"] = result["error"] or "worker_failed_or_timed_out"
    result["subprocess_receipt"] = receipt
    return dict(result)


def heartbeat(stop: Any) -> None:
    """Keep long native calls visible between phase boundaries."""
    while not stop.wait(30):
        progress("heartbeat")


def main(
    argv: list[str] | None = None,
    started: float | None = None,
    utc_origin: str | None = None,
    phase_timings: Json | None = None,
) -> int:
    """Measure once, run owned gates, record bounded health, then publish stable evidence."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261212", choices=["20261212"])
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--cold-replay", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    args = parser.parse_args(argv)
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop,), daemon=True)
    thread.start()
    try:
        if args.cold_replay:
            progress("cold_replay_before")
            report = replay(args.cold_replay)
            print(json.dumps(report), flush=True)
            progress("cold_replay_after")
            return int(not report["passed"])
        if args.worker:
            work = json.loads((args.worker / "work.json").read_bytes())
            runtime = collect(work, args.worker, work.get("deadline", time.monotonic() + 3300))
            return int(runtime["error"] is not None)
        began = time.monotonic() if started is None else started
        clock: Json = dict(
            start=began,
            utc=utc_origin or datetime.now(UTC).isoformat(),
            phases=phase_timings
            if phase_timings is not None
            else dict(measurement=0.0, owned_gates=0.0, artifact_gates=0.0, health_run=0.0),
        )
        raw = args.output.parent / "raw" / NAME / "invocations" / str(time.time_ns())
        raw.mkdir(parents=True, mode=0o700)
        work, runtime = dict(envelope(), roster=[]), empty_runtime()
        progress("measurement_before")
        phase = time.monotonic()
        try:
            work = source(ROOT)
            runtime = measure(work, raw, began + 3300)
        except (OSError, ValueError, KeyError) as error:
            runtime["error"] = "blocked_precondition_" + str(error)
            progress(runtime["error"])
        clock["phases"]["measurement"] = time.monotonic() - phase
        progress("measurement_after_owned_gates_before")
        phase = time.monotonic()
        checks, coverage = qualify(raw / "gates", began + 4350)
        clock["phases"]["owned_gates"] = time.monotonic() - phase
        health = dict(ran=[], failed=[], timeouts=[], affects_gate=False)
        candidate = raw / "candidate.json"
        publish(candidate, build(work, runtime, checks, coverage, health, clock, raw))
        phase = time.monotonic()
        py = str(ROOT / ".venv/bin/python")
        for name, cmd, timeout in [
            ("cold_replay", [py, "-I", str(ROOT / CLI), "--cold-replay", str(candidate)], 240),
            ("verifier_check", [py, "scripts/adversarial_verify.py", "--json", str(candidate)], 60),
            (
                "row_lint",
                [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
                60,
            ),
        ]:
            check = command(
                name,
                cmd,
                raw / "validation",
                min(timeout, max(0.01, began + 4450 - time.monotonic())),
            )
            if name == "verifier_check":
                report = json.loads(Path(check["stdout_reference"]["path"]).read_bytes())[
                    "reports"
                ][0]
                check["passed"] = verifier_check(report, check["timed_out"], check["exit_code"])
                check["verifier_report"] = report
            checks.append(check)
        clock["phases"]["artifact_gates"] = time.monotonic() - phase
        progress("owned_gates_after_health_before")
        phase = time.monotonic()
        health = health_run(raw / "health", min(300.0, max(0.01, began + 4750 - time.monotonic())))
        clock["phases"]["health_run"] = time.monotonic() - phase
        progress("health_after_publication_before")
        value = build(work, runtime, checks, coverage, health, clock, raw)
        publish(args.output, value)
        progress("publication_after_" + value["honest_verdict"])
        print(
            json.dumps(
                dict(
                    path=str(args.output),
                    total_live_forwards=value["total_live_forwards"],
                    honest_verdict=value["honest_verdict"],
                )
            ),
            flush=True,
        )
        return int(not value["mmlu_logits_b_ready_score"])
    finally:
        stop.set()
        thread.join(timeout=1)
