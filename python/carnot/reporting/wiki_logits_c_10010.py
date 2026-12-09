"""Collect frozen Wikipedia logits and retain label-free localization ingredients.

REQ-REPORT-10010-1/2/3/4/5/6: owned authentication, native work and publication gates.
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
    atomic_json as retained_atomic_json,
    build_current_work_receipt,
    canonical_hash,
    sha256_file,
    validate_current_work_receipt,
)
from carnot.reporting.acl_logits_c_9985 import features, prepare
from carnot.reporting.acl_logits_c_9985 import trace as retained_trace
from carnot.reporting.mmlupro_logits_a_9954 import numeric_diff
from carnot.reporting.mmlupro_logits_b_9955 import max_diff
from carnot.reporting.pad1024_runtime_worker_9981 import forward
from carnot.reporting.pad1024_runtime_runner_9981 import command
from carnot.reporting.pad1024_runtime_worker_9981 import telemetry
from carnot.reporting.readme_logits_b_9904 import token_offsets
from carnot.reporting.acl_logits_c_9985 import verifier_check as report_check
from carnot.reporting.wiki_logits_a_10008 import prefix_drift
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_10010_v844_wiki_logits_c"
TASK, MILESTONE, POLICY = "exp10010-wiki-logits-c", "2026.12.844", "current_milestone_only_v1"
CLI, TEST = f"scripts/experiments/{NAME}.py", "tests/python/test_v844_wiki_logits_c_10010.py"
OWNED = ["python/carnot/reporting/wiki_logits_c_10010.py", CLI]
MODEL_HASH = "sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169"
PINS = {
    "results/experiment_9994_v843_wiki_cohort_authority.json": "sha256:ce30b39e35feedae98119f65e0de282fd0cc67a4f2a48068819f8d234f3b6800",
    "results/experiment_9981_v842_pad1024_runtime_determinism.json": "sha256:dce10001e92f01918b52566cf24611fdc34be3d2856e06ed985c5b1f7cd1a4ff",
}
SHARD_PIN = "sha256:dc2800f1317a2f3d6f709ff1d0589dd4825f30a704bc0eb980fccf77c8ec0f38"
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
    "diagnostic_parity",
]
SUBSTRATE = "live_gpu1_frozen_gguf_pad1024_dual_teacher_forcing"

DIAGNOSTIC = dict(
    path=str(ROOT / "results/experiment_9998_v843_wiki_logits_c.json"),
    sha256="sha256:154010216cc6c7dad67728f01f4d2797253666e19e50a15594de2f5920b772af",
)
PHASES = [
    "launch",
    "input_load",
    "compute",
    "model_load",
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
]
FORBIDDEN = {
    "slice_start",
    "slice_end",
    "shard_item_count",
    "raw_npy_pair_count",
    "live_forward_count",
}


def progress(message: str) -> None:
    """Flush boundaries so a slow native call stays observable."""
    print("[exp10010] " + message, flush=True)


def envelope() -> Json:
    """Bind each owned JSON sidecar to the same frozen model and task."""
    return dict(
        experiment_id=10010,
        random_seed=10010,
        reproducibility_checksum=canonical_hash(dict(task_id=TASK, random_seed=10010)),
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
        or value["row"]["selection_order"] != index + 600
        or value["random_seed"] != 10010
    ):
        raise ValueError("checkpoint_identity_drift")
    for pair in value["raw_pairs"]:
        for mode in ("conditional", "unconditional"):
            read(pair[mode])
    return value


def health_run(raw: Path, budget: float = 600) -> Json:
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
    path = Path(receipt["path"])
    if any(
        any(word in p.lower() for word in ("label", "evaluator", "vault"))
        for p in (*path.parts, *path.resolve().parts)
    ):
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

    def __init__(self, path: Path, entry_clock: tuple[float, str] | None = None) -> None:
        self.start, self.started_at = entry_clock or (
            time.monotonic(),
            datetime.now(UTC).isoformat(),
        )
        self.path, self.name, self.since = path, "launch", 0.0
        self.spans: list[Json] = []

    def phase(self, name: str) -> None:
        now = time.monotonic() - self.start
        span = dict(phase=self.name, start=self.since, end=now)
        self.spans.append(span)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as stream:
            stream.write(json.dumps(seal(span)) + "\n")
            stream.flush()
        self.name, self.since = name, now
        progress("phase=" + name)


def gpu_sample(name: str) -> Json:
    sample = telemetry(1)
    sample.update(
        envelope(),
        phase=name,
        runner_identity=identity(),
        monitor_available=sample["status"] == "measured",
        concurrent_model_count=1,
        runner_selection="single_gpu_leased_gpu1",
    )
    return sample


def identity() -> Json:
    return dict(pid=os.getpid(), host=platform.node(), executable=sys.executable, cli=CLI)


def validate_roster(rows: list[Json]) -> None:
    """Require the exact public projection and matching sealed answer suffixes."""
    if len(rows) != 300 or len({r["item_id"] for r in rows}) != 300:
        raise ValueError("shard_identity_drift")
    for i, row in enumerate(rows, start=600):
        a, u, n = row["answer_start"], row["answer_start_uncond"], row["answer_token_count"]
        if (
            set(row) != PUBLIC_FIELDS
            or row["selection_order"] != i
            or row["static_role"] != "TEST300"
            or row["source_split"] != "test"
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
        or authority["wiki_cohort_authority_ready_score"] != 1
        or authority["evaluator_vault_unopened"] is not True
        or cfg["rung_id"] != "gpu1_fa_fp32_nographs_nb1024"
        or cfg["pad_length"] != 1024
        or cfg["llama_kwargs"]["flash_attn"] is not True
        or cfg["env_vars"]["CUDA_VISIBLE_DEVICES"] != "1"
    ):
        raise ValueError("unqualified_authority_or_runtime")
    all_rows = read(public)["rows"]
    if len(all_rows) != 900 or len({r["context_sha256"] for r in all_rows}) != 900:
        raise ValueError("public_roster_identity_drift")
    rows = all_rows[600:900]
    validate_roster(rows)
    native = [
        dict(path=cfg["llama_kwargs"]["model_path"], sha256=MODEL_HASH),
        *runtime["work"]["native_libraries"],
    ]
    if runtime["work"]["model"]["sha256"] != MODEL_HASH or any(
        sha256_file(Path(r["path"])) != r["sha256"] for r in native
    ):
        raise ValueError("model_native_hash_drift")
    diagnostic = read(DIAGNOSTIC)
    diagnostic_features = diagnostic["shard_features_reference"]
    diagnostic_traces = diagnostic["token_traces_reference"]
    read(diagnostic_features)
    read(diagnostic_traces)
    return dict(
        envelope(),
        diagnostic_features_reference=diagnostic_features,
        diagnostic_traces_reference=diagnostic_traces,
        config=cfg,
        roster=rows,
        pad_token_id=runtime["work"]["pad_token_id"],
        device_uuid=next(g["uuid"] for g in runtime["gpu_telemetry"]["samples"] if g["index"] == 1),
        source_references=[
            *refs,
            public,
            *native,
            DIAGNOSTIC,
            diagnostic_features,
            diagnostic_traces,
        ],
        code_references=[
            ref(ROOT / p)
            for p in [
                *OWNED,
                TEST,
                "python/carnot/reporting/acl_logits_c_9985.py",
                "python/carnot/reporting/pad1024_runtime_worker_9981.py",
                "python/carnot/reporting/mmlupro_logits_a_9954.py",
                "python/carnot/reporting/readme_logits_b_9904.py",
                "python/carnot/reporting/wiki_logits_a_10008.py",
                "python/carnot/reporting/mmlupro_logits_b_9955.py",
                "openspec/capabilities/v844-wiki-logits-c-10010/spec.md",
            ]
        ],
    )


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
            clock.phase("compute")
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
                result["collection_forwards_this_invocation"] += 1
                arrays.append(z[start - 1 : start + len(tokens)].copy())
                del z
                lease.heartbeat()
            clock.phase("cpu_features")
            c, u = arrays
            values = features(c, u, tokens)
            completed = dict(
                item_id=row["item_id"],
                selection_order=i + 600,
                status="completed",
                token_ids=tokens,
                features=values,
            )
            token_trace = trace(row, tokens, offsets, values)
            item_pairs: list[Json] = []
            item_checks: list[Json] = []
            validation_calls = 0
            if i % 10 == 0:
                clock.phase("raw_archive_and_spot_check")
                pair: Json = dict(item_id=row["item_id"], selection_order=i + 600)
                for mode, z in [("conditional", c), ("unconditional", u)]:
                    path = raw / f"{i:03}-{mode}.npy"
                    np.save(path, np.asarray(z, dtype=np.float32), allow_pickle=False)
                    pair[mode] = ref(path)
                    loaded = read(pair[mode])
                    error = float(np.max(np.abs(loaded - z)))
                    item_checks.append(
                        dict(
                            selection_order=i + 600,
                            mode=mode,
                            max_abs_logit_error=error,
                            passed=bool(np.array_equal(loaded, z)),
                        )
                    )
                item_pairs.append(pair)
                if i == 0:
                    for mode, start, expected in [
                        ("cond", row["answer_start"], c),
                        ("uncond", row["answer_start_uncond"], u),
                    ]:
                        clock.phase("raw_archive_and_spot_check")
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
                                selection_order=i + 600,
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
            if (i + 1) % 15 == 0:
                progress(f"items={i + 1}/300 forwards={2 * (i + 1)}/600")
            if i == 149:
                result["gpu_telemetry"].append(gpu_sample("mid_shard"))
        result["gpu_telemetry"].append(gpu_sample("after_shard"))
        clock.phase("checkpoint_resume")
        progress("spot_check_and_atomic_resume_before")
        recovered = [
            load_checkpoint(raw / "checkpoints" / f"{i:03}.jsonl", work, i)
            for i in range(len(result["rows"]))
        ]
        difference = max(
            numeric_diff(result["rows"], [r["row"] for r in recovered]),
            numeric_diff(result["token_traces"], [r["token_trace"] for r in recovered]),
        )
        references = [ref(raw / "checkpoints" / f"{i:03}.jsonl") for i in range(len(recovered))]
        atomic_json(raw / "checkpoint-references.json", dict(references=references))
        result["checkpoint_resume_summary"] = dict(
            verified=True,
            resumed_item_count=resumed,
            checkpoint_count=len(recovered),
            max_abs_diff=difference,
            basis="same authenticated reader as interrupted resume; exact numeric leaf comparison",
            sidecar_reference=ref(raw / "checkpoint-references.json"),
        )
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
    progress("spot_check_and_atomic_resume_after")
    result["cross_run_vs_exp9998"] = cross_run(work, result)
    atomic_json(raw / "runtime.json", result)
    return result


def cross_run(work: Json, runtime: Json) -> Json:
    """Compare fresh results with authenticated diagnostic data without reusing its values."""
    progress("cross_run_vs_exp9998_before")
    try:
        previous = read(work["diagnostic_features_reference"])["rows"]
        traces = read(work["diagnostic_traces_reference"])["rows"]
        if len(runtime["rows"]) != 300 or len(runtime["token_traces"]) != 300:
            raise ValueError("diagnostic_item_count_drift")
        difference = max(
            max_diff(runtime["rows"], previous), max_diff(runtime["token_traces"], traces)
        )
        result: Json = dict(
            passed=difference <= 1e-12,
            max_abs_diff=difference,
            item_count=len(previous),
            diagnostic_only=True,
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        result = dict(passed=False, max_abs_diff=None, error=str(error), diagnostic_only=True)
    progress("cross_run_vs_exp9998_after " + str(result))
    return result


def trace(row: Json, tokens: list[int], offsets: list[list[int]], values: Json) -> Json:
    """Expose named paper ingredients from the existing two logit arrays."""
    result = retained_trace(row, tokens, offsets, values)
    result.update(
        delta_E_tok_t=result["delta_E_tok_ctx_t"],
        F_cond_t=result["free_energy_cond_t"],
        F_uncond_t=result["free_energy_uncond_t"],
        cgm_grounding_margin_t=values["concor_candidate_margin"]["margin_t"],
        yamada_arase_predictability_t=values["input_evidence_predictability"][
            "conditional_probability_t"
        ],
        diagnostic_only=True,
    )
    return result


def verifier_check(result: Json) -> Json:
    """Apply the single clean/info predicate to every loaded verifier report."""
    try:
        report = read(result["stdout_reference"])
        reports = report["reports"]
        for row in reports:
            for severity in ("warning", "critical"):
                row.setdefault(
                    severity + "_count",
                    sum(f.get("severity") == severity for f in row.get("flags", [])),
                )
        result["passed"] = bool(reports) and all(
            report_check(row, result["timed_out"], result["exit_code"]) for row in reports
        )
        result["verifier_report"] = report
    except (OSError, ValueError, KeyError, TypeError):
        result["passed"] = False
    return result


def ready(work: Json, runtime: Json, checks: list[Json], coverage: Json) -> int:
    receipt = runtime["current_work_receipt"]
    return int(
        not runtime["error"]
        and len(runtime["rows"]) == 300
        and [r["item_id"] for r in runtime["rows"]] == [r["item_id"] for r in work["roster"]]
        and all(r["status"] == "completed" for r in runtime["rows"])
        and len(runtime["token_traces"]) == 300
        and [p["selection_order"] for p in runtime["raw_pairs"]] == list(range(600, 900, 10))
        and len(runtime["spot_checks"]) == 62
        and all(s["passed"] for s in runtime["spot_checks"])
        and runtime["spot_check_max_abs_logit_error"] == 0.0
        and runtime["label_access_count"] == 0
        and runtime.get("lease_release", {}).get("released") is True
        and not validate_current_work_receipt(receipt)
        and receipt["invocation_counts"]["model_loads_completed"] == 1
        and runtime["validation_forward_count"] == 2
        and runtime["checkpoint_resume_summary"].get("max_abs_diff") == 0.0
        and runtime["checkpoint_resume_summary"].get("verified") is True
        and runtime["cross_run_vs_exp9998"]["passed"]
        and runtime["cross_run_vs_exp9998"]["max_abs_diff"] <= 1e-12
        and receipt["invocation_counts"].get("forward_calls_completed") == 602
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
    return seal(
        dict(
            envelope(),
            run_date=date,
            duration_s=time.monotonic() - clock.start,
            task_classification="compute_bound",
            inference_substrate=SUBSTRATE,
            runner_identity=identity(),
            runner_selection="single_gpu_leased_gpu1",
            concurrent_model_count=1,
            phase_timing_basis="append-only disjoint closed CLOCK_MONOTONIC intervals since runner entry; measurements only",
            phase_timings_s={
                name: sum(r["end"] - r["start"] for r in clock.spans if r["phase"] == name)
                for name in dict.fromkeys([*PHASES, *[r["phase"] for r in clock.spans]])
            },
            phase_timing_log_reference=ref(clock.path),
            task_timestamps=timestamps,
            task_clock_reference=ref(raw / "task-clock.json"),
            task_started_at=clock.started_at,
            task_ended_at=timestamps["ended_at_utc"],
            gpu_telemetry=dict(
                task_id=TASK,
                experiment_id=10010,
                samples=runtime["gpu_telemetry"],
                monitor_available=observed,
                gpu_monitor_available=observed,
                concurrent_model_count=1,
                runner_selection="single_gpu_leased_gpu1",
            ),
            gpu_monitor_available=observed,
            health_run=dict(health, affects_gate=False),
            honest_verdict=("complete_" if score else "") + verdict + "_v844_wiki_logits_c",
            verdict_class=verdict,
            wiki_logits_c_ready_score=score,
            shard_spec=dict(shard_id="C", slice_range="600:900", slice_start=600, slice_end=900),
            collection_forward_count=2 * len(rows),
            spot_check_forward_count=runtime["validation_forward_count"],
            checkpoint_resume_summary=runtime["checkpoint_resume_summary"],
            item_count=len(rows),
            overall_live_forwards=runtime["current_work_receipt"]["invocation_counts"].get(
                "forward_calls_completed", 0
            ),
            raw_pair_count=len(runtime["raw_pairs"]),
            spot_check_max_abs_logit_error=runtime["spot_check_max_abs_logit_error"],
            cross_run_vs_exp9998_max_abs_diff=runtime["cross_run_vs_exp9998"]["max_abs_diff"],
            cross_run_vs_exp9998=runtime["cross_run_vs_exp9998"],
            diagnostic_exp9998_reference=DIAGNOSTIC,
            preconditions_checked=dict(
                runtime_authenticated=True, public_roster_only=True, evaluator_vault_unopened=True
            ),
            spot_check_basis="60 CPU archive comparisons plus2 fresh GPU1 forwards on item600; total602 (600 collection + 2 spot-check)",
            shard_features_reference=ref(raw / "features.json"),
            token_traces_reference=ref(raw / "token-traces.json"),
            prefix_drift_reference=ref(raw / "prefix-drift.json"),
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
            "CGM uses the conditional strongest non-answer candidate; diagnostic CONCOR margin, no labeled pairs. "
            "Yamada/Arase causal predictability proxy and GURI top-k identities/probabilities/margins "
            "are diagnostic ingredients, without masked encoder, learned evidence alignment or trained GURI. "
            "SHARS cumulative prefix drift and entropy are same-pass diagnostics, without rejection sampling. "
            "arXiv:2508.14496,2602.18671,2608.15804. Exp9981 qualifies runtime determinism; this run additionally re-forwards1 deterministic pair; Exp9998 is diagnostic-only parity evidence. "
            "Readiness measures collection integrity, not hallucination detection efficacy.",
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
                "shard_features_reference",
                "token_traces_reference",
                "raw_pairs_manifest_reference",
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
            row = runtime["rows"][pair["selection_order"] - 600]
            if (
                c.dtype != np.float32
                or u.dtype != np.float32
                or features(c, u, row["token_ids"]) != row["features"]
            ):
                raise ValueError("raw_feature_drift")
        summary = runtime["checkpoint_resume_summary"]
        checkpoint_refs = read(summary["sidecar_reference"])["references"]
        if (
            len(checkpoint_refs) != len(runtime["rows"])
            or summary != value["checkpoint_resume_summary"]
        ):
            raise ValueError("checkpoint_summary_drift")
        for i, receipt in enumerate(checkpoint_refs):
            read(receipt)
            if load_checkpoint(Path(receipt["path"]), work, i)["row"] != runtime["rows"][i]:
                raise ValueError("checkpoint_replay_drift")
        parity = cross_run(work, runtime)
        if (
            parity != runtime["cross_run_vs_exp9998"]
            or value["cross_run_vs_exp9998_max_abs_diff"] != parity["max_abs_diff"]
        ):
            raise ValueError("diagnostic_parity_drift")
        expected = ready(
            work, runtime, value["gate_check_summary"], value["owned_statement_coverage"]
        )
        verdict = "positive" if expected else ("blocked" if runtime["error"] else "disqualified")
        if (
            value["milestone"] != MILESTONE
            or value["task_id"] != TASK
            or value["experiment_id"] != 10010
            or type(value["experiment_id"]) is not int
            or value["wiki_logits_c_ready_score"] != expected
            or value["verdict_class"] != verdict
            or value["honest_verdict"]
            != ("complete_" if expected else "") + verdict + "_v844_wiki_logits_c"
            or value["gate_policy"] != POLICY
            or value["label_access_count"] != 0
            or value["random_seed"] != 10010
            or not isinstance(value["random_seed"], int)
            or value["shard_spec"]
            != dict(shard_id="C", slice_range="600:900", slice_start=600, slice_end=900)
            or bool(FORBIDDEN & value.keys())
            or any(
                value.get(k) != v for k, v in envelope().items() if k != "reproducibility_checksum"
            )
            or value["collection_forward_count"] != 2 * len(runtime["rows"])
            or value["spot_check_forward_count"] != runtime["validation_forward_count"]
            or value["raw_pair_count"] != len(manifest["rows"])
            or value["overall_live_forwards"]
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


def qualify(raw: Path, *, deadline: float | None = None) -> tuple[list[Json], Json]:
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
            command(
                name,
                argv,
                raw / "validation",
                min(
                    600 if name == "owned_pytest" else 300,
                    max(1.0, (deadline or (time.monotonic() + 1200)) - time.monotonic()),
                ),
            )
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
    progress("owned_statement_coverage_after " + str(coverage))
    return checks, coverage


def heartbeat(stop: threading.Event) -> None:
    while not stop.wait(45):
        progress("heartbeat native or validation call still active")


def main(argv: list[str] | None = None, *, entry_clock: tuple[float, str] | None = None) -> int:
    """Own the entry clock, validate current code, collect once and publish bounded health."""
    clock = Clock(Path("/tmp/exp10010-unused-phase-path"), entry_clock)
    progress("startup runner-entry monotonic clock initialized")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261209", choices=["20261209"])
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
        checks, coverage = qualify(raw / "checks", deadline=clock.start + 4500)
        checks.append(dict(name="diagnostic_parity", **runtime["cross_run_vs_exp9998"]))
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
            for name, arguments in plans:
                clock.phase("cold_replay" if name == "cold_replay" else "artifact_gates")
                publish(
                    candidate, build(work, runtime, checks, coverage, health, raw, args.date, clock)
                )
                progress(name + "_before")
                result = command(
                    name,
                    arguments,
                    raw / round_name,
                    min(180, max(1.0, clock.start + 4500 - time.monotonic())),
                )
                checks[:] = [r for r in checks if r["name"] != name]
                checks.append(verifier_check(result) if name == "adversarial" else result)
                progress(name + "_after passed=" + str(checks[-1]["passed"]))
        clock.phase("health_run")
        progress("health_run_before")
        health = health_run(
            raw / "health", budget=min(600, max(1.0, clock.start + 4500 - time.monotonic()))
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
            + str(artifact["overall_live_forwards"])
        )
        return 0
    finally:
        stop.set()
        thread.join()
