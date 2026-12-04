"""REQ-REPORT-9753-BLIND: collect sealed public text using the qualified runtime.

The legacy feature vector stays intact for later fitting; named scalar summaries
also expose the statistics requested by this collection milestone.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import re
import threading
import time
from typing import Any

from coverage import Coverage
import numpy as np

from carnot.gpu_lease_phase_journal import GpuLease
from carnot.reporting import runtime_determinism_9748 as d
from carnot.reporting.current_work_receipt import (
    atomic_json,
    build_current_work_receipt,
    canonical_hash,
    sha256_file,
    validate_current_work_receipt,
)
from carnot.reporting.logit_methods_9126 import Stream
from carnot.reporting.ragtruth_cohort_runner_v824 import command
from carnot.reporting.runtime_determinism_worker_9748 import forward, telemetry

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9753_v824_ragtruth_logits_c"
TASK = "exp9753-ragtruth-logits-b"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_ragtruth_logits_c_v824_9753.py"
OWNED = ["python/carnot/reporting/ragtruth_logits_c_v824.py", CLI]
POLICY = "current_milestone_only_v1"
PINS = {
    "results/experiment_9748_v824_runtime_determinism.json": "sha256:3bff26ee4d84b3745d63b86417569cac3e0fe19b407e4828fe438d02413ab172",
    "results/experiment_9750_v824_ragtruth_cohort_authority.json": "sha256:5b9a8c5319d5c38c70c1cce6e12dfd7ae1245e052f835bb158502d76465f55c0",
}
REQUIRED = [
    "owned_tests",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "owned_statement_coverage",
    "cold_replay",
    "adversarial",
    "row_lint",
]


def progress(phase: str) -> None:
    """Flush each boundary so native work never hides the runner's current phase."""
    print("[exp9753] " + phase, flush=True)


def ref(path: Path) -> Json:
    return dict(path=str(path.resolve()), sha256=sha256_file(path))


def publish(path: Path, artifact: Json) -> None:
    """Use the same canonical checksum for atomic publication and cold replay."""
    artifact["reproducibility_checksum"] = canonical_hash(
        {k: v for k, v in artifact.items() if k != "reproducibility_checksum"}
    )
    assert len(json.dumps(artifact).encode()) < 10_000_000, "primary exceeds 10 MB"
    atomic_json(path, artifact)


def validate_roster(value: Json) -> None:
    """Reject annotation keys before accepting text, and retain all intended siblings."""

    def blind(node: Any) -> None:
        if isinstance(node, dict):
            if set(node) & {"labels", "label", "hallucination", "is_hallucinated", "annotations"}:
                raise ValueError("annotation_field_in_public_roster")
            for child in node.values():
                blind(child)
        elif isinstance(node, list):
            for child in node:
                blind(child)

    blind(value)
    questions, rows = value["questions"], value["rows"]
    ids = [q["source_id"] for q in questions]
    if (
        len(questions) != 100
        or len(set(ids)) != 100
        or len(rows) != 300
        or [q["order"] for q in questions] != list(range(200, 300))
        or any(q["shard"] != 2 for q in questions)
        or len({r["unit_id"] for r in rows}) != 300
        or any(
            [r["qid"] for r in rows[3 * i : 3 * i + 3]] != [qid] * 3
            or any(r["order"] != 200 + i for r in rows[3 * i : 3 * i + 3])
            for i, qid in enumerate(ids)
        )
    ):
        raise ValueError("shard_c_roster_identity_drift")


def source(root: Path) -> Json:
    """Authenticate only the two authorities and Shard C, never follow evaluator references."""
    refs = [dict(path=str(root / name), sha256=digest) for name, digest in PINS.items()]
    runtime, cohort = [d.authenticated(r) for r in refs]
    config = runtime["qualified_runtime_config_pad1024"]
    if (
        runtime["runtime_determinism_ready_score"] != 1
        or runtime["pad1024_ready_score"] != 1
        or cohort["cohort_authority_ready_score"] != 1
        or config["pad_length"] != 1024
        or runtime["execution_mode"] not in ["single_pass", "consensus_3of7"]
        or config["execution_mode"] != runtime["execution_mode"]
    ):
        raise ValueError("authority_or_qualified_config_not_ready")
    public = cohort["shard_c_roster_reference"]
    roster = d.authenticated(public)
    validate_roster(roster)
    work = runtime["work"]
    native = [
        dict(path=work["model"]["model_path"], sha256=work["model"]["sha256"]),
        *work["native_libraries"],
    ]
    for item in native:
        if sha256_file(Path(item["path"])) != item["sha256"]:
            raise ValueError("model_native_hash_drift")
    device = config["cuda_device_index"]
    uuid = next(g["uuid"] for g in runtime["gpu_telemetry"] if g["index"] == device)
    result = dict(
        config=config,
        roster=roster["rows"],
        pad_token_id=work["pad_token_id"],
        raw_qids=[q["source_id"] for q in roster["questions"][:10]],
        spot_qids=[q["source_id"] for q in roster["questions"][:5]],
        device_uuid=uuid,
        source_references=[*refs, public, *native],
        code_references=[ref(ROOT / p) for p in [*OWNED, TEST]],
    )
    result["binding"] = canonical_hash(result)
    return result


def prepare(model: Any, row: Json) -> tuple[list[int], list[int], int]:
    """Score the literal sealed string, rejecting boundary changes rather than truncating it."""
    prefix = list(model.tokenize((row["question"] + "\n\n").encode(), add_bos=False, special=False))
    full = list(
        model.tokenize(
            (row["question"] + "\n\n" + row["answer_text"]).encode(), add_bos=False, special=False
        )
    )
    answer = full[len(prefix) :]
    if (
        not prefix
        or not answer
        or full[: len(prefix)] != prefix
        or len(full) != row["total_tokens"]
        or len(full) > 1024
        or len(answer) != row["answer_tokens"]
    ):
        raise ValueError("literal_token_alignment_drift")
    return full[:-1], answer, len(prefix)


def statistics(z: Any, tokens: list[int], prefix: int) -> Json:
    """Use Exp9126's exact reducer in bounded chunks so adjacent spill crosses chunks."""
    stream = Stream(z.shape[1], prefix)
    for start in range(0, len(tokens), 128):
        stream.add(
            z[start : start + 128],
            tokens[start : start + 128],
            list(range(prefix + start - 1, prefix + min(start + 128, len(tokens)) - 1)),
        )
    value = stream.finish()
    nll = [r["nll"] for r in value["token_statistics"]]
    spill = value["spill"]
    value["answer_level_features"] = dict(
        mean_nll=float(np.mean(nll)),
        max_nll=max(nll),
        std_nll=float(np.std(nll)),
        mean_entropy=value["features"][2],
        mean_marginal_energy=value["features"][4],
        mean_spill=float(np.mean(spill)) if spill else None,
        max_spill=max(spill) if spill else None,
    )
    return dict(value, logits_sha256=d.vector_hash(z))


def collect(work: Json, raw: Path, budget_s: float = 3300) -> Json:
    """Keep every intended slot and release the exclusive model even after a live failure."""
    import llama_cpp

    raw.mkdir(parents=True, exist_ok=True)
    began = time.monotonic_ns()
    config = work["config"]
    rows = [
        dict(
            {k: v for k, v in r.items() if k not in ["question", "answer_text"]},
            status="pending",
            features=None,
            token_count=0,
        )
        for r in work["roster"]
    ]
    result: Json = dict(
        rows=rows,
        error=None,
        raw_vectors=[],
        spot_checks=[],
        spot_check_max_abs_diff=None,
        gpu_telemetry=[],
        phase_timings_s={},
        consensus_calls=[],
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
        progress(kind + "_before")
        state, started = "failed", time.monotonic()
        try:
            value = fn()
            state = "completed"
            return value
        finally:
            events.append(dict(event, state=state, monotonic_ns=time.monotonic_ns()))
            timings = result["phase_timings_s"]
            timings[kind] = timings.get(kind, 0) + time.monotonic() - started
            atomic_json(raw / "events.json", dict(events=events))
            progress(kind + "_after_" + state)

    def call(tokens: list[int]) -> Any:
        hashes: list[str] = []
        receipt: Json = dict(passes=0, raw_hashes=hashes, winner_sha256=None)

        def once() -> Any:
            if (time.monotonic_ns() - began) / 1e9 >= budget_s:
                raise RuntimeError("live_deadline")
            receipt["passes"] += 1
            z = operation(
                "forward", lambda: forward(model, tokens, 1024, work["pad_token_id"], llama_cpp)
            )
            hashes.append(d.vector_hash(z))
            return z

        try:
            if config["execution_mode"] == "consensus_3of7":
                z, consensus = d.consensus(once)
                receipt.update(consensus)
            else:
                z = once()
                receipt["winner_sha256"] = hashes[-1]
            return z
        finally:
            result["consensus_calls"].append(receipt)
            atomic_json(raw / "consensus-calls.json", dict(calls=result["consensus_calls"]))

    def save_vector(z: Any, index: int) -> Json:
        path = raw / f"answer-{index:03}.npy"
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.save(stream, z, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        return ref(path)

    try:
        actual = {
            k: v
            for k, v in os.environ.items()
            if k.startswith(("CUDA_", "GGML_CUDA_")) or k == "CUBLAS_WORKSPACE_CONFIG"
        }
        if actual != config["env_vars"] or not llama_cpp.llama_supports_gpu_offload():
            raise ValueError("qualified_environment_or_cuda_unavailable")
        gpu = telemetry(config["cuda_device_index"])
        result["gpu_telemetry"].append(gpu)
        if gpu["uuid"] != work["device_uuid"]:
            raise ValueError("verified_device_drift")
        lease = GpuLease.acquire(
            runtime_dir=os.environ.get("CARNOT_GPU_LEASE_RUNTIME_DIR", "/tmp/carnot-gpu-leases"),
            task_id=TASK,
            device_uuid=gpu["uuid"],
            expected_model=config["llama_kwargs"]["model_path"],
            vram_before_mb=gpu["used_mb"],
            ttl_s=3400,
        )
        result["lease"] = lease.owner_receipt()
        lease.transition("admitted")
        lease.transition("loading")
        model = operation("model_load", lambda: llama_cpp.Llama(**config["llama_kwargs"]))
        if (
            model.metadata.get("general.architecture") != "qwen35"
            or int(model.token_eos()) != work["pad_token_id"]
        ):
            raise ValueError("architecture_or_tokenizer_drift")
        gpu = telemetry(config["cuda_device_index"])
        result["gpu_telemetry"].append(gpu)
        lease.transition("resident", vram_mb=gpu["used_mb"])
        lease.transition("inferencing")
        for q in range(100):
            for index in range(3 * q, 3 * q + 3):
                row = rows[index]
                row["status"] = "failed"
                tokens, answer, prefix = prepare(model, work["roster"][index])
                z = call(tokens)[prefix - 1 :]
                value = statistics(z, answer, prefix)
                row.update(
                    status="completed",
                    features=value["features"],
                    token_count=value["token_count"],
                    answer_level_features=value["answer_level_features"],
                    logits_sha256=value["logits_sha256"],
                    prepared=dict(prefix_length=prefix, answer_tokens=answer, input_tokens=tokens),
                )
                if row["qid"] in work["raw_qids"]:
                    vector = save_vector(z, index)
                    row["raw_vector_reference"] = vector
                    result["raw_vectors"].append(
                        dict(unit_id=row["unit_id"], qid=row["qid"], vector=vector)
                    )
            atomic_json(
                raw / "checkpoint.json",
                dict(
                    binding=work["binding"],
                    rows=rows[: 3 * q + 3],
                    completed_qids=[rows[3 * i]["qid"] for i in range(q + 1)],
                    consensus_calls_reference=ref(raw / "consensus-calls.json"),
                ),
            )
            if (q + 1) % 5 == 0:
                progress(f"qids={q + 1}/100 answers={3 * q + 3}/300")
                result["gpu_telemetry"].append(telemetry(config["cuda_device_index"]))
        progress("spot_check_before")
        for row in rows[:15]:
            p = row["prepared"]
            z = call(p["input_tokens"])[p["prefix_length"] - 1 :]
            baseline = d.authenticated(row["raw_vector_reference"])
            check = d.exact(baseline, z)
            result["spot_checks"].append(dict(unit_id=row["unit_id"], qid=row["qid"], **check))
        result["spot_check_max_abs_diff"] = max(
            r["max_abs_logit_error"] for r in result["spot_checks"]
        )
        progress("spot_check_after")
    except Exception as error:
        result["error"] = type(error).__name__ + ":" + str(error)
        progress("collection_failure_" + result["error"])
        atomic_json(
            raw / "checkpoint.json", dict(binding=work["binding"], rows=rows, error=result["error"])
        )
    finally:
        progress("model_unload_before")
        if model is not None:
            model.close()
        if lease is not None:
            if lease.document["phase"] in ["resident", "inferencing"]:
                lease.transition("unloading")
                lease.transition(
                    "validating",
                    vram_mb=telemetry(config["cuda_device_index"])["used_mb"],
                    exit_code=int(result["error"] is not None),
                    unload_observed=True,
                )
            lease.transition("terminal_complete" if not result["error"] else "terminal_blocked")
            result["lease_release"] = lease.release()
            lease.close()
        result["consensus_telemetry"] = d.consensus_summary(result["consensus_calls"])
        result["consensus_telemetry"].update(
            total_raw_forwards=sum(
                e["operation"] == "forward" and e["state"] == "attempted" for e in events
            ),
            single_pass_glitches_caught=sum(
                bool(c["raw_hashes"])
                and c["winner_sha256"] is not None
                and c["raw_hashes"][0] != c["winner_sha256"]
                for c in result["consensus_calls"]
            ),
        )
        result["current_work_receipt"] = build_current_work_receipt(
            run_id=raw.name,
            owner_pid=os.getpid(),
            events=events,
            inference_substrate="live_Qwen_GGUF_CUDA_teacher_forced_logits",
            inference_substrate_details=dict(generated_tokens=0),
            inference_substrate_class="model_load_no_generation",
            execution_venue="host",
            started_monotonic_ns=began,
            ended_monotonic_ns=time.monotonic_ns(),
        )
        result["phase_timings_s"]["collection_total"] = (time.monotonic_ns() - began) / 1e9
        atomic_json(raw / "runtime.json", result)
        progress("model_unload_after")
    return result


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Measure only owned statements and every test importing this new implementation."""
    raw.mkdir(parents=True, exist_ok=True)
    tests = sorted(
        {
            TEST,
            *(
                str(p.relative_to(ROOT))
                for p in (ROOT / "tests/python").rglob("test_*.py")
                if any(Path(f).stem in p.read_text(errors="replace") for f in OWNED)
            ),
        }
    )
    py = str(ROOT / ".venv/bin/python")
    commands = [
        (
            "owned_tests",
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
        ("ruff", [py, "-m", "ruff", "check", *OWNED, *tests]),
        ("format", [py, "-m", "ruff", "format", "--check", *OWNED, *tests]),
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
        ("spec_coverage", [py, "scripts/check_spec_coverage.py", *tests]),
    ]
    checks = [command(name, argv, raw / "validation", 300) for name, argv in commands]
    cov = Coverage(data_file=str(raw / "coverage"), config_file=False)
    cov.load()
    files: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), missing=missing, excluded=excluded)
        )
    total = sum(f["statements"] for f in files)
    missing_total = sum(len(f["missing"]) for f in files)
    coverage = dict(
        percent_covered=100 * (total - missing_total) / total if total else 0,
        excluded=sum(len(f["excluded"]) for f in files),
        per_file=files,
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=total > 0 and missing_total == 0 and coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    return checks, coverage


def health_run(raw: Path) -> Json:
    """Bound historical health once; keep its logs and every observed failure outside gates."""
    receipt = command(
        "health_run", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], raw, 180
    )
    failures = [
        line
        for key in ["stdout", "stderr"]
        for line in Path(receipt[key]["path"]).read_text(errors="replace").splitlines()
        if re.search(r"FAILED|ERROR|^E ", line)
    ]
    return dict(
        ran=[receipt],
        passed=[receipt["name"]] if receipt["passed"] else [],
        failed=[] if receipt["passed"] else [receipt["name"]],
        timeouts=[receipt["name"]] if receipt["timed_out"] else [],
        wall_time_s=receipt["wall_time_s"],
        failure_details=failures,
        affects_gate=False,
    )


def ready(work: Json, runtime: Json, checks: list[Json], coverage: Json) -> int:
    """Missing checks and incomplete current work cannot become a ready shard."""
    rows = runtime["rows"]
    receipt = runtime["current_work_receipt"]
    return int(
        not runtime["error"]
        and len(rows) == 300
        and [r["unit_id"] for r in rows] == [r["unit_id"] for r in work["roster"]]
        and all(r["status"] == "completed" for r in rows)
        and len(runtime["raw_vectors"]) == 30
        and len(runtime["spot_checks"]) == 15
        and all(r["passed"] for r in runtime["spot_checks"])
        and runtime["spot_check_max_abs_diff"] == 0
        and not validate_current_work_receipt(receipt)
        and receipt["invocation_counts"]["model_loads_completed"] == 1
        and receipt["invocation_counts"].get("forward_calls_completed", 0) >= 315
        and set(REQUIRED) <= {r["name"] for r in checks}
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
    raw: Path,
    date: str,
    duration: float,
    phases: Json,
) -> Json:
    """Offload answer tables while preserving a primary row for each independent qid."""
    atomic_json(raw / "work.json", work)
    atomic_json(
        raw / "features.json",
        dict(
            binding=work["binding"],
            rows=runtime["rows"],
            feature_names=[
                "log1p_token_count",
                "mean_nll",
                "mean_entropy",
                "max_entropy",
                "mean_marginal_energy",
                "mean_abs_spill",
                "spill_missing",
            ],
            requested_feature_names=[
                "mean_nll",
                "max_nll",
                "std_nll",
                "mean_entropy",
                "mean_marginal_energy",
                "mean_spill",
                "max_spill",
            ],
        ),
    )
    atomic_json(raw / "raw-vectors.json", dict(rows=runtime["raw_vectors"]))
    atomic_json(raw / "runtime.json", runtime)
    score = ready(work, runtime, checks, coverage)
    verdict = "positive" if score else "null"
    rows = [
        dict(
            qid=work["roster"][3 * i]["qid"],
            group_id=work["roster"][3 * i]["qid"],
            completed_answers=sum(
                r["status"] == "completed" for r in runtime["rows"][3 * i : 3 * i + 3]
            ),
            numerator=sum(r["status"] == "completed" for r in runtime["rows"][3 * i : 3 * i + 3]),
            denominator=3,
            absolute_metric=sum(
                r["status"] == "completed" for r in runtime["rows"][3 * i : 3 * i + 3]
            )
            / 3,
        )
        for i in range(100)
    ]
    return dict(
        experiment_id=9753,
        milestone="2026.12.824",
        task_id=TASK,
        run_date=date,
        duration_s=duration,
        phase_timings_s=phases,
        phase_timing_basis="monotonic elapsed seconds",
        task_classification="compute_bound",
        random_seed=work["config"]["llama_kwargs"].get("seed", 8199687),
        MODEL_SPECS=d.MODEL_SPECS,
        inference_substrate="live_Qwen_GGUF_CUDA_teacher_forced_logits",
        inference_substrate_class="model_load_no_generation",
        generated_tokens=0,
        verifier_is_oracle=False,
        concurrent_model_count=1,
        runner_identity=dict(pid=os.getpid(), host=platform.node(), cli=CLI),
        gpu_telemetry=runtime["gpu_telemetry"],
        gate_policy=POLICY,
        health_run=health,
        honest_verdict="complete_" + verdict + "_v824_ragtruth_logits_c",
        verdict_class=verdict,
        logits_c_ready_score=score,
        qualified_runtime_config_pad1024=work["config"],
        execution_mode=work["config"]["execution_mode"],
        consensus_telemetry=runtime["consensus_telemetry"],
        qid_count=100,
        response_count=300,
        completed_response_count=sum(r["status"] == "completed" for r in runtime["rows"]),
        spot_check_max_abs_diff=runtime["spot_check_max_abs_diff"],
        spot_check_rows=runtime["spot_checks"],
        features_reference=ref(raw / "features.json"),
        raw_vectors_reference=ref(raw / "raw-vectors.json"),
        work_reference=ref(raw / "work.json"),
        runtime_reference=ref(raw / "runtime.json"),
        rows=rows,
        per_unit_rows=[
            {k: r[k] for k in ["unit_id", "qid", "status", "token_count"]} for r in runtime["rows"]
        ],
        gate_check_summary=checks,
        owned_statement_coverage=coverage,
        current_work_receipts=[runtime["current_work_receipt"]],
        measurement_error=runtime["error"],
        preconditions_checked=dict(
            source_references=work["source_references"], device_uuid=work["device_uuid"]
        ),
        methodology="Live frozen Qwen teacher-forced full-vocabulary answer logits; literal prompt plus two newlines plus response; no generation or label access. Exact Exp9126 vector plus separately named requested summaries. First ten qids archived; first five repeated at shard end. No verifier efficacy claim.",
    )


def replay(path: Path) -> Json:
    """Authenticate the sealed evidence and recompute readiness instead of trusting its headline."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        if canonical_hash(value) != checksum:
            raise ValueError("artifact_checksum_drift")
        work = d.authenticated(value["work_reference"])
        if canonical_hash({k: v for k, v in work.items() if k != "binding"}) != work["binding"]:
            raise ValueError("work_binding_drift")
        for reference in [*work["source_references"], *work["code_references"]]:
            if sha256_file(Path(reference["path"])) != reference["sha256"]:
                raise ValueError("source_or_code_hash_drift")
        runtime = d.authenticated(value["runtime_reference"])
        features = d.authenticated(value["features_reference"])
        manifest = d.authenticated(value["raw_vectors_reference"])
        if features["rows"] != runtime["rows"] or manifest["rows"] != runtime["raw_vectors"]:
            raise ValueError("sidecar_row_drift")
        for item in manifest["rows"]:
            z = d.authenticated(item["vector"])
            row = next(r for r in runtime["rows"] if r["unit_id"] == item["unit_id"])
            stat = statistics(z, row["prepared"]["answer_tokens"], row["prepared"]["prefix_length"])
            if any(
                stat[k] != row[k] for k in ["features", "answer_level_features", "logits_sha256"]
            ):
                raise ValueError("raw_feature_drift")
        expected = ready(
            work, runtime, value["gate_check_summary"], value["owned_statement_coverage"]
        )
        verdict = "positive" if expected else "null"
        if (
            value["logits_c_ready_score"] != expected
            or value["verdict_class"] != verdict
            or value["honest_verdict"] != "complete_" + verdict + "_v824_ragtruth_logits_c"
            or value["qid_count"] != 100
            or value["response_count"] != 300
        ):
            raise ValueError("readiness_reduction_drift")
        return dict(passed=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def recover(work: Json, raw: Path) -> Json:
    """Retain a killed worker's saved answers and cancel only its unfinished calls."""
    checkpoint = (
        json.loads((raw / "checkpoint.json").read_bytes())
        if (raw / "checkpoint.json").exists()
        else dict(rows=[])
    )
    saved = {r["unit_id"]: r for r in checkpoint["rows"]}
    rows = [
        saved.get(
            r["unit_id"], dict(unit_id=r["unit_id"], qid=r["qid"], status="pending", token_count=0)
        )
        for r in work["roster"]
    ]
    events = (
        json.loads((raw / "events.json").read_bytes())["events"]
        if (raw / "events.json").exists()
        else []
    )
    ended = time.monotonic_ns()
    for event in list(events):
        if event["state"] == "attempted" and not any(
            e["call_id"] == event["call_id"] and e["state"] != "attempted" for e in events
        ):
            events.append(dict(event, state="cancelled", monotonic_ns=ended))
    owner = events[0]["owner_pid"] if events else os.getpid()
    receipt = build_current_work_receipt(
        run_id=raw.name,
        owner_pid=owner,
        events=events,
        inference_substrate="live_Qwen_GGUF_CUDA_teacher_forced_logits",
        inference_substrate_details=dict(generated_tokens=0),
        inference_substrate_class="model_load_no_generation",
        execution_venue="host",
        started_monotonic_ns=events[0]["monotonic_ns"] if events else ended,
        ended_monotonic_ns=ended,
    )
    calls = (
        json.loads((raw / "consensus-calls.json").read_bytes())["calls"]
        if (raw / "consensus-calls.json").exists()
        else []
    )
    summary = d.consensus_summary(calls)
    summary.update(
        total_raw_forwards=sum(
            e["operation"] == "forward" and e["state"] == "attempted" for e in events
        ),
        single_pass_glitches_caught=sum(
            bool(c["raw_hashes"])
            and c["winner_sha256"] is not None
            and c["raw_hashes"][0] != c["winner_sha256"]
            for c in calls
        ),
    )
    return dict(
        rows=rows,
        error="worker_failed_or_process_safety_timeout",
        spot_checks=[],
        spot_check_max_abs_diff=None,
        gpu_telemetry=[],
        phase_timings_s={},
        consensus_telemetry=summary,
        current_work_receipt=receipt,
        raw_vectors=[
            dict(unit_id=r["unit_id"], qid=r["qid"], vector=r["raw_vector_reference"])
            for r in rows
            if "raw_vector_reference" in r
        ],
    )


def main(argv: list[str] | None = None) -> int:
    """Run live work once, qualify owned code, measure historical health and publish atomically."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261203")
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / f"{NAME}.json")
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--collect-work", type=Path)
    args = parser.parse_args(argv)
    if args.verify:
        outcome = replay(args.verify)
        print(json.dumps(outcome), flush=True)
        return int(not outcome["passed"])
    if args.date != "20261203":
        parser.error("date must be 20261203")
    if args.collect_work:
        work = json.loads(args.collect_work.read_bytes())
        collect(work, args.raw)
        return 0
    began = time.monotonic()
    stop = threading.Event()

    def heartbeat() -> None:
        while not stop.wait(60):
            progress("heartbeat elapsed_s=" + str(round(time.monotonic() - began)))

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        raw = args.raw or ROOT / "results/raw" / NAME / str(time.time_ns())
        progress("authentication_before")
        work = source(ROOT)
        atomic_json(raw / "work.json", work)
        phases = dict(authentication_complete=time.monotonic() - began)
        progress("authentication_after live_collection_before")
        env = dict(os.environ)
        for key in list(os.environ):
            if key.startswith(("CUDA_", "GGML_CUDA_")) or key == "CUBLAS_WORKSPACE_CONFIG":
                del os.environ[key]
        os.environ.update(work["config"]["env_vars"])
        try:
            live = command(
                "live_collection",
                [
                    str(ROOT / ".venv/bin/python"),
                    "-u",
                    str(ROOT / CLI),
                    "--collect-work",
                    str(raw / "work.json"),
                    "--raw",
                    str(raw / "worker"),
                ],
                raw / "logs",
                3300,
            )
        finally:
            os.environ.clear()
            os.environ.update(env)
        worker = raw / "worker"
        runtime = (
            json.loads((worker / "runtime.json").read_bytes())
            if live["passed"] and (worker / "runtime.json").exists()
            else recover(work, worker)
        )
        phases.update(runtime["phase_timings_s"], live_complete=time.monotonic() - began)
        progress("live_collection_after owned_gates_before")
        checks, covered = qualify(raw / "checks")
        phases["owned_gates_complete"] = time.monotonic() - began
        candidate = raw / "candidate.json"
        value = build(
            work,
            runtime,
            checks,
            covered,
            dict(affects_gate=False),
            raw,
            args.date,
            time.monotonic() - began,
            phases,
        )
        publish(candidate, value)
        for name, command_args in [
            ("cold_replay", [str(ROOT / CLI), "--verify", str(candidate)]),
            ("adversarial", ["scripts/adversarial_verify.py", str(candidate), "--json"]),
            ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
        ]:
            checks.append(
                command(name, [str(ROOT / ".venv/bin/python"), *command_args], raw / "qa", 180)
            )
        progress("owned_gates_after health_run_before")
        health = health_run(raw / "health")
        phases["health_run_complete"] = time.monotonic() - began
        progress("health_run_after publication_before")
        value = build(
            work, runtime, checks, covered, health, raw, args.date, time.monotonic() - began, phases
        )
        value["live_process_receipt"] = live
        publish(args.output, value)
        progress("publication_after " + value["honest_verdict"])
        return 0
    finally:
        stop.set()
        thread.join()
