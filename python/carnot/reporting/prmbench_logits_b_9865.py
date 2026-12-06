"""Collect sealed reasoning-step logits without consulting correctness labels.

Raw answer slices and explicit invocation receipts let later consumers verify
features without loading the model or trusting the collector's headline.
"""

from __future__ import annotations

import argparse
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
from carnot.reporting import fever_logits_b_9832 as b
from carnot.reporting import pad512_runtime_9774 as d
from carnot.reporting.current_work_receipt import (
    atomic_json,
    build_current_work_receipt,
    canonical_hash,
    sha256_file,
    validate_current_work_receipt,
)
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.pad512_runtime_worker_9774 import forward
from carnot.reporting.prmbench_cohort_authority_9862 import ROW_FIELDS
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9865_v833_prmbench_logits_b"
TASK = "exp9865-prmbench-logits-a"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_prmbench_logits_b_9865.py"
OWNED = ["python/carnot/reporting/prmbench_logits_b_9865.py", CLI]
POLICY = "current_milestone_only_v1"
SUBSTRATE = "live_gpu_qwen38_27b_prmbench_shard_b"
MODEL_HASH = "sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169"
PINS = {
    "results/experiment_9774_v826_pad512_runtime_determinism.json": "sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7",
    "results/experiment_9861_v833_contract.json": "sha256:629b451d4f39ec53f2f2de798b110914a7944b8019c560c3f5b9d49717d9636f",
    "results/experiment_9862_v833_prmbench_cohort_authority.json": "sha256:3a4eb21184d25a8cc42551a3c652b2f65ad6cc6e8892adba1e62b59754bc6e57",
    "results/operational_retro_2026_12_832.json": "sha256:b4b94438892e0086c64a54ca35d69d3973ff4aa3a2b797b5f02a3fdf9eb10d8c",
}
SHARD_PIN = "sha256:ab05446006f61670c9dd83888c88a628ef6345af17ac1595503a1b7b681117df"
TEMPLATES = dict(
    conditional="Question: {question}\nPrior steps:\n{prefix}\nNext step: {step}\n",
    conditional_without_prior="Question: {question}\nNext step: {step}\n",
    unconditional="Next step: {step}\n",
    L_pad=512,
    add_bos=False,
    special=False,
)
REQUIRED = [
    "owned_pytest",
    "ast_importers",
    "ruff",
    "format",
    "mypy",
    "spec",
    "owned_statement_coverage",
    "cold_replay",
    "adversarial",
    "row_lint",
]
SPOTS = [0, 50, 100, 150]
PHASE_NAMES = ["launch", "model_load", "compute", "validation", "publication"]
START = time.monotonic()
INTERVALS: Json = {"launch": dict(start=0.0, end=0.0)}


def progress(message: str) -> None:
    """Flush boundaries so a slow native call remains distinguishable from a stall."""
    print("[exp9865] " + message, flush=True)


def reset_phases() -> None:
    """Each CLI invocation owns a fresh monotonic origin."""
    global START
    START = time.monotonic()
    INTERVALS.clear()
    INTERVALS["launch"] = dict(start=0.0, end=0.0)


def phase(name: str) -> None:
    """Close one interval before opening the next; durations never overlap."""
    now = time.monotonic() - START
    previous = next(reversed(INTERVALS))
    INTERVALS[previous]["end"] = now
    INTERVALS[name] = dict(start=now, end=now)
    progress("phase=" + name)


def metadata() -> Json:
    """Bind telemetry and sidecars to the current process and disjoint durations."""
    intervals = {k: dict(v) for k, v in INTERVALS.items()}
    intervals[next(reversed(intervals))]["end"] = time.monotonic() - START
    return dict(
        experiment_id=9865,
        task_id=TASK,
        gate_policy=POLICY,
        runner_identity=dict(
            pid=os.getpid(), host=platform.node(), executable=sys.executable, cli=CLI
        ),
        runner_selection="single_gpu_leased_gpu1",
        concurrent_model_count=1,
        phase_intervals_s=intervals,
        phase_timings_s={k: v["end"] - v["start"] for k, v in intervals.items()},
        phase_timing_basis="disjoint monotonic intervals since launch; end minus start seconds",
    )


def ref(path: Path) -> Json:
    return dict(path=str(path.resolve()), sha256=sha256_file(path))


def read(reference: Json) -> Any:
    """Reject vault paths before hashing, including labels hidden behind symlinks."""
    if any("label" in part.lower() for part in Path(reference["path"]).resolve().parts):
        raise ValueError("label_file_access_forbidden")
    return b.read(reference)


def gpu_sample(name: str) -> Json:
    return {**b.gpu_sample(name), **metadata(), "phase": name}


def validate_roster(rows: list[Json]) -> None:
    """The sealed public projection must retain every question and answer boundary."""
    if (
        len(rows) != 200
        or len({r["item_id"] for r in rows}) != 200
        or len({r["question_sha256"] for r in rows}) != 200
        or [r["selection_order"] for r in rows] != list(range(200, 400))
    ):
        raise ValueError("shard_identity_drift")
    for row in rows:
        a, e, u, v = (
            row[k]
            for k in ["answer_start", "answer_end", "answer_start_uncond", "answer_end_uncond"]
        )
        if (
            set(row) - ROW_FIELDS
            or not row["question"].strip()
            or not row["step"].strip()
            or row["shard"] != "b"
            or row["static_role"] != ("TRAIN300" if row["selection_order"] < 300 else "CAL100")
            or row["item_id"] != "prmbench/preview:" + row["source_row_id"]
            or not 0 < a < e < len(row["tokens_cond"]) == row["total_tokens_cond"] <= 512
            or not 0 < u < v < len(row["tokens_uncond"]) == row["total_tokens_uncond"] <= 512
            or e - a != v - u
            or e - a != row["answer_token_count"]
            or e - a < 2
            or row["tokens_cond"][a:e] != row["tokens_uncond"][u:v]
        ):
            raise ValueError("public_roster_or_token_alignment_drift")


def source(root: Path) -> Json:
    """Only authenticated public references are followed; evaluator refs stay opaque."""
    refs = [dict(path=str(root / name), sha256=digest) for name, digest in PINS.items()]
    runtime, contract, authority, _retro = [read(r) for r in refs]
    cfg = runtime["qualified_runtime_config_pad512"]
    if (
        runtime["pad512_runtime_ready_score"] != 1
        or runtime["dual_pass_isolation_ready_score"] != 1
        or contract["v826_runtime_retained_score"] != 1
        or authority["prmbench_cohort_authority_ready_score"] != 1
        or cfg["pad_length"] != 512
        or cfg["cuda_device_index"] != 1
        or cfg["generated_tokens"] != 0
        or cfg["execution_mode"] != "single_pass"
        or cfg["reset_method"] != "memory_clear"
        or cfg["env_vars"] != d.ENV
        or cfg["llama_kwargs"]["flash_attn"] is not True
        or cfg["llama_kwargs"]["n_batch"] != 512
        or cfg["llama_kwargs"]["n_ubatch"] != 512
        or cfg["rung_id"] != "gpu1_fa_fp32_nographs_nb512"
        or runtime["selected_rung_id"] != cfg["rung_id"]
    ):
        raise ValueError("unqualified_authority_or_config")
    shard = authority["shard_b_reference"]
    if shard["sha256"] != SHARD_PIN:
        raise ValueError("shard_pin_drift")
    roster = read(shard)["rows"]
    validate_roster(roster)
    protocol = authority["preregistered_protocol"]
    if (
        any(protocol["templates"].get(k) != v for k, v in TEMPLATES.items())
        or protocol["localized_contrastive_energy"] != b.ENERGY
        or protocol["probability_length_rich"] != b.PROBABILITY
    ):
        raise ValueError("preregistered_protocol_drift")
    native = [
        dict(path=cfg["llama_kwargs"]["model_path"], sha256=MODEL_HASH),
        *runtime["work"]["native_libraries"],
    ]
    if runtime["work"]["model"]["sha256"] != MODEL_HASH or any(
        sha256_file(Path(r["path"])) != r["sha256"] for r in native
    ):
        raise ValueError("model_native_hash_drift")
    work = dict(
        config=cfg,
        roster=roster,
        protocol=protocol,
        pad_token_id=runtime["work"]["pad_token_id"],
        device_uuid=next(g["uuid"] for g in runtime["gpu_telemetry"]["samples"] if g["index"] == 1),
        source_references=[*refs, shard, *native],
        code_references=[
            ref(ROOT / p)
            for p in [
                *OWNED,
                TEST,
                "python/carnot/reporting/fever_logits_b_9832.py",
                "python/carnot/reporting/pad512_runtime_9774.py",
                "python/carnot/reporting/pad512_runtime_worker_9774.py",
                "python/carnot/reporting/pad512_runtime_runner_9774.py",
                "python/carnot/reporting/current_work_receipt.py",
                "python/carnot/gpu_lease_phase_journal.py",
            ]
        ],
    )
    work["binding"] = canonical_hash(work)
    return work


def prepare(model: Any, row: Json, protocol: Json) -> list[int]:
    """Retokenize full prompts and prefixes so the newline never becomes a target."""
    templates = protocol["templates"]
    newline = list(model.tokenize(b"\n", add_bos=False, special=False))
    values = dict(row, prefix=row["prior_steps"])
    conditional = templates["conditional" if row["prior_steps"] else "conditional_without_prior"]
    for template, suffix, key in [
        (conditional, "", "tokens_cond"),
        (templates["unconditional"], "_uncond", "tokens_uncond"),
    ]:
        prefix = template.split(" {step}", 1)[0].format(**values)
        ids = list(model.tokenize(template.format(**values).encode(), add_bos=False, special=False))
        prefix_ids = list(model.tokenize(prefix.encode(), add_bos=False, special=False))
        if (
            ids != row[key]
            or ids[: len(prefix_ids)] != prefix_ids
            or not newline
            or len(prefix_ids) != row["answer_start" + suffix]
            or ids[-len(newline) :] != newline
            or len(ids) - len(newline) != row["answer_end" + suffix]
        ):
            raise ValueError("literal_token_alignment_drift")
    return list(row["tokens_cond"][row["answer_start"] : row["answer_end"]])


def features(conditional: Any, unconditional: Any, tokens: list[int]) -> Json:
    """Expose exact token potentials; likelihood gain alone cannot measure MIG."""
    result: Json = b.features(conditional, unconditional, tokens)
    potentials = {}
    for mode, raw in [("conditional", conditional), ("unconditional", unconditional)]:
        z = np.asarray(raw, dtype=np.float64)
        stats = d.statistics(z, tokens)
        potentials[mode] = dict(
            M_t=stats["marginal_energy"],
            D_t=stats["spill"],
            E_tok_t=(-z[np.arange(len(tokens)), tokens]).tolist(),
            nll_t=stats["nll"],
            entropy_t=stats["entropy"],
        )
    potentials["ctx"] = {
        key: (
            np.asarray(potentials["conditional"][key])
            - np.asarray(potentials["unconditional"][key])
        ).tolist()
        for key in potentials["conditional"]
    }
    gains = -np.asarray(potentials["ctx"]["nll_t"])
    result.update(
        token_potentials=potentials,
        delta_prm=dict(gain_t=gains.tolist(), step_gain=float(gains.mean()), measured=True),
        stepwise_mig=dict(
            measured=False,
            value=None,
            citation="https://arxiv.org/abs/2602.01034",
            formula="MIG_k=max(0,L_k-max_{i<k}L_i); L_k=mean log p(reference_answer|question,prefix_1:k)",
            reason="Sealed public shard has no reference answer; dual step passes do not include reference-answer prefix probes.",
        ),
    )
    return result


def collect(work: Json, raw: Path, budget_s: float = 3300) -> Json:
    """Retain completed slots on error, and always unload the sole leased model."""
    import llama_cpp

    raw.mkdir(parents=True, exist_ok=True)
    began = time.monotonic_ns()
    result: Json = dict(
        rows=[],
        raw_pairs=[],
        spot_checks=[],
        error=None,
        gpu_telemetry=[],
        spot_check_max_abs_logit_error=None,
        label_access_count=0,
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
        state = "failed"
        try:
            value = fn()
            state = "completed"
            return value
        finally:
            events.append(dict(event, state=state, monotonic_ns=time.monotonic_ns()))
            atomic_json(raw / "events.json", dict(events=events))
            progress(kind + "_after_" + state)

    def pair(row: Json) -> tuple[Any, Any, list[int]]:
        tokens = prepare(model, row, work["protocol"])
        values = []
        for mode, start in [("cond", row["answer_start"]), ("uncond", row["answer_start_uncond"])]:
            if (time.monotonic_ns() - began) / 1e9 >= budget_s:
                raise RuntimeError("live_deadline")
            z = operation(
                "forward",
                lambda: forward(model, row["tokens_" + mode], work["pad_token_id"], llama_cpp),
            )
            values.append(z[start - 1 : start - 1 + len(tokens)].copy())
            lease.heartbeat()
        return values[0], values[1], tokens

    def save(z: Any, index: int, mode: str) -> Json:
        path = raw / f"step-{index:03}-{mode}.npy"
        with path.with_suffix(".tmp").open("wb") as stream:
            np.save(stream, np.asarray(z, dtype=np.float32), allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        path.with_suffix(".tmp").replace(path)
        return ref(path)

    try:
        cfg = work["config"]
        actual = {
            k: v
            for k, v in os.environ.items()
            if k.startswith(("CUDA_", "GGML_CUDA_")) or k == "CUBLAS_WORKSPACE_CONFIG"
        }
        if actual != cfg["env_vars"] or not llama_cpp.llama_supports_gpu_offload():
            raise ValueError("qualified_environment_or_cuda_unavailable")
        result["env_vars"] = actual
        gpu = gpu_sample("launch")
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
        phase("model_load")
        model = operation("model_load", lambda: llama_cpp.Llama(**cfg["llama_kwargs"]))
        if (
            model.metadata.get("general.architecture") != "qwen35"
            or int(model.token_eos()) != work["pad_token_id"]
        ):
            raise ValueError("architecture_or_tokenizer_drift")
        gpu = gpu_sample("model_load")
        result["gpu_telemetry"].append(gpu)
        lease.transition("resident", vram_mb=gpu["used_mb"])
        lease.transition("inferencing")
        phase("compute")
        for index, row in enumerate(work["roster"]):
            c, u, tokens = pair(row)
            result["rows"].append(
                dict(
                    item_id=row["item_id"],
                    selection_order=index,
                    source_selection_order=row["selection_order"],
                    static_role=row["static_role"],
                    status="completed",
                    token_ids=tokens,
                    features=features(c, u, tokens),
                    conditional_sha256=d.vector_hash(c),
                    unconditional_sha256=d.vector_hash(u),
                )
            )
            if index % 10 == 0:
                result["raw_pairs"].append(
                    dict(
                        item_id=row["item_id"],
                        selection_order=index,
                        conditional=save(c, index, "conditional"),
                        unconditional=save(u, index, "unconditional"),
                    )
                )
            atomic_json(raw / "checkpoint.json", result)
            if (index + 1) % 10 == 0:
                progress(f"items={index + 1}/200 collection_forwards={2 * (index + 1)}/400")
                result["gpu_telemetry"].append(gpu_sample("compute"))
        progress("inference_after spot_checks_before")
        for index in SPOTS:
            c, u, _ = pair(work["roster"][index])
            archive = next(r for r in result["raw_pairs"] if r["selection_order"] == index)
            comparisons = [
                d.exact(read(archive[mode]), z)
                for mode, z in [("conditional", c), ("unconditional", u)]
            ]
            result["spot_checks"].append(
                dict(
                    selection_order=index,
                    passed=all(r["passed"] for r in comparisons),
                    max_abs_logit_error=max(r["max_abs_logit_error"] for r in comparisons),
                )
            )
        result["spot_check_max_abs_logit_error"] = max(
            r["max_abs_logit_error"] for r in result["spot_checks"]
        )
        progress("spot_checks_after")
    except Exception as error:
        result["error"] = type(error).__name__ + ":" + str(error)
        progress("collection_failure " + result["error"])
    finally:
        progress("model_unload_before")
        if model is not None:
            model.close()
        if lease is not None:
            if lease.document["phase"] in ["resident", "inferencing"]:
                lease.transition("unloading")
                gpu = gpu_sample("unloading")
                result["gpu_telemetry"].append(gpu)
                lease.transition(
                    "validating",
                    vram_mb=gpu["used_mb"],
                    unload_observed=True,
                    exit_code=int(result["error"] is not None),
                )
            lease.transition("terminal_complete" if not result["error"] else "terminal_blocked")
            result["lease_release"] = lease.release()
            lease.close()
        phase("validation")
        result["current_work_receipt"] = build_current_work_receipt(
            run_id=raw.name,
            owner_pid=os.getpid(),
            events=events,
            inference_substrate=SUBSTRATE,
            inference_substrate_details=dict(generated_tokens=0),
            inference_substrate_class="model_load_no_generation",
            execution_venue="host",
            started_monotonic_ns=began,
            ended_monotonic_ns=time.monotonic_ns(),
        )
        atomic_json(raw / "runtime.json", result)
        progress("model_unload_after")
    return result


def ready(work: Json, runtime: Json, checks: list[Json], coverage: Json) -> int:
    """Scientific collection integrity cannot be rescued by unrelated health tests."""
    receipt = runtime["current_work_receipt"]
    return int(
        not runtime["error"]
        and len(runtime["rows"]) == 200
        and [r["item_id"] for r in runtime["rows"]] == [r["item_id"] for r in work["roster"]]
        and all(r["status"] == "completed" for r in runtime["rows"])
        and [r["selection_order"] for r in runtime["raw_pairs"]] == list(range(0, 200, 10))
        and [r["selection_order"] for r in runtime["spot_checks"]] == SPOTS
        and all(r["passed"] for r in runtime["spot_checks"])
        and runtime["spot_check_max_abs_logit_error"] == 0.0
        and runtime["label_access_count"] == 0
        and runtime.get("lease_release", {}).get("released") is True
        and runtime["gpu_telemetry"]
        and all(
            s.get("status") == "measured" and s.get("utilization_status") == "measured"
            for s in runtime["gpu_telemetry"]
        )
        and not validate_current_work_receipt(receipt)
        and receipt["invocation_counts"]["model_loads_completed"] == 1
        and receipt["invocation_counts"].get("forward_calls_completed", 0) == 408
        and set(REQUIRED) <= {r["name"] for r in checks}
        and all(r["passed"] for r in checks)
        and coverage["percent_covered"] == 100.0
        and coverage["excluded"] == 0
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Measure only new statements and tests which import the new module."""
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


def health_run(raw: Path) -> Json:
    """Run the requested repository suite once, with a separate bounded receipt."""
    began = time.monotonic()
    receipt = command(
        "repository_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], raw, 180
    )
    failures = [
        line
        for key in ["stdout_reference", "stderr_reference"]
        for line in Path(receipt[key]["path"]).read_text(errors="replace").splitlines()
        if line.startswith(("FAILED ", "ERROR ", "E "))
    ]
    return dict(
        ran=[receipt["argv"]],
        passed=[receipt["name"]] if receipt["passed"] else [],
        failed=[] if receipt["passed"] else [receipt["name"]],
        timeouts=[receipt["name"]] if receipt["timed_out"] else [],
        wall_time_s=time.monotonic() - began,
        affects_gate=False,
        failure_details=failures,
        receipts=[receipt],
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
) -> Json:
    """Keep exact vectors in authenticated sidecars and compact unit rows in the artifact."""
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
                    raw_energy=b.RAW,
                ),
            ),
        ),
        ("raw-pairs", dict(rows=runtime["raw_pairs"])),
    ]:
        atomic_json(raw / (name + ".json"), value)
    score = ready(work, runtime, checks, coverage)
    verdict = "positive" if score else "disqualified"
    rows = [
        dict(
            item_id=r["item_id"],
            selection_order=r["selection_order"],
            source_selection_order=r["source_selection_order"],
            static_role=r["static_role"],
            token_count=len(r["token_ids"]),
            status=r["status"],
            absolute_metric=float(r["status"] == "completed"),
        )
        for r in runtime["rows"]
    ]
    return dict(
        **metadata(),
        milestone="2026.12.833",
        run_date=date,
        duration_s=time.monotonic() - START,
        task_classification="compute_bound",
        inference_substrate=SUBSTRATE,
        inference_substrate_class="model_load_no_generation",
        target_model="unsloth/Qwen3.8-27B-GGUF",
        MODEL_SPECS=["unsloth/Qwen3.8-27B-GGUF"],
        generated_tokens=0,
        verifier_is_oracle=False,
        random_seed=work["config"]["llama_kwargs"].get("seed", 8199687),
        health_run=health,
        gpu_telemetry=runtime["gpu_telemetry"],
        honest_verdict="complete_" + verdict + "_v833_prmbench_logits_b",
        verdict_class=verdict,
        prmbench_logits_b_ready_score=score,
        item_count=len(rows),
        forward_count=2 * len(rows),
        raw_pair_count=len(runtime["raw_pairs"]),
        spot_check_forward_count=2 * len(runtime["spot_checks"]),
        spot_check_max_abs_logit_error=runtime["spot_check_max_abs_logit_error"],
        label_access_count=runtime["label_access_count"],
        shard_features_reference=ref(raw / "features.json"),
        raw_pairs_manifest_reference=ref(raw / "raw-pairs.json"),
        work_reference=ref(raw / "work.json"),
        runtime_reference=ref(raw / "runtime.json"),
        rows=rows,
        per_unit_rows=rows,
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        qualified_runtime_config_pad512=work["config"],
        preconditions_checked=dict(
            source_references=work["source_references"],
            device_uuid=work["device_uuid"],
            label_files_unopened=True,
            exclusive_gpu_lease=True,
        ),
        sample_size_budget=dict(
            planned_items=200,
            collection_forwards=400,
            validation_forwards=8,
            planned_raw_pairs=20,
            process_safety_timeout_s=3300,
        ),
        current_work_receipts=[runtime["current_work_receipt"]],
        measurement_error=runtime["error"],
        stepwise_marginal_information_gain=dict(
            work["protocol"]["stepwise_marginal_information_gain"],
            measured=False,
            reason="No reference answers or reference-answer prefix probes in public dual-pass shard.",
        ),
        delta_prm_diagnostics=dict(
            measured=bool(rows),
            formula="gain_t=-delta_nll_ctx_t; step_gain=mean(gain_t)",
            scope="diagnostic only",
        ),
        methodology="Live GPU1 teacher-forced full-vocabulary Qwen3.8-27B Q4_K_M; sealed question/prior/step versus step-only prompts; "
        "pad512 native memory_clear each forward; zero generation and label access. Frozen float64 energy/probability vectors plus token potentials "
        "and DeltaPRM likelihood gain; paper MIG explicitly unmeasured without reference-answer probes. Twenty raw pairs; four repeated pairs "
        "(400 collection plus 8 validation forwards). Exclusive one-model lease, disjoint monotonic phases; readiness claims integrity, not efficacy.",
    )


def replay(path: Path) -> Json:
    """Recompute archived vectors and reduction while refusing altered sources or rows."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        if canonical_hash(value) != checksum:
            raise ValueError("artifact_checksum_drift")
        work, runtime, table, manifest = [
            read(value[k])
            for k in [
                "work_reference",
                "runtime_reference",
                "shard_features_reference",
                "raw_pairs_manifest_reference",
            ]
        ]
        if canonical_hash({k: v for k, v in work.items() if k != "binding"}) != work["binding"]:
            raise ValueError("work_binding_drift")
        for reference in [*work["source_references"], *work["code_references"]]:
            if sha256_file(Path(reference["path"])) != reference["sha256"]:
                raise ValueError("source_or_code_hash_drift")
        if table["rows"] != runtime["rows"] or manifest["rows"] != runtime["raw_pairs"]:
            raise ValueError("sidecar_row_drift")
        for pair in manifest["rows"]:
            c, u = [read(pair[mode]) for mode in ["conditional", "unconditional"]]
            row = runtime["rows"][pair["selection_order"]]
            if (
                c.dtype != np.float32
                or u.dtype != np.float32
                or features(c, u, row["token_ids"]) != row["features"]
                or d.vector_hash(c) != row["conditional_sha256"]
                or d.vector_hash(u) != row["unconditional_sha256"]
            ):
                raise ValueError("raw_feature_drift")
        expected = ready(
            work, runtime, value["gate_check_summary"], value["owned_statement_coverage"]
        )
        verdict = "positive" if expected else "disqualified"
        if (
            value["prmbench_logits_b_ready_score"] != expected
            or value["verdict_class"] != verdict
            or value["honest_verdict"] != "complete_" + verdict + "_v833_prmbench_logits_b"
            or value["item_count"] != len(runtime["rows"])
            or value["forward_count"] != 2 * len(runtime["rows"])
            or value["label_access_count"] != 0
            or value["raw_pair_count"] != len(runtime["raw_pairs"])
            or value["gpu_telemetry"] != runtime["gpu_telemetry"]
            or [r["item_id"] for r in value["rows"]] != [r["item_id"] for r in runtime["rows"]]
        ):
            raise ValueError("readiness_reduction_drift")
        return dict(passed=True, archived_pairs_verified=len(manifest["rows"]))
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None) -> int:
    """Qualify before loading; verify candidates before publishing the primary artifact."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261206")
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    if args.verify:
        outcome = replay(args.verify)
        print(json.dumps(outcome), flush=True)
        return int(not outcome["passed"])
    if args.date != "20261206":
        parser.error("date must be 20261206")
    reset_phases()
    stop = threading.Event()

    def heartbeat() -> None:
        while not stop.wait(45):
            progress("heartbeat elapsed_s=" + str(round(time.monotonic() - START)))

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        raw = args.raw or ROOT / "results/raw" / NAME / str(time.time_ns())
        progress("owned_gates_before")
        checks, coverage = qualify(raw / "checks")
        assert checks and all(r["passed"] for r in checks), "owned gates failed"
        progress("owned_gates_after authentication_before")
        work = source(ROOT)
        progress("authentication_after")
        saved_env = dict(os.environ)
        for key in list(os.environ):
            if key.startswith(("CUDA_", "GGML_CUDA_")) or key == "CUBLAS_WORKSPACE_CONFIG":
                del os.environ[key]
        os.environ.update(work["config"]["env_vars"])
        try:
            runtime = collect(
                work, raw / "worker", budget_s=max(0.0, 3300 - (time.monotonic() - START))
            )
        finally:
            os.environ.clear()
            os.environ.update(saved_env)
        candidate = raw / "candidate.json"
        health: Json = dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
        )
        py = str(ROOT / ".venv/bin/python")
        validations = [
            ("cold_replay", [str(ROOT / CLI), "--verify", str(candidate)]),
            ("adversarial", ["scripts/adversarial_verify.py", str(candidate), "--json"]),
            ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
        ]
        for round_name in ["qa", "final-qa"]:
            publish(candidate, build(work, runtime, checks, coverage, health, raw, args.date))
            for name, arguments in validations:
                progress(name + "_before")
                result = command(name, [py, *arguments], raw / round_name, 180)
                checks[:] = [r for r in checks if r["name"] != name]
                checks.append(b.verifier_check(result) if name == "adversarial" else result)
                progress(name + "_after")
        progress("validation_after health_run_before")
        health = health_run(raw / "health")
        progress("health_run_after")
        phase("publication")
        value = build(work, runtime, checks, coverage, health, raw, args.date)
        publish(candidate, value)
        value.update(metadata(), duration_s=time.monotonic() - START)
        publish(args.output, value)
        progress("publication_after " + value["honest_verdict"])
        return 0
    finally:
        stop.set()
        thread.join()
