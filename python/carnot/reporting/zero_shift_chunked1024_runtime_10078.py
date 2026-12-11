"""REQ-V849-C2-RUNTIME-1..6: Qualify long inputs with fixed GPU kernel batches."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import UTC, datetime
import hashlib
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
from carnot.reporting import codeagent_cost_and_factorial_shift_10043 as diagnostic
from carnot.reporting.codeagent_cost_and_factorial_shift_10043 import qualify as prior_qualify
from carnot.reporting.current_work_receipt import atomic_json as write_json
from carnot.reporting.current_work_receipt import (
    build_current_work_receipt,
    canonical_hash,
    sha256_file,
)
from carnot.reporting.halueval_admission_9788 import read, ref, require
from carnot.reporting.pad1024_runtime_worker_9981 import telemetry as gpu_sample
from carnot.reporting.pad512_runtime_9774 import isolation
from carnot.reporting.pad512_runtime_runner_9774 import command as run_command
from carnot.reporting.wiki_complete_cost_10015 import health_run, verifier_check

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = 10078, "exp10078-zero-shift-chunked1024-runtime", "2026.12.849"
NAME = "experiment_10078_v849_zero_shift_chunked1024_runtime"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v849_zero_shift_chunked1024_runtime_10078.py"
SPEC = "openspec/capabilities/v849-zero-shift-chunked1024-runtime-10078/spec.md"
OWNED = ["python/carnot/reporting/zero_shift_chunked1024_runtime_10078.py", CLI]
POLICY = "current_milestone_only_v1"
MODEL_HASH = "sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169"
PINS = {
    "results/experiment_9774_v826_pad512_runtime_determinism.json": "sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7",
    "results/experiment_10076_v849_ragtruth_data2txt_cohort_authority.json": "sha256:c7e8eaa0bf1a527dbcbe393581c1ed480ca2a38d34715ac06fb45770f13e9133",
    "results/experiment_10020_v845_truthfulqa_cohort_authority.json": "sha256:4cc8bf31d6c0e5c548dbcbaa54c05b33b8d1d7b41b164147b87df293e37d210c",
    "results/experiment_10062_v848_ai2science_cohort_authority.json": "sha256:f04d7fe78f6c3868627f4a03781d383be7036a14b9aa014e5301c33f1ab42510",
    "results/experiment_10064_v848_causal_factorial_pad_vs_batch.json": "sha256:619fa995f9dc2c953a38c9cc68e531f7f51be5193b78ff3c48bbb5a35ca7417f",
}
REQUIRED = {
    "owned_pytest",
    "owned_statement_coverage",
    "ast_importers",
    "ruff",
    "format",
    "mypy",
    "spec",
    "cold_replay",
    "verifier_check",
    "row_lint",
}
RUN_SPEC = dict(
    planned_forwards=348,
    canary=dict(items=100, forwards=200),
    repeat=dict(items=10, processes=3, forwards=60),
    short_parity=dict(items=10, cells=["C2", "C0"], forwards=40),
    cpu_audit=dict(items=8, cells=["C2", "C3", "CPU"], forwards=48),
    measurement_cap_s=3300,
    runner_cap_s=4800,
)


def progress(phase: str) -> None:
    """Flush UTC boundaries so native calls cannot hide a stalled process."""
    print(f"[exp10078] phase={phase} utc={datetime.now(UTC).isoformat()}", flush=True)


def source(root: Path) -> Json:
    """Read sealed public prompt tokens without opening evaluator sidecars."""
    progress("source_before")
    references = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    prior, authority, short_a, short_b, factorial = [read(r) for r in references]
    panels = []
    for value in (authority, short_a, short_b):
        r = value["public_roster_reference"]
        references.append(r)
        panels.append(read(r)["rows"])
    long = [
        r
        for r in panels[0]
        if r["static_role"] == "TRAIN240"
        and r["source_split"] == "train"
        and 512 < len(r["tokens_cond"]) <= 1024
    ]
    # Shortest audit inputs keep the independent CPU check within the safety cap.
    long.sort(key=lambda r: (len(r["tokens_cond"]), r["item_id"]))
    short = [
        r
        for panel in panels[1:]
        for r in panel
        if r["static_role"].startswith("TRAIN") and len(r["tokens_cond"]) <= 512
    ]
    require(
        len(long) >= 100 and len(short) >= 10 and len({r["item_id"] for r in long}) == len(long),
        "insufficient_unique_public_train",
    )
    configs = {}
    for cell, pad, batch in [("C0", 512, 512), ("C2", 1024, 512), ("C3", 1024, 1024)]:
        cfg = deepcopy(prior["qualified_runtime_config_pad512"])
        cfg.update(
            pad_length=pad,
            execution_mode="dual_pass",
            rung_id=f"gpu1_fa_fp32_nographs_lp{pad}_nb{batch}",
        )
        cfg["llama_kwargs"].update(n_ctx=2048, n_batch=batch, n_ubatch=batch)
        configs[cell] = cfg
    require(
        factorial["causal_factorial_shift_ready_score"] == 1.0
        and prior["work"]["model"]["sha256"] == MODEL_HASH,
        "retained_authority_drift",
    )
    progress("source_after")
    return dict(
        root=str(root),
        long=long[:100],
        short=short[:5] + [r for r in panels[2] if r["static_role"].startswith("TRAIN")][:5],
        configs=configs,
        pad_token_id=prior["work"]["pad_token_id"],
        target_model=prior["work"]["model"],
        source_references=references,
        native_references=[
            dict(path=configs["C2"]["llama_kwargs"]["model_path"], sha256=MODEL_HASH),
            *prior["work"]["native_libraries"],
        ],
    )


def jobs(work: Json) -> list[Json]:
    """Keep independent subprocesses and reversed pass order explicit in the plan."""
    plan = [("canary", "C2", work["long"], False)]
    plan += [(f"repeat{i}", "C2", work["long"][:10], i == 1) for i in range(3)]
    plan += [(f"short{cell}", cell, work["short"], False) for cell in ("C2", "C0")]
    plan += [(f"audit{cell}", cell, work["long"][:8], False) for cell in ("C2", "C3", "CPU")]
    return [
        dict(name=name, cell=cell, panel=panel, reverse=reverse)
        for name, cell, panel, reverse in plan
    ]


def worker(work: Json, raw: Path) -> Json:
    """Use one leased model and clear recurrent memory before every independent pass."""
    import llama_cpp

    raw.mkdir(parents=True, exist_ok=True)
    job = work["job"]
    cpu = job["cell"] == "CPU"
    config = deepcopy(work["configs"]["C2" if cpu else job["cell"]])
    kwargs = config["llama_kwargs"]
    if cpu:
        kwargs.update(n_gpu_layers=0, flash_attn=False)
    result: Json = dict(
        name=job["name"],
        cell=job["cell"],
        pid=os.getpid(),
        records=[],
        error=None,
        forward_count=0,
        oom_count=0,
        gpu_telemetry=[],
        env_vars={"CUDA_VISIBLE_DEVICES": ""} if cpu else config["env_vars"],
        llama_kwargs=kwargs,
        phase_timings_s={},
    )
    events: list[Json] = []
    began = time.monotonic_ns()
    model: Any = None
    lease: Any = None

    def operation(name: str, fn: Any) -> Any:
        event = dict(
            call_id=str(len(events)),
            operation=name,
            scope="current",
            transport="owned_runtime",
            run_id=raw.name,
            owner_pid=os.getpid(),
        )
        events.append(dict(event, state="attempted", monotonic_ns=time.monotonic_ns()))
        write_json(raw / "events.json", dict(events=events))
        start, state = time.monotonic(), "failed"
        progress(job["name"] + "_" + name + "_before")
        try:
            value = fn()
            state = "completed"
            return value
        finally:
            result["phase_timings_s"][name] = (
                result["phase_timings_s"].get(name, 0) + time.monotonic() - start
            )
            events.append(dict(event, state=state, monotonic_ns=time.monotonic_ns()))
            write_json(raw / "events.json", dict(events=events))
            progress(job["name"] + "_" + name + "_after")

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
        require(row["status"] == "measured" and row["index"] == 1, "gpu1_telemetry_missing")
        return row

    try:
        require(
            all(os.environ.get(k) == v for k, v in result["env_vars"].items()), "environment_drift"
        )
        if not cpu:
            require(llama_cpp.llama_supports_gpu_offload(), "gpu_offload_unavailable")
            row = sample("before_load")
            lease = GpuLease.acquire(
                runtime_dir=os.environ.get(
                    "CARNOT_GPU_LEASE_RUNTIME_DIR", "/tmp/carnot-gpu-leases"
                ),
                task_id=TASK,
                device_uuid=row["uuid"],
                expected_model=kwargs["model_path"],
                vram_before_mb=row["used_mb"],
                ttl_s=3400,
            )
            lease.transition("admitted")
            lease.transition("loading")
        model = operation("model_load", lambda: llama_cpp.Llama(**kwargs))
        require(
            model.metadata.get("general.architecture") == "qwen35"
            and model.token_eos() == work["pad_token_id"],
            "native_model_identity",
        )
        if lease is not None:
            lease.transition("resident", vram_mb=sample("resident")["used_mb"])
            lease.transition("inferencing")
        progress(job["name"] + "_forward_loop_before")
        for index, item in enumerate(job["panel"]):
            for mode in ("uncond", "cond") if job["reverse"] else ("cond", "uncond"):
                require(time.monotonic() < work["deadline"], "measurement_deadline")
                tokens = item["tokens_" + mode]
                require(
                    0
                    < item["answer_start" + ("_uncond" if mode == "uncond" else "")]
                    < len(tokens)
                    <= config["pad_length"],
                    "input_alignment",
                )

                def evaluate() -> Any:
                    model.reset()
                    llama_cpp.llama_memory_clear(llama_cpp.llama_get_memory(model._ctx.ctx), True)
                    model.eval(
                        tokens + [work["pad_token_id"]] * (config["pad_length"] - len(tokens))
                    )
                    return np.asarray(model.scores[: len(tokens)], dtype=np.float32)

                z = operation("forward", evaluate)
                result["forward_count"] += 1
                valid = z.shape == (len(tokens), model.n_vocab()) and bool(np.isfinite(z).all())
                require(
                    valid and bool(np.all(np.ptp(z, axis=1) > 0)), "nonfinite_or_glitched_logits"
                )
                record = dict(
                    item_id=item["item_id"],
                    mode=mode,
                    input_token_count=len(tokens),
                    finite=valid,
                    noncollapsed=True,
                    full_logits_sha256="sha256:" + hashlib.sha256(z.tobytes()).hexdigest(),
                )
                # Canary-only rows need validity receipts; shared probes keep full answer operands.
                if job["name"] != "canary" or index < 10:
                    start = item["answer_start" + ("_uncond" if mode == "uncond" else "")] - 1
                    path = raw / f"logits-{index:03}-{mode}.npy"
                    np.save(path, z[start : len(tokens) - 1], allow_pickle=False)
                    record["logits"] = ref(path)
                result["records"].append(record)
                if lease is not None:
                    sample("forward_completed")
                    lease.heartbeat()
                progress(f"{job['name']}_item_{index + 1}_{mode}_after")
        progress(job["name"] + "_forward_loop_after")
    except Exception as error:
        result["error"] = type(error).__name__ + ":" + str(error)
        result["oom_count"] = int(
            "out of memory" in str(error).lower() or "oom" in str(error).lower()
        )
        progress("worker_error_" + result["error"])
    finally:
        progress(job["name"] + "_unload_before")
        if model is not None:
            model.close()
        if lease is not None:
            if lease.document["phase"] == "inferencing":
                lease.transition("unloading")
                lease.transition(
                    "validating",
                    vram_mb=sample("after_unload")["used_mb"],
                    exit_code=int(result["error"] is not None),
                    unload_observed=True,
                )
            lease.transition("terminal_blocked" if result["error"] else "terminal_complete")
            result["lease_release"] = lease.release()
            lease.close()
        result["current_work_receipt"] = build_current_work_receipt(
            run_id=raw.name,
            owner_pid=os.getpid(),
            events=events,
            inference_substrate="live_gpu1_frozen_gguf_dual_teacher_forcing",
            inference_substrate_details=dict(generated_tokens=0),
            inference_substrate_class="model_load_no_generation",
            execution_venue="isolated_cpu" if cpu else "host_gpu1",
            started_monotonic_ns=began,
            ended_monotonic_ns=time.monotonic_ns(),
        )
        write_json(raw / "runtime.json", result)
        progress(job["name"] + "_unload_after")
    return result


def command(name: str, argv: list[str], raw: Path, timeout: float) -> Json:
    """Bound child work and expose both ends of every long subprocess call."""
    progress(name + "_before")
    receipt = run_command(name, mypy_args() if name == "mypy" else argv, raw, timeout)
    progress(name + "_after")
    return receipt


def measure(work: Json, raw: Path, deadline: float) -> Json:
    """Checkpoint complete cells and retain partial evidence after native failures."""
    result: Json = dict(runs=[], blocker=None)
    for r in work["native_references"]:
        progress("native_hash_before_" + Path(r["path"]).name)
        require(sha256_file(Path(r["path"])) == r["sha256"], "native_hash_drift")
        progress("native_hash_after_" + Path(r["path"]).name)
    for job in jobs(work):
        if time.monotonic() >= deadline:
            result["blocker"] = "blocked_measurement_deadline"
            break
        child = raw / job["name"]
        write_json(child / "work.json", dict(work, job=job, deadline=deadline))
        cpu = job["cell"] == "CPU"
        keys = sorted(
            {"CUBLAS_WORKSPACE_CONFIG"}
            | {k for k in os.environ if k.startswith(("CUDA_", "GGML_CUDA_"))}
        )
        env = {"CUDA_VISIBLE_DEVICES": ""} if cpu else work["configs"][job["cell"]]["env_vars"]
        receipt = command(
            job["name"],
            [
                "env",
                *["--unset=" + k for k in keys],
                *[k + "=" + v for k, v in env.items()],
                sys.executable,
                "-u",
                str(ROOT / CLI),
                "--worker",
                str(child),
            ],
            child,
            max(0.01, deadline - time.monotonic()),
        )
        path = child / "runtime.json"
        run = (
            json.loads(path.read_bytes())
            if path.exists()
            else dict(
                name=job["name"],
                cell=job["cell"],
                records=[],
                forward_count=0,
                error="missing_worker",
            )
        )
        run["subprocess_receipt"] = receipt
        if cpu and receipt["passed"]:
            run["cpu_only_verified"] = isolation(
                run, Path(receipt["stderr_reference"]["path"]).read_text()
            )["cpu_only_verified"]
        result["runs"].append(run)
        if not receipt["passed"] or run["error"] or run["forward_count"] != 2 * len(job["panel"]):
            result["blocker"] = "blocked_" + job["name"]
        write_json(raw / "measurements.json", result)
        if result["blocker"]:
            break
    return result


def arrays(record: Json) -> Any:
    """Authenticate operands before loading data for a scientific comparison."""
    r = record["logits"]
    require(sha256_file(Path(r["path"])) == r["sha256"], "logits_hash_drift")
    z = np.load(r["path"], allow_pickle=False, mmap_mode="r")
    require(z.ndim == 2 and bool(np.isfinite(z).all()), "invalid_logit_operand")
    return z


def pooled(a: Any, b: Any) -> Json:
    """Use sufficient statistics to pool all full-vocabulary answer logits."""
    x, y = np.asarray(a), np.asarray(b)
    require(x.shape == y.shape and x.size > 0, "comparison_shape_drift")
    sx, sy = float(x.sum(dtype=np.float64)), float(y.sum(dtype=np.float64))
    sxx = float(np.einsum("ij,ij->", x, x, dtype=np.float64))
    syy = float(np.einsum("ij,ij->", y, y, dtype=np.float64))
    sxy = float(np.einsum("ij,ij->", x, y, dtype=np.float64))
    n = int(x.size)
    variance = (sxx - sx * sx / n) * (syy - sy * sy / n)
    return dict(
        n=n,
        sum_x=sx,
        sum_y=sy,
        sum_xx=sxx,
        sum_yy=syy,
        sum_xy=sxy,
        pooled_pearson_r=(sxy - sx * sy / n) / float(np.sqrt(variance)) if variance > 0 else None,
        top1_token_agreement=float(np.mean(x.argmax(1) == y.argmax(1))),
        token_count=len(x),
        max_abs_logit_diff=float(np.max(np.abs(x - y))),
    )


def compare(
    left: Json,
    right: Json,
    panel: list[Json],
    cache: dict[str, Any],
    metric_cache: dict[tuple[str, str], Json],
) -> tuple[Json, list[Json]]:
    """Join by item and mode so reversed order cannot hide pass contamination."""
    per_unit = []
    for item in panel:
        for mode in ("cond", "uncond"):
            records = []
            for run in (left, right):
                matches = [
                    r
                    for r in run["records"]
                    if (r["item_id"], r["mode"]) == (item["item_id"], mode)
                ]
                require(len(matches) == 1, "comparison_identity_drift")
                records.append(matches[0])
            a, b = records
            operands = []
            for record in records:
                key = record["logits"]["path"]
                if key not in cache:
                    cache[key] = arrays(record)
                operands.append(cache[key])
            pair = (a["logits"]["sha256"], b["logits"]["sha256"])
            if pair not in metric_cache:
                metric_cache[pair] = pooled(*operands)
            metrics = metric_cache[pair]
            per_unit.append(
                dict(
                    item_id=item["item_id"],
                    mode=mode,
                    **metrics,
                    full_logits_bit_exact=a["full_logits_sha256"] == b["full_logits_sha256"],
                )
            )
    return aggregate(per_unit), per_unit


def aggregate(per_unit: list[Json]) -> Json:
    """Rebuild pooled results from sealed per-unit sufficient statistics."""
    sums = {
        k: sum(r[k] for r in per_unit)
        for k in ("n", "sum_x", "sum_y", "sum_xx", "sum_yy", "sum_xy")
    }
    n = sums["n"]
    covariance = sums["sum_xy"] - sums["sum_x"] * sums["sum_y"] / n
    variance = (sums["sum_xx"] - sums["sum_x"] ** 2 / n) * (sums["sum_yy"] - sums["sum_y"] ** 2 / n)
    return dict(
        pooled_pearson_r=covariance / float(np.sqrt(variance)) if variance > 0 else None,
        top1_token_agreement=sum(r["top1_token_agreement"] * r["token_count"] for r in per_unit)
        / sum(r["token_count"] for r in per_unit),
        max_abs_logit_diff=max(r["max_abs_logit_diff"] for r in per_unit),
        full_logits_bit_exact=all(r["full_logits_bit_exact"] for r in per_unit),
    )


def reduce(work: Json, runs: list[Json], comparison_rows: list[Json] | None = None) -> Json:
    """Require complete independent panels before a qualification claim."""
    expected = jobs(work)
    result: Json = dict(
        passed=False,
        rows=[],
        max_abs_3proc_diff=None,
        dual_pass_isolation_diff=None,
        max_abs_c2_vs_c0_diff=None,
        cpu_fp32_reference_c2_vs_c3_summary={},
        canary_glitch_count=None,
    )
    by_name = {r["name"]: r for r in runs}
    if set(by_name) != {j["name"] for j in expected}:
        return result
    if any(
        r.get("error")
        or r["forward_count"] != 2 * len(j["panel"])
        or len(r["records"]) != r["forward_count"]
        for j in expected
        for r in [by_name[j["name"]]]
    ):
        return result
    canary = by_name["canary"]["records"]
    result["canary_glitch_count"] = sum(not (r["finite"] and r["noncollapsed"]) for r in canary)
    comparisons = [
        ("repeat0", "repeat1", work["long"][:10]),
        ("repeat0", "repeat2", work["long"][:10]),
        ("canary", "repeat0", work["long"][:10]),
        ("shortC2", "shortC0", work["short"]),
        ("auditC2", "auditCPU", work["long"][:8]),
        ("auditC3", "auditCPU", work["long"][:8]),
        ("auditC2", "auditC3", work["long"][:8]),
    ]
    summaries = []
    cache: dict[str, Any] = {}
    metric_cache: dict[tuple[str, str], Json] = {}
    for left, right, panel in comparisons:
        if comparison_rows is None:
            summary, rows = compare(by_name[left], by_name[right], panel, cache, metric_cache)
        else:
            rows = [r for r in comparison_rows if r["comparison"] == left + "_vs_" + right]
            require(
                [(r["item_id"], r["mode"]) for r in rows]
                == [(p["item_id"], mode) for p in panel for mode in ("cond", "uncond")],
                "replay_comparison_identity_drift",
            )
            for row in rows:
                operands = [
                    next(
                        r
                        for r in by_name[name]["records"]
                        if (r["item_id"], r["mode"]) == (row["item_id"], row["mode"])
                    )
                    for name in (left, right)
                ]
                same = operands[0]["full_logits_sha256"] == operands[1]["full_logits_sha256"]
                require(row["full_logits_bit_exact"] == same, "replay_exactness_drift")
            summary = aggregate(rows)
        summaries.append(summary)
        result["rows"].extend(
            dict(r, comparison=left + "_vs_" + right, gate_policy=POLICY) for r in rows
        )
        progress("reduce_" + left + "_vs_" + right + "_after")
    result.update(
        max_abs_3proc_diff=max(s["max_abs_logit_diff"] for s in summaries[:2]),
        dual_pass_isolation_diff=max(s["max_abs_logit_diff"] for s in summaries[:3]),
        max_abs_c2_vs_c0_diff=summaries[3]["max_abs_logit_diff"],
        cpu_fp32_reference_c2_vs_c3_summary=dict(
            C2=summaries[4], C3=summaries[5], direct_C2_vs_C3=summaries[6]
        ),
    )
    result["passed"] = bool(
        result["canary_glitch_count"] == 0
        and all(s["full_logits_bit_exact"] and s["max_abs_logit_diff"] == 0 for s in summaries[:4])
        and summaries[4]["pooled_pearson_r"] is not None
        and summaries[4]["pooled_pearson_r"] >= 0.99
        and by_name["auditCPU"].get("cpu_only_verified")
        and len({by_name["repeat" + str(i)]["pid"] for i in range(3)}) == 3
    )
    return result


def mypy_args() -> list[str]:
    """Use strict types without inheriting the repository's legacy exclusions."""
    return [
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


def qualify(raw: Path, deadline: float) -> tuple[list[Json], Json]:
    """Reuse the scoped gate runner with only V849 paths and AST consumers."""
    with patch.multiple(
        diagnostic, ROOT=ROOT, OWNED=OWNED, TEST=TEST, SPEC=SPEC, command=command, progress=progress
    ):
        return prior_qualify(raw, deadline)


def publish(path: Path, value: Json) -> None:
    """Seal the exact artifact and reject an oversized primary document."""
    value["reproducibility_checksum"] = canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    require(
        len(json.dumps(value, indent=2, sort_keys=True).encode()) < 10_000_000, "primary_size_limit"
    )
    write_json(path, value)


def build(
    work: Json,
    measured: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    clock: Json,
    raw: Path,
) -> Json:
    """Keep code gates, measured evidence, and non-gating health results distinct."""
    runs = measured["runs"]
    summary: Json = (
        deepcopy(measured.get("reduction") or reduce(work, runs))
        if runs
        else dict(
            passed=False, rows=[], canary_glitch_count=None, cpu_fp32_reference_c2_vs_c3_summary={}
        )
    )
    rows = summary.pop("rows")
    telemetry = [t for r in runs for t in r.get("gpu_telemetry", [])]
    monitored = bool(telemetry) and all(
        t.get("status") == "measured"
        and t.get("index") == 1
        and t.get("milestone") == MILESTONE
        and t.get("task_id") == TASK
        for t in telemetry
    )
    forwards = sum(r["forward_count"] for r in runs)
    oom = sum(r.get("oom_count", 0) for r in runs)
    complete = not measured["blocker"] and forwards == RUN_SPEC["planned_forwards"]
    checked = REQUIRED <= {c["name"] for c in checks if c["passed"]}
    covered = coverage.get("percent_covered") == 100.0 and coverage.get("excluded", 0) == 0
    ready = bool(complete and checked and covered and monitored and summary["passed"] and oom == 0)
    # blocked_no_run applies only before a model call; partial live work keeps its substrate.
    no_run = forwards == 0 and bool(measured["blocker"])
    verdict = "blocked" if measured["blocker"] else ("positive" if ready else "null")
    target = deepcopy(
        work.get("target_model", dict(hf_id="unsloth/Qwen3.8-27B-GGUF", sha256=MODEL_HASH))
    )
    target.update(
        inference_weights_loaded=bool(runs), inference_invoked=bool(forwards), physical_gpu=1
    )
    return dict(
        experiment_id=EXPERIMENT,
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        run_date="20261211",
        honest_verdict=measured["blocker"] or f"complete_{verdict}_v849_chunked1024",
        verdict_class=verdict,
        random_seed=EXPERIMENT,
        inference_substrate="blocked_precondition_check_only"
        if no_run
        else "live_gpu1_frozen_gguf_dual_teacher_forcing",
        inference_substrate_class="blocked_no_run" if no_run else "model_load_no_generation",
        MODEL_SPECS=["unsloth/Qwen3.8-27B-GGUF"],
        target_model=target,
        generated_tokens=0,
        label_access_count=0,
        verifier_is_oracle=False,
        run_spec=deepcopy(RUN_SPEC),
        total_live_forwards=forwards,
        gpu_monitor_available=monitored,
        concurrent_model_count=1,
        runner_selection="single_gpu_leased_gpu1",
        gpu_telemetry=telemetry,
        phase_timings_s=deepcopy(clock["phases"]),
        task_timestamps=dict(
            started_at_utc=clock["utc"], ended_at_utc=datetime.now(UTC).isoformat()
        ),
        duration_s=time.monotonic() - clock["began"],
        task_clock_reference=ref(raw / "clock.json"),
        runner_identity=dict(pid=os.getpid(), host=platform.node(), task_id=TASK, cli=CLI),
        health_run=health,
        zero_shift_chunked1024_runtime_ready_score=float(ready),
        dual_pass_isolation_ready_score=float(ready),
        canary_glitch_count=summary["canary_glitch_count"],
        oom_count=oom,
        parity_summary={
            k: v for k, v in summary.items() if k not in ("cpu_fp32_reference_c2_vs_c3_summary",)
        },
        cpu_fp32_reference_c2_vs_c3_summary=summary["cpu_fp32_reference_c2_vs_c3_summary"],
        qualified_runtime_config=work.get("configs", {}).get("C2") if ready else None,
        candidate_runtime_config=work.get("configs", {}).get("C2"),
        rows=rows,
        per_unit_rows=deepcopy(rows),
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        measurement_reference=ref(raw / "measurements.json"),
        work_reference=ref(raw / "work.json") if (raw / "work.json").exists() else None,
        preconditions_checked=dict(
            frozen_model_required=True, public_train_only=True, exclusive_gpu1_lease_required=True
        ),
        methodology=dict(
            pass_modes=["conditional", "unconditional"],
            cpu_reference="CPU float32 compute on the same frozen Q4_K_M GGUF",
            state_reset="Python reset plus native llama_memory_clear before each pass",
            exact_comparisons="Full actual-input logits hash and answer-logit operands",
            cpu_comparisons="All answer prediction rows and all vocabulary columns",
        ),
        current_work_receipts=[
            r["current_work_receipt"] for r in runs if "current_work_receipt" in r
        ],
        claim_scope="Finite public TRAIN qualification; no population error or accuracy claim.",
    )


def replay(path: Path) -> Json:
    """Authenticate sidecars and recompute the scientific summary without a model load."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        require(canonical_hash(value) == checksum, "artifact_checksum_drift")
        require(
            (value["experiment_id"], value["task_id"], value["milestone"], value["gate_policy"])
            == (EXPERIMENT, TASK, MILESTONE, POLICY),
            "artifact_identity_drift",
        )
        seen: set[str] = set()

        def verify(node: Any) -> None:
            if isinstance(node, dict):
                if "path" in node and "sha256" in node and node["path"] not in seen:
                    require(sha256_file(Path(node["path"])) == node["sha256"], "sidecar_hash_drift")
                    seen.add(node["path"])
                for child in node.values():
                    verify(child)
            elif isinstance(node, list):
                for child in node:
                    verify(child)

        verify(value)
        measured = read(value["measurement_reference"])
        # Model bytes were hashed at measurement. Replay checks only portable evidence.
        for run in measured["runs"]:
            verify(run["records"])
            verify(run.get("subprocess_receipt", {}))
        work = (
            read(value["work_reference"])
            if value["work_reference"]
            else dict(long=[], short=[], configs={})
        )
        summary: Json = (
            reduce(work, measured["runs"], measured.get("reduction", {}).get("rows"))
            if measured["runs"]
            else dict(
                passed=False,
                rows=[],
                canary_glitch_count=None,
                cpu_fp32_reference_c2_vs_c3_summary={},
            )
        )
        require(
            sum(r["forward_count"] for r in measured["runs"]) == value["total_live_forwards"],
            "forward_count_drift",
        )
        require(summary["rows"] == value["rows"] == value["per_unit_rows"], "row_reduction_drift")
        require(
            summary["cpu_fp32_reference_c2_vs_c3_summary"]
            == value["cpu_fp32_reference_c2_vs_c3_summary"],
            "cpu_reduction_drift",
        )
        require(
            {
                k: v
                for k, v in summary.items()
                if k != "rows" and k != "cpu_fp32_reference_c2_vs_c3_summary"
            }
            == value["parity_summary"],
            "parity_drift",
        )
        require(
            all(
                t["milestone"] == MILESTONE and t["task_id"] == TASK for t in value["gpu_telemetry"]
            ),
            "telemetry_identity_drift",
        )
        return dict(
            passed=True, authenticated_file_count=len(seen), model_load_count=0, gate_policy=POLICY
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def heartbeat(stop: Any) -> None:
    """Keep model loading and long CPU calls visible between native returns."""
    while not stop.wait(30):
        progress("heartbeat")


def main(
    argv: list[str] | None = None, started: float | None = None, utc_origin: str | None = None
) -> int:
    """Measure once, gate owned code, then record bounded repository health."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261211", choices=["20261211"])
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--cold-replay", "--replay", dest="replay", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    args = parser.parse_args(argv)
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop,), daemon=True)
    thread.start()
    try:
        if args.replay:
            progress("cold_replay_before")
            result = replay(args.replay)
            progress("cold_replay_after")
            print(json.dumps(result), flush=True)
            return int(not result["passed"])
        if args.worker:
            result = worker(json.loads((args.worker / "work.json").read_bytes()), args.worker)
            return int(result["error"] is not None)
        began = time.monotonic() if started is None else started
        clock: Json = dict(began=began, utc=utc_origin or datetime.now(UTC).isoformat(), phases={})
        raw = args.output.parent / "raw" / NAME / "invocations" / str(time.time_ns())
        raw.mkdir(parents=True, mode=0o700)
        work: Json = dict(long=[], short=[], configs={})
        measured: Json = dict(runs=[], blocker=None)
        progress("measurement_before")
        phase = time.monotonic()
        try:
            work = source(ROOT)
            write_json(raw / "work.json", work)
            measured = measure(work, raw, began + 3300)
            measured["reduction"] = reduce(work, measured["runs"])
        except (OSError, ValueError, KeyError) as error:
            measured["blocker"] = "blocked_precondition_" + str(error)
            progress(measured["blocker"])
        clock["phases"]["measurement"] = time.monotonic() - phase
        write_json(raw / "work.json", work)
        write_json(raw / "measurements.json", measured)
        write_json(raw / "clock.json", clock)
        progress("measurement_after_owned_gates_before")
        phase = time.monotonic()
        checks, covered = qualify(raw / "gates", began + 4400)
        clock["phases"]["owned_gates"] = time.monotonic() - phase
        write_json(raw / "clock.json", clock)
        empty_health = dict(ran=[], failed=[], timeouts=[], affects_gate=False)
        candidate = raw / "candidate.json"
        publish(candidate, build(work, measured, checks, covered, empty_health, clock, raw))
        py = str(ROOT / ".venv/bin/python")
        for name, cmd, timeout in [
            ("cold_replay", [py, "-I", str(ROOT / CLI), "--cold-replay", str(candidate)], 30),
            ("verifier_check", [py, "scripts/adversarial_verify.py", "--json", str(candidate)], 60),
            (
                "row_lint",
                [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
                60,
            ),
        ]:
            check = command(name, cmd, raw / "validation", timeout)
            if name == "verifier_check":
                report = json.loads(Path(check["stdout_reference"]["path"]).read_bytes())[
                    "reports"
                ][0]
                check["passed"] = verifier_check(report, check["timed_out"], check["exit_code"])
                check["verifier_report"] = report
            checks.append(check)
        progress("owned_gates_after_health_before")
        phase = time.monotonic()
        health = health_run(raw, min(300.0, max(0.01, began + 4750 - time.monotonic())))
        clock["phases"]["health"] = time.monotonic() - phase
        write_json(raw / "clock.json", clock)
        progress("health_after_publication_before")
        value = build(work, measured, checks, covered, health, clock, raw)
        publish(args.output, value)
        progress("publication_after")
        print(
            json.dumps(
                dict(
                    path=str(args.output),
                    honest_verdict=value["honest_verdict"],
                    total_live_forwards=value["total_live_forwards"],
                )
            ),
            flush=True,
        )
        return int(value["verdict_class"] == "blocked")
    finally:
        stop.set()
        thread.join(timeout=1)
