"""REQ-REPORT-9981: qualify fixed pad1024 bytes independently of historical code.

Repeatability and CPU agreement answer different questions. Both are required
before this finite pilot can authorize the next dual-pass shards.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

from carnot.reporting.current_work_receipt import atomic_json as atomic_json
from carnot.reporting.current_work_receipt import canonical_hash as canonical_hash
from carnot.reporting.current_work_receipt import sha256_file as sha256_file

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9981_v842_pad1024_runtime_determinism"
TASK, SEED, POLICY = "exp9981-pad1024-runtime-determinism", 8429981, "current_milestone_only_v1"
CLI, TEST = f"scripts/experiments/{NAME}.py", "tests/python/test_v842_pad1024_runtime_9981.py"
OWNED = [
    f"python/carnot/reporting/pad1024_runtime{s}_9981.py" for s in ["", "_worker", "_runner"]
] + [CLI]
UPSTREAM = "results/experiment_9774_v826_pad512_runtime_determinism.json"
PIN = "sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7"
MODEL_SPECS = ["unsloth/Qwen3.8-27B-GGUF"]
ROSTER_UPSTREAM = "results/experiment_9980_v842_acl_cohort_authority.json"
ROSTER_PIN = "sha256:c6db9adff9d610e544fb20891fd3cc6cb377acd26e90e9408169bd93a8cc757f"
ENV = dict(
    CUDA_VISIBLE_DEVICES="1",
    GGML_CUDA_DISABLE_GRAPHS="1",
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
    GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F="1",
)
RUNG_IDS = ["gpu1_fa_fp32_nographs_nb1024", "gpu1_fa_default_nographs_nb1024"]
FEATURE_BOUNDS = dict(
    mean_nll=0.02,
    mean_entropy=0.03,
    mean_delta_nll_ctx=0.02,
    mean_M=0.15,
    p95_M=0.20,
    mean_E_tok=0.15,
    mean_delta_M_ctx=0.15,
    mean_delta_E_tok_ctx=0.15,
    mean_abs_D=0.20,
)
STATS = ["nll", "entropy", "marginal_energy", "spill"]
REQUIRED = [
    "owned_pytest",
    "zero_importers",
    "ruff",
    "format",
    "mypy",
    "spec",
    "cold_replay",
    "adversarial",
    "row_lint",
]
MODES = ["conditional", "unconditional"]


def progress(phase: str) -> None:
    """Expose phase boundaries before native work can hide a process stall."""
    print("[exp9981] " + phase, flush=True)


def ref(path: Path) -> Json:
    return dict(path=str(path.resolve()), sha256=sha256_file(path))


def authenticated(reference: Json) -> Any:
    path = Path(reference["path"])
    if sha256_file(path) != reference["sha256"]:
        raise ValueError("evidence_hash_mismatch:" + str(path))
    return (
        np.load(path, allow_pickle=False)
        if path.suffix == ".npy"
        else json.loads(path.read_bytes())
    )


def source(root: Path) -> Json:
    """Use only sealed public tokens; evaluator labels and source parquets stay closed."""
    authority = dict(path=str(root / UPSTREAM), sha256=PIN)
    old = authenticated(authority)
    work = old["work"]
    native = [
        dict(path=work["model"]["model_path"], sha256=work["model"]["sha256"]),
        *work["native_libraries"],
    ]
    for item in native:
        if sha256_file(Path(item["path"])) != item["sha256"]:
            raise ValueError("model_native_drift")
    roster_authority = dict(path=str(root / ROSTER_UPSTREAM), sha256=ROSTER_PIN)
    roster_ref = authenticated(roster_authority)["public_roster_reference"]
    public = authenticated(roster_ref)
    candidates = [
        r
        for r in public["rows"]
        if 513 <= len(r["tokens_cond"]) <= 1024
        and r["answer_start"] > 0
        and r["answer_token_count"] >= 3
    ]
    units = []
    for target in [513, 615, 717, 819, 921, 1024]:
        if not candidates:
            raise ValueError("insufficient_public_probes")
        row = min(candidates, key=lambda r: (abs(len(r["tokens_cond"]) - target), r["item_id"]))
        candidates.remove(row)
        start = row["answer_start"]
        answer = row["tokens_cond"][start:]
        if len(answer) != row["answer_token_count"]:
            raise ValueError("public_answer_alignment")
        units.append(
            dict(
                unit_id=row["item_id"],
                prefix_tokens=row["tokens_cond"][:start],
                answer_tokens=answer,
                probe_token_count=len(row["tokens_cond"]),
            )
        )
    cfg = dict(old["qualified_runtime_config_pad512"])
    cfg.update(
        env_vars=ENV,
        pad_length=1024,
        execution_mode="dual_pass",
        reset_method="memory_clear",
        generated_tokens=0,
        rung_id=RUNG_IDS[0],
    )
    cfg["llama_kwargs"] = dict(
        cfg["llama_kwargs"], flash_attn=True, n_batch=1024, n_ubatch=1024, n_ctx=1024
    )
    return dict(
        model=work["model"],
        native_libraries=work["native_libraries"],
        embedded_tokenizer=dict(native[0], scope="GGUF embedded tokenizer and weights"),
        units=units + [units[-1], units[-1]],
        pad_token_id=work["pad_token_id"],
        config=cfg,
        rung_ids=RUNG_IDS,
        source_references=[authority, roster_authority, roster_ref, *native],
        historical_receipts={},
        label_access_count=0,
        target_model=work["model"],
        retained_measurement=work.get("retained_measurement"),
        gate_policy=POLICY,
        milestone="2026.12.842",
        experiment_id=9981,
        task_id=TASK,
    )


def verifier_check(report: Json, timed_out: bool, exit_code: int) -> bool:
    """Apply the same fail-closed predicate to clean and informational reports."""
    return bool(
        not timed_out
        and report.get("loaded") is True
        and report.get("max_severity", 2) <= 0
        and report.get("warning_count", 1) == 0
        and report.get("critical_count", 1) == 0
        and all(f.get("severity") == "info" for f in report.get("flags", []))
        and exit_code in (0, 1)
    )


def vector_hash(z: Any) -> str:
    return "sha256:" + hashlib.sha256(z.tobytes()).hexdigest()


def majority(hashes: list[str]) -> Json:
    """A faulty first repeat must not redefine every clean repeat as a glitch."""
    if not hashes:
        raise ValueError("empty_canary")
    counts = Counter(hashes)
    canonical, count = counts.most_common(1)[0]
    glitches = [i for i, value in enumerate(hashes) if value != canonical]
    return dict(
        canonical_sha256=canonical,
        has_majority=count > len(hashes) / 2,
        repeats_run=len(hashes),
        glitch_count=len(glitches),
        glitch_indices=glitches,
        distinct_hashes=dict(counts),
    )


def exact(a: Any, b: Any) -> Json:
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("comparison_shape_or_nonfinite")
    error = float(np.max(np.abs(a - b)))
    same = bool(np.array_equal(a, b) and a.tobytes() == b.tobytes())
    return dict(passed=same and error == 0.0, bit_exact=same, max_abs_logit_error=error)


def isolation(runtime: Json, text: str) -> Json:
    """Positive native backend evidence is stronger than a CPU environment label."""
    backends = [
        int(v) for v in re.findall(r"(?:n_backends|backend_ptrs.size\(\))\s*=\s*(\d+)", text)
    ]
    offloads = re.findall(r"offloaded (\d+)/(\d+) layers", text)
    buffers = len(re.findall(r"CUDA\d* compute buffer", text))
    return dict(
        cpu_only_verified=runtime.get("env_vars") == {"CUDA_VISIBLE_DEVICES": ""}
        and runtime.get("llama_kwargs", {}).get("n_gpu_layers") == 0
        and backends == [1]
        and not offloads
        and buffers == 0,
        backend_counts=backends,
        offloaded_layers=offloads,
        cuda_compute_buffer_occurrences=buffers,
    )


def statistics(z: Any, tokens: list[int]) -> Json:
    """Reduce stable full-vocabulary statistics; spill uses the next token's normalizer."""
    z = np.asarray(z, dtype=np.float64)
    centered = z - z.max(axis=1, keepdims=True)
    logp = centered - np.log(np.exp(centered).sum(axis=1, keepdims=True))
    lse = z.max(axis=1) + np.log(np.exp(centered).sum(axis=1))
    selected = z[np.arange(len(tokens)), tokens]
    return dict(
        nll=(lse - selected).tolist(),
        entropy=(-np.sum(np.exp(logp) * logp, axis=1)).tolist(),
        marginal_energy=(-lse).tolist(),
        spill=(-selected[:-1] + lse[1:]).tolist(),
    )


def correlation(a: Any, b: Any) -> Json:
    valid = (
        len(a) > 1
        and len(a) == len(b)
        and np.isfinite(a).all()
        and np.isfinite(b).all()
        and np.ptp(a) > 0
        and np.ptp(b) > 0
    )
    return dict(pearson=float(np.corrcoef(a, b)[0, 1]) if valid else None)


def aligned(row: Json) -> bool:
    """Scale NLL error by CPU difficulty; short energy traces need a lower floor."""
    return bool(
        row.get("top1_token_agreement_rate", 0) >= 0.95
        and row.get("mean_abs_delta_nll", float("inf")) <= 0.06
        and row.get("relative_delta_nll", float("inf")) <= 0.05
        and all(
            row.get("correlations", {}).get(k, {}).get("pearson") is not None
            and row["correlations"][k]["pearson"]
            >= (0.99 if k in STATS[:2] else (0.90 if row["answer_token_count"] < 20 else 0.95))
            for k in STATS
        )
    )


def alignment(a: Any, b: Any, tokens: list[int]) -> Json:
    sa, sb = [statistics(z, tokens) for z in [a, b]]
    delta = float(np.mean(np.abs(np.asarray(sa["nll"]) - sb["nll"])))
    mean_cpu = float(np.mean(sb["nll"]))
    row = dict(
        answer_token_count=len(tokens),
        mean_cpu_nll=mean_cpu,
        top1_token_agreement_rate=float(np.mean(a.argmax(1) == b.argmax(1))),
        mean_abs_delta_nll=delta,
        relative_delta_nll=delta / mean_cpu if mean_cpu > 0 else float("inf"),
        correlations={k: correlation(sa[k], sb[k]) for k in STATS},
    )
    return dict(row, passed=aligned(row))


def controls(rows: list[Json], count: int) -> bool:
    return len(rows) == count and all(
        r.get("passed") is True
        and r.get("bit_exact") is True
        and r.get("max_abs_logit_error") == 0.0
        for r in rows
    )


def rung_work(work: Json, rung: str) -> Json:
    """Copy nested configuration so switching precision cannot alter the first rung."""
    env = dict(ENV)
    if rung == RUNG_IDS[1]:
        env.pop("GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F")
    return dict(work, config=dict(work["config"], env_vars=env, rung_id=rung))


def rung_runs(runtime: Json, rung: str) -> list[Json]:
    return [
        run
        for run in runtime["runs"]
        if run["job"]["kind"] == "cpu" or run["job"].get("rung_id", RUNG_IDS[0]) == rung
    ]


def answer_features(c: Any, u: Any, tokens: list[int]) -> Json:
    """Align BOS-free unconditional tokens before taking context differences."""
    cs, us = statistics(c, tokens), statistics(u, tokens[1:])
    cm, um = [np.asarray(s["marginal_energy"]) for s in (cs, us)]
    ce = -np.asarray(c, dtype=np.float64)[np.arange(len(tokens)), tokens]
    ue = -np.asarray(u, dtype=np.float64)[np.arange(len(tokens) - 1), tokens[1:]]
    return dict(
        mean_nll=float(np.mean(cs["nll"])),
        mean_entropy=float(np.mean(cs["entropy"])),
        mean_delta_nll_ctx=float(np.mean(np.asarray(cs["nll"])[1:] - us["nll"])),
        mean_M=float(np.mean(cm)),
        p95_M=float(np.quantile(cm, 0.95, method="linear")),
        mean_E_tok=float(np.mean(ce)),
        mean_delta_M_ctx=float(np.mean(cm[1:] - um)),
        mean_delta_E_tok_ctx=float(np.mean(ce[1:] - ue)),
        mean_abs_D=float(np.mean(np.abs(cs["spill"]))),
    )


def feature_parity(work: Json, a: list[Json], b: list[Json]) -> Json:
    """Compare answer reductions directly rather than infer them from correlation."""
    panel = [(i, mode) for i in range(6) for mode in MODES]
    if any([(r["unit_index"], r["mode"]) for r in rows] != panel for rows in (a, b)):
        return dict(passed=False, reason="incomplete_feature_panel", rows=[], mae={})
    rows: list[Json] = []
    for i in range(6):
        features = [
            answer_features(
                authenticated(records[2 * i]["logits"]),
                authenticated(records[2 * i + 1]["logits"]),
                work["units"][i]["answer_tokens"],
            )
            for records in (a, b)
        ]
        delta = {k: features[0][k] - features[1][k] for k in FEATURE_BOUNDS}
        rows.append(
            dict(unit_index=i, candidate=features[0], reference=features[1], signed_delta=delta)
        )
    mae = {k: float(np.mean([abs(row["signed_delta"][k]) for row in rows])) for k in FEATURE_BOUNDS}
    return dict(
        passed=all(mae[k] <= bound for k, bound in FEATURE_BOUNDS.items()),
        mae=mae,
        bounds=FEATURE_BOUNDS,
        rows=rows,
        answer_count=6,
        formulas_authority="python/carnot/reporting/halueval_general_cohort_9763.py:protocol",
    )


def fallback_needed(summary: Json) -> bool:
    """Every qualification failure warrants a complete fallback measurement."""
    return not rung_passed(summary)


def rung_passed(summary: Json) -> bool:
    canary = summary["stress_canary_rows"]
    return bool(
        len(canary) == 1
        and canary[0]["repeats_run"] == 200
        and canary[0]["has_majority"]
        and canary[0]["glitch_count"] == 0
        and canary[0]["max_abs_diff"] == 0.0
        and controls(summary["cross_process_rows"], 36)
        and controls(summary["pad_invariance_rows"], 12)
        and controls(summary["dual_pass_isolation_rows"], 48)
        and summary["cpu_alignment_summary"]["passed"]
        and summary["feature_parity_summary"]["passed"]
    )


def select_rung(summaries: list[Json]) -> str | None:
    return next(
        (rung for rung, summary in zip(RUNG_IDS, summaries, strict=True) if rung_passed(summary)),
        None,
    )


def shift_audit(work: Json, fp32: list[Json], default: list[Json]) -> Json:
    """Measure kernel score shifts; this pilot cannot estimate conformal coverage."""
    feature = feature_parity(work, fp32, default)
    rows = []
    if feature.get("answer_count") == 6:
        for a, b in zip(fp32, default, strict=True):
            tokens = work["units"][a["unit_index"]]["answer_tokens"][
                int(a["mode"] == "unconditional") :
            ]
            rows.append(
                dict(
                    unit_index=a["unit_index"],
                    mode=a["mode"],
                    **alignment(authenticated(a["logits"]), authenticated(b["logits"]), tokens),
                )
            )
    return dict(
        status="measured" if len(rows) == 12 else "unavailable",
        paper="https://arxiv.org/abs/2610.28937",
        candidate=RUNG_IDS[0],
        reference=RUNG_IDS[1],
        feature_shift=feature,
        score_shift_rows=rows,
        scope="Inference configuration score shifts only; no conformal coverage estimate.",
    )


def reduce(work: Json, runs: list[Json]) -> Json:
    """Recompute each comparison from pinned raw tensors, including on cold replay."""
    panel = [(i, mode) for i in range(6) for mode in MODES]
    complete = [
        run for run in runs if [(row["unit_index"], row["mode"]) for row in run["records"]] == panel
    ]
    gpu = [run for run in complete if run["job"]["kind"] == "gpu"]
    cpu = [run for run in complete if run["job"]["kind"] == "cpu"]
    fresh = [
        run
        for run in runs
        if run["job"]["kind"] == "fresh"
        and len(run["records"]) == 1
        and (run["records"][0]["unit_index"], run["records"][0]["mode"]) in panel
    ]
    result: Json = dict(
        stress_canary_rows=[],
        cross_process_rows=[],
        pad_invariance_rows=[],
        dual_pass_isolation_rows=[],
        per_unit_rows=[],
        cpu_alignment_summary=dict(passed=False),
        feature_parity_summary=dict(passed=False),
    )
    pooled: Json = {k: [[], []] for k in STATS}
    if gpu:
        hashes = gpu[0].get("canary_hashes", [])
        result["stress_canary_rows"] = [majority(hashes)] if hashes else []
        if hashes:
            vectors = gpu[0]["canary_vectors"]
            canonical = authenticated(vectors[result["stress_canary_rows"][0]["canonical_sha256"]])
            result["stress_canary_rows"][0]["max_abs_diff"] = max(
                exact(canonical, authenticated(v))["max_abs_logit_error"] for v in vectors.values()
            )
        for run in gpu:
            for a, b in zip(gpu[0]["records"], run["records"], strict=True):
                row = dict(
                    unit_index=a["unit_index"],
                    mode=a["mode"],
                    process=run["job"]["process"],
                    **exact(authenticated(a["logits"]), authenticated(b["logits"])),
                )
                result["cross_process_rows"].append(row)
                result["dual_pass_isolation_rows"].append(
                    dict(row, comparison="AB_vs_" + run["order"])
                )
                if "alternate_logits" in b:
                    result["pad_invariance_rows"].append(
                        dict(
                            unit_index=b["unit_index"],
                            mode=b["mode"],
                            pad_id_a=work["pad_token_id"],
                            pad_id_b=0 if work["pad_token_id"] else 1,
                            **exact(
                                authenticated(b["logits"]), authenticated(b["alternate_logits"])
                            ),
                        )
                    )
        for run in fresh:
            b = run["records"][0]
            a = next(
                v
                for v in gpu[0]["records"]
                if (v["unit_index"], v["mode"]) == (b["unit_index"], b["mode"])
            )
            result["dual_pass_isolation_rows"].append(
                dict(
                    unit_index=b["unit_index"],
                    mode=b["mode"],
                    comparison="AB_vs_fresh",
                    **exact(authenticated(a["logits"]), authenticated(b["logits"])),
                )
            )
        if cpu:
            for a, b in zip(gpu[0]["records"], cpu[0]["records"], strict=True):
                tokens = work["units"][a["unit_index"]]["answer_tokens"][
                    int(a["mode"] == "unconditional") :
                ]
                za, zb = authenticated(a["logits"]), authenticated(b["logits"])
                result["per_unit_rows"].append(
                    dict(unit_index=a["unit_index"], mode=a["mode"], **alignment(za, zb, tokens))
                )
                for side, z in enumerate([za, zb]):
                    stats = statistics(z, tokens)
                    for key in STATS:
                        pooled[key][side].extend(stats[key])
            corr = {k: correlation(*v) for k, v in pooled.items()}
            per_rows = result["per_unit_rows"]
            count = len(pooled["nll"][0])
            delta = float(np.mean(np.abs(np.asarray(pooled["nll"][0]) - pooled["nll"][1])))
            top1 = (
                sum(r["top1_token_agreement_rate"] * r["answer_token_count"] for r in per_rows)
                / count
            )
            result["cpu_alignment_summary"] = dict(
                passed=len(per_rows) == 12
                and count == sum(2 * len(u["answer_tokens"]) - 1 for u in work["units"][:6])
                and all(
                    corr[k]["pearson"] is not None and corr[k]["pearson"] >= floor
                    for k, floor in zip(STATS, [0.99] * 4, strict=True)
                )
                and delta / float(np.mean(pooled["nll"][1])) <= 0.05,
                correlations=corr,
                answer_token_count=count,
                mean_abs_delta_nll=delta,
                relative_dNLL=delta / float(np.mean(pooled["nll"][1])),
                top1_token_agreement_rate=top1,
            )
            result["feature_parity_summary"] = feature_parity(
                work, gpu[0]["records"], cpu[0]["records"]
            )
    return result


def build(
    work: Json,
    runtime: Json,
    checks: list[Json],
    covered: Json,
    health: Json,
    duration: float,
    timings: Json,
) -> Json:
    """Readiness uses only current code checks; health and elapsed time are evidence."""
    summaries = [reduce(work, rung_runs(runtime, rung)) for rung in RUNG_IDS]
    selected = select_rung(summaries)
    reduced = summaries[RUNG_IDS.index(selected or RUNG_IDS[0])]
    gpu_panels = [
        [
            run
            for run in runtime["runs"]
            if run["job"].get("rung_id", RUNG_IDS[0]) == rung
            and run["job"]["kind"] in ("gpu", "comparison")
            and len(run["records"]) == 12
        ]
        for rung in RUNG_IDS
    ]
    audit = shift_audit(
        work,
        gpu_panels[0][0]["records"] if gpu_panels[0] else [],
        gpu_panels[1][0]["records"] if gpu_panels[1] else [],
    )
    checked = (
        len(checks) == len(REQUIRED)
        and {c["name"] for c in checks} == set(REQUIRED)
        and all(c["passed"] for c in checks)
    )
    coverage_ok = (
        covered.get("percent_covered") == 100.0
        and covered.get("missing") == covered.get("excluded") == 0
        and covered.get("files") == OWNED
    )
    receipts = [
        run["current_work_receipt"] for run in runtime["runs"] if "current_work_receipt" in run
    ]
    samples = [t for run in runtime["runs"] for t in run.get("gpu_telemetry", [])]
    measured = [s for s in samples if s["status"] == "measured"]
    isolated = [run["cpu_isolation"] for run in runtime["runs"] if "cpu_isolation" in run]
    errors = [run["error"] for run in runtime["runs"] if run.get("error")]
    canary = reduced["stress_canary_rows"]
    base = checked and coverage_ok and not runtime["errors"] and not errors
    exact_ok = (
        len(canary) == 1
        and canary[0]["repeats_run"] == 200
        and canary[0]["has_majority"]
        and canary[0]["glitch_count"] == 0
        and canary[0]["max_abs_diff"] == 0.0
        and controls(reduced["cross_process_rows"], 36)
        and controls(reduced["pad_invariance_rows"], 12)
    )
    cpu_ok = (
        len(isolated) == 1
        and isolated[0]["cpu_only_verified"]
        and reduced["cpu_alignment_summary"]["passed"]
    )
    oom = sum(run.get("oom_count", 0) for run in runtime["runs"])
    ready = bool(
        base
        and selected is not None
        and exact_ok
        and cpu_ok
        and oom == 0
        and bool(measured)
        and all(
            all(
                k in t
                for k in ["free_mb", "used_mb", "power_w", "temperature_c", "utilization_gpu_pct"]
            )
            for t in measured
        )
    )
    dual = bool(base and controls(reduced["dual_pass_isolation_rows"], 48))
    positive = ready and dual
    forward_times = [
        v
        for run in runtime["runs"]
        if run["job"]["kind"] == "gpu"
        for v in run.get("forward_timings_s", [])
    ]
    mean_forward = float(np.mean(forward_times)) if forward_times else None
    return dict(
        experiment_id=9981,
        milestone="2026.12.842",
        task_id=TASK,
        run_date="20261208",
        duration_s=duration,
        phase_timings_s=timings,
        phase_timing_basis="runner_entry_monotonic_append_only_disjoint_spans",
        task_timestamps=work.get("task_timestamps", {}),
        task_clock_reference=work.get("task_clock_reference"),
        target_model=work["model"],
        retained_measurement=work.get("retained_measurement"),
        runner_selection="single_gpu_leased_gpu1",
        gpu_monitor_available=bool(measured),
        label_access_count=0,
        oom_count=oom,
        cpu_reference_parity_summary=reduced["cpu_alignment_summary"],
        canary_glitch_count=canary[0]["glitch_count"] if canary else None,
        canary_max_abs_diff=canary[0].get("max_abs_diff") if canary else None,
        **{
            k: max((r["max_abs_logit_error"] for r in reduced[v]), default=None)
            for k, v in [
                ("pad_invariance_max_abs_diff", "pad_invariance_rows"),
                ("cross_process_max_abs_diff", "cross_process_rows"),
                ("dual_pass_isolation_max_abs_diff", "dual_pass_isolation_rows"),
            ]
        },
        runner_identity="v842_gpu1_pad1024_exclusive_serial_dual_pass",
        concurrent_model_count=1,
        gpu_telemetry=dict(status="measured" if measured else "unavailable", samples=samples),
        task_classification="compute_bound",
        random_seed=SEED,
        MODEL_SPECS=MODEL_SPECS,
        inference_substrate="live_gpu_qwen38_27b_pad1024_determinism",
        inference_substrate_class="model_load_no_generation",
        requested_inference_substrate_class="model_load_no_generation",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=POLICY,
        health_run=health,
        honest_verdict="complete_positive_v842_pad1024_runtime"
        if positive
        else "complete_null_v842_pad1024_runtime",
        verdict_class="positive" if positive else "null",
        pad1024_runtime_ready_score=int(ready),
        dual_pass_isolation_ready_score=int(dual),
        execution_mode="dual_pass",
        selected_rung_id=selected,
        qualified_runtime_config_pad1024=rung_work(work, selected or RUNG_IDS[0])["config"]
        if selected
        else None,
        rung_qualification_summary=[
            dict(rung_id=rung, **summary) for rung, summary in zip(RUNG_IDS, summaries, strict=True)
        ],
        model_shift_audit_2610_28937=audit,
        **reduced,
        cpu_only_isolation_receipts=isolated,
        vram_summary=dict(
            oom_count=oom,
            status="measured" if measured else "unavailable",
            peak_used_mb=max((s["used_mb"] for s in measured), default=None),
            minimum_free_mb=min((s["free_mb"] for s in measured), default=None),
            sampling="before/after model load and every forward; observed envelope",
        ),
        shard_budget_summary=dict(
            items=300,
            forwards_per_item=2,
            forwards_per_shard=600,
            measured_forward_count=len(forward_times),
            mean_forward_s=mean_forward,
            estimated_inference_s=600 * mean_forward if mean_forward is not None else None,
            timing_affects_gate=False,
        ),
        rows=reduced["per_unit_rows"],
        gate_check_summary=checks,
        owned_statement_coverage=covered,
        preconditions_checked=dict(
            authority_authenticated=True,
            exact_model_native_and_embedded_tokenizer_pinned=True,
            exclusive_lease_required=True,
            cpu_backend_evidence_required=True,
        ),
        sample_size_budget=dict(
            stress_repeats=200,
            pilot_units=6,
            cross_processes=3,
            fresh_reference_processes=12,
            measurement_cap_s=3300,
        ),
        current_work_receipts=receipts,
        model_invocation_counts={
            k: sum(r.get("invocation_counts", {}).get(k, 0) for r in receipts)
            for k in [
                "model_loads_attempted",
                "model_loads_completed",
                "forward_calls_attempted",
                "forward_calls_completed",
                "generated_tokens",
            ]
        },
        work=work,
        source_references=work["source_references"],
        historical_receipts=work["historical_receipts"],
        measurement_errors=runtime["errors"] + errors,
        claim_scope="Finite six-unit dual-pass qualification; no population-zero error claim.",
    )
