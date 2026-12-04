"""REQ-REPORT-9736: evidence and numerical bounds for a serial runtime experiment.

Exact comparisons detect observed faults. Correlation gates separately establish
whether a repeatable configuration retains the frozen CPU energy statistics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from carnot.reporting.current_work_receipt import atomic_json as atomic_json
from carnot.reporting.current_work_receipt import canonical_hash as canonical_hash
from carnot.reporting.current_work_receipt import sha256_file as sha256_file
from carnot.reporting.logit_methods_9126 import Stream

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9736_v823_runtime_determinism"
TASK, SEED, POLICY = "exp9736-runtime-determinism", 8239736, "current_milestone_only_v1"
CLI, TEST = f"scripts/experiments/{NAME}.py", "tests/python/test_runtime_determinism_9736.py"
OWNED = [
    f"python/carnot/reporting/runtime_determinism{suffix}_9736.py"
    for suffix in ["", "_worker", "_runner"]
] + [CLI]
MODEL_SPECS = [dict(hf_id="unsloth/Qwen3.8-27B-GGUF", quantization="Q4_K_M")]
PINS = {
    "results/experiment_9724_v822_logit_runtime.json": "sha256:bbc5f68033127cda7d870745a346f328d8f2a7dbebfca12ed6d96bab64ae9112",
    "results/experiment_9733_v822_complete_cost.json": "sha256:d937fb81677e7a613195605d1edaf3ef169def9f4ad10271f5c5a61bffdf089d",
}
RUNG_IDS = [
    "gpu0_fp32_nographs_nb256",
    "gpu0_fp32_blocking_nopinned",
    "gpu1_default_nographs_nb256",
    "gpu1_fp32_nographs_nb256",
    "gpu1_default_blocking_nopinned",
]
STATS = ["nll", "entropy", "marginal_energy", "spill"]
BOUNDS = [0.0, 0.05, 0.05, 0.25, 0.30, 0.35, 0.05]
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


def progress(phase: str) -> None:
    """Flush boundaries so the operator can distinguish work from a stalled call."""
    print("[exp9736] " + phase, flush=True)


def ref(path: Path) -> Json:
    return dict(path=str(path.resolve()), sha256=sha256_file(path))


def authenticated(reference: Json) -> Any:
    path = Path(reference["path"])
    if sha256_file(path) != reference["sha256"]:
        raise ValueError("sidecar_hash_mismatch:" + str(path))
    return (
        np.load(path, allow_pickle=False)
        if path.suffix == ".npy"
        else json.loads(path.read_bytes())
    )


def source(root: Path) -> Json:
    """Authenticate the frozen pilot and native bytes before any model is loaded."""
    sources = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    authority = [authenticated(v) for v in sources][0]
    runtime = authenticated(authority["runtime_reference_sidecar"])
    work = authority["work"]
    byte_refs = [
        dict(path=work["model"]["model_path"], sha256=work["model"]["sha256"]),
        *work["native_libraries"],
    ]
    for item in byte_refs:
        if sha256_file(Path(item["path"])) != item["sha256"]:
            raise ValueError("model_native_drift")
    for item in runtime["cpu_records"]:
        authenticated(item["logits"])
    units = [dict(unit_id=u["unit_id"], **u["prepared"]) for u in runtime["units"]]
    if len(units) != 10 or sum(len(u["answer_tokens"]) for u in units[:6]) != 449:
        raise ValueError("pilot_panel_drift")
    return dict(
        model=work["model"],
        native_libraries=work["native_libraries"],
        llama_kwargs=authority["qualified_runtime_config"]["llama_kwargs"],
        units=units,
        pad_token_id=runtime["pad_token_id"],
        source_references=[*sources, authority["runtime_reference_sidecar"], *byte_refs],
    )


def ladder(work: Json) -> list[Json]:
    rows = []
    for i, name in enumerate(RUNG_IDS):
        env = dict(
            CUDA_VISIBLE_DEVICES=str(int(i >= 2)),
            GGML_CUDA_DISABLE_GRAPHS="1",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
        )
        if i in [0, 1, 3]:
            env["GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F"] = "1"
        if i in [1, 4]:
            env.update(CUDA_LAUNCH_BLOCKING="1", GGML_CUDA_NO_PINNED="1")
        rows.append(
            dict(
                rung_id=name,
                env_vars=env,
                cuda_device_index=int(i >= 2),
                llama_kwargs=dict(
                    work["llama_kwargs"],
                    n_batch=256,
                    n_ubatch=256,
                    n_ctx=2048,
                    flash_attn=False,
                    logits_all=True,
                ),
            )
        )
    return rows


def exact(a: Any, b: Any) -> Json:
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("comparison_shape_or_nonfinite")
    error = float(np.max(np.abs(a - b)))
    return dict(
        bit_exact=bool(np.array_equal(a, b)),
        max_abs_logit_error=error,
        passed=bool(error == 0.0 and np.array_equal(a, b)),
    )


def statistics(z: Any, tokens: list[int]) -> Json:
    stream = Stream(z.shape[1], 1)
    for start in range(0, len(tokens), 128):
        stop = min(start + 128, len(tokens))
        stream.add(z[start:stop], tokens[start:stop], list(range(start, stop)))
    return dict(stream.finish())


def series(stat: Json, key: str) -> list[float]:
    return list(stat[key] if key == "spill" else [v[key] for v in stat["token_statistics"]])


def correlation(a: Any, b: Any) -> Json:
    valid = (
        len(a) > 1
        and len(a) == len(b)
        and np.isfinite(a).all()
        and np.isfinite(b).all()
        and np.ptp(a) > 0
        and np.ptp(b) > 0
    )
    return dict(
        status="measured" if valid else "undefined",
        pearson=float(np.corrcoef(a, b)[0, 1]) if valid else None,
    )


def correlated(row: Json, key: str, floor: float) -> bool:
    value = row.get("correlations", {}).get(key, {}).get("pearson")
    return bool(value is not None and np.isfinite(value) and value >= floor)


def aligned(row: Json) -> bool:
    return bool(
        row.get("top1_token_agreement_rate", 0) >= 0.95
        and row.get("mean_abs_delta_nll", float("inf")) <= 0.05
        and all(correlated(row, k, 0.99 if k in STATS[:2] else 0.95) for k in STATS)
    )


def alignment_metrics(a: Any, b: Any, tokens: list[int]) -> Json:
    sa, sb = [statistics(z, tokens) for z in [a, b]]
    row = dict(
        top1_token_agreement_rate=float(np.mean(a.argmax(axis=1) == b.argmax(axis=1))),
        mean_abs_delta_nll=float(
            np.mean(np.abs(np.asarray(series(sa, "nll")) - series(sb, "nll")))
        ),
        correlations={k: correlation(series(sa, k), series(sb, k)) for k in STATS},
    )
    return dict(row, passed=aligned(row))


def summarize(gpu: list[Json], cpu: list[Json], work: Json, count: int) -> tuple[list[Json], Json]:
    rows, features = [], []
    pooled: Json = {k: [[], []] for k in STATS}
    for g, c in zip(gpu, cpu, strict=True):
        i = g["unit_index"]
        if c["unit_index"] != i:
            raise ValueError("cpu_unit_mismatch")
        unit = work["units"][i]
        p, answer = len(unit["prefix_tokens"]) - 1, unit["answer_tokens"]
        a, b = [authenticated(v["logits"])[p:] for v in [g, c]]
        rows.append(dict(alignment_metrics(a, b, answer), unit_index=i, unit_id=unit["unit_id"]))
        stats = [statistics(z, answer) for z in [a, b]]
        features.append(np.abs(np.asarray(stats[0]["features"]) - stats[1]["features"]))
        for key in STATS:
            for side in range(2):
                pooled[key][side].extend(series(stats[side], key))
    correlations = {k: correlation(*v) for k, v in pooled.items()}
    maes = {
        k: float(np.mean(np.abs(np.asarray(v[0]) - v[1]))) if v[0] else None
        for k, v in pooled.items()
    }
    feature_maes = np.mean(features, axis=0).tolist() if features else []
    passed = bool(
        len(rows) == count
        and [r["unit_index"] for r in rows] == list(range(count))
        and all(r["passed"] for r in rows)
        and all(
            correlated(dict(correlations=correlations), k, 0.99 if k in STATS[:2] else 0.985)
            for k in STATS
        )
        and maes["marginal_energy"] <= 0.30
        and maes["spill"] <= 0.45
        and len(feature_maes) == 7
        and all(np.isfinite(v) and v <= b for v, b in zip(feature_maes, BOUNDS, strict=True))
        and (count != 6 or len(pooled["nll"][0]) == 449)
    )
    return rows, dict(
        passed=passed,
        answer_token_count=len(pooled["nll"][0]),
        spill_transition_count=len(pooled["spill"][0]),
        correlations=correlations,
        pooled_maes=maes,
        feature_maes=feature_maes,
        feature_mae_bounds=BOUNDS,
    )


def clean(row: Json, repeats: int) -> bool:
    return (
        row.get("repeats_run") == repeats
        and row.get("glitch_count") == 0
        and row.get("max_abs_logit_error") == 0.0
        and not row.get("error")
    )


def select(rows: list[Json]) -> Json | None:
    eligible = [
        row
        for row in rows
        if clean(row, 200)
        and len(row.get("cpu_reference_rows", [])) == 2
        and all(correlated(r, k, -1) for r in row["cpu_reference_rows"] for k in STATS)
    ]
    return (
        max(
            eligible,
            key=lambda row: (
                min(
                    r["correlations"][k]["pearson"]
                    for r in row["cpu_reference_rows"]
                    for k in STATS[2:]
                ),
                row["rung_id"] == RUNG_IDS[2],
                -RUNG_IDS.index(row["rung_id"]),
            ),
        )
        if eligible
        else None
    )


def classify(rows: list[Json]) -> str:
    if len(rows) == 5 and rows[0].get("glitch_count", 0) > 0:
        if rows[1].get("glitch_count") == 0:
            return "synchronization_sensitive_observation_async_or_pinned_path"
        if all(clean(row, 200) for row in rows[2:]):
            return "device_specific_gpu0_fault_consistent_with_hardware_not_proof_of_GDDR6X"
    return "inconclusive_fault_origin_from_finite_canaries"


def build(
    work: Json,
    runtime: Json,
    checks: list[Json],
    covered: Json,
    health: Json,
    duration: float,
    timings: Json,
) -> Json:
    """Release only simultaneously supported configs; failed live work remains a null."""
    stress, chosen = runtime.get("stress_canary_rows", []), runtime.get("selected")
    q, pad = runtime.get("qualification", {}), runtime.get("pad1024", {})
    gates = bool(
        set(REQUIRED) <= {c["name"] for c in checks if c["passed"]}
        and covered.get("percent_covered") == 100.0
        and covered.get("missing") == covered.get("excluded") == 0
        and covered.get("files") == OWNED
    )
    controls = lambda rows, n: (
        len(rows) == n
        and all(
            row.get("passed") is True
            and row.get("bit_exact") is True
            and row.get("max_abs_logit_error") == 0.0
            for row in rows
        )
    )
    selected = select(stress)
    chosen_ok = bool(
        selected is not None
        and chosen
        and all(
            chosen.get(k) == selected.get(k)
            for k in ["rung_id", "env_vars", "llama_kwargs", "cuda_device_index"]
        )
    )
    base = bool(
        gates
        and len(stress) == 5
        and [row.get("rung_id") for row in stress] == RUNG_IDS
        and all(row.get("repeats_run") == 200 for row in stress)
        and chosen_ok
        and len(runtime.get("cpu_isolation", [])) == 2
        and all(row.get("cpu_only_verified") for row in runtime["cpu_isolation"])
    )
    ready256 = bool(
        base
        and not q.get("error")
        and runtime.get("cpu_alignment_summary", {}).get("passed")
        and controls(q.get("repeat_rows", []), 6)
        and controls(q.get("cross_rows", []), 6)
        and controls(q.get("pad_rows", []), 10)
    )
    telemetry = pad.get("gpu_telemetry", [])
    ready1024 = bool(
        base
        and clean(pad.get("canary", {}), 50)
        and pad.get("llama_kwargs")
        == dict(chosen["llama_kwargs"], n_batch=1024, n_ubatch=1024, n_ctx=2048)
        and pad.get("env_vars") == chosen["env_vars"]
        and not pad.get("error")
        and controls(pad.get("pad_rows", []), 4)
        and runtime.get("pad1024_cpu_summary", {}).get("passed")
        and pad.get("oom_count") == 0
        and telemetry
        and min(t["free_mb"] for t in telemetry) >= 4096
    )
    config256 = dict(chosen, pad_length=256, reset_method="memory_clear") if ready256 else None
    config1024 = (
        dict(
            chosen,
            pad_length=1024,
            reset_method="memory_clear",
            llama_kwargs=dict(chosen["llama_kwargs"], n_batch=1024, n_ubatch=1024, n_ctx=2048),
        )
        if ready1024
        else None
    )
    ready = ready256 and ready1024
    return dict(
        experiment_id=9736,
        milestone="2026.12.823",
        task_id=TASK,
        run_date="20261203",
        duration_s=duration,
        phase_timings_s=dict(runtime.get("phase_timings_s", {}), **timings),
        task_classification="compute_bound",
        random_seed=SEED,
        MODEL_SPECS=MODEL_SPECS,
        inference_substrate="live_Qwen_GGUF_serial_CUDA_teacher_forced_logits",
        inference_substrate_class="model_load_no_generation",
        requested_inference_substrate_class="model_load_no_generation",
        generated_tokens=0,
        verifier_is_oracle=False,
        concurrent_model_count=1,
        runner_identity="v823_serial_clean_cpu_gpu0_gpu1_200repeat_dual_padding",
        gpu_telemetry=runtime.get("gpu_telemetry", []),
        gate_policy=POLICY,
        health_run=health,
        honest_verdict="complete_positive_v823_runtime_determinism"
        if ready
        else "complete_null_v823_runtime_determinism",
        verdict_class="positive" if ready else "null",
        runtime_determinism_ready_score=int(ready256),
        pad1024_ready_score=int(ready1024),
        qualified_runtime_config_pad256=config256,
        qualified_runtime_config_pad1024=config1024,
        stress_canary_rows=stress,
        pad1024_canary_rows=[pad["canary"]] if "canary" in pad else [],
        cpu_reference_rows=runtime.get("cpu_reference_rows", []),
        cpu_alignment_summary=runtime.get("cpu_alignment_summary", {}),
        pad1024_cpu_alignment_summary=runtime.get("pad1024_cpu_summary", {}),
        cpu_only_isolation_receipts=runtime.get("cpu_isolation", []),
        root_cause_classification=classify(stress),
        rows=q.get("pad_rows", []),
        per_unit_rows=runtime.get("cpu_reference_rows", []),
        pad1024_pad_invariance_rows=pad.get("pad_rows", []),
        pad1024_vram_summary=dict(
            oom_count=pad.get("oom_count"),
            peak_used_mb=max((t["used_mb"] for t in telemetry), default=None),
            minimum_free_mb=min((t["free_mb"] for t in telemetry), default=None),
        ),
        gate_check_summary=checks,
        owned_statement_coverage=covered,
        current_work_receipts=runtime.get("current_work_receipts", []),
        model_invocation_counts={
            key: sum(
                receipt.get("invocation_counts", {}).get(key, 0)
                for receipt in runtime.get("current_work_receipts", [])
            )
            for key in [
                "model_loads_attempted",
                "model_loads_completed",
                "forward_calls_attempted",
                "forward_calls_completed",
                "generated_tokens",
            ]
        },
        source_references=work["source_references"],
        work=work,
        measurement_errors=runtime.get("errors", []),
        claim_scope="Finite repeat canaries and CPU alignment; no population-zero or physical-memory proof.",
    )
