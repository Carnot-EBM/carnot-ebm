"""REQ-REPORT-9748: exact repeat decisions and CPU alignment stay separate.

Hash agreement measures observed repeatability. Fresh CPU comparisons check
whether those repeatable logits still represent the frozen teacher-forced model.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

from carnot.reporting.current_work_receipt import atomic_json as atomic_json
from carnot.reporting.current_work_receipt import canonical_hash as canonical_hash
from carnot.reporting.current_work_receipt import sha256_file as sha256_file
from carnot.reporting.logit_methods_9126 import Stream

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9748_v824_runtime_determinism"
TASK, SEED, POLICY = "exp9748-runtime-determinism", 8249748, "current_milestone_only_v1"
CLI, TEST = f"scripts/experiments/{NAME}.py", "tests/python/test_runtime_determinism_9748.py"
OWNED = [
    f"python/carnot/reporting/runtime_determinism{s}_9748.py" for s in ["", "_worker", "_runner"]
] + [CLI]
MODEL_SPECS = [dict(hf_id="unsloth/Qwen3.8-27B-GGUF", quantization="Q4_K_M")]
PINS = {
    "results/experiment_9724_v822_logit_runtime.json": "sha256:bbc5f68033127cda7d870745a346f328d8f2a7dbebfca12ed6d96bab64ae9112",
    "results/experiment_9736_v823_runtime_determinism.json": "sha256:b02f98fa77201db562d3993d7286561a6265c252045b19b56ef9ac5979102c18",
}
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


def progress(phase: str) -> None:
    """Flush before slow operations so the operator can observe a live run."""
    print("[exp9748] " + phase, flush=True)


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
    """Reject changed pilot, model or native bytes before admitting live work."""
    refs = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    authority, _previous = [authenticated(v) for v in refs]
    runtime = authenticated(authority["runtime_reference_sidecar"])
    work = authority["work"]
    native = [
        dict(path=work["model"]["model_path"], sha256=work["model"]["sha256"]),
        *work["native_libraries"],
    ]
    for item in native:
        if sha256_file(Path(item["path"])) != item["sha256"]:
            raise ValueError("model_native_drift")
    for row in runtime["cpu_records"]:
        authenticated(row["logits"])
    units = [dict(unit_id=u["unit_id"], **u["prepared"]) for u in runtime["units"]]
    if len(units) != 10 or sum(len(u["answer_tokens"]) for u in units[:6]) != 449:
        raise ValueError("pilot_panel_drift")
    return dict(
        model=work["model"],
        native_libraries=work["native_libraries"],
        llama_kwargs=authority["qualified_runtime_config"]["llama_kwargs"],
        units=units,
        pad_token_id=runtime["pad_token_id"],
        source_references=[*refs, authority["runtime_reference_sidecar"], *native],
    )


def ladder(work: Json) -> list[Json]:
    rows = []
    for i, label in enumerate(["default", "fp32", "fp32_nofusion"]):
        env = dict(
            CUDA_VISIBLE_DEVICES="1",
            GGML_CUDA_DISABLE_GRAPHS="1",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
        )
        if i:
            env["GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F"] = "1"
        if i == 2:
            env["GGML_CUDA_DISABLE_FUSION"] = "1"
        name = [
            "gpu1_fa_default_nographs_nb256",
            "gpu1_fa_fp32_nographs_nb256",
            "gpu1_fa_fp32_nographs_nofusion_nb256",
        ][i]
        rows.append(
            dict(
                rung_id=name,
                env_vars=env,
                cuda_device_index=1,
                llama_kwargs=dict(
                    work["llama_kwargs"], flash_attn=True, n_ctx=2048, n_batch=256, n_ubatch=256
                ),
            )
        )
    return rows


def vector_hash(z: Any) -> str:
    return "sha256:" + hashlib.sha256(z.tobytes()).hexdigest()


def majority(hashes: list[str]) -> Json:
    """A faulty first repeat must not make every clean repeat appear faulty."""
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


def consensus(call: Callable[[], Any]) -> tuple[Any, Json]:
    """Require three exact vectors; two recurring corruptions cannot form a quorum."""
    hashes: list[str] = []
    for _ in range(7):
        z = call()
        digest = vector_hash(z)
        hashes.append(digest)
        if hashes.count(digest) == 3:
            return z, dict(passes=len(hashes), raw_hashes=hashes, winner_sha256=digest)
    raise ValueError("consensus_no_quorum:" + ",".join(hashes))


def consensus_summary(calls: list[Json]) -> Json:
    passes = sum(c["passes"] for c in calls)
    glitches = sum(h != c["winner_sha256"] for c in calls for h in c["raw_hashes"])
    return dict(
        call_count=len(calls),
        total_raw_forwards=passes,
        mean_passes_per_call=passes / len(calls) if calls else None,
        max_passes_per_call=max((c["passes"] for c in calls), default=0),
        single_pass_glitch_rate=glitches / passes if passes else None,
        retry_overhead_ratio=passes / (3 * len(calls)) if calls else None,
    )


def exact(a: Any, b: Any) -> Json:
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("comparison_shape_or_nonfinite")
    error = float(np.max(np.abs(a - b)))
    same = bool(np.array_equal(a, b) and a.tobytes() == b.tobytes())
    return dict(passed=same and error == 0.0, bit_exact=same, max_abs_logit_error=error)


def isolation(runtime: Json, text: str) -> Json:
    """Require positive CPU backend evidence, rather than trusting an environment label."""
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
    stream = Stream(z.shape[1], 1)
    stream.add(z, tokens, list(range(len(tokens))))
    return dict(stream.finish())


def series(stat: Json, key: str) -> list[float]:
    return list(stat[key] if key == "spill" else [t[key] for t in stat["token_statistics"]])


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
    return bool(
        row.get("top1_token_agreement_rate", 0) >= 0.95
        and row.get("mean_abs_delta_nll", float("inf")) <= 0.05
        and all(
            row.get("correlations", {}).get(k, {}).get("pearson") is not None
            and row["correlations"][k]["pearson"] >= (0.99 if k in STATS[:2] else 0.95)
            for k in STATS
        )
    )


def alignment(a: Any, b: Any, tokens: list[int]) -> Json:
    sa, sb = [statistics(z, tokens) for z in [a, b]]
    row = dict(
        top1_token_agreement_rate=float(np.mean(a.argmax(1) == b.argmax(1))),
        mean_abs_delta_nll=float(
            np.mean(np.abs(np.asarray(series(sa, "nll")) - series(sb, "nll")))
        ),
        correlations={k: correlation(series(sa, k), series(sb, k)) for k in STATS},
    )
    return dict(row, passed=aligned(row))


def summarize(gpu: list[Json], cpu: list[Json], work: Json, count: int) -> tuple[list[Json], Json]:
    """Pool only answer-token statistics; prefix tokens are not part of the pilot N."""
    rows: list[Json] = []
    pooled: Json = {k: [[], []] for k in STATS}
    for g, c in zip(gpu[:count], cpu[:count], strict=True):
        i = g["unit_index"]
        if c["unit_index"] != i:
            raise ValueError("cpu_unit_mismatch")
        unit = work["units"][i]
        offset, answer = len(unit["prefix_tokens"]) - 1, unit["answer_tokens"]
        a, b = [authenticated(v["logits"])[offset:] for v in [g, c]]
        rows.append(dict(alignment(a, b, answer), unit_index=i, unit_id=unit["unit_id"]))
        for side, z in enumerate([a, b]):
            stat = statistics(z, answer)
            for key in STATS:
                pooled[key][side].extend(series(stat, key))
    correlations = {k: correlation(*v) for k, v in pooled.items()}
    passed = (
        len(rows) == count
        and [r["unit_index"] for r in rows] == list(range(count))
        and all(r["passed"] for r in rows)
        and all(v["pearson"] is not None and v["pearson"] >= 0.985 for v in correlations.values())
        and (count != 6 or len(pooled["nll"][0]) == 449)
    )
    return rows, dict(
        passed=passed, correlations=correlations, answer_token_count=len(pooled["nll"][0])
    )


def controls(rows: list[Json], count: int) -> bool:
    return len(rows) == count and all(
        r.get("passed") is True
        and r.get("bit_exact") is True
        and r.get("max_abs_logit_error") == 0.0
        for r in rows
    )


def canary_clean(row: Json, count: int) -> bool:
    return (
        row.get("repeats_run") == count
        and row.get("glitch_count") == 0
        and row.get("has_majority") is True
        and not row.get("error")
    )


def build(
    work: Json,
    runtime: Json,
    checks: list[Json],
    covered: Json,
    health: Json,
    duration: float,
    timings: Json,
) -> Json:
    """Readiness follows current code checks; old suite failures remain health evidence."""
    chosen = runtime.get("selected")
    mode = runtime.get("execution_mode", "single_pass")
    stress = runtime.get("stress_canary_rows", [])
    consensus_rows = runtime.get("consensus_canary_rows", [])
    q, pad = runtime.get("qualification", {}), runtime.get("pad1024", {})
    gates = (
        len(checks) == len(REQUIRED)
        and {c["name"] for c in checks} == set(REQUIRED)
        and all(c["passed"] for c in checks)
        and covered.get("percent_covered") == 100.0
        and covered.get("missing") == covered.get("excluded") == 0
        and covered.get("files") == OWNED
    )
    clean_stage_a = any(
        canary_clean(row, 200) and row.get("cpu_alignment_passed") for row in stress
    )
    stage_b = (
        len(stress) == 3
        and all(r.get("glitch_count", 0) > 0 for r in stress)
        and len(consensus_rows) == 1
        and canary_clean(consensus_rows[0], 100)
        and consensus_rows[0].get("canonical_match") is True
    )
    base = bool(
        gates
        and chosen
        and not runtime.get("errors")
        and ((mode == "single_pass" and clean_stage_a) or (mode == "consensus_3of7" and stage_b))
    )
    isolated = runtime.get("cpu_isolation", [])
    ready256 = bool(
        base
        and len(isolated) >= 1
        and isolated[0]["cpu_only_verified"]
        and runtime.get("cpu_alignment_summary", {}).get("passed")
        and controls(q.get("pad_rows", []), 6)
        and controls(runtime.get("cross_process_rows", []), 21)
        and not q.get("error")
    )
    telemetry = pad.get("gpu_telemetry", [])
    ready1024 = bool(
        base
        and len(isolated) == 2
        and isolated[1]["cpu_only_verified"]
        and canary_clean(pad.get("canary", {}), 30)
        and controls(pad.get("pad_rows", []), 3)
        and runtime.get("pad1024_cpu_summary", {}).get("passed")
        and pad.get("oom_count") == 0
        and telemetry
        and min(t["free_mb"] for t in telemetry) > 0
        and not pad.get("error")
    )
    config = dict(chosen or {}, execution_mode=mode, reset_method="memory_clear")
    ready = ready256 and ready1024
    receipts = runtime.get("current_work_receipts", [])
    return dict(
        experiment_id=9748,
        milestone="2026.12.824",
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
        runner_identity="v824_gpu1_flash_attention_exact_consensus_dual_padding",
        gpu_telemetry=runtime.get("gpu_telemetry", []),
        gate_policy=POLICY,
        health_run=health,
        honest_verdict=(
            "complete_positive_v824_runtime_determinism"
            if ready
            else "complete_null_v824_runtime_determinism"
        ),
        verdict_class="positive" if ready else "null",
        runtime_determinism_ready_score=int(ready256),
        pad1024_ready_score=int(ready1024),
        execution_mode=mode,
        consensus_telemetry=runtime.get("consensus_telemetry", {}),
        qualified_runtime_config_pad256=dict(config, pad_length=256) if ready256 else None,
        qualified_runtime_config_pad1024=dict(
            config,
            pad_length=1024,
            llama_kwargs=dict(config.get("llama_kwargs", {}), n_batch=1024, n_ubatch=1024),
        )
        if ready1024
        else None,
        stress_canary_rows=stress,
        consensus_canary_rows=consensus_rows,
        pad1024_canary_rows=[pad["canary"]] if "canary" in pad else [],
        cpu_reference_rows=runtime.get("cpu_reference_rows", []),
        cpu_alignment_summary=runtime.get("cpu_alignment_summary", {}),
        pad1024_cpu_reference_rows=runtime.get("pad1024_cpu_rows", []),
        pad1024_cpu_alignment_summary=runtime.get("pad1024_cpu_summary", {}),
        cpu_only_isolation_receipts=isolated,
        root_cause_classification=(
            "upstream_qwen35_cuda_race_mitigated_by_exact_consensus"
            if mode == "consensus_3of7" and ready
            else "flash_attention_configuration_qualified_on_finite_canaries"
            if ready
            else "finite_canary_qualification_incomplete_or_failed"
        ),
        rows=q.get("pad_rows", []),
        per_unit_rows=runtime.get("cpu_reference_rows", []),
        cross_process_rows=runtime.get("cross_process_rows", []),
        pad1024_pad_invariance_rows=pad.get("pad_rows", []),
        pad1024_vram_summary=dict(
            oom_count=pad.get("oom_count"),
            peak_used_mb=max((t["used_mb"] for t in telemetry), default=None),
            minimum_free_mb=min((t["free_mb"] for t in telemetry), default=None),
        ),
        gate_check_summary=checks,
        owned_statement_coverage=covered,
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
        source_references=work["source_references"],
        work=work,
        measurement_errors=runtime.get("errors", []),
        claim_scope="Finite exact canaries and CPU alignment; no population-zero error proof.",
    )
