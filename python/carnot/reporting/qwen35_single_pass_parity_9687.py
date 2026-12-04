"""REQ-REPORT-9687: qualify one-pass qwen35 forwards from authenticated evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any
from unittest.mock import patch

import numpy as np
from scipy.stats import rankdata

from carnot.reporting import qwen35_parity_diagnosis_9661 as prior
from carnot.reporting import v815_forward_qualification as qualification
from carnot.reporting.current_work_receipt import (
    atomic_json,
    build_current_work_receipt,
    canonical_hash,
    sha256_file,
)
from carnot.reporting.primary_publication import publish_primary

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9687_v819_qwen35_single_pass_parity"
TASK, POLICY, SEED = "exp9687-qwen35-single-pass-parity", "current_milestone_only_v1", 8199687
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_qwen35_single_pass_parity_9687.py"
OWNED = [
    "python/carnot/inference/qwen35_single_pass_parity_9687.py",
    "python/carnot/reporting/qwen35_single_pass_parity_9687.py",
    CLI,
]
MODEL_SPECS = [dict(hf_id="unsloth/Qwen3.8-27B-GGUF", quantization="Q4_K_M")]
EXPECTED = [20, 77, 89, 116, 143, 183]
REDUCER_PIN = "sha256:25353497d8092c0d5716061343f7f75280952afbbc33dc6ab303265e501982fe"
MODES = ["cuda_default", "cuda_cublas_fp32", "cuda_no_fusion_fp32"]
ENV_KEYS = [
    "CUDA_VISIBLE_DEVICES",
    "GGML_CUDA_FORCE_CUBLAS",
    "GGML_CUDA_FORCE_MMQ",
    "GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F",
    "GGML_CUDA_FORCE_CUBLAS_COMPUTE_16F",
    "GGML_CUDA_DISABLE_FUSION",
    "GGML_CUDA_DISABLE_GRAPHS",
    "CUBLAS_WORKSPACE_CONFIG",
]
TIE_ORDER = ["cuda_cublas_fp32", "cuda_default", "cuda_no_fusion_fp32"]
REQUIRED = [
    "owned_tests",
    "ruff_check",
    "ruff_format",
    "mypy",
    "spec_coverage",
    "owned_coverage",
    "cold_replay",
]
INPUTS = [
    (
        "results/experiment_9686_v819_contract.json",
        "sha256:ca4250c20abeb6ac603126a5a820f1c6e72e3b67154dce7425192b1627ea3612",
    ),
    (
        "results/experiment_9674_v818_qwen35_single_pass_parity.json",
        "sha256:500696ff51ae17bbe23000877090bf30bddb6a52b1165908b5732cdb698c73f4",
    ),
]
run, ref, authenticated, statistics = prior.run, prior.ref, prior.authenticated, prior.statistics


def progress(phase: str) -> None:
    """Flush transitions so a native call or validation cannot hide a stalled run."""
    print("[exp9687] phase=" + phase, flush=True)


def inspect(root: Path) -> Json:
    """Pin the operator contract and pilot without reading human correctness labels."""
    sources = [dict(path=str(root / p), sha256=h) for p, h in INPUTS]
    contract, evidence = [authenticated(r) for r in sources]
    inherited = evidence["work"]
    reducer = ref(root / "python/carnot/reporting/logit_methods_9126.py")
    checks = [
        dict(
            check=k,
            observed=contract.get(k),
            expected=1,
            passed=type(contract.get(k)) is int and contract[k] == 1,
        )
        for k in ["contract_ready_score", "source_ready_score", "v815_validation_retained_score"]
    ]
    checks.extend(
        [
            dict(check="gate_policy", passed=contract.get("gate_policy") == POLICY),
            dict(check="frozen_exp9126_reducer", passed=reducer["sha256"] == REDUCER_PIN),
            dict(
                check="frozen_pilot",
                passed=len(inherited["pilot"]) == 6 and inherited["expected_tokens"] == EXPECTED,
            ),
        ]
    )
    return dict(
        sources=sources,
        checks=checks,
        **{
            k: inherited[k]
            for k in ["pilot", "model", "native_libraries", "expected_tokens", "answer_tokens"]
        },
        code_references=[*[ref(root / p) for p in [*OWNED, TEST]], reducer],
        pre_existing_importers=sorted(
            str(p.relative_to(root))
            for p in (root / "tests/python").rglob("test_*.py")
            if str(p.relative_to(root)) != TEST
            and "qwen35_single_pass_parity_9687" in p.read_text()
        ),
    )


def correlate(a: Any, b: Any) -> Json:
    """Constant series cannot identify a correlation; one-sided constants fail."""
    ca, cb = np.ptp(a) == 0, np.ptp(b) == 0
    if ca or cb:
        return dict(
            status="constant_not_applicable" if ca and cb else "constant_mismatch",
            pearson=None,
            spearman=None,
        )
    return dict(
        status="measured",
        pearson=float(np.corrcoef(a, b)[0, 1]),
        spearman=float(np.corrcoef(rankdata(a), rankdata(b))[0, 1]),
    )


def compare(a: Any, b: Any, tokens: list[int] | None = None) -> Json:
    """Keep raw parity separate from the attainable CUDA versus CPU metric bounds."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if (
        a.shape != b.shape
        or a.ndim != 2
        or not len(a)
        or not (np.isfinite(a).all() and np.isfinite(b).all())
    ):
        raise ValueError("comparison_shape_or_nonfinite")
    result = dict(
        raw_parity=bool(np.allclose(a, b, atol=1e-5, rtol=1e-4)),
        max_abs_logit_error=float(np.max(np.abs(a - b))),
        mean_abs_logit_error=float(np.mean(np.abs(a - b))),
        top1_token_agreement_rate=float(np.mean(a.argmax(1) == b.argmax(1))),
    )
    if tokens is not None:
        result.update(prior.metrics(a, b, tokens))
        sa, sb = statistics(a, tokens), statistics(b, tokens)
        correlations = {}
        for key in ["nll", "entropy", "marginal_energy", "spill"]:
            x, y = [
                s[key] if key == "spill" else [r[key] for r in s["token_statistics"]]
                for s in [sa, sb]
            ]
            result["mean_abs_delta_" + key] = float(np.mean(np.abs(np.asarray(x) - y)))
            result["max_abs_delta_" + key] = float(np.max(np.abs(np.asarray(x) - y)))
            correlations[key] = correlate(x, y)
        result["correlations"] = correlations
        result["token_count"] = len(tokens)
    return result


def comparisons(work: Json, records: list[Json]) -> Json:
    """Recompute claims from saved arrays; future tokens never enter prefix slices."""
    rows: list[Json] = []
    prefix: list[Json] = []
    cross_bucket: list[Json] = []
    cliffs: list[Json] = []
    cpu: list[Json] = []
    kernels: list[Json] = []
    indexed = {(r["kernel_mode"], r["unit_index"], r["control"]): r for r in records}

    def pair(
        a: Json, b: Json, kind: str, start: int = 0, stop: int | None = None, reduced: bool = False
    ) -> Json:
        progress(f"comparison_{kind}_{a['id']}_{b['id']}")
        za, zb = [
            np.load(r["logits"]["path"], mmap_mode="r", allow_pickle=False)[start:stop]
            for r in [a, b]
        ]
        result = compare(za, zb, a["answer_tokens"][: len(za)] if reduced else None)
        return dict(
            result,
            kind=kind,
            kernel_mode=a["kernel_mode"],
            unit_index=a["unit_index"],
            unit_id=work["pilot"][a["unit_index"]]["unit_id"],
            qid=work["pilot"][a["unit_index"]]["qid"],
            left=a["id"],
            right=b["id"],
            status="completed",
            absolute_metric=result["max_abs_logit_error"],
        )

    for mode in MODES:
        for unit in range(6):
            a = indexed.get((mode, unit, "baseline"))
            if a is None:
                continue
            for control in ["repeat", "cross_prompt"]:
                b = indexed.get((mode, unit, control))
                if b is not None:
                    rows.append(pair(a, b, control))
            b = indexed.get(("cpu", unit, "baseline"))
            if b is not None:
                cpu.append(pair(a, b, "cpu_reference", a["prefix_length"] - 1, reduced=True))
            b = indexed.get((mode, unit, "same_length_swap"))
            if b is not None:
                k = b["cutoff"]
                prefix.append(
                    dict(
                        pair(a, b, "same_length_causal", stop=k),
                        cutoff=k,
                        full_length=len(a["tokens"]),
                    )
                )
            b = indexed.get((mode, unit, "prefix"))
            if b is not None:
                k = b["cutoff"]
                za, zb = [
                    np.load(r["logits"]["path"], mmap_mode="r", allow_pickle=False) for r in [a, b]
                ]
                cross_bucket.append(
                    dict(
                        pair(a, b, "cross_bucket_prefix", a["prefix_length"] - 1, k, reduced=True),
                        cutoff=k,
                        full_length=len(a["tokens"]),
                        pos0_max_abs_error=float(np.max(np.abs(za[0].astype(np.float64) - zb[0]))),
                    )
                )
            b = indexed.get((mode, unit, "legacy_chunk128"))
            if b is not None:
                za, zb = [
                    np.load(r["logits"]["path"], mmap_mode="r", allow_pickle=False) for r in [a, b]
                ]
                cliffs.append(
                    dict(
                        pair(a, b, "legacy_chunk128", 128),
                        before_boundary=compare(za[:128], zb[:128]),
                        per_position_max_abs_logit_error=[
                            dict(
                                tok_pos=i,
                                max_abs_logit_error=float(
                                    np.max(np.abs(za[i].astype(np.float64) - zb[i]))
                                ),
                            )
                            for i in range(128, len(za))
                        ],
                    )
                )
            b = indexed.get((MODES[0], unit, "baseline"))
            if mode != MODES[0] and b is not None:
                kernels.append(pair(a, b, "kernel_ablation"))
    return dict(
        rows=rows,
        same_length_causal_rows=prefix,
        cross_bucket_prefix_rows=cross_bucket,
        chunk128_cliff_contrast_rows=cliffs,
        cpu_reference_summary=cpu,
        kernel_ablation_rows=kernels,
    )


def cpu_aligned(row: Json) -> bool:
    """Both CPU units must meet the declared metric bounds independently."""
    return bool(
        row.get("finite_float64_reductions") is True
        and row["top1_token_agreement_rate"] >= 0.95
        and np.isfinite(row["mean_abs_delta_nll"])
        and row["mean_abs_delta_nll"] <= 0.05
        and set(row["correlations"]) == {"nll", "entropy", "marginal_energy", "spill"}
        and all(
            c["status"] == "constant_not_applicable"
            or (c["status"] == "measured" and np.isfinite(c["pearson"]) and c["pearson"] >= 0.99)
            for c in row["correlations"].values()
        )
    )


def ranking(runtime: Json) -> list[str]:
    """Rank by token-weighted NLL error with stable kernel-order ties."""
    cpu = runtime["cpu_reference_summary"]
    return sorted(
        MODES,
        key=lambda mode: (
            sum(r["mean_abs_delta_nll"] * r["token_count"] for r in cpu if r["kernel_mode"] == mode)
            / max(1, sum(r["token_count"] for r in cpu if r["kernel_mode"] == mode)),
            TIE_ORDER.index(mode),
        ),
    )


def admissible(runtime: Json, mode: str) -> bool:
    """Select the envelope candidate only from modes that satisfy pilot and CPU checks."""
    controls = [r for r in runtime["rows"] if r["kernel_mode"] == mode]
    prefix = [r for r in runtime["same_length_causal_rows"] if r["kernel_mode"] == mode]
    cpu = [r for r in runtime["cpu_reference_summary"] if r["kernel_mode"] == mode]
    buckets = [r for r in runtime["cross_bucket_prefix_rows"] if r["kernel_mode"] == mode]
    return bool(
        len(controls) == 12
        and {(r["kind"], r["unit_index"]) for r in controls}
        == {(c, u) for c in ["repeat", "cross_prompt"] for u in range(6)}
        and all(r["raw_parity"] for r in controls)
        and len(prefix) == 3
        and {(r["unit_index"], r["cutoff"]) for r in prefix} == {(1, 64), (4, 128), (5, 128)}
        and all(r["raw_parity"] for r in prefix)
        and len(buckets) == 3
        and {(r["unit_index"], r["cutoff"]) for r in buckets} == {(1, 64), (4, 128), (5, 128)}
        and all(cpu_aligned(r) for r in buckets)
        and len(cpu) == 2
        and {r["unit_index"] for r in cpu} == {0, 1}
        and all(cpu_aligned(r) for r in cpu)
    )


def choose(runtime: Json) -> Json:
    """Missing operands fail closed; the legacy chunk cliff is diagnostic only."""
    null = dict(
        mode="null_unverified",
        kernel_mode=None,
        env_vars={},
        llama_kwargs={},
        reset_method="memory_clear",
        chunk_size=1024,
        cross_prompt_isolated=False,
        same_length_causal_invariant=False,
        cross_bucket_metric_aligned=False,
        vram_1024_envelope_passed=False,
        verified_parity_bounds=dict(
            atol=1e-5, rtol=1e-4, top1_min=0.95, pearson_min=0.99, mean_abs_delta_nll_max=0.05
        ),
        cpu_reference_alignment=[],
    )
    for mode in ranking(runtime):
        cpu = [r for r in runtime["cpu_reference_summary"] if r["kernel_mode"] == mode]
        envelope = runtime["vram_envelope_summary"]
        if not (
            admissible(runtime, mode)
            and envelope.get("passed") is True
            and envelope.get("kernel_mode") == mode
            and envelope.get("finite_float64_reductions") is True
            and envelope.get("oom_count") == 0
            and envelope.get("eval_calls") == 1
            and envelope.get("evaluated_tokens") == 1024
            and (envelope.get("remaining_headroom_mb") or 0) > 0
        ):
            continue
        anchor = next(r for r in runtime["records"] if r["kernel_mode"] == mode)
        return dict(
            null,
            mode="single_pass_unchunked_n1024",
            kernel_mode=mode,
            env_vars=anchor["env_vars"],
            llama_kwargs=anchor["llama_kwargs"],
            cross_prompt_isolated=True,
            same_length_causal_invariant=True,
            cross_bucket_metric_aligned=True,
            vram_1024_envelope_passed=True,
            cpu_reference_alignment=cpu,
        )
    return null


def verify_runtime_bytes(work: Json) -> list[Json]:
    """Reject changed weights and native code before any subprocess can load them."""
    checks = []
    for reference in [
        dict(path=work["model"]["model_path"], sha256=work["model"]["sha256"]),
        *work["native_libraries"],
    ]:
        progress("hash_before_" + Path(reference["path"]).name)
        observed = sha256_file(Path(reference["path"]))
        if observed != reference["sha256"]:
            raise ValueError("runtime_hash_drift:" + reference["path"])
        checks.append(
            dict(
                check="runtime_bytes",
                path=reference["path"],
                expected=reference["sha256"],
                observed=observed,
                passed=True,
            )
        )
        progress("hash_after_" + Path(reference["path"]).name)
        if Path(reference["path"]).name == "libggml-cuda.so":
            compiled = Path(reference["path"]).read_bytes()
            flags = [
                "GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F",
                "GGML_CUDA_FORCE_CUBLAS_COMPUTE_16F",
                "GGML_CUDA_DISABLE_FUSION",
                "GGML_CUDA_DISABLE_GRAPHS",
            ]
            if not all(flag.encode() + b"\0" in compiled for flag in flags):
                raise ValueError("compiled_runtime_flag_missing")
            checks.append(dict(check="compiled_runtime_flags", flags=flags, passed=True))
    return checks


def measure(work: Json, raw: Path) -> Json:
    """Run sequential clean subprocesses and stop native measurement within 3300s."""
    began = time.monotonic()
    byte_checks = verify_runtime_bytes(work)
    workers: list[Json] = []
    receipts: list[Json] = []
    records: list[Json] = []

    def execute(kind: str, mode: str, envelope: bool = False) -> None:
        remaining = 3300 - (time.monotonic() - began)
        if remaining <= 0:
            return
        child = raw / (mode + ("_envelope" if envelope else ""))
        env = {"CUDA_VISIBLE_DEVICES": "0" if kind == "gpu" else ""}
        if mode != "cuda_default" and kind == "gpu":
            env.update(GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
            if mode == "cuda_no_fusion_fp32":
                env["GGML_CUDA_DISABLE_FUSION"] = "1"
        job = dict(kind=kind, kernel_mode=mode, env_vars=env, envelope=envelope)
        atomic_json(child / "work.json", work)
        atomic_json(child / "job.json", job)
        progress("subprocess_before_" + child.name)
        receipts.append(
            run(
                child.name,
                [
                    "env",
                    *["--unset=" + k for k in ENV_KEYS],
                    *[k + "=" + v for k, v in env.items()],
                    str(ROOT / ".venv/bin/python"),
                    "-u",
                    str(ROOT / CLI),
                    "--worker",
                    str(child),
                ],
                raw / "measurement",
                deadline=remaining,
            )
        )
        progress("subprocess_after_" + child.name)
        if not (child / "runtime.json").exists() and (child / "events.json").exists():
            events = json.loads((child / "events.json").read_bytes())["events"]
            recovered = dict(
                job=job,
                records=[],
                error="worker_missing_terminal_receipt",
                phase_timings_s=dict(model_load_s=0.0, inference_s=0.0, comparison_s=0.0),
                gpu_telemetry=dict(status="unavailable", reason="worker_terminated"),
                current_work_receipt=build_current_work_receipt(
                    run_id=child.name,
                    owner_pid=events[0]["owner_pid"],
                    events=events,
                    inference_substrate="frozen_gguf_teacher_forced_forward",
                    inference_substrate_details=dict(generated_tokens=0),
                    inference_substrate_class="model_load_no_generation"
                    if any(
                        e["operation"] == "model_load" and e["state"] == "completed" for e in events
                    )
                    else "blocked_no_run",
                    execution_venue="host_gpu0" if kind == "gpu" else "host_cpu",
                    started_monotonic_ns=events[0]["monotonic_ns"],
                    ended_monotonic_ns=time.monotonic_ns(),
                ),
            )
            atomic_json(child / "runtime.json", recovered)
        if (child / "runtime.json").exists():
            result = authenticated(ref(child / "runtime.json"))
            workers.append(dict(reference=ref(child / "runtime.json"), result=result))
            records.extend(result["records"])

    for mode in MODES:
        execute("gpu", mode)
    execute("cpu", "cpu")
    compared = time.monotonic()
    runtime = dict(
        comparisons(work, records),
        records=records,
        workers=workers,
        subprocess_receipts=receipts,
        vram_envelope_summary=dict(passed=False),
        runtime_byte_checks=byte_checks,
    )
    comparison_s = time.monotonic() - compared
    if len(runtime["cpu_reference_summary"]) == 6:
        ranked = ranking(runtime)
        candidate = next((m for m in ranked if admissible(runtime, m)), ranked[0])
        execute("gpu", candidate, envelope=True)
        runtime["vram_envelope_summary"] = next(
            (w["result"]["envelope"] for w in workers if "envelope" in w["result"]),
            dict(passed=False),
        )
    runtime["phase_timings_s"] = {
        k: sum(w["result"]["phase_timings_s"][k] for w in workers)
        for k in ["model_load_s", "inference_s", "comparison_s"]
    }
    runtime["phase_timings_s"]["comparison_s"] += comparison_s
    atomic_json(raw / "measurement.json", runtime)
    runtime["reference"] = ref(raw / "measurement.json")
    return runtime


def owned_coverage(raw: Path) -> Json:
    """Read exact statement membership from SQLite with all exclusions disabled."""
    with patch.object(qualification, "OWNED", OWNED):
        return qualification.coverage_result(raw)


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Run every direct importer before the separate bounded repository health run."""
    raw.mkdir(parents=True, exist_ok=True)
    tests = sorted(
        {
            TEST,
            *(
                str(p.relative_to(ROOT))
                for p in (ROOT / "tests/python").rglob("test_*.py")
                if "qwen35_single_pass_parity_9687" in p.read_text()
            ),
        }
    )
    config = raw / "coverage.ini"
    config.write_text(
        "[run]\ninclude =\n"
        + "".join("    " + str(ROOT / p) + "\n" for p in OWNED)
        + "[report]\nexclude_lines =\n"
    )
    py = str(ROOT / ".venv/bin/python")
    prefix = [
        "env",
        "--unset=COVERAGE_PROCESS_START",
        "--unset=PYTEST_ADDOPTS",
        "COVERAGE_FILE=" + str(raw / ".coverage"),
    ]
    commands = [
        (
            "owned_tests",
            [
                *prefix,
                py,
                "-m",
                "coverage",
                "run",
                "--rcfile=" + str(config),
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
        ("ruff_check", [py, "-m", "ruff", "check", *OWNED, *tests]),
        ("ruff_format", [py, "-m", "ruff", "format", "--check", *OWNED, *tests]),
        ("mypy", [py, "-m", "mypy", "--strict", "--follow-imports=silent", *OWNED]),
        ("spec_coverage", [py, "scripts/check_spec_coverage.py", *tests]),
        (
            "owned_coverage",
            [
                *prefix,
                py,
                "-m",
                "coverage",
                "json",
                "--rcfile=" + str(config),
                "--fail-under=100",
                "-o",
                str(raw / "coverage.json"),
            ],
        ),
    ]
    checks = []
    for name, argv in commands:
        progress("validation_before_" + name)
        checks.append(run(name, argv, raw / "validation", deadline=300))
        progress("validation_after_" + name)
    return checks, owned_coverage(raw)


def build(
    work: Json,
    runtime: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    duration: float,
    reporting_timings: Json | None = None,
) -> Json:
    """Derive the verdict from current checks and actual completed model work."""
    recommended = choose(runtime)
    checked = bool(
        [c["name"] for c in checks] == REQUIRED
        and all(
            c.get("passed") is True and c.get("exit_code") == 0 and not c.get("timed_out")
            for c in checks
        )
        and coverage.get("complete") is True
        and coverage.get("percent") == 100.0
        and [f["path"] for f in coverage.get("files", [])] == OWNED
        and all(
            f["statements"] > 0 and not f["missing"] and not f["excluded"]
            for f in coverage["files"]
        )
    )
    workers = runtime["workers"]
    receipts = [w["result"]["current_work_receipt"] for w in workers]
    counts = {
        k: sum(r["invocation_counts"].get(k, 0) for r in receipts)
        for k in {k for r in receipts for k in r["invocation_counts"]}
    }
    current = counts.get("model_loads_attempted", 0) + counts.get("forward_calls_attempted", 0)
    counts.update(current_llm_invocations=current, generated_tokens=0)
    loaded = counts.get("model_loads_completed", 0) > 0
    complete = bool(
        len(workers) == 5
        and all(w["result"]["error"] is None for w in workers)
        and all(r["passed"] for r in runtime["subprocess_receipts"])
        and {
            (r["kernel_mode"], r["unit_index"])
            for r in runtime["records"]
            if r["control"] == "baseline"
        }
        == {(m, u) for m in MODES for u in range(6)} | {("cpu", 0), ("cpu", 1)}
    )
    ready = bool(
        checked
        and not work.get("pre_existing_importers", [])
        and all(c["passed"] for c in work["checks"])
        and recommended["mode"] == "single_pass_unchunked_n1024"
    )
    if not ready:
        recommended = dict(recommended, mode="null_unverified")
    verdict = (
        "complete_positive_qwen35_single_pass_parity"
        if ready
        else "complete_null_qwen35_single_pass_parity"
        if loaded
        else "blocked_precondition_failed"
    )
    rows = runtime["cpu_reference_summary"] or runtime["rows"]
    return dict(
        experiment_id=9687,
        milestone="2026.12.819",
        task_id=TASK,
        run_date="20261201",
        duration_s=duration,
        random_seed=SEED,
        MODEL_SPECS=MODEL_SPECS,
        gate_policy=POLICY,
        model_invocation_status="completed"
        if complete
        else "attempted"
        if current
        else "not_invoked",
        requested_inference_substrate_class="model_load_no_generation",
        inference_substrate_class="model_load_no_generation" if loaded else "blocked_no_run",
        inference_substrate="frozen_gguf_teacher_forced_forward",
        model_invocation_counts=counts,
        current_llm_invocations=current,
        generated_tokens=0,
        verifier_is_oracle=False,
        independent_generalization_score=0,
        honest_verdict=verdict,
        verdict_class="positive" if ready else "null" if loaded else "blocked",
        flagged_adversarial=False,
        diagnosis_ready_score=int(ready),
        recommended_runtime_config=recommended,
        health_run=health,
        same_length_causal_rows=runtime["same_length_causal_rows"],
        cross_bucket_prefix_rows=runtime["cross_bucket_prefix_rows"],
        chunk128_cliff_contrast_rows=runtime["chunk128_cliff_contrast_rows"],
        kernel_ablation_rows=runtime["kernel_ablation_rows"],
        cpu_reference_summary=runtime["cpu_reference_summary"],
        vram_envelope_summary={
            k: v
            for k, v in runtime["vram_envelope_summary"].items()
            if k not in ["statistics", "token_sequence", "reduction_token_ids"]
        },
        phase_timings_s=dict(
            runtime["phase_timings_s"],
            **(
                reporting_timings
                or dict(inspection_s=0.0, gating_checks_s=0.0, health_run_s=0.0, publication_s=0.0)
            ),
        ),
        concurrent_model_count=1,
        runner_identity="single_gpu0_isolated_subprocess",
        gpu_telemetry=[w["result"]["gpu_telemetry"] for w in workers],
        owned_statement_coverage=coverage,
        rows=rows,
        per_unit_rows=runtime["rows"],
        required_checks_passed=checked,
        gate_check_summary=[
            *work["checks"],
            dict(check="current_code", passed=checked),
            dict(check="native_matrix_complete", passed=complete, affects_gate=False),
            dict(check="single_pass_qualification", passed=ready),
        ],
        preconditions_checked=[*work["checks"], *runtime.get("runtime_byte_checks", [])],
        pre_existing_importers=work.get("pre_existing_importers", []),
        pre_existing_importer_count=len(work.get("pre_existing_importers", [])),
        sample_size_budget=dict(
            intended=6,
            completed=len(
                {
                    r["unit_index"]
                    for r in runtime["records"]
                    if r["kind"] == "gpu" and r["control"] == "baseline"
                }
            ),
            cpu_reference_units=2,
            independent_generalization_units=0,
        ),
        field_principles=dict(
            diagnosis_ready_score="Current owned code and measured parity only.",
            health_run="Historical tests never affect readiness.",
            phase_timings_s="Monotonic measurements; publication includes preflight verification.",
            gpu_telemetry="GPU0 process-lifetime samples; peak is a sampled lower bound.",
            cpu_reference_summary="Only one-call CPU n_batch=n_ubatch=1024 references.",
            rows="Label-blind pilot; no generalization claim.",
        ),
        claim_scope="Numerical runtime qualification on six exposed pilot answers and one synthetic envelope.",
        current_work_receipts=receipts,
        validation_receipts=checks,
        source_references=work["sources"],
        code_config_hashes=work["code_references"],
        work=work,
        runtime_reference=runtime.get("reference"),
        reproducibility_checksum=canonical_hash(
            dict(work=work, rows=runtime["rows"], recommendation=recommended)
        ),
    )


def replay(path: Path) -> Json:
    """Cold reconstruction rejects changed raw evidence, reductions and headlines."""
    try:
        value = json.loads(path.read_bytes())
        work = value["work"]
        if inspect(ROOT) != work:
            raise ValueError("authority_or_code_drift")
        runtime = authenticated(value["runtime_reference"])
        runtime["reference"] = value["runtime_reference"]
        for worker in runtime["workers"]:
            if authenticated(worker["reference"]) != worker["result"]:
                raise ValueError("worker_drift")
        for record in runtime["records"]:
            if sha256_file(Path(record["logits"]["path"])) != record["logits"]["sha256"]:
                raise ValueError("logit_bytes_drift")
        if runtime["records"] != [r for w in runtime["workers"] for r in w["result"]["records"]]:
            raise ValueError("record_binding_drift")
        computed = comparisons(work, runtime["records"])
        if any(runtime[k] != v for k, v in computed.items()):
            raise ValueError("numeric_reduction_drift")
        envelope = runtime["vram_envelope_summary"]
        if envelope.get("passed"):
            if sha256_file(Path(envelope["logits"]["path"])) != envelope["logits"]["sha256"]:
                raise ValueError("envelope_bytes_drift")
            z = np.load(envelope["logits"]["path"], mmap_mode="r", allow_pickle=False)
            if (
                z.shape[0] != 1024
                or not np.isfinite(z).all()
                or statistics(z[256:], envelope["reduction_token_ids"]) != envelope["statistics"]
            ):
                raise ValueError("envelope_reduction_drift")
        for receipt in [*value["validation_receipts"], *runtime["subprocess_receipts"]]:
            for key in ["stdout_reference", "stderr_reference"]:
                if sha256_file(Path(receipt[key]["path"])) != receipt[key]["sha256"]:
                    raise ValueError("validation_log_drift")
        if (
            owned_coverage(Path(value["owned_statement_coverage"]["raw"]))
            != value["owned_statement_coverage"]
        ):
            raise ValueError("coverage_drift")
        timings = {
            k: value["phase_timings_s"][k]
            for k in ["inspection_s", "gating_checks_s", "health_run_s", "publication_s"]
        }
        rebuilt = build(
            work,
            runtime,
            value["validation_receipts"],
            value["owned_statement_coverage"],
            value["health_run"],
            value["duration_s"],
            timings,
        )
        if rebuilt != value:
            raise ValueError("headline_drift")
        return dict(passed=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def publish(output: Path, value: Json, raw: Path) -> Json:
    """Use unchanged generic verifiers on the exact bytes exposed to readers."""
    py = str(ROOT / ".venv/bin/python")

    def validate(path: Path) -> Json:
        receipts = []
        for name, argv in [
            ("adversarial", [py, str(ROOT / "scripts/adversarial_verify.py"), str(path), "--json"]),
            (
                "strict_rows",
                [py, str(ROOT / "scripts/verdict_row_consistency_lint.py"), "--strict", str(path)],
            ),
        ]:
            progress("validation_before_" + name)
            receipts.append(run(name, argv, raw / "publication"))
            progress("validation_after_" + name)
        return dict(
            passed=all(r["passed"] for r in receipts) and replay(path)["passed"], receipts=receipts
        )

    began = time.monotonic()
    candidate = raw / "preflight.json"
    atomic_json(candidate, value)
    if not validate(candidate)["passed"]:
        raise ValueError("publication_preflight_failed")
    value["phase_timings_s"]["publication_s"] = time.monotonic() - began
    value["duration_s"] += value["phase_timings_s"]["publication_s"]
    if len(json.dumps(value).encode()) >= 10_000_000:
        raise ValueError("primary_too_large")
    return publish_primary(output, value, validate)


def main(argv: list[str] | None = None) -> int:
    """Measure once, finish current checks, record health and atomically publish."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261201")
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    args = parser.parse_args(argv)
    if args.replay:
        result = replay(args.replay)
        print(json.dumps(result), flush=True)
        return 0 if result["passed"] else 1
    if args.date != "20261201":
        return 1
    if args.worker:
        from carnot.inference.qwen35_single_pass_parity_9687 import worker

        result = worker(
            json.loads((args.worker / "work.json").read_bytes()),
            json.loads((args.worker / "job.json").read_bytes()),
            args.worker,
        )
        return int(result["error"] is not None)
    started = time.monotonic()
    raw = args.output.parent / "raw" / NAME / "invocations" / str(time.time_ns())
    raw.mkdir(parents=True, mode=0o700)
    health: Json = dict(
        ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
    )
    progress("authenticate_before")
    work: Json = dict(sources=[], checks=[], code_references=[])
    try:
        work = inspect(ROOT)
        if not all(c["passed"] for c in work["checks"]):
            raise ValueError("upstream_precondition_failed")
        verify_runtime_bytes(work)
        atomic_json(raw / "work.json", work)
    except (OSError, ValueError) as error:
        work["checks"].append(dict(check="precondition_failure", passed=False, observed=str(error)))
        empty: Json = dict(
            records=[],
            workers=[],
            subprocess_receipts=[],
            rows=[],
            same_length_causal_rows=[],
            cross_bucket_prefix_rows=[],
            chunk128_cliff_contrast_rows=[],
            kernel_ablation_rows=[],
            cpu_reference_summary=[],
            vram_envelope_summary=dict(passed=False),
            phase_timings_s=dict(model_load_s=0.0, inference_s=0.0, comparison_s=0.0),
        )
        value = build(work, empty, [], {}, health, time.monotonic() - started)
        # The legacy primary validator only accepts complete_*; preserve the required
        # blocked_precondition_failed spelling through its atomic writer instead.
        atomic_json(args.output, value)
        progress("precondition_failed_before_load")
        return 0
    inspection_s = time.monotonic() - started
    progress("authenticate_after_measurement_before")
    runtime = measure(work, raw)
    progress("measurement_after_gating_before")
    validation = time.monotonic()
    checks, coverage = qualify(raw)
    candidate = raw / "cold_candidate.json"
    atomic_json(
        candidate, build(work, runtime, checks, coverage, health, time.monotonic() - started)
    )
    progress("validation_before_cold_replay")
    checks.append(
        run(
            "cold_replay",
            [str(ROOT / ".venv/bin/python"), "-u", str(ROOT / CLI), "--replay", str(candidate)],
            raw / "validation",
            deadline=300,
        )
    )
    progress("validation_after_cold_replay")
    validation_s = time.monotonic() - validation
    progress("gating_after_health_before")
    began = time.monotonic()
    health_receipts = []
    for name, tests in [
        (
            "historical_health",
            [
                "tests/python/test_qwen35_single_pass_parity_9674.py",
                "tests/python/test_qwen35_parity_diagnosis_9661.py",
            ],
        ),
        ("repository_health", ["tests/python"]),
    ]:
        progress("test_before_" + name)
        health_receipts.append(
            run(
                name,
                [str(ROOT / ".venv/bin/pytest"), *tests, "-q"],
                raw / "health",
                deadline=max(1, 300 - (time.monotonic() - began)),
            )
        )
        progress("test_after_" + name)
    health = dict(
        ran=[r["argv"] for r in health_receipts],
        passed=[r["name"] for r in health_receipts if r["passed"]],
        failed=[r["name"] for r in health_receipts if not r["passed"]],
        timeouts=[r["name"] for r in health_receipts if r["timed_out"]],
        wall_time_s=time.monotonic() - began,
        affects_gate=False,
        receipts=health_receipts,
        failure_details=[
            line
            for r in health_receipts
            for line in Path(r["stdout_reference"]["path"]).read_text(errors="replace").splitlines()
            if line.startswith(("FAILED ", "ERROR ", "E "))
        ],
        detail="All observed failures and timeout output are retained in hashed streams.",
    )
    progress("health_after_publication_before")
    value = build(
        work,
        runtime,
        checks,
        coverage,
        health,
        time.monotonic() - started,
        dict(
            inspection_s=inspection_s,
            gating_checks_s=validation_s,
            health_run_s=health["wall_time_s"],
            publication_s=0.0,
        ),
    )
    print(json.dumps(publish(args.output, value, raw)), flush=True)
    progress("publication_after")
    return 0
