"""REQ-REPORT-9724: label-blind CUDA ablation with isolated all-six CPU parity.

Frozen helpers retain the raw determinism and resource controls. New alignment
bounds distinguish probability parity from the absolute raw-logit energy scale.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from carnot.inference.sota_models import cached_current_model
from carnot.reporting import logit_runtime_9712 as frozen

Json = dict[str, Any]
ROOT = frozen.ROOT
NAME, TASK, SEED = "experiment_9724_v822_logit_runtime", "exp9724-logit-runtime", 8229724
POLICY = "current_milestone_only_v1"
CLI, TEST = f"scripts/experiments/{NAME}.py", "tests/python/test_logit_runtime_9724.py"
OWNED = [
    "python/carnot/reporting/logit_runtime_9724.py",
    "python/carnot/inference/logit_runtime_9724.py",
    "python/carnot/reporting/logit_runtime_runner_9724.py",
    CLI,
]
MODEL_SPECS = frozen.MODEL_SPECS
methods, prepare, check = frozen.methods, frozen.prepare, frozen.check
atomic_json, canonical_hash, sha256_file = (
    frozen.atomic_json,
    frozen.canonical_hash,
    frozen.sha256_file,
)
diagnosis, load, metrics = frozen.diagnosis, frozen.load, frozen.metrics
reduce_units, exercise = frozen.reduce_units, frozen.exercise
reduce_canary, cpu_isolation = frozen.reduce_canary, frozen.cpu_isolation
STATISTICS, ENV_KEYS = frozen.STATISTICS, frozen.ENV_KEYS
RUNG_IDS = [
    "cuda_gpu0_fp32_nographs",
    "cuda_gpu0_default_nographs",
    "cuda_gpu0_fp32_nographs_nofusion",
    "cuda_gpu0_fp32_nographs_nb256",
]
FEATURE_BOUNDS = [0.0, 0.05, 0.05, 0.25, 0.30, 0.35, 0.05]
PINS = dict(
    frozen.PINS,
    **{
        "results/experiment_9723_v822_contract.json": "a1b1d2075aff98255e579cd8c95a224b027f7b4d1c5c61df5153019f7f3fa503",
        "results/experiment_9687_v819_qwen35_single_pass_parity.json": "2506948cfefcc72fd1c8eed57ae58551a603b6624f8502d8ee37a5da3c2484fc",
        "results/experiment_9712_v821_logit_runtime.json": "6532f6f4ff196f38c9e101af5f9bf5efb9a2b0566f5869e05e1cc01fd980cfb8",
    },
)


def progress(phase: str) -> None:
    """Flush native and subprocess boundaries for the operator and supervisor."""
    print("[exp9724] phase=" + phase, flush=True)


def inspect(root: Path) -> Json:
    """Authenticate frozen producers and current cache without opening human labels."""
    with patch.object(frozen.prior, "OWNED", OWNED), patch.object(frozen.prior, "TEST", TEST):
        work = frozen.prior.inspect(root)
    try:
        for path, digest in PINS.items():
            ref = dict(path=str(root / path), sha256="sha256:" + digest)
            if sha256_file(root / path) != ref["sha256"]:
                raise ValueError("immutable_source_drift:" + path)
            work["sources"].append(ref)
        contract = diagnosis.authenticated(
            methods.ref(root / "results/experiment_9723_v822_contract.json")
        )
        work["checks"].extend(
            dict(check=k, passed=type(contract.get(k)) is int and contract[k] == 1)
            for k in [
                "contract_ready_score",
                "v819_parity_retained_score",
                "static_methods_ready_score",
            ]
        )
        cached = cached_current_model(gpu_index=0)
        work["checks"].append(
            dict(
                check="cached_current_model",
                passed=bool(
                    cached
                    and cached["hf_id"] == MODEL_SPECS[0]["hf_id"]
                    and cached["model_path"] == work["model"]["model_path"]
                ),
            )
        )
        if work["pre_existing_importers"]:
            raise ValueError("pre_existing_importers")
    except (OSError, ValueError, KeyError, TypeError) as error:
        work["checks"].append(dict(check="v822_authority", passed=False, observed=str(error)))
    return work


def ladder(work: Json) -> list[Json]:
    """Freeze four GPU0 configurations in the operator's deterministic tie order."""
    rows = []
    for i, name in enumerate(RUNG_IDS):
        env = dict(
            CUDA_VISIBLE_DEVICES="0",
            GGML_CUDA_DISABLE_GRAPHS="1",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
        )
        if i != 1:
            env["GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F"] = "1"
        if i == 2:
            env["GGML_CUDA_DISABLE_FUSION"] = "1"
        batch = 256 if i == 3 else 1024
        kwargs = dict(
            work["recommended_runtime_config"]["llama_kwargs"],
            n_batch=batch,
            n_ubatch=batch,
            n_ctx=2048,
            flash_attn=False,
            logits_all=True,
        )
        rows.append(dict(rung_id=name, env_vars=env, cuda_device_index=0, llama_kwargs=kwargs))
    return rows


def correlated(row: Json, key: str, floor: float) -> bool:
    """A missing, constant or nonfinite series cannot support a correlation gate."""
    value = row.get("correlations", {}).get(key, {})
    r = value.get("pearson")
    return bool(
        value.get("status") == "measured" and r is not None and np.isfinite(r) and r >= floor
    )


def cpu_aligned(row: Json) -> bool:
    """Keep probability parity strict while requiring an explicit energy-scale floor."""
    return bool(
        row.get("top1_token_agreement_rate", 0) >= 0.95
        and row.get("mean_abs_delta_nll", float("inf")) <= 0.05
        and all(correlated(row, k, 0.99 if k in ["nll", "entropy"] else 0.95) for k in STATISTICS)
    )


def select_ablation(rows: list[Json]) -> Json | None:
    """Choose the first strict configuration, otherwise the best worst energy correlation."""
    if (
        len(rows) != 4
        or [r.get("rung_id") for r in rows] != RUNG_IDS
        or any(
            [r.get("unit_index") for r in row.get("cpu_reference_rows", [])] != [0, 1]
            or not all(
                correlated(r, k, -1.0) for r in row["cpu_reference_rows"] for k in STATISTICS
            )
            for row in rows
        )
    ):
        return None
    for row in rows:
        if all(correlated(r, k, 0.99) for r in row["cpu_reference_rows"] for k in STATISTICS):
            return row
    return max(
        rows,
        key=lambda row: min(
            r["correlations"][k]["pearson"]
            for r in row["cpu_reference_rows"]
            for k in ["marginal_energy", "spill"]
        ),
    )


def config(work: Json, selected: Json, tier: str) -> Json:
    """Release only the exact measured config and explicit simultaneous parity bounds."""
    value = deepcopy(work["recommended_runtime_config"])
    value.update(
        selected_config_id=selected["rung_id"],
        kernel_mode=selected["rung_id"],
        cuda_device_index=0,
        mode="single_pass_padded_n256_cap1024",
        pad_length=256,
        cap_length=1024,
        env_vars=selected["env_vars"],
        llama_kwargs=selected["llama_kwargs"],
        reset_method="memory_clear",
        selected_cpu_alignment_tier=tier,
    )
    value["verified_parity_bounds"] = dict(
        atol=0.0,
        rtol=0.0,
        top1_min=0.95,
        mean_abs_delta_nll_max=0.05,
        probability_pearson_min=0.99,
        energy_pearson_min=0.95,
        pooled_probability_pearson_min=0.99,
        pooled_energy_pearson_min=0.985,
        pooled_energy_mae_max=0.30,
        pooled_spill_mae_max=0.45,
        feature_mae_max=FEATURE_BOUNDS,
    )
    return value


def alignment(runtime: Json) -> tuple[list[Json], Json]:
    """Pool fresh answer statistics and features without cross-answer spill transitions."""
    rows, features = [], []
    pooled: dict[str, list[list[float]]] = {k: [[], []] for k in STATISTICS}
    for record in runtime.get("cpu_records", []):
        i = record["unit_index"]
        unit = runtime["units"][i]
        p, answer = len(unit["prepared"]["prefix_tokens"]) - 1, unit["prepared"]["answer_tokens"]
        gpu, cpu = load(unit["baseline"])[p:], load(record["logits"])[p:]
        row = metrics(gpu, cpu, answer)
        rows.append(
            dict(
                row, unit_index=i, unit_id=unit["unit_id"], pad_length=256, passed=cpu_aligned(row)
            )
        )
        stats = [diagnosis.statistics(z, answer) for z in [gpu, cpu]]
        features.append(
            np.abs(np.asarray(stats[0]["features"], dtype=float) - stats[1]["features"])
        )
        for k in STATISTICS:
            for side, stat in enumerate(stats):
                pooled[k][side].extend(
                    stat[k] if k == "spill" else [r[k] for r in stat["token_statistics"]]
                )
    correlations = {k: diagnosis.correlate(*v) for k, v in pooled.items()} if rows else {}
    maes = (
        {k: float(np.mean(np.abs(np.asarray(v[0]) - v[1]))) for k, v in pooled.items()}
        if rows
        else {}
    )
    feature_maes = np.mean(features, axis=0).tolist() if rows else []
    pooled_ok = bool(
        rows
        and all(
            correlated(
                dict(correlations=correlations), k, 0.99 if k in ["nll", "entropy"] else 0.985
            )
            for k in STATISTICS
        )
        and maes["marginal_energy"] <= 0.30
        and maes["spill"] <= 0.45
    )
    feature_ok = len(feature_maes) == 7 and all(
        np.isfinite(v) and v <= b for v, b in zip(feature_maes, FEATURE_BOUNDS, strict=True)
    )
    tier = (
        "strict_per_unit_r99"
        if rows and all(correlated(r, k, 0.99) for r in rows for k in STATISTICS)
        else "all6_pooled_energy_and_feature_parity"
    )
    return rows, dict(
        answer_token_count=len(pooled["nll"][0]),
        spill_transition_count=len(pooled["spill"][0]),
        correlations=correlations,
        pooled_maes=maes,
        feature_maes=feature_maes,
        feature_mae_bounds=FEATURE_BOUNDS,
        pooled_passed=pooled_ok,
        features_passed=feature_ok,
        selected_cpu_alignment_tier=tier,
        passed=len(rows) == 6
        and [r["unit_index"] for r in rows] == list(range(6))
        and all(r["passed"] for r in rows)
        and pooled_ok
        and feature_ok,
    )


def budgets(lengths: list[Json], cost: Json) -> list[Json]:
    """Keep frozen complete-population resource budgets without timing gates."""
    return list(frozen.budgets(lengths, cost))


def runtime_valid(work: Json, runtime: Json) -> bool:
    """Require every fresh numerical primitive, ablation, canary and all-six gate."""
    chosen = select_ablation(runtime.get("ablation_rows", []))
    if chosen is None:
        return False
    order = [chosen["rung_id"], *[k for k in RUNG_IDS if k != chosen["rung_id"]]]
    canaries = runtime.get("determinism_canary_rows", [])
    if not canaries or len(canaries) > 4:
        return False
    for i, row in enumerate(canaries):
        expected = ladder(work)[RUNG_IDS.index(order[i])]
        if any(row.get(k) != v for k, v in expected.items()) or row.get("repeats_run") != 20:
            return False
        if i < len(canaries) - 1 and (
            row.get("glitch_count", 0) < 1 or row.get("passed") is not False
        ):
            return False
    selected = canaries[-1]
    summary = runtime.get("cpu_alignment_summary", {})
    cfg = config(work, selected, summary.get("selected_cpu_alignment_tier", ""))
    rows = [*runtime.get("rows", []), *runtime.get("boundary_rows", [])]
    prefixes = [c for r in rows for c in r.get("padded_prefix_rows", [])]
    extra = runtime.get("supplemental_padded_prefix_rows", [])
    cpu = runtime.get("cpu_reference_rows", [])
    return bool(
        selected.get("passed") is True
        and selected.get("glitch_count") == 0
        and selected.get("max_abs_logit_error") == 0.0
        and selected.get("first_nonzero_pos") is None
        and runtime.get("blocker") is None
        and frozen.prior.prior.runtime_valid(dict(work, recommended_runtime_config=cfg), runtime)
        and len(rows) == 10
        and all(
            r.get("pad_invariance", {}).get("passed") is True
            and r["pad_invariance"].get("bit_exact") is True
            and r["pad_invariance"].get("max_abs_logit_error") == 0.0
            and [c.get("cutoff") for c in r.get("padded_prefix_rows", [])]
            == [k for k in [1, 64, 127, 128, 129] if k < r.get("original_tokens", 0)]
            for r in rows
        )
        and len(prefixes) == 33
        and len(extra) == 1
        and all(
            c.get("passed") is True
            and c.get("bit_exact") is True
            and c.get("max_abs_logit_error") == 0.0
            for c in [*prefixes, *extra]
        )
        and runtime.get("cpu_only_isolation_receipt", {}).get("cpu_only_verified") is True
        and len(cpu) == 6
        and [r.get("unit_index") for r in cpu] == list(range(6))
        and all(cpu_aligned(r) for r in cpu)
        and summary.get("passed") is True
        and summary.get("answer_token_count") == 449
        and summary.get("spill_transition_count") == 443
        and all(
            correlated(summary, k, 0.99 if k in ["nll", "entropy"] else 0.985) for k in STATISTICS
        )
        and all(
            np.isfinite(summary.get("pooled_maes", {}).get(k, float("inf")))
            and summary["pooled_maes"][k] <= bound
            for k, bound in [("marginal_energy", 0.30), ("spill", 0.45)]
        )
        and len(summary.get("feature_maes", [])) == 7
        and all(
            np.isfinite(v) and v <= bound
            for v, bound in zip(summary["feature_maes"], FEATURE_BOUNDS, strict=True)
        )
        and runtime.get("pad_token_id") is not None
        and runtime.get("alt_pad_token_id") == (0 if runtime["pad_token_id"] != 0 else 1)
        and len(runtime.get("shard_budget_rows", [])) == 3
        and all(
            r.get("passed") is True
            and r.get("length_bucket_splits") == 0
            and r.get("pad_length") == 256
            and r.get("answer_count") == 300
            and r.get("free_disk_bytes", 0) >= 2 * 1024**3
            for r in runtime["shard_budget_rows"]
        )
    )
