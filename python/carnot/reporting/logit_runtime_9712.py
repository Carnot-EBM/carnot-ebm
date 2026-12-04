"""REQ-REPORT-9712: authenticate deterministic fixed-batch evidence, never labels."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re
from typing import Any
from unittest.mock import patch

import numpy as np

from carnot.reporting import logit_runtime_9700 as prior

Json = dict[str, Any]
ROOT = prior.ROOT
NAME, TASK, SEED = "experiment_9712_v821_logit_runtime", "exp9712-logit-runtime", 8219712
POLICY = "current_milestone_only_v1"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_logit_runtime_9712.py"
OWNED = [
    "python/carnot/reporting/logit_runtime_9712.py",
    "python/carnot/inference/logit_runtime_9712.py",
    "python/carnot/reporting/logit_runtime_runner_9712.py",
    CLI,
]
MODEL_SPECS = prior.MODEL_SPECS
methods, prepare, check = prior.methods, prior.prepare, prior.check
atomic_json, canonical_hash, sha256_file = (
    prior.atomic_json,
    prior.canonical_hash,
    prior.sha256_file,
)
diagnosis, load, metrics = prior.diagnosis, prior.load, prior.metrics
budgets, reduce_units = prior.budgets, prior.reduce_units
STATISTICS = prior.STATISTICS
ENV_KEYS = [*diagnosis.ENV_KEYS, "GGML_CUDA_NO_PINNED"]
RUNG_IDS = [
    "cuda_gpu0_fp32_nographs",
    "cuda_gpu0_fp32_nographs_nofusion",
    "cuda_gpu0_fp32_nographs_nofusion_nb256",
    "cuda_gpu0_fp32_nographs_nofusion_nb256_nopinned",
    "cuda_gpu1_fp32_nographs_nofusion",
]
PINS = {
    "results/experiment_9711_v821_contract.json": "d8ce5ec04c9944260ea5b016dfb71d84646f3023806b4eb32bb0e2cdbbbeaee6",
    "results/experiment_9700_v820_logit_runtime.json": "a22e19455289542761597168d61419b27ea6c64608bd021c2561143b7c7a403d",
    "python/carnot/inference/logit_runtime_9700.py": "fb0e3a1c6e1d8c6366df183696a788f1d4726eb8e1505a76833fe162d934a5cb",
    "python/carnot/reporting/logit_runtime_9700.py": "16e82e493b0ba773f9c0a26e5f435a4790f905086423003f1333d6e3f7850cc3",
    "python/carnot/inference/logit_runtime_9689.py": "f08309ba95d80d2eb71ed87cdd8aed5da19ffac10d63933ad23beceacecaf60f",
    "python/carnot/reporting/logit_runtime_9689.py": "423053b6af671f2d9b163952b6c62fea76e404251da9e1edc7dd322ab68259bf",
    "python/carnot/inference/qwen35_single_pass_parity_9687.py": "3fb315a6d995321c758d3601e7fd76b0d6226fd0bd111bd90047592d75947f46",
    "python/carnot/reporting/qwen35_single_pass_parity_9687.py": "1381d68abcffcf1b3a8384170dc2581dc733595c217e84d78f186175472b74a8",
}


def progress(phase: str) -> None:
    """Make native and subprocess phase boundaries visible immediately."""
    print("[exp9712] phase=" + phase, flush=True)


def inspect(root: Path) -> Json:
    """Retain the V820 roster while pinning this milestone's contract and source."""
    with patch.object(prior, "OWNED", OWNED), patch.object(prior, "TEST", TEST):
        work = prior.inspect(root)
    try:
        for path, digest in PINS.items():
            reference = dict(path=str(root / path), sha256="sha256:" + digest)
            if sha256_file(root / path) != reference["sha256"]:
                raise ValueError("immutable_source_drift:" + path)
            work["sources"].append(reference)
        contract = diagnosis.authenticated(work["sources"][-len(PINS)])
        work["checks"].append(
            dict(check="v821_contract", passed=contract["contract_ready_score"] == 1)
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        work["checks"].append(dict(check="v821_authority", passed=False, observed=str(error)))
    work["pre_existing_importers"] = sorted(
        str(p.relative_to(root))
        for p in (root / "tests/python").rglob("test_*.py")
        if str(p.relative_to(root)) != TEST and any(Path(n).stem in p.read_text() for n in OWNED)
    )
    work["checks"].append(
        dict(check="zero_pre_existing_importers", passed=not work["pre_existing_importers"])
    )
    return work


def ladder(work: Json) -> list[Json]:
    """Freeze the four GPU0 ablations and conditional GPU1 hardware isolation."""
    rows = []
    for i, name in enumerate(RUNG_IDS):
        env = dict(
            CUDA_VISIBLE_DEVICES="1" if i == 4 else "0",
            GGML_CUDA_DISABLE_GRAPHS="1",
            GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F="1",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
        )
        if i > 0:
            env["GGML_CUDA_DISABLE_FUSION"] = "1"
        if i == 3:
            env["GGML_CUDA_NO_PINNED"] = "1"
        batch = 256 if i in [2, 3] else 1024
        kwargs = dict(
            work["recommended_runtime_config"]["llama_kwargs"],
            n_batch=batch,
            n_ubatch=batch,
            flash_attn=False,
        )
        rows.append(
            dict(
                rung_id=name,
                env_vars=env,
                cuda_device_index=int(env["CUDA_VISIBLE_DEVICES"]),
                llama_kwargs=kwargs,
            )
        )
    return rows


def select(rows: list[Json]) -> Json | None:
    """A later rung is eligible only after measured glitches on every earlier rung."""
    for i, row in enumerate(rows):
        if i >= 5 or row.get("rung_id") != RUNG_IDS[i] or row.get("repeats_run") != 20:
            return None
        if (
            row.get("passed") is True
            and row.get("glitch_count") == 0
            and row.get("max_abs_logit_error") == 0.0
            and row.get("first_nonzero_pos") is None
        ):
            return row
        if row.get("glitch_count", 0) < 1:
            return None
    return None


def config(work: Json, rung: Json) -> Json:
    """Release the exact measured runtime with a zero-tolerance raw logit bound."""
    value = deepcopy(work["recommended_runtime_config"])
    value.update(
        selected_rung=rung["rung_id"],
        cuda_device_index=rung["cuda_device_index"],
        env_vars=rung["env_vars"],
        llama_kwargs=rung["llama_kwargs"],
        kernel_mode=rung["rung_id"],
    )
    value["verified_parity_bounds"].update(atol=0.0, rtol=0.0)
    return value


def reduce_canary(rung: Json, records: list[Json]) -> Json:
    """Reconstruct repeat counts and onset positions from authenticated float32 arrays."""
    glitches, worst, first = 0, 0.0, None
    if records:
        baseline = load(records[0])
        for reference in records:
            z = load(reference)
            if z.shape != baseline.shape or not np.isfinite(z).all():
                raise ValueError("invalid_canary_logits")
            error = float(np.max(np.abs(z - baseline)))
            worst = max(worst, error)
            if error != 0:
                glitches += 1
                onset = int(np.flatnonzero(np.any(z != baseline, axis=1))[0])
                first = onset if first is None else min(first, onset)
    return dict(
        rung,
        records=records,
        repeats_run=len(records),
        glitch_count=glitches,
        max_abs_logit_error=worst,
        first_nonzero_pos=first,
        passed=len(records) == 20 and glitches == 0,
    )


def cpu_isolation(stderr: str, visible: str | None) -> Json:
    """Require positive backend evidence as well as absence of GPU compute/offload."""
    backends = [int(n) for n in re.findall(r"backend_ptrs.size\(\)\s*=\s*(\d+)", stderr)]
    layers = [int(n) for n in re.findall(r"offloaded\s+(\d+)(?:/\d+)?\s+.*?to GPU", stderr)]
    buffers = stderr.count("CUDA0 compute buffer")
    return dict(
        cuda_visible_devices=visible,
        backend_counts=backends,
        cuda_compute_buffer_occurrences=buffers,
        offloaded_layers=layers,
        cpu_only_verified=visible == ""
        and bool(backends)
        and set(backends) == {1}
        and buffers == 0
        and not any(layers),
    )


def runtime_valid(work: Json, runtime: Json) -> bool:
    """Canary selection and CPU isolation supplement every unchanged V820 numeric gate."""
    rung = select(runtime.get("determinism_canary_rows", []))
    if rung is None:
        return False
    blueprint = ladder(work)[RUNG_IDS.index(rung["rung_id"])]
    if any(rung.get(k) != v for k, v in blueprint.items()):
        return False
    extra = runtime.get("supplemental_padded_prefix_rows", [])
    return bool(
        len(extra) == 1
        and extra[0].get("passed") is True
        and extra[0].get("bit_exact") is True
        and extra[0].get("max_abs_logit_error") == 0.0
        and runtime.get("cpu_only_isolation_receipt", {}).get("cpu_only_verified") is True
        and prior.runtime_valid(dict(work, recommended_runtime_config=config(work, rung)), runtime)
    )


def exercise(model: Any, work: Json, raw: Path, call: Any) -> Json:
    """Retain the 33 original cutoffs and measure one alternate-pad prefix intersection."""
    extra = []

    def capture(tokens: list[int]) -> Any:
        if len(tokens) == 1024:
            progress("supplemental_prefix_before")
            p = prepare(model, work["pilot"][0])
            pad = 0 if model.token_eos() != 0 else 1
            z = call(p["prefix_tokens"][:1] + [pad] * 255)
            path = raw / "prefix34.npy"
            np.save(path, z[:1], allow_pickle=False)
            unit = json.loads((raw / "unit-6.json").read_bytes())
            extra.append(
                dict(
                    unit_id="boundary-1",
                    cutoff=1,
                    control="alternate_pad_prefix",
                    pad_token_id=pad,
                    baseline=unit["baseline"],
                    short=methods.ref(path),
                    **prior.exact(load(unit["baseline"])[:1], z[:1]),
                )
            )
            progress("supplemental_prefix_after")
        return call(tokens)

    result = prior.exercise(model, work, raw, capture)
    result["supplemental_padded_prefix_rows"] = extra
    return result
