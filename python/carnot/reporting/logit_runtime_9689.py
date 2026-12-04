"""REQ-REPORT-9689: qualify the diagnosed runtime without selecting on human labels.

Single-pass causal controls keep batch length fixed. Shorter batches separately
measure the numerical changes caused by the native kernel's batch dispatch.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any
from unittest.mock import patch

import numpy as np

from carnot.reporting import logit_runtime_9637 as old
from carnot.reporting import qwen35_single_pass_parity_9687 as diagnosis
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file
from carnot.inference.qwen35_single_pass_parity_9687 import swap_suffix

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME, TASK, SEED = "experiment_9689_v819_logit_runtime", "exp9689-logit-runtime", 8199689
POLICY = "current_milestone_only_v1"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_logit_runtime_9689.py"
OWNED = [
    "python/carnot/reporting/logit_runtime_9689.py",
    "python/carnot/inference/logit_runtime_9689.py",
    "python/carnot/reporting/logit_runtime_runner_9689.py",
    CLI,
]
MODEL_SPECS = old.MODEL_SPECS
methods, prepare, check = old.methods, old.prepare, old.check
INPUTS = [
    (
        "results/experiment_9687_v819_qwen35_single_pass_parity.json",
        "sha256:2506948cfefcc72fd1c8eed57ae58551a603b6624f8502d8ee37a5da3c2484fc",
        "diagnosis_ready_score",
    ),
    (
        "results/experiment_9686_v819_contract.json",
        "sha256:ca4250c20abeb6ac603126a5a820f1c6e72e3b67154dce7425192b1627ea3612",
        "static_methods_ready_score",
    ),
    old.INPUTS[2],
]


def progress(phase: str) -> None:
    """Flush transitions so native work remains observable to the supervisor."""
    print("[exp9689] phase=" + phase, flush=True)


def _inspect(root: Path) -> Json:
    """Authenticate exact producers before inheriting their protocol or runtime."""
    with patch.object(old, "INPUTS", INPUTS):
        work = old.inspect(root)
    source = diagnosis.authenticated(dict(path=str(root / INPUTS[0][0]), sha256=INPUTS[0][1]))
    config = source["recommended_runtime_config"]
    work.update(
        {
            k: source["work"][k]
            for k in ["model", "native_libraries", "expected_tokens", "answer_tokens"]
        }
    )
    work["recommended_runtime_config"] = config
    work["code_references"] = [methods.ref(root / p) for p in [*OWNED, TEST]]
    work["checks"].extend(
        [
            dict(check="frozen_pilot", passed=work["pilot"] == source["work"]["pilot"]),
            dict(
                check="frozen_reducer",
                passed=sha256_file(root / "python/carnot/reporting/logit_methods_9126.py")
                == diagnosis.REDUCER_PIN,
            ),
            dict(
                check="diagnosed_config",
                passed=config["mode"] == "single_pass_unchunked_n1024"
                and config["chunk_size"] == 1024
                and config["reset_method"] == "memory_clear"
                and config["llama_kwargs"]["n_batch"] == config["llama_kwargs"]["n_ubatch"] == 1024
                and config["verified_parity_bounds"]
                == dict(
                    atol=1e-5,
                    rtol=1e-4,
                    top1_min=0.95,
                    pearson_min=0.99,
                    mean_abs_delta_nll_max=0.05,
                ),
            ),
        ]
    )
    return work


def inspect(root: Path) -> Json:
    """Missing or corrupt authority is a terminal refusal, not an unreported crash."""
    try:
        return _inspect(root)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(
            checks=[dict(check="authority", passed=False, observed=str(error))],
            sources=[dict(path=str(root / p), sha256=h) for p, h, _ in INPUTS],
            pilot=[],
            roster=[],
            protocol=methods.protocol(),
            recommended_runtime_config={},
            code_references=[methods.ref(root / p) for p in [*OWNED, TEST]],
        )


def load(reference: Json) -> Any:
    """A saved vector is evidence only while its exact bytes remain authenticated."""
    if sha256_file(Path(reference["path"])) != reference["sha256"]:
        raise ValueError("logit_bytes_drift")
    return np.load(reference["path"], mmap_mode="r", allow_pickle=False)


def budgets(lengths: list[Json], cost: Json) -> list[Json]:
    """A repeated answer cannot substitute for the complete capped lexical population."""
    rows = old.budgets(lengths, cost)
    complete = len(lengths) == len({r["unit_id"] for r in lengths}) == 900 and all(
        0 < r["total_tokens"] <= 1024 for r in lengths
    )
    for row in rows:
        row["passed"] = bool(row["passed"] and complete)
        row["projected_storage_bytes"] = row.pop("measured_storage_bytes")
    return rows


def runtime_valid(work: Json, runtime: Json) -> bool:
    """Recompute admission from primitive operands instead of trusting runtime_ok."""
    config = work["recommended_runtime_config"]
    envelope = runtime.get("envelope", {})
    rows, boundaries = runtime.get("rows", []), runtime.get("boundary_rows", [])
    return bool(
        len(rows) == 6
        and len(boundaries) == 4
        and [len(r.get("token_ids", [])) for r in boundaries] == [1, 127, 128, 129]
        and all(
            r.get("passed") is True
            and r.get("same_prompt_bit_exact") is True
            and r.get("cross_prompt_bit_exact") is True
            and r.get("finite_float64_reductions") is True
            and r.get("alignment_exact") is True
            and r.get("token_ids_identical") is True
            for r in [*rows, *boundaries]
        )
        and envelope.get("passed") is True
        and envelope.get("eval_calls") == 1
        and envelope.get("evaluated_tokens") == 1024
        and envelope.get("oom_count") == 0
        and envelope.get("finite_float64_reductions") is True
        and envelope.get("remaining_headroom_bytes", 0) > 0
        and runtime.get("offload_layers", [])[-1:] == [["66", "66"]]
        and runtime.get("env_vars") == config.get("env_vars")
        and runtime.get("llama_kwargs") == config.get("llama_kwargs")
        and runtime.get("runtime_reference", {}).get("recommended_runtime_config") == config
    )


def metrics(a: Any, b: Any, tokens: list[int]) -> Json:
    """Require identifiable series, with missing spill pairs explicitly inapplicable."""
    result = diagnosis.compare(a, b)
    sa, sb = [diagnosis.statistics(z, tokens) for z in [a, b]]
    correlations = {}
    for key in ["nll", "entropy", "marginal_energy", "spill"]:
        x, y = [
            s[key] if key == "spill" else [r[key] for r in s["token_statistics"]] for s in [sa, sb]
        ]
        correlations[key] = (
            diagnosis.correlate(x, y)
            if len(x) > 1
            else dict(status="constant_not_applicable", pearson=None, spearman=None)
        )
    result.update(
        finite_float64_reductions=True,
        correlations=correlations,
        mean_abs_delta_nll=float(
            np.mean(
                np.abs(
                    np.asarray([r["nll"] for r in sa["token_statistics"]])
                    - [r["nll"] for r in sb["token_statistics"]]
                )
            )
        ),
        bit_exact=bool(np.array_equal(a, b)),
    )
    result["passed"] = diagnosis.cpu_aligned(result)
    return result


def reduce_units(units: list[Json]) -> list[Json]:
    """Recompute every pilot claim from raw full-vocabulary arrays and token positions."""
    rows = []
    for unit in units:
        progress("reduce_" + unit["unit_id"])
        a, b, c = [load(unit[k]) for k in ["baseline", "repeat", "cross_prompt"]]
        p, answer = len(unit["prepared"]["prefix_tokens"]), unit["prepared"]["answer_tokens"]
        stream = methods.Stream(a.shape[1], p)
        for start in range(0, len(answer), 128):
            stop = min(start + 128, len(answer))
            stream.add(
                a[p - 1 + start : p - 1 + stop],
                answer[start:stop],
                list(range(p - 1 + start, p - 1 + stop)),
            )
        statistics = stream.finish()
        causal, bucket = [], []
        for control in unit["controls"]:
            k = control["cutoff"]
            tokens = unit["prepared"]["prefix_tokens"] + answer[:-1]
            if control["swapped_tokens"] != swap_suffix(tokens, k, unit["donor_tokens"]):
                raise ValueError("suffix_control_drift")
            z = load(control["swapped"])
            raw = diagnosis.compare(a[:k], z)
            causal.append(
                dict(
                    cutoff=k,
                    full_length=len(a),
                    **raw,
                    bit_exact=bool(np.array_equal(a[:k], z)),
                    passed=bool(np.array_equal(a[:k], z)) and raw["raw_parity"],
                )
            )
            short = load(control["short"])
            count = k - p + 1
            value = (
                metrics(a[p - 1 : k], short[p - 1 : k], answer[:count])
                if count >= 2
                else dict(
                    passed=True,
                    status="not_applicable_no_two_answer_tokens",
                    token_count=max(0, count),
                )
            )
            bucket.append(
                dict(
                    cutoff=k,
                    full_length=len(a),
                    pos0_max_abs_error=float(np.max(np.abs(a[0].astype(np.float64) - short[0]))),
                    **value,
                )
            )
        expected = [k for k in [1, 64, 127, 128, 129] if k < len(a)]
        reset = bool(np.array_equal(a, b) and np.array_equal(a, c))
        passed = bool(
            unit["token_ids_identical"]
            and unit["alignment_exact"]
            and reset
            and [r["cutoff"] for r in causal] == expected
            and all(r["passed"] for r in [*causal, *bucket])
            and np.isfinite(a).all()
        )
        rows.append(
            dict(
                unit_id=unit["unit_id"],
                qid=unit["qid"],
                group_id=unit["qid"],
                sibling=unit["sibling"],
                arm="frozen_forward",
                condition="single_pass_unchunked_n1024",
                seed=SEED,
                status="completed",
                exclusion_reason=None,
                censor_reason=None,
                absolute_metric=int(passed),
                numerator=int(passed),
                denominator=1,
                passed=passed,
                parity=passed,
                token_ids_identical=unit["token_ids_identical"],
                first_answer_position=p - 1,
                alignment_exact=unit["alignment_exact"],
                token_ids=answer,
                prefix_tokens=unit["prepared"]["prefix_tokens"],
                full_vocabulary=a.shape[1],
                evaluated_tokens=len(a),
                native_eval_calls=1,
                same_prompt_bit_exact=bool(np.array_equal(a, b)),
                cross_prompt_bit_exact=bool(np.array_equal(a, c)),
                finite_float64_reductions=True,
                statistics=statistics,
                causal_rows=causal,
                cross_bucket_rows=bucket,
                **unit["cost"],
            )
        )
    return rows


def exercise(model: Any, work: Json, raw: Path, call: Any) -> Json:
    """Measure real forwards and persistence; synthetic controls never replace the pilot."""
    units = []
    records = []

    def capture(tokens: list[int], keep: int | None = None) -> tuple[Json, float]:
        progress(f"capture_before_{len(records)}_tokens{len(tokens)}")
        began = time.monotonic()
        z = call(tokens)
        elapsed = time.monotonic() - began
        if z.shape != (len(tokens), model.n_vocab()) or not np.isfinite(z).all():
            raise ValueError("nonfinite_or_vocabulary_drift")
        path = raw / f"forward-{len(records)}.npy"
        np.save(path, z[:keep], allow_pickle=False)
        reference = methods.ref(path)
        records.append(dict(logits=reference, tokens=tokens, retained_rows=len(z[:keep])))
        progress("capture_after_" + path.stem)
        return reference, elapsed

    prepared = [prepare(model, r) for r in work["pilot"]]
    for index, item in enumerate(
        [
            *work["pilot"],
            *[
                dict(work["pilot"][0], unit_id=f"boundary-{n}", boundary=n)
                for n in [1, 127, 128, 129]
            ],
        ]
    ):
        progress(f"unit_before_{index}")
        p = (
            prepared[index]
            if index < 6
            else dict(
                prepared[0], answer_tokens=(prepared[0]["answer_tokens"] * 130)[: item["boundary"]]
            )
        )
        tokens = p["prefix_tokens"] + p["answer_tokens"][:-1]
        identical = prepare(model, item) == p if index < 6 else True
        if index < 6:
            identical = (
                identical
                and p["answer_tokens"] == work["answer_tokens"][index]
                and len(tokens) == work["expected_tokens"][index]
            )
        baseline, elapsed = capture(tokens)
        repeat, _ = capture(tokens)
        donor = prepared[(index + 1) % 6]
        donor_tokens = donor["prefix_tokens"] + donor["answer_tokens"][:-1]
        capture(donor_tokens, 1)
        cross, _ = capture(tokens)
        controls = []
        for k in [1, 64, 127, 128, 129]:
            if k < len(tokens):
                swapped_tokens = swap_suffix(tokens, k, donor_tokens)
                swapped, _ = capture(swapped_tokens, k)
                short, _ = capture(tokens[:k])
                controls.append(
                    dict(cutoff=k, swapped=swapped, short=short, swapped_tokens=swapped_tokens)
                )
        unit = dict(
            unit_id=item["unit_id"],
            qid=item["qid"],
            sibling=item["sibling"],
            prepared=p,
            token_ids_identical=identical,
            alignment_exact=tokens[len(p["prefix_tokens"]) - 1 :]
            == [p["prefix_tokens"][-1], *p["answer_tokens"][:-1]],
            baseline=baseline,
            repeat=repeat,
            cross_prompt=cross,
            controls=controls,
            donor_tokens=donor_tokens,
            cost=dict(
                forward_s=elapsed,
                reduction_s=0.0,
                serialization_s=0.0,
                checkpoint_s=0.0,
                storage_bytes=0,
            ),
        )
        began = time.monotonic()
        row = reduce_units([unit])[0]
        unit["cost"]["reduction_s"] = time.monotonic() - began
        began = time.monotonic()
        encoded = json.dumps(row, allow_nan=False).encode()
        unit["cost"]["serialization_s"] = time.monotonic() - began
        unit["cost"]["storage_bytes"] = len(encoded)
        began = time.monotonic()
        atomic_json(raw / f"unit-{index}.json", unit)
        unit["cost"]["checkpoint_s"] = time.monotonic() - began
        units.append(unit)
        atomic_json(raw / "partial.json", dict(units=units, records=records))
        progress(f"unit_after_{index}")
    pool = prepared[-1]["prefix_tokens"] + prepared[-1]["answer_tokens"]
    tokens = (pool * 1025)[:1025]
    reference, elapsed = capture(tokens[:1024])
    stats = diagnosis.statistics(load(reference)[256:], tokens[257:])
    envelope = dict(
        logits=reference,
        evaluated_tokens=1024,
        eval_calls=1,
        oom_count=0,
        statistics=stats,
        reduction_token_ids=tokens[257:],
        finite_float64_reductions=True,
        forward_s=elapsed,
        passed=stats["status"] == "completed",
    )
    rows = reduce_units(units)
    return dict(
        units=units, records=records, rows=rows[:6], boundary_rows=rows[6:], envelope=envelope
    )
