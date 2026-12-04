"""REQ-REPORT-9700: qualify one fixed batch without changing historical runtimes.

Every panel forward uses 256 tokens, so answer length cannot select a different
CUDA matrix kernel. Saved arrays support independent reconstruction of claims.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from carnot.reporting import logit_runtime_9689 as prior

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME, TASK, SEED = "experiment_9700_v820_logit_runtime", "exp9700-logit-runtime", 8209700
POLICY = "current_milestone_only_v1"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_logit_runtime_9700.py"
OWNED = [
    "python/carnot/reporting/logit_runtime_9700.py",
    "python/carnot/inference/logit_runtime_9700.py",
    "python/carnot/reporting/logit_runtime_runner_9700.py",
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
STATISTICS = ["nll", "entropy", "marginal_energy", "spill"]
CONTRACT = (
    "results/experiment_9699_v820_contract.json",
    "sha256:f4af776db4e269e3241f99b1bab6665e564cd651a469f2c17215713f87ab5c07",
)


def progress(phase: str) -> None:
    """Keep native calls observable while the supervisor waits for evidence."""
    print("[exp9700] phase=" + phase, flush=True)


def inspect(root: Path) -> Json:
    """Authenticate the new contract and inherit the pinned, label-blind roster."""
    work = prior.inspect(root)
    try:
        reference = dict(path=str(root / CONTRACT[0]), sha256=CONTRACT[1])
        contract = diagnosis.authenticated(reference)
        work["sources"].append(reference)
        work["checks"].extend(
            check(root / CONTRACT[0], key, 1, contract.get(key))
            for key in [
                "contract_ready_score",
                "v819_parity_retained_score",
                "static_methods_ready_score",
            ]
        )
        source = diagnosis.authenticated(
            dict(path=str(root / prior.INPUTS[0][0]), sha256=prior.INPUTS[0][1])
        )
        measured = diagnosis.authenticated(source["runtime_reference"])
        work["unpadded_cpu_references"] = [
            r for r in measured["records"] if r["kind"] == "cpu" and r["control"] == "baseline"
        ]
        original = work["recommended_runtime_config"]
        work["recommended_runtime_config"] = dict(
            mode="single_pass_padded_n256_cap1024",
            pad_length=256,
            cap_length=1024,
            kernel_mode="cuda_cublas_fp32",
            **{
                k: original[k]
                for k in ["env_vars", "llama_kwargs", "reset_method", "verified_parity_bounds"]
            },
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        work["checks"].append(dict(check="v820_authority", passed=False, observed=str(error)))
    work["code_references"] = [methods.ref(root / p) for p in [*OWNED, TEST]]
    work["pre_existing_importers"] = sorted(
        str(p.relative_to(root))
        for p in (root / "tests/python").rglob("test_*.py")
        if str(p.relative_to(root)) != TEST and any(Path(n).stem in p.read_text() for n in OWNED)
    )
    work["checks"].append(
        dict(check="zero_pre_existing_importers", passed=not work["pre_existing_importers"])
    )
    return work


def budgets(lengths: list[Json], cost: Json) -> list[Json]:
    """Project actual fixed-batch work rather than unpadded token throughput."""
    rows = prior.budgets(lengths, cost)
    complete = all(0 < r["total_tokens"] <= 256 for r in lengths)
    for row in rows:
        row.update(
            passed=row["passed"] and complete,
            evaluated_tokens=row["answer_count"] * 256,
            pad_length=256,
            length_bucket_splits=0,
        )
        row["projected_shard_s"] = (
            cost["load_s"]
            + row["evaluated_tokens"] * cost["worst_token_s"]
            + 300 * (cost["serialization_s"] + cost["checkpoint_s"])
        )
    return rows


def exact(a: Any, b: Any) -> Json:
    """Exact raw equality also proves zero change in every deterministic reduction."""
    row = diagnosis.compare(a, b)
    equal = bool(np.array_equal(a, b))
    return dict(
        row,
        bit_exact=equal,
        mean_abs_delta_nll=0.0 if equal else None,
        passed=equal and row["max_abs_logit_error"] == 0.0,
    )


def cpu_aligned(row: Json) -> bool:
    """Both CPU units need identifiable support for all four frozen statistics."""
    return bool(
        row.get("top1_token_agreement_rate", 0) >= 0.95
        and row.get("mean_abs_delta_nll", float("inf")) <= 0.05
        and set(row.get("correlations", {})) == set(STATISTICS)
        and all(
            c.get("status") == "measured"
            and c.get("pearson") is not None
            and np.isfinite(c["pearson"])
            and c["pearson"] >= 0.99
            for c in row["correlations"].values()
        )
    )


def reduce_units(units: list[Json]) -> list[Json]:
    """Derive repeat, isolation, padding and prefix claims from authenticated arrays."""
    rows = []
    for unit in units:
        progress("reduce_" + unit["unit_id"])
        a, b, c, alt = [
            load(unit[k]) for k in ["baseline", "repeat", "cross_prompt", "alternate_pad"]
        ]
        p, answer = len(unit["prepared"]["prefix_tokens"]), unit["prepared"]["answer_tokens"]
        stream = methods.Stream(a.shape[1], p)
        for start in range(0, len(answer), 128):
            end = min(start + 128, len(answer))
            stream.add(
                a[p - 1 + start : p - 1 + end],
                answer[start:end],
                list(range(p - 1 + start, p - 1 + end)),
            )
        stats = stream.finish()
        prefix = [
            dict(
                cutoff=r["cutoff"], full_length=len(a), **exact(a[: r["cutoff"]], load(r["short"]))
            )
            for r in unit["controls"]
        ]
        repeat, cross, pad = exact(a, b), exact(a, c), exact(a, alt)
        passed = bool(
            unit["token_ids_identical"]
            and unit["alignment_exact"]
            and all(r["passed"] for r in [repeat, cross, pad, *prefix])
            and [r["cutoff"] for r in prefix] == [k for k in [1, 64, 127, 128, 129] if k < len(a)]
        )
        rows.append(
            dict(
                unit_id=unit["unit_id"],
                qid=unit["qid"],
                group_id=unit["qid"],
                sibling=unit["sibling"],
                arm="frozen_forward",
                condition="single_pass_padded_n256_cap1024",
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
                alignment_exact=unit["alignment_exact"],
                first_answer_position=p - 1,
                token_ids=answer,
                prefix_tokens=unit["prepared"]["prefix_tokens"],
                full_vocabulary=a.shape[1],
                original_tokens=len(a),
                evaluated_tokens=256,
                native_eval_calls=1,
                same_prompt_bit_exact=repeat["passed"],
                cross_prompt_bit_exact=cross["passed"],
                finite_float64_reductions=stats["status"] == "completed",
                same_prompt_comparison=repeat,
                cross_prompt_comparison=cross,
                pad_invariance=pad,
                padded_prefix_rows=prefix,
                statistics=stats,
                **unit["cost"],
            )
        )
    return rows


def runtime_valid(work: Json, runtime: Json) -> bool:
    """Missing primitive controls cannot be replaced by a cached success boolean."""
    rows = [*runtime.get("rows", []), *runtime.get("boundary_rows", [])]
    cpu = runtime.get("cpu_reference_rows", [])
    return bool(
        prior.runtime_valid(work, runtime)
        and len(rows) == 10
        and all(
            r.get("pad_invariance", {}).get("passed") is True
            and [c.get("cutoff") for c in r.get("padded_prefix_rows", [])]
            == [k for k in [1, 64, 127, 128, 129] if k < r.get("original_tokens", 0)]
            and all(
                c.get("passed") is True
                and c.get("bit_exact") is True
                and c.get("max_abs_logit_error") == 0.0
                for c in r.get("padded_prefix_rows", [])
            )
            for r in rows
        )
        and len(cpu) == 2
        and [r.get("unit_index") for r in cpu] == [0, 1]
        and all(cpu_aligned(r) for r in cpu)
        and runtime.get("pad_token_id") is not None
        and runtime.get("alt_pad_token_id") == (0 if runtime["pad_token_id"] != 0 else 1)
        and len(runtime.get("shard_budget_rows", [])) == 3
        and all(r.get("passed") is True for r in runtime["shard_budget_rows"])
    )


def exercise(model: Any, work: Json, raw: Path, call: Any) -> Json:
    """Measure fixed-batch controls and a separate unpadded 1024-token cap."""
    began = time.monotonic()
    units: list[Json] = []
    records: list[Json] = []
    pad = int(model.token_eos())
    alternate = 0 if pad != 0 else 1

    def capture(tokens: list[int], pad_id: int = pad, cap: bool = False) -> tuple[Json, float]:
        progress(f"capture_before_{len(records)}_tokens{len(tokens)}")
        start = time.monotonic()
        evaluated = tokens if cap else tokens + [pad_id] * (256 - len(tokens))
        if not 1 <= len(tokens) <= (1024 if cap else 256):
            raise ValueError("invalid_padded_length")
        z = call(evaluated)
        elapsed = time.monotonic() - start
        if z.shape != (len(evaluated), model.n_vocab()) or not np.isfinite(z).all():
            raise ValueError("nonfinite_or_vocabulary_drift")
        path = raw / f"forward-{len(records)}.npy"
        np.save(path, z[: len(tokens)], allow_pickle=False)
        reference = methods.ref(path)
        records.append(
            dict(
                logits=reference,
                tokens=tokens,
                evaluated_tokens=len(evaluated),
                pad_token_id=pad_id,
                eval_calls=1,
            )
        )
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
        p = (
            prepared[index]
            if index < 6
            else dict(
                prepared[0], answer_tokens=(prepared[0]["answer_tokens"] * 130)[: item["boundary"]]
            )
        )
        tokens = p["prefix_tokens"] + p["answer_tokens"][:-1]
        identical = index >= 6 or (
            prepare(model, item) == p
            and p["answer_tokens"] == work["answer_tokens"][index]
            and len(tokens) == work["expected_tokens"][index]
        )
        baseline, elapsed = capture(tokens)
        repeat, _ = capture(tokens)
        donor = prepared[(index + 1) % 6]
        capture(donor["prefix_tokens"] + donor["answer_tokens"][:-1])
        cross, _ = capture(tokens)
        alt, _ = capture(tokens, alternate)
        controls = []
        for k in [1, 64, 127, 128, 129]:
            if k < len(tokens):
                short, _ = capture(tokens[:k])
                controls.append(dict(cutoff=k, short=short))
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
            alternate_pad=alt,
            controls=controls,
            cost=dict(
                forward_s=elapsed,
                reduction_s=0.0,
                serialization_s=0.0,
                checkpoint_s=0.0,
                storage_bytes=0,
            ),
        )
        start = time.monotonic()
        row = reduce_units([unit])[0]
        unit["cost"]["reduction_s"] = time.monotonic() - start
        start = time.monotonic()
        encoded = json.dumps(row, allow_nan=False).encode()
        unit["cost"]["serialization_s"] = time.monotonic() - start
        unit["cost"]["storage_bytes"] = len(encoded)
        start = time.monotonic()
        atomic_json(raw / f"unit-{index}.json", unit)
        unit["cost"]["checkpoint_s"] = time.monotonic() - start
        units.append(unit)
        atomic_json(raw / "partial.json", dict(units=units, records=records))
    pilot_s = time.monotonic() - began
    began = time.monotonic()
    pool = prepared[-1]["prefix_tokens"] + prepared[-1]["answer_tokens"]
    tokens = (pool * 1025)[:1025]
    reference, elapsed = capture(tokens[:1024], cap=True)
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
        units=units,
        records=records,
        rows=rows[:6],
        boundary_rows=rows[6:],
        envelope=envelope,
        pad_token_id=pad,
        alt_pad_token_id=alternate,
        phase_timings_s=dict(
            gpu_pilot_and_controls_s=pilot_s, vram_envelope_s=time.monotonic() - began
        ),
    )
