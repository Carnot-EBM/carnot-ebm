"""REQ-REPORT-9924: replay frozen tool-output item and token heads without labels.

Timing measures one CPU scoring batch. It establishes neither predictive efficacy
nor acceleration of generation. CAL rank operands remain frozen diagnostics.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import sys
import threading
from tempfile import TemporaryDirectory
import time
from typing import Any

from coverage import Coverage
import numpy as np

from carnot.reporting import summ_rust_parity_9898 as base
from carnot.reporting.dialogue_prospective_energy_9812 import raw_score as nonlinear_score
from carnot.reporting.gsmplus_rust_parity_9885 import raw_score
from carnot.reporting.rust_energy_head_parity_9803 import sigmoid
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.v828_contract import verifier_check
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9924_v837_tool_rust_parity"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v837_tool_rust_parity_9924.py"
RUST = "crates/carnot-core/src/bin/contrastive_energy_9924.rs"
OWNED = ["python/carnot/reporting/tool_rust_parity_9924.py", CLI]
CORE = [
    *base.CORE[:8],
    "readme_localized_transfer",
    "readme_combined_transfer",
    "summ_transfer",
    "gsmplus_transfer",
    "prmbench_transfer",
    "fever_transfer",
    "qa_transfer",
    "dialogue_transfer",
    "general_transfer",
]
TOKENS = [
    "token_contrastive_energy_temporal",
    "token_prob_entropy_temporal",
    "token_combined_temporal",
    "legacy_token_contrastive_energy",
]
ROLES = ["TRAIN360", "CAL240", "TEST300"]
METHODS = ["SCRC_hoeffding", "SAFER_clopper_pearson", "SCoRE_betting_evalues", "fst_cp", "eclosure"]
ALPHAS = ["0.1", "0.2", "0.4"]
POLICY = "current_milestone_only_v1"
REQUIRED = base.REQUIRED
PINS = {
    "experiment_9919_v837_tool_admission.json": "sha256:d3ca80e498d4b5c4c57b8f517bf56f8e1fd76a95e9ea8f31a0ef9f13e1c1ec3d",
    "experiment_9920_v837_tool_prospective_energy.json": "sha256:76a0c1af8605edb7c839d3e8c1c072b2d41873e206a3434928c1bb26da3ec7d9",
}
require, read, reference = base.require, base.read, base.reference
progress, clock_state, mark, heartbeat = base.progress, base.clock_state, base.mark, base.heartbeat
unsafe_scan = base.unsafe_scan


def null_table(pairs: list[tuple[float, float]], count: int) -> list[float]:
    """Recover the numerical null multiset from a sealed CAL empirical survival table."""
    ordered = sorted(set(pairs))
    require(bool(ordered) and count > 0, "empty CAL rank table")
    ranks = [round(p * (count + 1) - 1) for _, p in ordered] + [0]
    require(
        ranks[0] == count
        and all(0 <= r <= count for r in ranks)
        and all(abs(p - (r + 1) / (count + 1)) <= 1e-14 for (_, p), r in zip(ordered, ranks)),
        "invalid CAL ranks",
    )
    require(all(a >= b for a, b in zip(ranks, ranks[1:])), "nonmonotone CAL ranks")
    return [score for i, (score, _) in enumerate(ordered) for _ in range(ranks[i] - ranks[i + 1])]


def tail(null: list[float], values: list[float]) -> list[float]:
    """Use conservative upper-tail ranks, including equal scores in the null tail."""
    ordered = sorted(null)
    require(bool(ordered) and all(math.isfinite(v) for v in [*ordered, *values]), "invalid ranks")
    return [(1 + len(null) - bisect_left(ordered, v)) / (1 + len(null)) for v in values]


def covariates(rows: list[Json]) -> Any:
    """Use the frozen combined public covariates, counting shared length once."""
    return np.asarray(
        [
            r["features"]["localized_contrastive_energy"]
            + r["features"]["probability_length_rich"][1:]
            for r in rows
        ]
    )


def residual_operands(
    rows: list[Json], sealed: list[Json], arm: str, policy: Json, anchor: list[float] | None = None
) -> list[float]:
    """Recover omitted numeric CAL residuals from sealed TRAIN/CAL rank equations.

    This inverts retained calibration diagnostics, never annotation records.
    TEST scores and ranks do not participate in reconstruction.
    """
    x = covariates(rows[:600])
    z = (x - policy["center"]) / policy["scale"]
    weights = np.exp(-0.5 * np.minimum(np.mean((z[:, None] - z[None, 360:600]) ** 2, axis=2), 1400))
    weights[np.arange(360, 600), np.arange(240)] = 0.0
    p = np.asarray([r["arms"][arm]["probability"] for r in sealed[:600]])
    low, high = np.minimum(p[360:], 1 - p[360:]), np.maximum(p[360:], 1 - p[360:])
    scores = np.stack([p, 1 - p], axis=1)
    lower = low[None, None, :] >= scores[:, :, None]
    delta = (high[None, None, :] >= scores[:, :, None]).astype(float) - lower
    matrix = (weights[:, None, :] * delta).reshape(-1, 240)
    rhs = (
        np.asarray(policy["label_candidate_pvalues"][:600]) * (1 + weights.sum(1)[:, None])
        - 1
        - (weights[:, None, :] * lower).sum(2)
    ).ravel()
    solution, _, rank, _ = np.linalg.lstsq(matrix, rhs, rcond=None)
    require(anchor is not None or rank == 240, "unidentified CAL residual system")
    masses = np.rint(solution)
    if anchor is not None:
        q = np.asarray([r["arms"]["general_transfer"]["probability"] for r in sealed[360:600]])
        values = np.where(np.asarray(anchor) == q, p[360:], 1 - p[360:])
        masses = (values == high).astype(float)
    require(
        bool(np.isin(masses, [0, 1]).all() and np.max(np.abs(matrix @ masses - rhs)) <= 1e-10),
        "DS numeric residual reconstruction drift",
    )
    return list(np.where(masses > 0, high, low).tolist())


def dscp(policy: Json, z: Any, index: int, p: float) -> Json:
    """Recompute proximity weights and candidate ranks from numerical CAL operands."""
    closest = min(policy["score_grid"], key=lambda v: abs(v - p))
    p = closest if abs(closest - p) <= 1e-12 else p
    weights = np.exp(-0.5 * np.minimum(np.mean((z[360:600] - z[index]) ** 2, axis=1), 1400))
    if 360 <= index < 600:
        weights[index - 360] = 0.0
    total = float(weights.sum())
    residual = np.asarray(policy["residuals"])
    values = [
        (1 + float(weights[residual >= abs(candidate - p)].sum())) / (1 + total)
        for candidate in [0, 1]
    ]
    return dict(
        pvalues=values,
        prediction_set=[i for i, v in enumerate(values) if v > 0.1],
        effective_size=total**2 / max(float(weights @ weights), 1e-300),
    )


def ebh(values: list[float]) -> list[bool]:
    """Apply e-BH only within the explicitly supplied family."""
    require(bool(values) and all(math.isfinite(v) and v >= 0 for v in values), "invalid e-family")
    legal = [
        v for i, v in enumerate(sorted(values, reverse=True)) if v >= len(values) / (0.05 * (i + 1))
    ]
    cut = legal[-1] if legal else None
    return [cut is not None and v >= cut for v in values]


def window_tail(null: list[float], values: list[float]) -> list[float]:
    """Restore inclusive calibration ties within the fixed score rounding envelope."""
    ordered = sorted(null)
    snapped = []
    for value in values:
        i = bisect_left(ordered, value)
        closest = min(ordered[max(0, i - 1) : i + 1], key=lambda v: abs(v - value))
        snapped.append(closest if abs(closest - value) <= 1e-12 else value)
    return tail(ordered, snapped)


def sources(root: Path) -> Json:
    """Authenticate only public operands and prediction seals, never evaluator links."""
    refs = [reference(root / "results" / name) for name in PINS]
    require(all(r["sha256"] == PINS[Path(r["path"]).name] for r in refs), "upstream hash drift")
    admission, producer = [read(r) for r in refs]
    require(
        admission["label_access_count"]
        == producer["test300_label_access_count"]
        == producer["test300_span_access_count"]
        == 0
        and producer["test300_labels_accessed"] is False
        and producer["cal240_touched_before_pure_cert"] is False,
        "label seal drift",
    )
    links = [
        admission["static_view_reference"],
        admission["token_traces_admitted_reference"],
        producer["fitted_heads_reference"],
        producer["full_prediction_reference"],
        producer["token_prediction_reference"],
        producer["prediction_seal_reference"],
        producer["token_prediction_seal_reference"],
    ]
    features, traces, heads, sealed, tokens, seal, token_seal = [read(r) for r in links]
    require(
        seal["full_item_count"] == 900
        and seal["predictions_per_item"] == 17
        and token_seal["token_head_count"] == 4
        and seal["fitted_heads_reference"] == links[2]
        and seal["full_prediction_reference"] == links[3]
        and token_seal["token_prediction_reference"] == links[4]
        and seal["payload_sha256"] == canonical_hash(sealed["rows"])
        and token_seal["payload_sha256"] == canonical_hash(tokens["rows"]),
        "prediction seal drift",
    )
    require(
        set(heads["heads"]) == set(heads["policies"]) == set(CORE)
        and set(heads["token_heads"]) == set(heads["token_policies"]) == set(TOKENS),
        "head drift",
    )
    rows = [r for role in ROLES for r in features["splits"][role]]
    ids = [(r["item_id"], r["static_role"]) for r in rows]
    require(
        len(ids) == len(set(ids)) == 900
        and [role for _, role in ids] == [ROLES[0]] * 360 + [ROLES[1]] * 240 + [ROLES[2]] * 300
        and all(i.startswith("lettucedetect-tool-output:") for i, _ in ids),
        "population drift",
    )
    for collection in [sealed["rows"], tokens["rows"]]:
        require([(r["item_id"], r["static_role"]) for r in collection] == ids, "seal order drift")
    policies = {}
    anchor = residual_operands(
        rows, sealed["rows"], "general_transfer", heads["policies"]["general_transfer"]["dscp"]
    )
    for arm in CORE:
        progress("numeric_CAL_operands_" + arm)
        policy = heads["policies"][arm]
        policies[arm] = {
            **{m: policy["lane_a"][m]["targets"] for m in METHODS[:3]},
            **{m: policy[m]["targets"] for m in METHODS[3:]},
            "cfc_pac": policy["cfc_pac"]["groups"],
            "dscp": {
                **{k: policy["dscp"][k] for k in ["center", "scale"]},
                "residuals": residual_operands(rows, sealed["rows"], arm, policy["dscp"], anchor),
                "score_grid": [r["arms"][arm]["probability"] for r in sealed["rows"][360:600]],
            },
            "null_scores": null_table(
                [
                    (r["arms"][arm]["probability"], r["arms"][arm]["citeguard_pvalue"])
                    for r in sealed["rows"][360:600]
                ],
                120,
            ),
        }
    token_policies = {}
    for arm in TOKENS:
        policy = heads["token_policies"][arm]
        pairs = [
            (v, p)
            for r in tokens["rows"][360:600]
            for v, p in zip(
                r["arms"][arm]["probability"],
                r["arms"][arm]["pooled_token_pvalues_diagnostic"],
                strict=True,
            )
        ]
        token_policies[arm] = dict(
            null_context_maxima=policy["null_context_maxima"],
            pooled_null=null_table(pairs, policy["faithful_cal_token_count"]),
            window_null=null_table(
                [
                    (w["score"], w["pooled_pvalue"])
                    for r in tokens["rows"][360:600]
                    for w in r["arms"][arm]["windows"]
                ],
                policy["faithful_cal_window_count"],
            ),
        )
    for trace in traces["rows"]:
        trace.update(trace["temporal_features"])
    target = producer["target_model"]
    require(
        target["inference_invoked"] is False
        and target["sha256"]
        == "sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169",
        "model drift",
    )
    return dict(
        input=dict(
            heads=heads["heads"],
            policies=policies,
            rows=[
                {
                    k: r[k]
                    for k in [
                        "item_id",
                        "static_role",
                        "answer_token_count",
                        "answer_length_tertile",
                        "features",
                    ]
                }
                for r in rows
            ],
            traces=[
                {
                    k: t[k]
                    for k in [
                        "item_id",
                        "answer_byte_offsets",
                        *sorted({f for h in heads["token_heads"].values() for f in h["features"]}),
                    ]
                }
                for t in traces["rows"]
            ],
            token_heads=heads["token_heads"],
            token_policies=token_policies,
        ),
        sealed=sealed["rows"],
        token_sealed=tokens["rows"],
        frozen=heads,
        source_references=refs + links,
        target_model=target,
    )


def accept(target: Json, probability: float) -> bool:
    """Honor explicit certification, including uncertified CFC candidate thresholds."""
    cut = target["threshold"]
    require(
        type(target["certified"]) is bool
        and (cut is None or math.isfinite(cut) and -1 <= cut <= 1)
        and (cut is not None or not target["certified"]),
        "invalid certificate",
    )
    return bool(target["certified"] and cut is not None and probability <= cut)


def evaluate(data: Json) -> Json:
    """Score fresh item/token probabilities and apply every frozen certification lane."""
    source = data["input"]
    rows, token_rows = [], []
    x = covariates(source["rows"])
    standardized = {
        a: (x - source["policies"][a]["dscp"]["center"]) / source["policies"][a]["dscp"]["scale"]
        for a in CORE
    }
    for index, (row, trace) in enumerate(zip(source["rows"], source["traces"], strict=True)):
        if index % 100 == 0:
            progress("python_scoring_item_" + str(index))
        require(
            trace["item_id"] == row["item_id"]
            and len(trace["answer_byte_offsets"]) == row["answer_token_count"],
            "token alignment",
        )
        arms = {}
        for arm in CORE:
            head, policy = source["heads"][arm], source["policies"][arm]
            c = head["calibration"]
            require(math.isfinite(c["temperature"]) and c["temperature"] > 0, "invalid temperature")
            raw = (
                float(nonlinear_score(head, [row])[0])
                if head["kind"] in {"kan_tsl_energy", "svgp_kan_energy"}
                else raw_score(head, row)
            )
            p = sigmoid(
                c.get("platt_slope", 1.0) * raw / c["temperature"] + c.get("platt_intercept", 0.0)
            )
            arms[arm] = dict(
                probability=p,
                decision=base.decision(p),
                selective_accept={m: {a: accept(policy[m][a], p) for a in ALPHAS} for m in METHODS},
                cfc_pac_accept=accept(policy["cfc_pac"][row["answer_length_tertile"]], p),
                citeguard_pvalue=tail(policy["null_scores"], [p])[0],
                dscp=dscp(policy["dscp"], standardized[arm], index, p),
            )
        rows.append(dict(item_id=row["item_id"], static_role=row["static_role"], arms=arms))
        token_arms = {}
        for arm in TOKENS:
            h, policy = source["token_heads"][arm], source["token_policies"][arm]
            probability = [
                sigmoid(
                    sum(
                        (trace[f][i] - m) / sd * w
                        for f, m, sd, w in zip(
                            h["features"], h["mean"], h["std"], h["weights"], strict=True
                        )
                    )
                    + h["bias"]
                )
                for i in range(row["answer_token_count"])
            ]
            null = policy["null_context_maxima"]
            windows = [
                dict(
                    start=i,
                    end=min(i + 8, len(probability)),
                    score=sum(probability[i : i + 8]) / len(probability[i : i + 8]),
                )
                for i in range(0, len(probability), 8)
            ]
            for window in windows:
                window["pvalue"] = tail(null, [window["score"]])[0]
                window["start_byte"] = trace["answer_byte_offsets"][window["start"]][0]
                window["end_byte"] = trace["answer_byte_offsets"][window["end"] - 1][1]
                window["pooled_pvalue"] = window_tail(policy["window_null"], [window["score"]])[0]
                window["evalue"] = 0.5 / math.sqrt(window["pooled_pvalue"])
            token_arms[arm] = dict(
                probability=probability,
                pvalues=tail(null, probability),
                pooled_token_pvalues_diagnostic=tail(policy["pooled_null"], probability),
                windows=windows,
            )
        token_rows.append(
            dict(
                item_id=row["item_id"],
                static_role=row["static_role"],
                answer_byte_offsets=trace["answer_byte_offsets"],
                arms=token_arms,
            )
        )
    corrections: Json = {}
    for arm in [*CORE, *TOKENS]:
        families = (
            {"citeguard": [r["arms"][arm]["citeguard_pvalue"] for r in rows[600:]]}
            if arm in CORE
            else {
                "token": [v for r in token_rows[600:] for v in r["arms"][arm]["pvalues"]],
                "window": [
                    w["pvalue"] for r in token_rows[600:] for w in r["arms"][arm]["windows"]
                ],
            }
        )
        corrections[arm] = {
            name + "_" + method: base.bh(values, 0.05 / divisor)
            for name, values in families.items()
            for method, divisor in [
                ("bh", 1.0),
                ("by", sum(1 / i for i in range(1, len(values) + 1))),
            ]
        }
        if arm in TOKENS:
            docs = [r["arms"][arm]["windows"] for r in token_rows]
            pooled = [w["pooled_pvalue"] for windows in docs[600:] for w in windows]
            evalues = [w["evalue"] for windows in docs[600:] for w in windows]
            corrections[arm].update(
                pooled_window_bh=base.bh(pooled, 0.05),
                pooled_window_ebh=ebh(evalues),
                within_document=[
                    dict(
                        bh=base.bh([w["pooled_pvalue"] for w in windows], 0.05),
                        ebh=ebh([w["evalue"] for w in windows]),
                    )
                    for windows in docs
                ],
            )
    return dict(rows=rows, token_rows=token_rows, corrections=corrections)


def numeric_diff(values: list[float], other: list[float]) -> float:
    """Reject shape/nonfinite drift before reducing an absolute score difference."""
    a, b = np.asarray(values, dtype=float), np.asarray(other, dtype=float)
    require(
        bool(
            a.ndim == b.ndim == 1
            and a.shape == b.shape
            and a.size > 0
            and np.isfinite(a).all()
            and np.isfinite(b).all()
            and (a >= 0).all()
            and (a <= 1).all()
            and (b >= 0).all()
            and (b <= 1).all()
        ),
        "invalid probabilities",
    )
    diff = float(np.max(np.abs(a - b)))
    require(diff <= 1e-12, "probability drift")
    return diff


def rank_check(null: list[float], scores: list[float], ranks: list[float]) -> None:
    """Bound rank differences at floating point ties by the score parity envelope."""
    ordered = np.sort(np.asarray(null, dtype=float))
    values, observed = np.asarray(scores, dtype=float), np.asarray(ranks, dtype=float)
    require(
        bool(ordered.size > 0 and np.isfinite(ordered).all() and np.isfinite(values).all()),
        "invalid ranks",
    )
    lower = (1 + len(null) - np.searchsorted(ordered, values + 1e-12)) / (1 + len(null))
    upper = (1 + len(null) - np.searchsorted(ordered, values - 1e-12)) / (1 + len(null))
    require(
        bool(
            observed.shape == values.shape
            and np.isfinite(observed).all()
            and (observed >= lower).all()
            and (observed <= upper).all()
        ),
        "rank outside rounding bounds",
    )


def write_operands(path: Path, value: Json) -> None:
    """Stream large numerical batches so JSON formatting cannot multiply peak memory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, allow_nan=False, sort_keys=True, separators=(",", ":"))
    temporary.replace(path)


def compare(data: Json, python: Json, rust: Json) -> Json:
    """Compare complete populations to independent seals, then reduce nested evidence."""
    source, frozen = data["input"], data["frozen"]
    ids = [(r["item_id"], r["static_role"]) for r in source["rows"]]
    breakdown: Json = {}
    records = []
    for result in [python, rust]:
        for kind in ["rows", "token_rows"]:
            require(
                [(r["item_id"], r["static_role"]) for r in result[kind]] == ids,
                "prediction order drift",
            )
        require(result["corrections"] == python["corrections"], "correction decision drift")
    for arm in [*CORE, *TOKENS]:
        maximum = 0.0
        rank_maximum = 0.0
        ds_maximum = 0.0
        splits = {role: dict(item_count=0, max_abs_score_diff=0.0) for role in ROLES}
        is_token = arm in TOKENS
        policy = source["token_policies" if is_token else "policies"][arm]
        for i, (py, rs, sealed) in enumerate(
            zip(
                python["token_rows" if is_token else "rows"],
                rust["token_rows" if is_token else "rows"],
                data["token_sealed" if is_token else "sealed"],
                strict=True,
            )
        ):
            a, b, c = [r["arms"][arm] for r in [py, rs, sealed]]
            av, bv, cv = [v["probability"] if is_token else [v["probability"]] for v in [a, b, c]]
            diff = max(numeric_diff(av, bv), numeric_diff(av, cv))
            if is_token:
                require(
                    py["answer_byte_offsets"]
                    == rs["answer_byte_offsets"]
                    == sealed["answer_byte_offsets"]
                    == source["traces"][i]["answer_byte_offsets"],
                    "byte offset drift",
                )
                for v in [a, b, c]:
                    rank_check(policy["null_context_maxima"], av, v["pvalues"])
                    rank_check(policy["pooled_null"], av, v["pooled_token_pvalues_diagnostic"])
                    require(
                        [(w["start"], w["end"]) for w in v["windows"]]
                        == [(w["start"], w["end"]) for w in a["windows"]],
                        "window alignment drift",
                    )
                    diff = max(
                        diff,
                        numeric_diff(
                            [w["score"] for w in a["windows"]], [w["score"] for w in v["windows"]]
                        ),
                    )
                    rank_check(
                        policy["null_context_maxima"],
                        [w["score"] for w in a["windows"]],
                        [w["pvalue"] for w in v["windows"]],
                    )
                    rank_check(
                        policy["window_null"],
                        [w["score"] for w in a["windows"]],
                        [w["pooled_pvalue"] for w in v["windows"]],
                    )
                    require(
                        all(
                            w["start_byte"]
                            == source["traces"][i]["answer_byte_offsets"][w["start"]][0]
                            and w["end_byte"]
                            == source["traces"][i]["answer_byte_offsets"][w["end"] - 1][1]
                            and math.isclose(
                                w["evalue"],
                                0.5 / math.sqrt(w["pooled_pvalue"]),
                                rel_tol=0,
                                abs_tol=1e-12,
                            )
                            for w in v["windows"]
                        ),
                        "window byte/evalue drift",
                    )
            else:
                require(
                    a["decision"] == b["decision"]
                    and a["selective_accept"] == b["selective_accept"]
                    and a["cfc_pac_accept"] == b["cfc_pac_accept"]
                    and a["selective_accept"]["fst_cp"] == c["fst_cp_accept"],
                    "item decision drift",
                )
                for v in [a, b, c]:
                    rank_check(policy["null_scores"], av, [v["citeguard_pvalue"]])
                rank_maximum = max(rank_maximum, abs(a["citeguard_pvalue"] - b["citeguard_pvalue"]))
                expected_ds = frozen["policies"][arm]["dscp"]
                for v in [a, b]:
                    ds_maximum = max(
                        ds_maximum,
                        numeric_diff(
                            v["dscp"]["pvalues"], expected_ds["label_candidate_pvalues"][i]
                        ),
                        numeric_diff(a["dscp"]["pvalues"], v["dscp"]["pvalues"]),
                    )
                    require(
                        v["dscp"]["prediction_set"] == expected_ds["prediction_sets"][i]
                        and abs(
                            v["dscp"]["effective_size"]
                            - expected_ds["effective_calibration_sizes"][i]
                        )
                        <= 1e-10,
                        "DS decision drift",
                    )
            maximum = max(maximum, diff)
            split = splits[py["static_role"]]
            split["item_count"] += 1
            split["max_abs_score_diff"] = max(split["max_abs_score_diff"], diff)
        expected = (
            {
                k: v["accepted"]
                for k, v in frozen["token_policies"][arm].items()
                if k
                in {
                    "token_bh",
                    "token_by",
                    "window_bh",
                    "window_by",
                    "pooled_window_bh",
                    "pooled_window_ebh",
                }
            }
            if is_token
            else {
                "citeguard_" + m: frozen["policies"][arm]["citeguard"]["test300_" + m]["accepted"]
                for m in ["bh", "by"]
            }
        )
        if is_token:
            expected["within_document"] = [
                {m: d[m]["accepted"] for m in ["bh", "ebh"]}
                for d in frozen["token_policies"][arm]["within_document"]
            ]
        require(python["corrections"][arm] == expected, "sealed correction drift")
        breakdown[arm] = dict(
            max_abs_score_diff=maximum,
            max_abs_rank_diff=rank_maximum,
            agreement_rate=1.0,
            splits=splits,
        )
        if not is_token:
            breakdown[arm].update(
                max_abs_dscp_pvalue_diff=ds_maximum, dscp_decision_agreement_rate=1.0
            )
    for py, rs, tp, tr in zip(
        python["rows"], rust["rows"], python["token_rows"], rust["token_rows"], strict=True
    ):
        records.append(
            dict(
                item_id=py["item_id"],
                static_role=py["static_role"],
                python=py,
                rust=rs,
                token_python=tp,
                token_rust=tr,
            )
        )
    return dict(
        item_count=900,
        head_count=17,
        token_head_count=4,
        label_access_count=0,
        rust_unsafe_blocks_count=0,
        decision_agreement_rate=1.0,
        parity_breakdown=breakdown,
        max_abs_prob_diff_all_heads=max(breakdown[a]["max_abs_score_diff"] for a in CORE),
        max_abs_token_score_diff=max(breakdown[a]["max_abs_score_diff"] for a in TOKENS),
        rows=[
            dict(head=a, item_count=900, kind="token" if a in TOKENS else "item")
            for a in [*CORE, *TOKENS]
        ],
        per_unit_rows=records,
    )


def measure(data: Json, raw: Path) -> Json:
    """Measure both scorers separately from operand loading and process startup."""
    raw.mkdir(parents=True, exist_ok=True)
    write_operands(raw / "operands.json", data["input"])
    progress("exp9924_python_scoring_before")
    began = time.perf_counter()
    py_rows = evaluate(data)
    python_ms = (time.perf_counter() - began) * 1000
    progress("exp9924_python_scoring_after")
    receipt = command(
        "rust_evaluation",
        [
            str(ROOT / "target/release/contrastive_energy_9924"),
            str(raw / "operands.json"),
            str(raw / "rust_predictions.json"),
        ],
        raw / "logs",
        120,
    )
    require(receipt["passed"], "Rust evaluation failed")
    rust_ms = float(Path(receipt["stderr_reference"]["path"]).read_text().strip().split("=")[-1])
    result = compare(data, py_rows, json.loads((raw / "rust_predictions.json").read_bytes()))
    return dict(
        result,
        python_batch_ms=python_ms,
        rust_batch_ms=rust_ms,
        observed_speedup_ratio=python_ms / rust_ms,
        timing_scope="single CPU scoring batch, excluding JSON IO/process startup; descriptive only",
        current_work_receipts=[
            dict(
                operation="f64_item_token_parity",
                model_loaded=False,
                generated_tokens=0,
                receipt=receipt,
            )
        ],
    )


def protected() -> Json:
    """Authenticate existing references and the operator-owned conductor bytes."""
    return {
        p: sha256_file(ROOT / p)
        for p in [
            "crates/carnot-core/src/bin/contrastive_energy_9911.rs",
            "python/carnot/reporting/readme_rust_parity_9911.py",
            "scripts/experiments/experiment_9911_v836_readme_rust_parity.py",
            "python/carnot/reporting/tool_prospective_energy_9920.py",
            "scripts/research_conductor.py",
            "crates/carnot-core/Cargo.toml",
            "Cargo.toml",
        ]
    }


def rust_coverage(raw: Path) -> Json:
    """Use LLVM counters for this binary only, without rebuilding dependencies."""
    raw.mkdir(parents=True, exist_ok=True)
    receipts = []
    executables = []
    for kind, profile in [("main", "dev"), ("tests", "test")]:
        receipt = command(
            "rust_instrument_" + kind,
            [
                "cargo",
                "rustc",
                "-p",
                "carnot-core",
                "--bin",
                "contrastive_energy_9924",
                "--features",
                "serde_json/float_roundtrip",
                "--profile",
                profile,
                "--message-format=json",
                "--",
                "-Cinstrument-coverage",
                "-Copt-level=0",
            ],
            raw,
            600,
        )
        receipts.append(receipt)
        require(receipt["passed"], "Rust instrumentation failed")
        messages = [
            json.loads(line)
            for line in Path(receipt["stdout_reference"]["path"]).read_text().splitlines()
        ]
        executables.append(next(m["executable"] for m in messages if m.get("executable")))
    data = sources(ROOT)
    write_operands(raw / "operands.json", data["input"])
    for kind, executable, arguments in [
        (
            "main",
            executables[0],
            [str(raw / "operands.json"), str(raw / "predictions.json")],
        ),
        ("tests", executables[1], []),
    ]:
        receipt = command(
            "rust_profile_" + kind,
            [
                "env",
                "LLVM_PROFILE_FILE=" + str(raw / ("profile-" + kind + "-%p.profraw")),
                executable,
                *arguments,
            ],
            raw,
            120,
        )
        receipts.append(receipt)
        require(receipt["passed"], "Rust instrumented execution failed")
    invalid = command(
        "rust_profile_invalid_usage",
        ["env", "LLVM_PROFILE_FILE=" + str(raw / "profile-invalid-%p.profraw"), executables[0]],
        raw,
        120,
    )
    invalid["passed"] = (
        not invalid["passed"] and not invalid["timed_out"] and invalid["exit_code"] != 0
    )
    invalid["expected_nonzero_exit"] = True
    receipts.append(invalid)
    require(invalid["passed"], "invalid CLI did not fail closed")
    merged = raw / "merged.profdata"
    receipt = command(
        "rust_coverage_merge",
        [
            "llvm-profdata",
            "merge",
            "-sparse",
            *[str(p) for p in raw.glob("profile-*.profraw")],
            "-o",
            str(merged),
        ],
        raw,
        120,
    )
    receipts.append(receipt)
    require(receipt["passed"], "Rust coverage merge failed")
    receipt = command(
        "rust_coverage_export",
        [
            "llvm-cov",
            "export",
            executables[0],
            "-object=" + executables[1],
            "-instr-profile=" + str(merged),
            str(ROOT / RUST),
        ],
        raw,
        120,
    )
    receipts.append(receipt)
    require(receipt["passed"], "Rust coverage export failed")
    report = json.loads(Path(receipt["stdout_reference"]["path"]).read_bytes())
    summary = next(
        f["summary"] for f in report["data"][0]["files"] if f["filename"] == str(ROOT / RUST)
    )
    lines, functions = summary["lines"], summary["functions"]
    return dict(
        name="rust_line_coverage",
        passed=lines["count"] > 0 and lines["percent"] == 100.0 and functions["percent"] == 100.0,
        lines=lines,
        functions=functions,
        excluded=0,
        receipts=receipts,
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Only owned code and AST-discovered consumer tests determine qualification."""
    consumers = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in consumers if p.startswith("tests/"))})
    py = str(ROOT / ".venv/bin/python")
    cov_file = raw / "coverage"
    jobs = [
        (
            "owned_pytest",
            [
                "env",
                "COVERAGE_FILE=" + str(cov_file),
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
        ("ruff", [py, "-m", "ruff", "check", *OWNED, *tests]),
        ("format", [py, "-m", "ruff", "format", "--check", *OWNED, *tests]),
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
        ("spec_coverage", [py, "scripts/check_spec_coverage.py", *tests, RUST]),
        ("rustfmt", ["rustfmt", "--check", "--edition", "2021", RUST]),
        (
            "cargo_clippy",
            [
                "env",
                "RUSTC_WORKSPACE_WRAPPER=clippy-driver",
                "cargo",
                "rustc",
                "-p",
                "carnot-core",
                "--bin",
                "contrastive_energy_9924",
                "--features",
                "serde_json/float_roundtrip",
                "--",
                "-D",
                "warnings",
            ],
        ),
        (
            "cargo_test",
            [
                "cargo",
                "test",
                "-p",
                "carnot-core",
                "--bin",
                "contrastive_energy_9924",
                "--features",
                "serde_json/float_roundtrip",
            ],
        ),
        (
            "cargo_build",
            [
                "cargo",
                "build",
                "--release",
                "-p",
                "carnot-core",
                "--bin",
                "contrastive_energy_9924",
                "--features",
                "serde_json/float_roundtrip",
            ],
        ),
    ]
    checks = [command(name, argv, raw / "logs", 600) for name, argv in jobs]
    next(c for c in checks if c["name"] == "cargo_clippy")["scope"] = (
        "clippy-driver -D warnings on the owned binary; full cargo clippy library diagnostics are health only"
    )
    checks.append(unsafe_scan(ROOT / RUST))
    checks.append(rust_coverage(raw / "native_coverage"))
    checks.append(
        dict(
            name="ast_importer_check",
            passed=all(p in tests for p in consumers if p.startswith("tests/")),
            observed=consumers,
            inspection="Python AST import inspection",
        )
    )
    cov = Coverage(data_file=str(cov_file), config_file=False)
    cov.load()
    per_file: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        per_file.append(
            dict(path=path, statements=len(statements), excluded=excluded, missing=missing)
        )
    total = sum(r["statements"] for r in per_file)
    missing_count = sum(len(r["missing"]) for r in per_file)
    excluded_count = sum(len(r["excluded"]) for r in per_file)
    coverage = dict(
        percent_covered=100 * (total - missing_count) / total if total else 0.0,
        missing=missing_count,
        excluded=excluded_count,
        per_file=per_file,
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and missing_count == 0 and excluded_count == 0,
            observed=coverage,
        )
    )
    return checks, coverage


def health_run(raw: Path) -> Json:
    """Historical failures are recorded once and cannot affect a current gate."""
    began = time.monotonic()
    receipts = []
    for name, argv in [
        ("historical_workspace_fmt", ["cargo", "fmt", "--check"]),
        (
            "historical_library_clippy",
            [
                "cargo",
                "clippy",
                "-p",
                "carnot-core",
                "--bin",
                "contrastive_energy_9924",
                "--",
                "-D",
                "warnings",
            ],
        ),
        ("historical_cargo_test", ["cargo", "test"]),
    ]:
        receipts.append(command(name, argv, raw, 30))
    receipt = command(
        "repository_health",
        [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
        raw,
        120,
    )
    receipts.append(receipt)
    details = [
        line
        for checked in receipts
        for key in ["stdout_reference", "stderr_reference"]
        for line in Path(checked[key]["path"]).read_text(errors="replace").splitlines()
        if any(marker in line for marker in ["FAILED", "ERROR", "E   ", "error:", "Diff in"])
    ]
    return dict(
        ran=receipts,
        passed=[r["name"] for r in receipts if r["passed"]],
        failed=[r["name"] for r in receipts if not r["passed"]],
        timeouts=[r["name"] for r in receipts if r["timed_out"]],
        failure_details=details,
        wall_time_s=time.monotonic() - began,
        affects_gate=False,
    )


def readiness(checks: list[Json], coverage: Json) -> int:
    """Absent checks fail; historical results and timing never enter the conjunction."""
    return int(
        len(checks) == len({r["name"] for r in checks})
        and set(REQUIRED) <= {r["name"] for r in checks}
        and all(r["passed"] for r in checks)
        and coverage["percent_covered"] == 100.0
        and coverage["excluded"] == 0
        and coverage["missing"] == 0
    )


def build(
    data: Json,
    result: Json,
    checks: list[Json],
    coverage: Json,
    date: str,
    phases: Json,
    duration: float,
) -> Json:
    """Only complete owned gates and numerical/decision parity support readiness."""
    score = int(
        readiness(checks, coverage)
        and result.get("item_count") == 900
        and result.get("head_count") == 17
        and result.get("token_head_count") == 4
        and result.get("label_access_count") == result.get("rust_unsafe_blocks_count") == 0
        and all(
            math.isfinite(result.get(k, math.inf)) and result[k] <= 1e-12
            for k in ["max_abs_prob_diff_all_heads", "max_abs_token_score_diff"]
        )
        and result.get("decision_agreement_rate") == 1.0
    )
    verdict = "positive" if score else "disqualified"
    return dict(
        result,
        experiment_id=9924,
        task_id="exp9924-tool-rust-parity",
        milestone="2026.12.837",
        run_date=date,
        duration_s=duration,
        gate_policy=POLICY,
        inference_substrate="no_model_load_v837_tool_rust_parity",
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        target_model=data["target_model"],
        generated_tokens=0,
        verifier_is_oracle=False,
        random_seed=9924,
        phase_timings_s=phases,
        phase_timing_basis="disjoint measured monotonic spans from task-local start; no disk mtime",
        runner_identity=dict(
            executable=sys.executable, pid=os.getpid(), cli=CLI, host=os.uname().nodename
        ),
        honest_verdict="complete_" + verdict + "_v837_tool_rust_parity",
        verdict_class=verdict,
        tool_rust_parity_ready_score=score,
        cargo_clippy_passed=any(c["name"] == "cargo_clippy" and c["passed"] for c in checks),
        cargo_test_passed=any(c["name"] == "cargo_test" and c["passed"] for c in checks),
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        health_run=dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
        ),
        methodology="Deterministic CPU float64 replay of all 900 tool-output items, 17 item heads, "
        "Pure-CAL240 SCRC/SAFER/SCoRE, FST-CP, DS-CP, CFC-PAC, CiteGuard BH/BY and e-Closure; "
        "four temporal token heads, token/window scores, pooled and document BH/e-BH and BY. "
        "Omitted numeric DS-CP CAL residual operands are recovered by solving sealed TRAIN/CAL "
        "candidate rank equations using public covariate weights; annotations are never read. "
        "A full-rank CAL residual system resolves shared residual orientation in other heads. "
        "Numerical ranks snap to frozen CAL scores only within the 1e-12 score envelope. "
        "Frozen numerical null multisets are "
        "reconstructed only from sealed CAL240 survival ranks and probabilities when upstream omitted "
        "null arrays. TEST scores/decisions never enter scorer operands. No labels or spans are opened, "
        "no fit or model invocation occurs. Rank ties are bounded by the 1e-12 score envelope; "
        "all final decisions match exactly. Pooled token ranks are diagnostic. Timing is descriptive "
        "and never gates readiness. No efficacy, exchangeability, target certificate or new theorem claim.",
        source_references=data["source_references"],
        code_references=[
            reference(ROOT / p)
            for p in [
                *OWNED,
                TEST,
                RUST,
                "openspec/capabilities/v837-tool-rust-9924/spec.md",
                *protected(),
            ]
        ],
    )


def publish(path: Path, value: Json) -> None:
    """Retain immutable streamed row evidence before atomically sealing the small artifact."""
    if isinstance(value["per_unit_rows"], list):
        directory = Path(value.get("work_directory", path.parent))
        sidecar = directory / "per_unit_rows.pending.json"
        write_operands(
            sidecar,
            dict(
                rows=value["per_unit_rows"],
                gate_policy=POLICY,
                phase_timings_s=dict(value["phase_timings_s"]),
                runner_identity=value["runner_identity"],
            ),
        )
        digest = sha256_file(sidecar)
        retained = directory / ("per_unit_rows-" + digest.removeprefix("sha256:") + ".json")
        sidecar.replace(retained)
        value["per_unit_rows"] = dict(path=str(retained), sha256=digest, row_count=900)
    value.pop("reproducibility_checksum", None)
    value["reproducibility_checksum"] = canonical_hash(value)
    atomic_json(path, value)
    require(path.stat().st_size < 10_000_000, "primary artifact exceeds 10 MB")


def replay(path: Path) -> Json:
    """Authenticate retained bytes and recompute science in a fresh native process."""
    artifact = json.loads(path.read_bytes())
    checksum = artifact.pop("reproducibility_checksum")
    require(checksum == canonical_hash(artifact), "artifact checksum drift")
    for ref in artifact["code_references"] + artifact["source_references"]:
        require(sha256_file(Path(ref["path"])) == ref["sha256"], "replay evidence drift")
    data = sources(ROOT)
    with TemporaryDirectory(prefix="exp9924-cold-") as directory:
        fresh = measure(data, Path(directory))
    for key in [
        "item_count",
        "head_count",
        "token_head_count",
        "label_access_count",
        "rust_unsafe_blocks_count",
        "decision_agreement_rate",
        "parity_breakdown",
        "max_abs_prob_diff_all_heads",
        "max_abs_token_score_diff",
        "rows",
        "per_unit_rows",
    ]:
        actual = read(artifact[key])["rows"] if key == "per_unit_rows" else artifact[key]
        require(actual == fresh[key], "replay scientific drift: " + key)
    expected = build(
        data,
        fresh,
        artifact["gate_check_summary"],
        artifact["owned_statement_coverage"],
        artifact["run_date"],
        artifact["phase_timings_s"],
        artifact["duration_s"],
    )
    for key in [
        "tool_rust_parity_ready_score",
        "verdict_class",
        "honest_verdict",
        "milestone",
        "task_id",
        "experiment_id",
        "gate_policy",
        "MODEL_SPECS",
        "target_model",
    ]:
        require(
            type(artifact[key]) is type(expected[key]) and artifact[key] == expected[key],
            "replay identity/readiness drift: " + key,
        )
    return dict(passed=True, item_count=900, label_access_count=0)


def main(argv: list[str] | None = None) -> int:
    """Gate owned work, record bounded health once, then publish sealed evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261207")
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        progress("cold_replay_before")
        print(json.dumps(replay(args.replay)), flush=True)
        progress("cold_replay_after")
        return 0
    clock = clock_state()
    start_path = ROOT / "results/raw" / NAME / "preparation/task_start.json"
    if start_path.exists():
        start = json.loads(start_path.read_bytes())
        clock.update(
            began=start["start_monotonic"],
            started_at=start["start_utc"],
            started_ns=round(start["start_monotonic"] * 1e9),
        )
    raw = ROOT / "results/raw" / NAME / str(time.time_ns())
    raw.mkdir(parents=True, exist_ok=True)
    atomic_json(raw / "task_clock.json", clock)
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop,), daemon=True)
    thread.start()
    try:
        progress("authentication_before")
        baseline = protected()
        data = sources(ROOT)
        mark(clock, "01_authentication")
        progress("owned_gates_before")
        checks, coverage = qualify(raw)
        mark(clock, "02_owned_gates")
        if not all(c["passed"] for c in checks):
            progress("owned_gate_failed: " + ",".join(c["name"] for c in checks if not c["passed"]))
            return 1
        progress("parity_measurement_before")
        result = measure(data, raw)
        mark(clock, "03_measurement")
        require(clock["boundary"] <= 3300, "measurement safety deadline exceeded")
        checks.append(
            dict(
                name="nonmutation",
                passed=baseline == protected(),
                observed=canonical_hash(baseline),
            )
        )
        candidate = raw / "candidate.json"
        py = str(ROOT / ".venv/bin/python")
        qa = {"cold_replay", "verifier_check", "row_lint"}
        for stage in ["preflight", "qualified"]:
            progress(stage + "_verification_before")
            artifact = build(
                data, result, checks, coverage, args.date, clock["phases"], clock["boundary"]
            )
            artifact["work_directory"] = str(raw)
            publish(candidate, artifact)
            jobs = [
                (
                    "cold_replay",
                    ["env", "--unset=PYTHONPATH", py, str(ROOT / CLI), "--replay", str(candidate)],
                ),
                ("verifier_check", [py, "scripts/adversarial_verify.py", str(candidate), "--json"]),
                (
                    "row_lint",
                    [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
                ),
            ]
            current = []
            for name, command_argv in jobs:
                receipt = command(name, command_argv, raw / "logs" / stage, 300)
                current.append(verifier_check(receipt) if name == "verifier_check" else receipt)
            checks[:] = [r for r in checks if r["name"] not in qa] + current
            progress(stage + "_verification_after")
        mark(clock, "04_current_gates")
        progress("historical_health_before")
        health = health_run(raw / "health")
        mark(clock, "05_historical_health")
        progress("publication_before")
        mark(clock, "06_publication_preparation")
        require(clock["boundary"] <= 4800, "process safety deadline exceeded")
        artifact = build(
            data, result, checks, coverage, args.date, clock["phases"], clock["boundary"]
        )
        artifact.update(
            health_run=health,
            work_directory=str(raw),
            task_started_at=clock["started_at"],
            task_ended_at=clock["ended_at"],
            task_started_monotonic_ns=clock["started_ns"],
            task_ended_monotonic_ns=clock["ended_ns"],
        )
        atomic_json(raw / "task_clock.json", clock)
        output = ROOT / "results" / (NAME + ".json")
        publish(output, artifact)
        progress(
            "published: "
            + str(output)
            + " verdict="
            + artifact["verdict_class"]
            + " item_diff="
            + str(artifact["max_abs_prob_diff_all_heads"])
            + " token_diff="
            + str(artifact["max_abs_token_score_diff"])
            + " owned_coverage="
            + str(coverage["percent_covered"])
        )
        return 0 if artifact["tool_rust_parity_ready_score"] else 1
    finally:
        stop.set()
        thread.join()
