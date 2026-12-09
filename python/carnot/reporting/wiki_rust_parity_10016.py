"""REQ-REPORT-10016-PARITY: independent label-blind Wikipedia native deployment replay.

Frozen calibration diagnostics are replayed, never fitted. Numerical parity does
not establish efficacy or justify a target-domain statistical certificate.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import UTC, datetime
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any

from coverage import Coverage
import numpy as np
from scipy.special import expit

from carnot.reporting.acl_prospective_energy_9987 import (
    portable_features,
    probability,
    raw_score,
)
from carnot.reporting.wiki_prospective_energy_10012 import (
    ARMS,
    TOKEN_FEATURES,
    population,
    smoothed_p,
)
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.readme_rust_parity_9911 import accept, null_table
from carnot.reporting.summ_prospective_energy_9894 import bh
from carnot.reporting.summ_rust_parity_9898 import decision, read, reference, require, unsafe_scan
from carnot.reporting.tool_rust_parity_9924 import covariates
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = 10016, "exp10016-wiki-rust-parity", "2026.12.844"
NAME = "experiment_10016_v844_wiki_rust_parity"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v844_wiki_rust_parity_10016.py"
RUST = "crates/carnot-core/src/bin/contrastive_energy_10016.rs"
SPEC = "openspec/capabilities/v844-wiki-rust-parity-10016/spec.md"
OWNED = ["python/carnot/reporting/wiki_rust_parity_10016.py", CLI]
CORE, TOKENS = ARMS, list(TOKEN_FEATURES)
METHODS = ["SCRC_hoeffding", "SAFER_clopper_pearson", "SCoRE_betting_evalues", "fst_cp", "eclosure"]
ALPHAS, ROLES = ["0.1", "0.2", "0.4"], ["TRAIN360", "CAL240", "TEST300"]
POLICY = "current_milestone_only_v1"
QA = ["cold_replay", "verifier_check", "row_lint"]
REQUIRED = [
    "owned_pytest",
    "ruff",
    "format",
    "mypy",
    "spec",
    "rustfmt",
    "cargo_clippy",
    "cargo_test",
    "cargo_build",
    "zero_unsafe",
    "rust_line_coverage",
    "ast_importers",
    "owned_statement_coverage",
    "nonmutation",
    *QA,
]
PINS = {
    "experiment_10011_v844_wiki_admission.json": "sha256:5cd7f2293a4c50af80dde3e3a426fbbac9da1fbe1b6809a67fab9e4eb31178b1",
    "experiment_10012_v844_wiki_prospective_energy.json": "sha256:95c724e0154111fb98469d5b8e50a9529feb3ccc1a2d8e498dbb9aa4ebd93695",
}
PHASES = [
    "launch",
    "input_load",
    "compute",
    "owned_gates",
    "cold_replay",
    "artifact_gates",
    "health_run",
    "publication",
]


def progress(message: str) -> None:
    """Make every execution boundary visible to the operator."""
    print("[exp10016] " + message, flush=True)


def clock_state(began: float | None = None, started_at: str | None = None) -> Json:
    """Anchor elapsed measurements to runner entry, including heavy imports."""
    return dict(
        began=time.monotonic() if began is None else began,
        started_at=started_at or datetime.now(UTC).isoformat(),
        boundary=0.0,
        phases={},
    )


def mark(clock: Json, phase: str, path: Path) -> None:
    """Append adjacent closed spans; previous phase records cannot be rewritten."""
    end = time.monotonic() - clock["began"]
    require(phase not in clock["phases"] and end >= clock["boundary"], "invalid phase sequence")
    span = dict(start_s=clock["boundary"], end_s=end, duration_s=end - clock["boundary"])
    with path.open("a") as stream:
        stream.write(json.dumps(dict(phase=phase, **span)) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    clock["phases"][phase] = span
    clock["boundary"] = end
    progress(phase + "_after")


def verifier_check(report: Json, timed_out: bool, exit_code: int) -> bool:
    """One clean/info-only predicate applies to every verification receipt."""
    return bool(
        not timed_out
        and report.get("loaded") is True
        and report.get("max_severity", 99) <= 0
        and report.get("warning_count", 1) == report.get("critical_count", 1) == 0
        and all(f.get("severity") == "info" for f in report.get("flags", []))
        and exit_code in (0, 1)
    )


def residual_operands(
    rows: list[Json], sealed: list[Json], arm: str, policy: Json, anchor: list[float] | None
) -> list[float]:
    """Recover CAL numeric residuals from TRAIN/CAL ranks; TEST never participates."""
    z = (covariates(rows[:600]) - policy["center"]) / policy["scale"]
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
    if anchor is None:
        solution, _, rank, _ = np.linalg.lstsq(matrix, rhs, rcond=None)
        require(rank == 240, "unidentified CAL residuals")
        masses = np.rint(solution)
    else:
        q = np.asarray([r["arms"][CORE[0]]["probability"] for r in sealed[360:600]])
        masses = (np.where(np.asarray(anchor) == q, p[360:], 1 - p[360:]) == high).astype(float)
    require(
        bool(np.isin(masses, [0, 1]).all() and np.max(np.abs(matrix @ masses - rhs)) <= 1e-10),
        "CAL residual drift",
    )
    return list(np.where(masses > 0, high, low).tolist())


def sources(root: Path) -> Json:
    """Read authenticated public features and seals without following vault links."""
    refs = [reference(root / "results" / name) for name in PINS]
    require(all(r["sha256"] == PINS[Path(r["path"]).name] for r in refs), "upstream hash drift")
    admitted, frozen = [read(r) for r in refs]
    require(
        admitted["label_access_count"]
        == frozen["test300_label_access_count"]
        == frozen["test300_span_access_count"]
        == 0
        and frozen["test300_labels_accessed"] is False
        and frozen["cal240_touched_before_pure_cert"] is False,
        "label seal drift",
    )
    links = [
        admitted["static_view_reference"],
        admitted["token_trace_view_reference"],
        frozen["fitted_heads_reference"],
        frozen["token_heads_reference"],
        frozen["full_prediction_reference"],
        frozen["token_prediction_reference"],
        frozen["prediction_seal_reference"],
    ]
    static, traces, fitted, tokens, sealed, token_seal, seal = [read(r) for r in links]
    require(
        seal["full_item_count"] == 900
        and seal["predictions_per_item"] == 23
        and seal["token_head_count"] == 3
        and seal["item_payload_sha256"] == canonical_hash(sealed["rows"])
        and seal["token_payload_sha256"] == canonical_hash(token_seal["rows"])
        and all(
            seal[k] == frozen[k]
            for k in [
                "fitted_heads_reference",
                "token_heads_reference",
                "full_prediction_reference",
                "token_prediction_reference",
            ]
        ),
        "prediction seal drift",
    )
    require(
        set(fitted["heads"]) == set(fitted["policies"]) == set(CORE)
        and set(tokens["heads"]) == set(tokens["policies"]) == set(TOKENS),
        "head drift",
    )
    rows = [r for role in ROLES for r in static["splits"][role]["rows"]]
    population(rows)
    cuts = np.quantile([r["answer_token_count"] for r in rows[:360]], [1 / 3, 2 / 3])
    for row, trace, expected, tok in zip(
        rows, traces["rows"], sealed["rows"], token_seal["rows"], strict=True
    ):
        require(
            all(row[k] == trace[k] == expected[k] == tok[k] for k in ["item_id", "static_role"])
            and len(trace["answer_byte_offsets"]) == row["answer_token_count"],
            "alignment drift",
        )
        row["features"].update(
            portable_features(trace),
            cgm_semantic_energy=row["features"]["symmetric_cgm_energy"],
            cgm_prob_control=row["features"]["symmetric_cgm_probability_control"],
        )
        nll = np.asarray(trace["nll_cond_t"])
        trace["input_unpredictability_t"] = (1 - np.exp(-nll)).tolist()
        trace["input_probability_gain_t"] = (np.asarray(trace["nll_uncond_t"]) - nll).tolist()
        row["evidence_length_tertile"] = ["short", "medium", "long"][
            int(np.searchsorted(cuts, row["answer_token_count"], side="right"))
        ]
    policies, token_policies = {}, {}
    anchor = None
    for arm in CORE:
        progress("calibration_operands_" + arm)
        policy = fitted["policies"][arm]
        residuals = residual_operands(rows, sealed["rows"], arm, policy["dscp"], anchor)
        if anchor is None:
            anchor = residuals
        policies[arm] = {
            **{m: policy["lane_a"][m]["targets"] for m in METHODS[:3]},
            **{m: policy[m]["targets"] for m in METHODS[3:]},
            "hgcrc": policy["hgcrc"]["groups"],
            "csa": [
                dict(threshold=t["threshold"], certified=t["crossed"])
                for t in policy["csa"]["grid"]
            ],
            "clift": [
                dict(
                    polarity=t["polarity"],
                    certified=t["chosen"] is not None,
                    threshold=t["polarity"] * t["chosen"]["threshold"]
                    if t["chosen"] is not None
                    else None,
                )
                for t in policy["clift"]["bank"]
            ],
            "dscp": {
                **{k: policy["dscp"][k] for k in ["center", "scale"]},
                "residuals": residuals,
                "score_grid": [r["arms"][arm]["probability"] for r in sealed["rows"][360:600]],
            },
            "null_scores": sorted(
                null_table(
                    [
                        (r["arms"][arm]["probability"], r["arms"][arm]["citeguard_pvalue"])
                        for r in sealed["rows"][360:600]
                    ],
                    120,
                )
            ),
        }
    for arm in TOKENS:
        policy = tokens["policies"][arm]
        pairs = [
            (v, p)
            for r in token_seal["rows"][360:600]
            for v, p in zip(
                r["arms"][arm]["probability"],
                r["arms"][arm]["pooled_token_pvalues_diagnostic"],
                strict=True,
            )
        ]
        token_policies[arm] = dict(
            null_context_maxima=sorted(policy["null_context_maxima"]),
            pooled_null=sorted(null_table(pairs, policy["faithful_cal_token_count"])),
        )
    return dict(
        input=dict(
            experiment_id=EXPERIMENT,
            task_id=TASK,
            milestone=MILESTONE,
            gate_policy=POLICY,
            target_model=frozen["target_model"],
            heads=fitted["heads"],
            policies=policies,
            rows=rows,
            traces=traces["rows"],
            token_heads=tokens["heads"],
            token_policies=token_policies,
        ),
        sealed=sealed["rows"],
        sealed_tokens=token_seal["rows"],
        frozen=fitted,
        frozen_tokens=tokens,
        source_references=refs + links,
        target_model=frozen["target_model"],
    )


def rank_tail(null: list[float], values: list[float]) -> list[float]:
    """Restore numerical ties without merging nearby unequal Wikipedia scores."""
    grid = np.sort(null)
    snapped = []
    for value in values:
        i = int(np.searchsorted(grid, value))
        closest = min(grid[max(0, i - 1) : i + 1], key=lambda v: abs(v - value))
        snapped.append(closest if abs(closest - value) <= 1e-15 else value)
    return list(((1 + len(grid) - np.searchsorted(grid, snapped)) / (1 + len(grid))).tolist())


def evaluate(data: Json) -> Json:
    """Compute Python batches independently and apply every frozen numerical lane."""
    source = data["input"]
    rows = [
        dict(item_id=r["item_id"], static_role=r["static_role"], arms={}) for r in source["rows"]
    ]
    for arm in CORE:
        progress("python_head_" + arm)
        h, policy = source["heads"][arm], source["policies"][arm]
        raw, probabilities = raw_score(h, source["rows"]), probability(h, source["rows"])
        ds = policy["dscp"]
        z = (covariates(source["rows"]) - ds["center"]) / ds["scale"]
        residual = np.asarray(ds["residuals"])
        for i, row in enumerate(source["rows"]):
            p = float(probabilities[i])
            closest = min(ds["score_grid"], key=lambda v: abs(v - p))
            rank_p = closest if abs(closest - p) <= 1e-12 else p
            weights = np.exp(-0.5 * np.minimum(np.mean((z[360:600] - z[i]) ** 2, axis=1), 1400))
            if 360 <= i < 600:
                weights[i - 360] = 0.0
            total = float(weights.sum())
            pv = [
                (1 + float(weights[residual >= abs(candidate - rank_p)].sum())) / (1 + total)
                for candidate in [0, 1]
            ]
            selected = {m: {a: accept(policy[m][a], p) for a in ALPHAS} for m in METHODS}
            rows[i]["arms"][arm] = dict(
                probability=p,
                raw_score=float(raw[i]),
                decision=decision(p),
                selective_accept=selected,
                multialpha_accept=selected["fst_cp"],
                hgcrc_accept=accept(policy["hgcrc"][row["evidence_length_tertile"]], p),
                csa_accept=[accept(t, p) for t in policy["csa"]],
                clift_accept=[accept(t, t["polarity"] * p) for t in policy["clift"]],
                citeguard_pvalue=rank_tail(policy["null_scores"], [p])[0],
                dscp=dict(
                    pvalues=pv,
                    prediction_set=[j for j, v in enumerate(pv) if v > 0.1],
                    effective_size=total**2 / max(float(weights @ weights), 1e-300),
                ),
            )
    token_rows = []
    for i, trace in enumerate(source["traces"]):
        if i % 100 == 0:
            progress(f"python_token_item_{i}")
        arms = {}
        for arm in TOKENS:
            h, policy = source["token_heads"][arm], source["token_policies"][arm]
            x = np.column_stack([trace[f] for f in h["features"]])
            probabilities = list(
                expit(((x - h["mean"]) / h["std"]) @ h["weights"] + h["bias"]).tolist()
            )
            null = policy["null_context_maxima"]
            windows = [
                dict(
                    start=j,
                    end=min(j + 8, len(probabilities)),
                    start_byte=trace["answer_byte_offsets"][j][0],
                    end_byte=trace["answer_byte_offsets"][min(j + 8, len(probabilities)) - 1][1],
                    score=float(np.mean(probabilities[j : j + 8])),
                )
                for j in range(0, len(probabilities), 8)
            ]
            for window in windows:
                window["pvalue"] = rank_tail(null, [window["score"]])[0]
            # Freeze CAL tie membership against cross-language rounding at 1e-15.
            grid = np.asarray(null)
            snapped = []
            for value in probabilities:
                closest = float(grid[np.argmin(abs(grid - value))])
                snapped.append(closest if abs(closest - value) <= 1e-15 else value)
            smooth = smoothed_p(
                null,
                snapped,
                [f"{arm}:{trace['item_id']}:token:{j}" for j in range(len(probabilities))],
            )
            for window in windows:
                value = window["score"]
                closest = float(grid[np.argmin(abs(grid - value))])
                window["smoothed_pvalue"] = smoothed_p(
                    null,
                    [closest if abs(closest - value) <= 1e-15 else value],
                    [f"{arm}:{trace['item_id']}:window:{window['start']}"],
                )[0]
            arms[arm] = dict(
                probability=probabilities,
                smoothed_pvalues=smooth,
                pvalues=rank_tail(null, probabilities),
                pooled_token_pvalues_diagnostic=rank_tail(policy["pooled_null"], probabilities),
                windows=windows,
            )
        token_rows.append(
            dict(
                item_id=trace["item_id"],
                static_role=trace["static_role"],
                answer_byte_offsets=trace["answer_byte_offsets"],
                arms=arms,
            )
        )
    corrections = {}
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
            name + "_" + method: bh(values, 0.05 / divisor)["accepted"]
            for name, values in families.items()
            for method, divisor in [
                ("bh", 1.0),
                ("by", sum(1 / i for i in range(1, len(values) + 1))),
            ]
        }
        if arm in TOKENS:
            conformal: Json = {}
            for name, field in [("discrete", "pvalue"), ("smoothed", "smoothed_pvalue")]:
                token_field = field + "s"
                families = {
                    "token": [v for r in token_rows[600:] for v in r["arms"][arm][token_field]],
                    "window": [
                        w[field] for r in token_rows[600:] for w in r["arms"][arm]["windows"]
                    ],
                }
                conformal[name] = {
                    str(q): {
                        family + "_" + method: bh(values, q / divisor)["accepted"]
                        for family, values in families.items()
                        for method, divisor in [
                            ("bh", 1.0),
                            ("by", sum(1 / j for j in range(1, len(values) + 1))),
                        ]
                    }
                    for q in [0.1, 0.2]
                }
            corrections[arm]["conformal"] = conformal
    return dict(rows=rows, token_rows=token_rows, corrections=corrections)


def numeric_diff(a: Any, b: Any) -> float:
    """Reduce finite aligned numerical arrays; invalid values cannot hide in maxima."""
    left, right = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    require(
        left.shape == right.shape
        and left.size > 0
        and bool(np.isfinite(left).all() and np.isfinite(right).all()),
        "numeric shape/nonfinite drift",
    )
    return float(np.max(np.abs(left - right)))


def compare(data: Json, python: Json, rust: Json) -> Json:
    """Compare both languages, prediction seals and every frozen decision family."""
    ids = [(r["item_id"], r["static_role"]) for r in data["input"]["rows"]]
    breakdown: Json = {}
    for output in [python, rust]:
        for key, arms in [("rows", CORE), ("token_rows", TOKENS)]:
            require(
                [(r["item_id"], r["static_role"]) for r in output[key]] == ids
                and all(set(r["arms"]) == set(arms) for r in output[key]),
                "prediction order/head drift",
            )
        require(output["corrections"] == python["corrections"], "family correction drift")
    for arm in CORE:
        policy = data["frozen"]["policies"][arm]
        splits = {}
        for role in ROLES:
            indices = [i for i, (_, r) in enumerate(ids) if r == role]
            diff, dsmax = 0.0, 0.0
            for i in indices:
                expected = data["sealed"][i]["arms"][arm]
                py = python["rows"][i]["arms"][arm]
                for output in [python, rust]:
                    actual = output["rows"][i]["arms"][arm]
                    diff = max(
                        diff,
                        numeric_diff([actual["probability"]], [expected["probability"]]),
                        numeric_diff([actual["probability"]], [py["probability"]]),
                    )
                    dsmax = max(
                        dsmax,
                        numeric_diff(
                            actual["dscp"]["pvalues"], policy["dscp"]["label_candidate_pvalues"][i]
                        ),
                    )
                    require(
                        diff <= 1e-12
                        and dsmax <= 1e-12
                        and numeric_diff([actual["raw_score"]], [expected["raw_score"]]) <= 1e-9,
                        "item numeric drift",
                    )
                    require(
                        all(
                            actual[k] == py[k]
                            for k in [
                                "decision",
                                "selective_accept",
                                "hgcrc_accept",
                                "csa_accept",
                                "clift_accept",
                                "multialpha_accept",
                            ]
                        )
                        and actual["selective_accept"]["fst_cp"] == expected["fst_cp_accept"]
                        and actual["citeguard_pvalue"] == expected["citeguard_pvalue"]
                        and actual["dscp"]["prediction_set"] == policy["dscp"]["prediction_sets"][i]
                        and numeric_diff(
                            [actual["dscp"]["effective_size"]],
                            [policy["dscp"]["effective_calibration_sizes"][i]],
                        )
                        <= 1e-9,
                        "item decision drift",
                    )
            splits[role] = dict(
                item_count=len(indices),
                max_abs_prob_diff=diff,
                max_abs_dscp_pvalue_diff=dsmax,
                decision_agreement_rate=1.0,
            )
        require(
            python["corrections"][arm]
            == {
                "citeguard_bh": policy["citeguard"]["test300_bh"]["accepted"],
                "citeguard_by": policy["citeguard"]["test300_by"]["accepted"],
            },
            "CiteGuard family drift",
        )
        breakdown[arm] = dict(
            splits=splits,
            max_abs_prob_diff=max(v["max_abs_prob_diff"] for v in splits.values()),
            decision_agreement_rate=1.0,
        )
    token_max = 0.0
    token_breakdown = {}
    for arm in TOKENS:
        diff = 0.0
        smooth_diff = 0.0
        for i, expected in enumerate(data["sealed_tokens"]):
            for output in [python, rust]:
                row = output["token_rows"][i]
                require(
                    row["answer_byte_offsets"] == expected["answer_byte_offsets"], "offset drift"
                )
                actual, seal = row["arms"][arm], expected["arms"][arm]
                diff = max(diff, numeric_diff(actual["probability"], seal["probability"]))
                require(
                    diff <= 1e-12
                    and all(
                        actual[k] == seal[k] for k in ["pvalues", "pooled_token_pvalues_diagnostic"]
                    ),
                    "token rank drift",
                )
                smooth_diff = max(
                    smooth_diff, numeric_diff(actual["smoothed_pvalues"], seal["smoothed_pvalues"])
                )
                require(smooth_diff <= 1e-12, "smoothed token drift")
                require(len(actual["windows"]) == len(seal["windows"]), "window count drift")
                for a, b in zip(actual["windows"], seal["windows"], strict=True):
                    require(
                        all(
                            a[k] == b[k]
                            for k in ["start", "end", "start_byte", "end_byte", "pvalue"]
                        )
                        and numeric_diff([a["score"]], [b["score"]]) <= 1e-12,
                        "span drift",
                    )
                    smooth_diff = max(
                        smooth_diff, numeric_diff([a["smoothed_pvalue"]], [b["smoothed_pvalue"]])
                    )
                    require(smooth_diff <= 1e-12, "smoothed span drift")
        policy = data["frozen_tokens"]["policies"][arm]
        for family in ["discrete", "smoothed"]:
            for q in ["0.1", "0.2"]:
                for kind in ["token_bh", "token_by", "window_bh", "window_by"]:
                    accepted = python["corrections"][arm]["conformal"][family][q][kind]
                    require(
                        [i for i, value in enumerate(accepted) if value]
                        == policy[family][q][kind]["rejected_indices"],
                        "token family drift",
                    )
        token_breakdown[arm] = dict(
            max_abs_diff=diff, max_abs_smoothed_pvalue_diff=smooth_diff, decision_agreement_rate=1.0
        )
        token_max = max(token_max, diff)
    return dict(
        item_count=900,
        head_count=23,
        token_head_count=3,
        label_access_count=0,
        unsafe_block_count=0,
        max_abs_prob_diff_all_heads=max(v["max_abs_prob_diff"] for v in breakdown.values()),
        token_max_abs_diff=token_max,
        decision_agreement_rate=1.0,
        parity_breakdown=dict(item_heads=breakdown, token_heads=token_breakdown),
        rows=[dict(head=a, item_count=900, status="completed") for a in [*CORE, *TOKENS]],
        per_unit_rows=[
            dict(
                item_id=p["item_id"],
                static_role=p["static_role"],
                python=p,
                rust=r,
                python_tokens=pt,
                rust_tokens=rt,
            )
            for p, r, pt, rt in zip(
                python["rows"], rust["rows"], python["token_rows"], rust["token_rows"], strict=True
            )
        ],
    )


def measure(data: Json, raw: Path) -> Json:
    """Measure one batch excluding IO/startup; speedup never enters readiness."""
    atomic_json(raw / "operands.json", data["input"])
    progress("python_batch_before")
    began = time.perf_counter()
    python = evaluate(data)
    python_ms = (time.perf_counter() - began) * 1000
    progress("python_batch_after")
    receipt = command(
        "rust_evaluation",
        [
            str(ROOT / "target/release/contrastive_energy_10016"),
            str(raw / "operands.json"),
            str(raw / "rust_predictions.json"),
        ],
        raw / "logs",
        180,
    )
    require(receipt["passed"], "Rust evaluation failed")
    progress("rust_all_900_items_after")
    rust_ms = float(Path(receipt["stderr_reference"]["path"]).read_text().strip().split("=")[-1])
    result = compare(data, python, json.loads((raw / "rust_predictions.json").read_bytes()))
    progress("float64_parity_at_most_1e-12_verified")
    return dict(
        result,
        python_batch_ms=python_ms,
        rust_batch_ms=rust_ms,
        descriptive_batch_speedup_x=python_ms / rust_ms,
        timing_scope="single CPU float64 batch; excludes IO and process startup; descriptive only",
        current_work_receipts=[
            dict(
                operation="wiki_native_parity",
                model_loaded=False,
                generated_tokens=0,
                receipt=receipt,
            )
        ],
    )


def protected() -> Json:
    """Keep frozen reference implementations and operator control bytes unchanged."""
    return {
        p: sha256_file(ROOT / p)
        for p in [
            "crates/carnot-core/src/bin/contrastive_energy_9991.rs",
            "python/carnot/reporting/acl_rust_parity_9991.py",
            "scripts/experiments/experiment_9991_v842_acl_rust_parity.py",
            "tests/python/test_v842_acl_rust_parity_9991.py",
            "crates/carnot-core/src/bin/contrastive_energy_9962.rs",
            "crates/carnot-core/src/bin/contrastive_energy_9911.rs",
            "python/carnot/reporting/mmlupro_rust_parity_9962.py",
            "python/carnot/reporting/historical_contract_inputs.py",
            "scripts/research_conductor.py",
            "Cargo.toml",
            "crates/carnot-core/Cargo.toml",
        ]
    }


def build(
    data: Json, result: Json, checks: list[Json], coverage: Json, date: str, clock: Json
) -> Json:
    """Readiness depends only on complete owned checks and numerical evidence."""
    names = [c["name"] for c in checks]
    score = int(
        len(names) == len(set(names))
        and set(REQUIRED) <= set(names)
        and all(c["passed"] for c in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("missing") == coverage.get("excluded") == 0
        and result.get("item_count") == 900
        and result.get("head_count") == 23
        and result.get("token_head_count") == 3
        and result.get("label_access_count") == result.get("unsafe_block_count") == 0
        and all(
            math.isfinite(result.get(k, math.inf)) and result[k] <= 1e-12
            for k in ["max_abs_prob_diff_all_heads", "token_max_abs_diff"]
        )
        and result.get("decision_agreement_rate") == 1.0
    )
    verdict = "positive" if score else "disqualified"
    return dict(
        result,
        experiment_id=EXPERIMENT,
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        run_date=date,
        verdict_class=verdict,
        honest_verdict="complete_" + verdict + "_v844_wiki_rust_parity",
        wiki_rust_parity_ready_score=score,
        target_model=data["target_model"],
        MODEL_SPECS=[],
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
        generated_tokens=0,
        random_seed=10016,
        smoothing_random_seed=10012,
        runner_identity=dict(
            executable=sys.executable, pid=os.getpid(), cli=CLI, host=os.uname().nodename
        ),
        duration_s=clock["boundary"],
        phase_timing_basis="runner-entry append-only disjoint closed monotonic spans; publication includes evidence serialization and draft commit; final atomic primary commit excluded; reported measurements never gate",
        phase_timings_s=deepcopy(clock["phases"]),
        task_timestamps=dict(
            started_at_utc=clock["started_at"],
            ended_at_utc=datetime.now(UTC).isoformat(),
            wall_time_s=clock["boundary"],
            started_monotonic_s=clock["began"],
            ended_monotonic_s=clock["began"] + clock["boundary"],
        ),
        task_clock_reference=dict(
            clock="time.monotonic", origin_s=clock["began"], utc_origin=clock["started_at"]
        ),
        health_run=dict(ran=[], passed=[], failed=[], timeouts=[], affects_gate=False),
        owned_statement_coverage=coverage,
        gate_check_summary=deepcopy(checks),
        source_references=data["source_references"],
        code_references=[reference(ROOT / p) for p in [*OWNED, TEST, RUST, SPEC, *protected()]],
        methodology="Independent Python and zero-unsafe pure-Rust float64 replay of 900 Wikipedia items, 23 frozen item heads, three token heads and byte-aligned spans. Apply Pure-CAL240 FST-CP, SCRC, SAFER, SCoRE, CiteGuard Span-FDR BH/BY, HG-CRC, DS-CP, frozen CSA certificates, CLIFT and e-Closure. Smoothed conformal token/window diagnostics use whole tie blocks and SHA256 hypothesis-ID draws with frozen Exp10012 seed 10012; verify discrete/smoothed BH/BY at q=.10/.20. Fixed pseudo-random draws and dependent windows do not establish the paper's randomized FDR guarantee. Recover omitted numerical CAL ranks only from sealed TRAIN/CAL diagnostics. No evaluator annotation access, fitting or model load. Speedup is descriptive. This is deployment parity, not efficacy or target-domain certification.",
    )


def publish(path: Path, value: Json) -> None:
    """Retain bulky evidence with task provenance and authenticate the primary JSON."""
    if isinstance(value["per_unit_rows"], list):
        sidecar = Path(value.get("work_directory", path.parent)) / "per_unit_rows.json"
        keys = [
            "experiment_id",
            "task_id",
            "milestone",
            "gate_policy",
            "target_model",
            "MODEL_SPECS",
            "inference_substrate_class",
            "verifier_is_oracle",
            "runner_identity",
            "phase_timing_basis",
            "phase_timings_s",
            "task_timestamps",
            "task_clock_reference",
        ]
        atomic_json(sidecar, dict({k: value[k] for k in keys}, rows=value["per_unit_rows"]))
        value["per_unit_rows"] = dict(reference(sidecar), row_count=900)
    value.pop("reproducibility_checksum", None)
    value["reproducibility_checksum"] = canonical_hash(value)
    atomic_json(path, value)


def run(name: str, argv: list[str], raw: Path, timeout: float = 600) -> Json:
    """Print flushed boundaries around bounded, heartbeat-enabled child work."""
    progress(name + "_before")
    receipt = command(name, argv, raw, timeout)
    progress(name + "_after passed=" + str(receipt["passed"]))
    return receipt


def rust_coverage(raw: Path) -> Json:
    """Use LLVM counters for this binary only, without rebuilding dependencies."""
    raw.mkdir(parents=True, exist_ok=True)
    receipts = []
    executables = []
    for kind, profile in [("main", "dev"), ("tests", "test")]:
        receipt = run(
            "rust_instrument_" + kind,
            [
                "cargo",
                "rustc",
                "-p",
                "carnot-core",
                "--bin",
                "contrastive_energy_10016",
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
    atomic_json(raw / "operands.json", data["input"])
    for kind, executable, arguments in [
        (
            "main",
            executables[0],
            [str(raw / "operands.json"), str(raw / "predictions.json")],
        ),
        ("tests", executables[1], []),
    ]:
        receipt = run(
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
    invalid = run(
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
    receipt = run(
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
    receipt = run(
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
    """Run only owned checks and AST-discovered tests importing the new module."""
    progress("ast_importers_before")
    consumers = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in consumers if p.startswith("tests/"))})
    progress("ast_importers_after")
    py, cov_file = str(ROOT / ".venv/bin/python"), raw / "coverage"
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
        ("spec", [py, "scripts/check_spec_coverage.py", *tests, RUST]),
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
                "contrastive_energy_10016",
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
                "contrastive_energy_10016",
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
                "contrastive_energy_10016",
                "--features",
                "serde_json/float_roundtrip",
            ],
        ),
    ]
    checks = [run(name, argv, raw / "logs") for name, argv in jobs]
    next(c for c in checks if c["name"] == "cargo_clippy")["scope"] = (
        "clippy-driver -D warnings on owned binary; unchanged library diagnostics are recorded by post-gate package clippy in health_run"
    )
    progress("zero_unsafe_before")
    scan = unsafe_scan(ROOT / RUST)
    progress("zero_unsafe_after passed=" + str(scan["passed"]))
    checks.extend(
        [
            scan,
            rust_coverage(raw / "native_coverage"),
            dict(
                name="ast_importers",
                passed=all(p in tests for p in consumers if p.startswith("tests/")),
                observed=consumers,
                inspection="Python AST import inspection",
            ),
        ]
    )
    progress("owned_statement_coverage_before")
    cov = Coverage(data_file=str(cov_file), config_file=False)
    cov.load()
    per_file: list[Json] = []
    for path in OWNED:
        _, statements, exclusions, misses, _ = cov.analysis2(str(ROOT / path))
        per_file.append(
            dict(path=path, statements=len(statements), excluded=exclusions, missing=misses)
        )
    total = sum(r["statements"] for r in per_file)
    missing, excluded = (
        sum(len(r["missing"]) for r in per_file),
        sum(len(r["excluded"]) for r in per_file),
    )
    coverage = dict(
        percent_covered=100 * (total - missing) / total if total else 0.0,
        missing=missing,
        excluded=excluded,
        per_file=per_file,
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and missing == excluded == 0,
            observed=coverage,
        )
    )
    progress("owned_statement_coverage_after percent=" + str(coverage["percent_covered"]))
    return checks, coverage


def health_run(raw: Path) -> Json:
    """Run the complete historical suite once after gates, bounded to 600 seconds."""
    began = time.monotonic()
    receipts = []
    for name, argv, limit in [
        ("repository_fmt", ["cargo", "fmt", "--check"], 30),
        (
            "repository_clippy",
            [
                "cargo",
                "clippy",
                "-p",
                "carnot-core",
                "--bin",
                "contrastive_energy_10016",
                "--",
                "-D",
                "warnings",
            ],
            30,
        ),
        ("repository_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], 600),
    ]:
        receipts.append(
            run(name, argv, raw, min(limit, max(0.01, 600 - (time.monotonic() - began))))
        )
    details = [
        line
        for receipt in receipts
        for key in ["stdout_reference", "stderr_reference"]
        for line in Path(receipt[key]["path"]).read_text(errors="replace").splitlines()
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


def replay(path: Path) -> Json:
    """Authenticate retained bytes and recompute science in a fresh native process."""
    artifact = json.loads(path.read_bytes())
    checksum = artifact.pop("reproducibility_checksum")
    require(checksum == canonical_hash(artifact), "artifact checksum drift")
    for ref in artifact["code_references"] + artifact["source_references"]:
        require(sha256_file(Path(ref["path"])) == ref["sha256"], "replay evidence drift")
    data = sources(ROOT)
    with TemporaryDirectory(prefix="exp10016-cold-") as directory:
        fresh = measure(data, Path(directory))
    for key in [
        "item_count",
        "head_count",
        "token_head_count",
        "label_access_count",
        "unsafe_block_count",
        "max_abs_prob_diff_all_heads",
        "token_max_abs_diff",
        "decision_agreement_rate",
        "parity_breakdown",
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
        clock_state(),
    )
    for key in [
        "experiment_id",
        "task_id",
        "milestone",
        "gate_policy",
        "random_seed",
        "wiki_rust_parity_ready_score",
        "verdict_class",
        "honest_verdict",
        "target_model",
        "MODEL_SPECS",
    ]:
        require(
            type(artifact[key]) is type(expected[key]) and artifact[key] == expected[key],
            "replay identity/readiness drift: " + key,
        )
    return dict(passed=True, item_count=900, label_access_count=0)


def qa(candidate: Path, raw: Path, names: list[str]) -> list[Json]:
    """Use one verifier predicate and preserve raw diagnostic logs."""
    py = str(ROOT / ".venv/bin/python")
    jobs = dict(
        cold_replay=[
            "env",
            "--unset=PYTHONPATH",
            py,
            "-u",
            str(ROOT / CLI),
            "--replay",
            str(candidate),
        ],
        verifier_check=[py, "scripts/adversarial_verify.py", str(candidate), "--json"],
        row_lint=[py, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
    )
    checks = []
    for name in names:
        receipt = run(name, jobs[name], raw, 360)
        if name == "verifier_check":
            try:
                reports = json.loads(Path(receipt["stdout_reference"]["path"]).read_bytes())[
                    "reports"
                ]
                require(
                    isinstance(reports, list)
                    and len(reports) == 1
                    and isinstance(reports[0], dict),
                    "invalid verifier reports",
                )
                for report in reports:
                    for severity in ["warning", "critical"]:
                        report.setdefault(
                            severity + "_count",
                            sum(f.get("severity") == severity for f in report["flags"]),
                        )
                receipt["passed"] = all(
                    verifier_check(r, receipt["timed_out"], receipt["exit_code"]) for r in reports
                )
                receipt["report"] = reports
            except (ValueError, OSError, KeyError, TypeError):
                receipt["passed"] = False
        checks.append(receipt)
    return checks


def main(argv: list[str] | None = None, clock: Json | None = None) -> int:
    """Run current-work gates, bounded health and final authenticated publication."""
    clock = clock_state() if clock is None else clock
    progress("startup")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261209")
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        print(json.dumps(replay(args.replay)), flush=True)
        return 0
    raw = ROOT / "results/raw" / NAME / str(time.time_ns())
    raw.mkdir(parents=True, exist_ok=True)
    events, candidate = raw / "phase_events.jsonl", raw / "candidate.json"
    mark(clock, "launch", events)
    baseline = protected()
    progress("input_load_before")
    data = sources(ROOT)
    mark(clock, "input_load", events)
    progress("compute_before")
    # Build the production executable before measuring or invoking native tests.
    receipt = run(
        "initial_cargo_build",
        [
            "cargo",
            "build",
            "--release",
            "-p",
            "carnot-core",
            "--bin",
            "contrastive_energy_10016",
            "--features",
            "serde_json/float_roundtrip",
        ],
        raw / "logs",
    )
    require(receipt["passed"], "release build failed")
    result = measure(data, raw)
    mark(clock, "compute", events)
    require(clock["boundary"] <= 3300, "measurement safety deadline")
    progress("owned_gates_before")
    checks, coverage = qualify(raw)
    checks.append(
        dict(name="nonmutation", passed=baseline == protected(), observed=canonical_hash(baseline))
    )
    mark(clock, "owned_gates", events)
    for stage in ["preflight", "qualified"]:
        value = build(data, result, checks, coverage, args.date, clock)
        value["work_directory"] = str(raw)
        publish(candidate, value)
        current = qa(candidate, raw / stage, ["cold_replay"])
        if stage == "preflight":
            mark(clock, "cold_replay", events)
        current += qa(candidate, raw / stage, ["verifier_check", "row_lint"])
        checks = [c for c in checks if c["name"] not in QA] + current
    mark(clock, "artifact_gates", events)
    value = build(data, result, checks, coverage, args.date, clock)
    require(value["wiki_rust_parity_ready_score"] == 1, "owned qualification failed")
    progress("health_run_before")
    health = health_run(raw / "health")
    mark(clock, "health_run", events)
    progress("publication_before")
    value = build(data, result, checks, coverage, args.date, clock)
    value.update(health_run=health, work_directory=str(raw))
    publish(candidate, value)
    mark(clock, "publication", events)
    require(clock["boundary"] <= 4800, "process safety deadline")
    value.update(
        duration_s=clock["boundary"],
        phase_timings_s=deepcopy(clock["phases"]),
        task_timestamps=dict(
            value["task_timestamps"],
            ended_at_utc=datetime.now(UTC).isoformat(),
            wall_time_s=clock["boundary"],
            ended_monotonic_s=clock["began"] + clock["boundary"],
        ),
        phase_events_reference=reference(events),
    )
    publish(ROOT / "results" / (NAME + ".json"), value)
    progress(
        "published verdict="
        + value["verdict_class"]
        + " probability_diff="
        + str(result["max_abs_prob_diff_all_heads"])
        + " coverage="
        + str(coverage["percent_covered"])
    )
    return 0
