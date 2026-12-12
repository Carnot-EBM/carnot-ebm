"""REQ-V852-QA-RUST-1: compare independent Rust and Python science.

Public CAL pair diagnostics supply numerical loss operands. No annotation file
is needed. Deployment parity does not establish efficacy or hardware speedup.
"""

from __future__ import annotations

import argparse
import ast
from copy import deepcopy
from datetime import UTC, datetime
import gc
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any

from coverage import Coverage
import numpy as np
from pygments import lex
from pygments.lexers import RustLexer
from pygments.token import Comment, String

from carnot.reporting.acl_prospective_energy_9987 import probability
from carnot.reporting.ragtruth_qa_admission_10111 import clock_state, read, verifier_check
from carnot.reporting.ragtruth_qa_prospective_energy_10112 import (
    ARMS,
    PRIMARY,
    bcea_actions,
    calibrate,
    population,
    caelum_scores,
    conditional,
    token_calibrate,
    trace_rows,
    compcrc,
    selective_policies,
    entropy_scores,
)
from carnot.reporting.readme_prospective_energy_9907 import token_matrix
from scipy.special import expit
from scipy.optimize import milp, Bounds, LinearConstraint
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file
from carnot.reporting.halueval_admission_9788 import require
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = 10121, "exp10121-ragtruth-qa-rust-parity", "2026.12.852"
NAME = "experiment_10121_v852_ragtruth_qa_rust_parity"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v852_ragtruth_qa_rust_parity_10121.py"
RUST = "crates/carnot-core/src/bin/contrastive_energy_10121.rs"
SPEC = "openspec/capabilities/v852-ragtruth-qa-rust-parity-10121/spec.md"
OWNED = ["python/carnot/reporting/ragtruth_qa_rust_parity_10121.py", CLI]
CORE, ALPHAS = ARMS, ["0.1", "0.2", "0.4"]
POLICY, SEED = "current_milestone_only_v1", 10121
DIFFS = [
    "prob_all_heads_diff",
    "tok_head_diff",
    "rank_gap_diff",
    "compcrc_diff",
    "sc_conformal_diff",
    "scope_diff",
    "sev_ctrc_diff",
    "cfc_pac_diff",
    "caelum_diff",
    "bbcrc_bcea_diff",
    "ecrc_slice_diff",
    "fst_cp_diff",
    "span_fdr_diff",
]
QA = ["verifier_check", "row_lint"]
REQUIRED = [
    "cargo_build",
    "cargo_test",
    "cargo_clippy",
    "rustfmt",
    "safety_scan",
    "zero_tautology",
    "ast_importers",
    "owned_pytest",
    "ruff",
    "format",
    "mypy",
    "spec",
    "owned_statement_coverage",
    "nonmutation",
    "cold_replay",
    *QA,
]
PINS = {
    10111: (
        "results/experiment_10111_v851_ragtruth_qa_admission.json",
        "sha256:435c611c5b5126210522157b00a10a72e3f7c80668757b4e7cea63ac5dd04d33",
    ),
    10112: (
        "results/experiment_10112_v851_ragtruth_qa_prospective_energy.json",
        "sha256:d2392374c3c682080a848c8f468929a05eac2aea85cff600a3e72eacff6f5ee4",
    ),
}

PROTECTED = [
    "crates/carnot-core/src/bin/contrastive_energy_10079.rs",
    "python/carnot/reporting/ai2science_rust_parity_closure_10079.py",
    "tests/python/test_v849_ai2science_rust_parity_closure_10079.py",
    "python/carnot/reporting/ragtruth_qa_prospective_energy_10112.py",
    "crates/carnot-core/src/bin/contrastive_energy_10093.rs",
    "scripts/verdict_row_consistency_lint.py",
    "scripts/adversarial_verify.py",
    *[p for p, _ in PINS.values()],
    "crates/carnot-core/src/bin/contrastive_energy_10072.rs",
    "python/carnot/reporting/ai2science_rust_parity_10072.py",
    "tests/python/test_v848_ai2science_rust_parity_10072.py",
    "crates/carnot-core/src/bin/contrastive_energy_10044.rs",
    "python/carnot/reporting/truthfulqa_rust_parity_10030.py",
    "python/carnot/reporting/codeagent_rust_parity_10044.py",
    "python/carnot/reporting/historical_contract_inputs.py",
    "scripts/research_conductor.py",
    "ops/status.md",
    "ops/changelog.md",
    "_bmad/traceability.md",
    "Cargo.toml",
    "crates/carnot-core/Cargo.toml",
]


def progress(phase: str) -> None:
    """Flush timestamps so the operator can detect a stalled phase."""
    print(f"[exp10121] phase={phase} timestamp={datetime.now(UTC).isoformat()}", flush=True)


def mark(clock: Json, phase: str) -> None:
    """Close adjacent spans so each phase owns its elapsed time."""
    require(phase not in clock["phases"], "duplicate_phase")
    end = time.monotonic() - clock["began"]
    clock["phases"][phase] = dict(
        start_s=clock["boundary"], end_s=end, duration_s=end - clock["boundary"]
    )
    clock["boundary"] = end
    progress(phase + "_after")


def reference(path: Path) -> Json:
    """Bind exact bytes so changed evidence cannot pass authentication."""
    require(
        not any(
            word in part.lower()
            for part in (*path.parts, *path.resolve().parts)
            for word in ["label", "vault", "evaluator"]
        ),
        "private_access_forbidden",
    )
    return dict(path=str(path.resolve()), sha256=sha256_file(path))


def recipes() -> Json:
    """Retain random index recipes, never expected numerical outputs."""
    rng = np.random.default_rng(10112)
    batches = rng.permutation(180).reshape(18, 10)
    bootstrap = rng.integers(0, 10, size=(18, 32, 10))
    weights = rng.dirichlet(np.ones(10), size=18)
    pairs = rng.permutation(180).reshape(90, 2)
    orders = {}
    for n in range(181):
        rng = np.random.default_rng(10112)
        orders[str(n)] = [rng.permutation(n).tolist() for _ in range(20)]
    return dict(
        batches=batches.tolist(),
        bootstrap=bootstrap.tolist(),
        weights=weights.tolist(),
        pairs=pairs.tolist(),
        orders=orders,
        source_seed=10112,
    )


def recover_losses(p: Any, policy: Json, recipe: Json) -> list[int]:
    """Recover unique CAL binary operands from public disjoint pair factors."""
    losses = np.full(180, -1, dtype=int)
    factors = policy["ecrc_and_slice"]["slice"]["paired_factors"]
    for (i, j), factor in zip(recipe["pairs"], factors, strict=True):
        candidates = []
        for left in [0, 1]:
            for right in [0, 1]:
                a, b = np.exp(4 * abs(left - p[i])), np.exp(4 * abs(right - p[j]))
                if abs(2 * a / (a + b) - factor) <= 1e-12:
                    candidates.append((left, right))
        require(len(candidates) == 1, "ambiguous_CAL_operands")
        losses[i], losses[j] = candidates[0]
    require(bool(np.isin(losses, [0, 1]).all()), "missing_CAL_operands")
    return list(losses.tolist())


def recover_severity(rows: list[Json], policies: Json, losses: list[int]) -> list[int]:
    """Recover equivalent CAL severity operands from public tail constraints."""
    progress("severity_operands_before")
    y = np.asarray(losses)
    masks, lower, upper = [], [], []
    for arm in CORE:
        p = np.asarray([r["arms"][arm]["probability"] for r in rows[240:420]])
        for g in policies[arm]["ctrc"]["targets"]["0.1"]["grid"]:
            total = round(36 * g["l_statistic"])
            require(0 <= total <= 72, "invalid_severity_tail")
            mask = (p <= g["threshold"]) & (y == 1)
            count = int(mask.sum())
            twos = total - min(count, 36)
            masks.append(mask.astype(float))
            lower.append(twos)
            upper.append(twos if total < 72 else count)
        weights = np.exp(-4 * p)
        weighted_twos = 2 * policies[arm]["score"]["calibration_weighted_loss_sum"] - float(
            y @ weights
        )
        masks.append(weights * 10000)
        lower.append(weighted_twos * 10000)
        upper.append(weighted_twos * 10000)
    result = milp(
        np.arange(180) / 180,
        integrality=np.ones(180),
        bounds=Bounds(np.zeros(180), y),
        constraints=LinearConstraint(np.asarray(masks), lower, upper),
        options=dict(time_limit=20),
    )
    require(result.success, "severity_constraints_infeasible")
    severity = y + np.rint(result.x).astype(int)
    require(
        bool(np.all(np.asarray(masks) @ (severity - y) >= np.asarray(lower) - 1e-8)),
        "severity_operand_drift",
    )
    progress("severity_operands_after")
    return list(map(int, severity))


def sources(root: Path) -> Json:
    """Read pinned public evidence. Keep evaluator references opaque."""
    progress("input_authentication_before")
    refs = [dict(path=str(root / p), sha256=h) for p, h in PINS.values()]
    admission, frozen = [read(r) for r in refs]
    require(
        admission["experiment_id"] == 10111
        and frozen["experiment_id"] == 10112
        and admission["milestone"] == frozen["milestone"] == "2026.12.851"
        and admission["ragtruth_qa_admission_ready_score"] == 1
        and frozen["ragtruth_qa_static_predictions_ready_score"] == 1
        and frozen["test_label_access_count"] == admission["label_access_count"] == 0
        and frozen["evaluator_vault_opened"] is admission["evaluator_vault_opened"] is False,
        "source_identity_or_custody_drift",
    )
    links = [
        admission["static_view_reference"],
        frozen["fitted_heads_reference"],
        frozen["full_prediction_reference"],
        frozen["prediction_seal_reference"],
    ]
    require(
        links[1]["sha256"]
        == "sha256:edc7b12eae7c16c7ab75c7ed7c759b2df7026c242ea21ff9a898409c6982e8c1",
        "fitted_head_pin_drift",
    )
    static, fitted, predictions, seal = [read(r) for r in links]
    trace_ref = admission["token_view_reference"]
    traces = trace_rows(trace_ref)
    payload = {k: predictions[k] for k in ["rows", "token_rows"]}
    require(
        seal["payload_sha256"] == canonical_hash(payload)
        and seal["fitted_heads_reference"] == links[1]
        and seal["full_prediction_reference"] == links[2]
        and seal["fitted_parameters_sha256"]
        == canonical_hash({k: fitted[k] for k in ["heads", "token_heads", "choices"]})
        and seal["test_evaluation_performed"] is False,
        "prediction_seal_drift",
    )
    rows = [r for role in ["TRAIN240", "CAL180", "TEST180"] for r in static["splits"][role]["rows"]]
    population(rows)
    cuts = np.quantile([r["answer_token_count"] for r in rows[:240]], [1 / 3, 2 / 3])
    for row in rows:
        row["answer_length_tertile"] = ["short", "medium", "long"][
            int(np.searchsorted(cuts, row["answer_token_count"], side="right"))
        ]
    ids = [(r["item_id"], r["static_role"]) for r in rows]
    require(
        all(
            [(r["item_id"], r["static_role"]) for r in bank] == ids
            for bank in [predictions["rows"], predictions["token_rows"], traces]
        )
        and set(fitted["heads"]) == set(fitted["policies"]) == set(CORE)
        and len(fitted["token_heads"]) == 5,
        "alignment_drift",
    )
    recipe = recipes()
    cp = np.asarray([r["arms"][PRIMARY]["probability"] for r in predictions["rows"][240:420]])
    losses = recover_losses(cp, fitted["policies"][PRIMARY], recipe)
    severity = recover_severity(predictions["rows"], fitted["policies"], losses)
    progress("input_authentication_after items=600 annotation_files_opened=0")
    return dict(
        input=dict(
            rows=rows,
            heads=fitted["heads"],
            choices=fitted["choices"],
            token_heads=fitted["token_heads"],
            traces=traces,
            cal_losses=losses,
            cal_severity=severity,
            recipes=recipe,
        ),
        sealed=predictions["rows"],
        sealed_tokens=predictions["token_rows"],
        sealed_policies=fitted["policies"],
        sealed_token_policies=fitted["token_policies"],
        source_references=refs + links + [trace_ref],
        target_model=frozen["target_model"],
    )


def compcrc_view(policy: Json) -> Json:
    """Keep decisions and numerical certificates without language-specific JSON hashes."""
    targets = deepcopy(policy["targets"])
    for target in targets.values():
        target.pop("selected_candidate_sha256")
        target["stages"] = [
            {k: v for k, v in stage.items() if k not in ["name", "loss_scope"]}
            for stage in target["stages"]
        ]
    return dict(targets=targets)


def policy_view(policy: Json) -> Json:
    """Select every numerical lane without copying unrelated citation text."""
    return dict(
        compcrc=compcrc_view(policy["compcrc"]),
        score={
            k: policy["score"][k]
            for k in ["generalized_evalues", "calibration_weighted_loss_sum", "targets"]
        },
        scope=dict(targets=policy["scope"]["targets"]),
        cfc_pac=dict(groups=policy["cfc_pac"]["groups"]),
        caelum=dict(targets=policy["caelum"]["targets"]),
        fst_cp=policy["fst_cp"]["targets"],
        scrc_i={
            k: policy["scrc_i"][k]
            for k in [
                "selection_threshold",
                "selection_rate",
                "coverage_lcb",
                "dkw_half_width",
                "targets",
            ]
        },
        ctrc={k: policy["ctrc"][k] for k in ["tail_level", "dkw_half_width", "targets"]},
        bbcrc={k: policy["bbcrc"][k]["targets"] for k in ["bb_crc", "rbwa_crc"]},
        bcea=dict(residual_quantile=policy["bcea"]["residual_quantile"]),
        ecrc=policy["ecrc_and_slice"]["ecrc"]["targets"],
        slice={
            k: policy["ecrc_and_slice"]["slice"][k]
            for k in ["paired_factors", "paired_final_logwealth", "marginal_evalues"]
        },
    )


def token_view(policies: Json) -> Json:
    """Retain numerical scores and every fixed-family Span-FDR decision."""
    return {
        arm: {
            k: p[k]
            for k in [
                "null_context_count",
                "faithful_cal_token_count",
                "minimum_context_pvalue",
                "null_context_maxima",
                "discrete",
                "smoothed",
                "betting_ebh",
                "test_token_count",
                "test_window_count",
            ]
        }
        for arm, p in policies.items()
    }


def evaluate(data: Json) -> Json:
    """Recompute all frozen heads and policies without labels or fitting."""
    source = data["input"]
    features, y = source["rows"], source["cal_losses"]
    rank = source["token_heads"]["token_rank_gap_attribution"]
    span_scores = np.asarray(
        [
            max(
                expit(
                    ((token_matrix(t, rank["features"]) - rank["mean"]) / rank["std"])
                    @ rank["weights"]
                    + rank["bias"]
                )
            )
            for t in source["traces"]
        ]
    )
    rows = [dict(item_id=r["item_id"], static_role=r["static_role"], arms={}) for r in features]
    diagnostics = {}
    for arm in CORE:
        progress("python_head_" + arm)
        p = probability(source["heads"][arm], features)
        choice = source["choices"][arm]
        policy = calibrate(p[240:420], y, choice["threshold_sequence"], p, source["cal_severity"])
        policy.update(
            selective_policies(
                p[240:420],
                np.asarray(source["cal_severity"]) / 2,
                p,
                choice["scope_thresholds"],
                (p[240:420] >= 0.5) != y,
            )
        )
        policy["compcrc"] = compcrc(
            p[240:420], span_scores[240:420], y, choice["compcrc_candidates"], p, span_scores
        )
        policy["cfc_pac"] = conditional(features[240:420], p[240:420], np.asarray(y), choice)
        cc = choice["caelum"]
        scores = caelum_scores(features, p, cc["weight"])
        lane = calibrate(scores[240:420], y, cc["threshold_sequence"], scores)["fst_cp"]
        policy["caelum"] = dict(targets=lane["targets"])
        view = policy_view(policy)
        view["caelum"] = policy["caelum"]
        diagnostics[arm] = view
        actions = [
            a
            for lo, hi in [(0, 240), (240, 420), (420, 600)]
            for a in bcea_actions(
                p[lo:hi], view["fst_cp"]["0.1"]["threshold"], view["bcea"]["residual_quantile"]
            )
        ]
        lanes = {
            k: view[k] if k in ["fst_cp", "ecrc"] else view[k]["targets"]
            for k in ["fst_cp", "scrc_i", "ctrc", "ecrc"]
        }
        lanes.update(view["bbcrc"])
        for i, row in enumerate(rows):
            accepts = {
                k: bool(v["0.1"]["threshold"] is not None and p[i] <= v["0.1"]["threshold"])
                for k, v in lanes.items()
            }
            cut = policy["cfc_pac"]["groups"][features[i]["answer_length_tertile"]]["threshold"]
            accepts["cfc_pac"] = bool(cut is not None and p[i] <= cut)
            cut = lane["targets"]["0.1"]["threshold"]
            accepts["caelum"] = bool(cut is not None and scores[i] <= cut)
            cut = policy["scope"]["targets"]["0.1"]["threshold"]
            accepts["scope"] = bool(cut is not None and entropy_scores(p[i]) <= cut)
            accepts["compcrc"] = policy["compcrc"]["targets"]["0.1"]["accepts"][i]
            row["arms"][arm] = dict(
                score_generalized_evalue=policy["score"]["generalized_evalues"][i],
                score_test_selected=(
                    i - 420 in policy["score"]["targets"]["0.1"]["test_ebh"]["rejected_indices"]
                )
                if i >= 420
                else None,
                scope_judge_label=int(p[i] >= 0.5),
                probability=float(p[i]),
                bcea=actions[i],
                accepts=accepts,
                caelum_abstention_score=float(scores[i]),
                slice_evalue=view["slice"]["marginal_evalues"][i],
            )
    token_rows = [
        dict(
            item_id=r["item_id"],
            static_role=r["static_role"],
            answer_byte_offsets=t["answer_byte_offsets"],
            arms={},
        )
        for r, t in zip(features, source["traces"], strict=True)
    ]
    for arm, head in source["token_heads"].items():
        progress("python_token_" + arm)
        for row, trace in zip(token_rows, source["traces"], strict=True):
            x = token_matrix(trace, head["features"])
            row["arms"][arm] = dict(
                probability=expit(
                    ((x - head["mean"]) / head["std"]) @ head["weights"] + head["bias"]
                ).tolist()
            )
    token_diagnostics = token_view(token_calibrate(token_rows, np.asarray(y)))
    return dict(
        rows=rows,
        diagnostics=diagnostics,
        token_rows=token_rows,
        token_diagnostics=token_diagnostics,
    )


def tree_diff(left: Any, right: Any) -> float:
    """Require complete structures and exact discrete values before comparing floats."""
    if isinstance(left, dict) and isinstance(right, dict):
        require(left.keys() == right.keys(), "mapping_drift")
        return max((tree_diff(left[k], right[k]) for k in left), default=0.0)
    if isinstance(left, list) and isinstance(right, list):
        require(len(left) == len(right), "array_drift")
        return max((tree_diff(a, b) for a, b in zip(left, right, strict=True)), default=0.0)
    if type(left) is float or type(right) is float:
        require(
            type(left) in (int, float)
            and type(right) in (int, float)
            and math.isfinite(left)
            and math.isfinite(right),
            "nonfinite_or_type_drift",
        )
        return float(abs(left - right))
    require(type(left) is type(right) and left == right, "decision_drift")
    return 0.0


def compare(data: Json, python: Json, rust: Json) -> Json:
    """Compare independent implementations with sealed upstream numerical evidence."""
    ids = [(r["item_id"], r["static_role"]) for r in data["input"]["rows"]]
    for output in [python, rust]:
        require(
            all(
                [(r["item_id"], r["static_role"]) for r in output[k]] == ids
                for k in ["rows", "token_rows"]
            )
            and all(set(r["arms"]) == set(CORE) for r in output["rows"]),
            "prediction_alignment_drift",
        )
    breakdown, maxima = [], dict.fromkeys(DIFFS, 0.0)
    lane_keys = dict(
        fst_cp="fst_cp_diff",
        scrc_i="sc_conformal_diff",
        score="sc_conformal_diff",
        scope="scope_diff",
        compcrc="compcrc_diff",
        ctrc="sev_ctrc_diff",
        bbcrc="bbcrc_bcea_diff",
        bcea="bbcrc_bcea_diff",
        ecrc="ecrc_slice_diff",
        slice="ecrc_slice_diff",
        cfc_pac="cfc_pac_diff",
        caelum="caelum_diff",
    )
    for arm in CORE:
        lane_max = dict.fromkeys(DIFFS, 0.0)
        frozen = policy_view(data["sealed_policies"][arm])
        for output in [python, rust]:
            for lane, key in lane_keys.items():
                lane_max[key] = max(
                    lane_max[key],
                    tree_diff(output["diagnostics"][arm][lane], frozen[lane]),
                    tree_diff(output["diagnostics"][arm][lane], python["diagnostics"][arm][lane]),
                )
            for i, sealed in enumerate(data["sealed"]):
                row = output["rows"][i]["arms"][arm]
                lane_max["prob_all_heads_diff"] = max(
                    lane_max["prob_all_heads_diff"],
                    tree_diff(row, sealed["arms"][arm]),
                    tree_diff(row, python["rows"][i]["arms"][arm]),
                )
        require(
            all(math.isfinite(v) and v <= 1e-12 for v in lane_max.values()), "lane_numeric_drift"
        )
        breakdown.append(
            dict(
                head=arm,
                item_count=600,
                decision_agreement_exact=True,
                status="completed",
                parity_summary=lane_max,
            )
        )
        maxima = {k: max(maxima[k], lane_max[k]) for k in DIFFS}
    for output in [python, rust]:
        maxima["tok_head_diff"] = max(
            maxima["tok_head_diff"],
            tree_diff(output["token_rows"], data["sealed_tokens"]),
            tree_diff(output["token_rows"], python["token_rows"]),
        )
        maxima["span_fdr_diff"] = max(
            maxima["span_fdr_diff"],
            tree_diff(output["token_diagnostics"], token_view(data["sealed_token_policies"])),
            tree_diff(output["token_diagnostics"], python["token_diagnostics"]),
        )
    for output in [python, rust]:
        maxima["rank_gap_diff"] = max(
            maxima["rank_gap_diff"],
            max(
                tree_diff(
                    row["arms"]["token_rank_gap_attribution"],
                    sealed["arms"]["token_rank_gap_attribution"],
                )
                for row, sealed in zip(output["token_rows"], data["sealed_tokens"], strict=True)
            ),
        )
    require(all(math.isfinite(v) and v <= 1e-12 for v in maxima.values()), "token_numeric_drift")
    per_unit = [
        dict(
            item_id=p["item_id"],
            static_role=p["static_role"],
            head_count=29,
            token_head_count=5,
            parity_summary=dict(
                prob_all_heads_diff=tree_diff(p, r),
                tok_head_diff=tree_diff(python["token_rows"][i], rust["token_rows"][i]),
            ),
            decision_agreement_exact=True,
        )
        for i, (p, r) in enumerate(zip(python["rows"], rust["rows"], strict=True))
    ]
    return dict(
        item_count=600,
        head_count=29,
        token_head_count=5,
        unsafe_block_count=0,
        test_label_access_count=0,
        evaluator_vault_opened=False,
        decision_agreement_exact=True,
        parity_summary=maxima,
        max_abs_parity_diff_overall=max(maxima.values()),
        rows=breakdown,
        per_unit_rows=per_unit,
        numerical_diagnostics=dict(
            python=python["diagnostics"],
            rust=rust["diagnostics"],
            python_tokens=python["token_diagnostics"],
            rust_tokens=rust["token_diagnostics"],
        ),
    )


def heartbeat(stop: threading.Event, name: str) -> None:
    """Show child liveness without changing any timing gate."""
    while not stop.wait(45):
        progress(name + "_heartbeat")


def run(name: str, argv: list[str], raw: Path, timeout: float = 600) -> Json:
    """Flush child boundaries and retain heartbeat-enabled process receipts."""
    progress(name + "_before")
    stop = threading.Event()
    worker = threading.Thread(target=heartbeat, args=(stop, name), daemon=True)
    worker.start()
    try:
        receipt = command(name, argv, raw, timeout)
    finally:
        stop.set()
        worker.join()
    progress(name + "_after passed=" + str(receipt["passed"]))
    return receipt


def cargo(action: str, release: bool = False) -> list[str]:
    """Use exact package commands with roundtrip-safe JSON float parsing."""
    return [
        *(["env", "RUSTC_WORKSPACE_WRAPPER=clippy-driver"] if action == "clippy" else []),
        "cargo",
        "rustc" if action == "clippy" else action,
        *(["--release"] if release else []),
        "-p",
        "carnot-core",
        "--bin",
        "contrastive_energy_10121",
        "--features",
        "serde_json/float_roundtrip",
        *(["--", "-D", "warnings"] if action == "clippy" else []),
    ]


def measure(data: Json, raw: Path) -> Json:
    """Run both languages on all rows; startup timing has no gate vote."""
    gc.collect()
    progress("python_batch_before")
    began = time.monotonic()
    python = evaluate(data)
    python_s = time.monotonic() - began
    progress("python_batch_after")
    atomic_json(raw / "operands.json", data["input"])
    receipt = run(
        "native_score",
        [
            str(ROOT / "target/release/contrastive_energy_10121"),
            str(raw / "operands.json"),
            str(raw / "native.json"),
        ],
        raw / "logs",
        180,
    )
    require(receipt["passed"], "native_execution_failed")
    rust = json.loads((raw / "native.json").read_bytes())
    result = compare(data, python, rust)
    del rust
    atomic_json(raw / "python.json", python)
    atomic_json(raw / "diagnostics.json", result.pop("numerical_diagnostics"))
    return dict(
        result,
        python_batch_s=python_s,
        native_process_s=receipt["wall_time_s"],
        timing_scope="CPU replay; native time includes startup and IO; descriptive only",
        prediction_references=dict(
            python=reference(raw / "python.json"), rust=reference(raw / "native.json")
        ),
        numerical_diagnostics=reference(raw / "diagnostics.json"),
        native_receipt=receipt,
    )


def safety_scan(path: Path) -> Json:
    """Strip comments and strings so text examples cannot hide code violations."""
    code = "".join(
        v for t, v in lex(path.read_text(), RustLexer()) if t not in Comment and t not in String
    )
    counts = {
        "unsafe_block_count": len(re.findall(r"\bunsafe\s*\{", code)),
        "panic_operation_count": len(
            re.findall(r"\b(?:unwrap|expect|panic|unreachable|todo|unimplemented)\s*[!(]", code)
        ),
        "index_operation_count": len(re.findall(r"\b(?!in\b)\w+\s*\[", code)),
    }
    return dict(name="safety_scan", passed=not any(counts.values()), **counts)


def tautology_scan(path: Path) -> Json:
    """Reject self-comparisons because they cannot establish independent parity."""
    tree = ast.parse(path.read_text())
    count = sum(
        isinstance(n, ast.Compare) and any(ast.dump(n.left) == ast.dump(v) for v in n.comparators)
        for n in ast.walk(tree)
    )
    return dict(name="zero_tautology", passed=count == 0, count=count)


def build(
    data: Json,
    result: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    date: str,
    clock: Json,
) -> Json:
    """Require every current gate; old health results cannot affect readiness."""
    names = [c["name"] for c in checks]
    score = int(
        len(names) == len(set(names))
        and set(REQUIRED) <= set(names)
        and all(c["passed"] for c in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("missing") == coverage.get("excluded") == 0
        and result.get("item_count") == 600
        and result.get("head_count") == 29
        and result.get("token_head_count") == 5
        and result.get("unsafe_block_count") == result.get("test_label_access_count") == 0
        and result.get("evaluator_vault_opened") is False
        and result.get("decision_agreement_exact") is True
        and set(result.get("parity_summary", {})) == set(DIFFS)
        and all(
            math.isfinite(result["parity_summary"][k]) and 0 <= result["parity_summary"][k] <= 1e-12
            for k in DIFFS
        )
        and result.get("max_abs_parity_diff_overall") == max(result["parity_summary"].values())
    )
    verdict = "positive" if score else "disqualified"
    return dict(
        result,
        rust_binary_reference=reference(ROOT / "target/release/contrastive_energy_10121"),
        experiment_id=EXPERIMENT,
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        run_date=date,
        random_seed=SEED,
        honest_verdict="complete_" + verdict + "_v852_ragtruth_qa_rust_parity",
        verdict_class=verdict,
        ragtruth_qa_rust_parity_ready_score=score,
        kani_discipline_summary=dict(
            unsafe_blocks=0,
            checked_bounds=True,
            finite_guards=True,
            panic_operations=0,
            formal_kani_proof=False,
            reference="https://arxiv.org/abs/2607.01504",
        ),
        descriptive_speedup_summary=dict(
            python_batch_s=result.get("python_batch_s"),
            native_process_s=result.get("native_process_s"),
            timing_is_gate=False,
        ),
        target_model=data["target_model"],
        MODEL_SPECS=[],
        verifier_is_oracle=False,
        inference_substrate="independent_python_and_safe_rust_float64_cpu_replay",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        runner_identity=dict(
            cli=CLI, executable=sys.executable, pid=os.getpid(), host=os.uname().nodename
        ),
        phase_timings_s=deepcopy(clock["phases"]),
        duration_s=clock["boundary"],
        task_timestamps=dict(
            started_at_utc=clock["started_at"],
            ended_at_utc=datetime.now(UTC).isoformat(),
            wall_time_s=clock["boundary"],
        ),
        task_clock_reference=dict(
            clock="time.monotonic", origin_s=clock["began"], utc_origin=clock["started_at"]
        ),
        health_run=health,
        owned_statement_coverage=coverage,
        gate_check_summary=deepcopy(checks),
        source_references=data["source_references"],
        code_references=[reference(ROOT / p) for p in [*OWNED, TEST, SPEC, RUST, *PROTECTED]],
        methodology="All 600 QA items, 29 item heads, and five token heads. Independent native float64 scoring and CAL risk statistics. No fitting, annotation access, model load, efficacy claim, hardware speedup claim, or formal Kani proof.",
    )


def publish(path: Path, value: Json) -> None:
    """Hash the full primary payload before its atomic publication."""
    if "python" in value.get("numerical_diagnostics", {}):
        sidecar = path.with_suffix(".diagnostics.json")
        atomic_json(sidecar, value["numerical_diagnostics"])
        value["numerical_diagnostics"] = reference(sidecar)
    require(len(json.dumps(value, indent=2).encode()) < 10_000_000, "primary_json_size_limit")
    value.pop("reproducibility_checksum", None)
    value["reproducibility_checksum"] = canonical_hash(value)
    atomic_json(path, value)


def replay(path: Path) -> Json:
    """Recompute native science so rehashed summaries cannot replace evidence."""
    from tempfile import TemporaryDirectory

    progress("cold_replay_before")
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        require(checksum == canonical_hash(value), "checksum_drift")
        require(
            value["experiment_id"] == EXPERIMENT
            and value["task_id"] == TASK
            and value["milestone"] == MILESTONE
            and value["random_seed"] == SEED
            and type(value["random_seed"]) is int
            and value["gate_policy"] == POLICY,
            "replay_identity_drift",
        )
        for ref in value["code_references"]:
            require(reference(Path(ref["path"])) == ref, "code_hash_drift")
        data = sources(ROOT)
        require(data["source_references"] == value["source_references"], "source_reference_drift")
        with TemporaryDirectory(prefix="exp10121-replay-") as name:
            result = measure(data, Path(name))
            expected = build(
                data,
                result,
                value["gate_check_summary"],
                value["owned_statement_coverage"],
                value["health_run"],
                value["run_date"],
                clock_state(),
            )
            del data
            for key in [
                "parity_summary",
                "max_abs_parity_diff_overall",
                "item_count",
                "head_count",
                "token_head_count",
                "rows",
                "per_unit_rows",
                "unsafe_block_count",
                "test_label_access_count",
                "evaluator_vault_opened",
                "decision_agreement_exact",
                "ragtruth_qa_rust_parity_ready_score",
                "honest_verdict",
                "verdict_class",
            ]:
                require(
                    tree_diff(expected[key], value[key]) <= 1e-12, "replay_reduction_drift_" + key
                )
            require(
                value["prediction_references"].keys() == result["prediction_references"].keys(),
                "prediction_reference_drift",
            )
            for key, ref in result["prediction_references"].items():
                retained = value["prediction_references"][key]
                require(
                    reference(Path(retained["path"])) == retained
                    and retained["sha256"] == ref["sha256"],
                    "retained_prediction_drift",
                )
            retained = value["numerical_diagnostics"]
            require(
                reference(Path(retained["path"])) == retained
                and retained["sha256"] == result["numerical_diagnostics"]["sha256"],
                "retained_diagnostic_drift",
            )
        progress("cold_replay_after passed=true")
        return dict(
            passed=True,
            item_count=600,
            head_count=29,
            token_head_count=5,
            test_label_access_count=0,
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        progress("cold_replay_after passed=false")
        return dict(passed=False, error=str(error))


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Run only owned files and AST importers; count all owned Python statements."""
    raw.mkdir(parents=True, exist_ok=True)
    progress("AST_importers_before")
    consumers = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in consumers if p.startswith("tests/"))})
    progress("AST_importers_after")
    checks = [dict(name="ast_importers", passed=True, importers=consumers, tested=tests)]
    py = str(ROOT / ".venv/bin/python")
    jobs = [
        ("cargo_build", cargo("build", release=True)),
        ("cargo_test", cargo("test")),
        ("cargo_clippy", cargo("clippy")),
        ("rustfmt", ["rustfmt", "--check", "--edition", "2021", RUST]),
        (
            "owned_pytest",
            [
                "env",
                "COVERAGE_FILE=" + str(raw / "coverage"),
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
    ]
    checks.extend(run(name, argv, raw / "logs", 600) for name, argv in jobs)
    next(c for c in checks if c["name"] == "cargo_clippy")["scope"] = (
        "clippy-driver -D warnings on the owned binary; exact package clippy runs in health_run"
    )
    checks.extend([safety_scan(ROOT / RUST), tautology_scan(ROOT / OWNED[0])])
    cov = Coverage(data_file=str(raw / "coverage"), config_file=False)
    cov.set_option("report:exclude_lines", [])
    cov.load()
    files: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), missing=missing, excluded=excluded)
        )
    total, missing_total = (
        sum(f["statements"] for f in files),
        sum(len(f["missing"]) for f in files),
    )
    coverage = dict(
        percent_covered=100.0 * (total - missing_total) / total if total else 0.0,
        missing=missing_total,
        excluded=sum(len(f["excluded"]) for f in files),
        per_file=files,
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and missing_total == coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    progress("owned_statement_coverage_after percent=" + str(coverage["percent_covered"]))
    return checks, coverage


def qa(candidate: Path, raw: Path) -> list[Json]:
    """Use one severity predicate and retain raw diagnostic reports."""
    py = str(ROOT / ".venv/bin/python")
    checks = []
    for name, argv in [
        ("verifier_check", [py, "scripts/adversarial_verify.py", "--json", str(candidate)]),
        ("row_lint", [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]:
        receipt = run(name, argv, raw, 180)
        if name == "verifier_check":
            try:
                reports = json.loads(Path(receipt["stdout_reference"]["path"]).read_bytes())[
                    "reports"
                ]
                for report in reports:
                    for severity in ["warning", "critical"]:
                        report.setdefault(
                            severity + "_count",
                            sum(f.get("severity") == severity for f in report["flags"]),
                        )
                receipt["verifier_report"] = reports
                receipt["passed"] = bool(reports) and all(
                    verifier_check(r, receipt["timed_out"], receipt["exit_code"]) for r in reports
                )
            except (OSError, ValueError, KeyError, TypeError):
                receipt["passed"] = False
        checks.append(receipt)
    return checks


def main(argv: list[str] | None = None, clock: Json | None = None) -> int:
    """Measure, gate, run bounded health once, and publish complete evidence."""
    clock = clock if clock is not None else clock_state()
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", choices=["20261212"], default="20261212")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--cold-replay", type=Path)
    args = parser.parse_args(argv)
    mark(clock, "launch")
    if args.cold_replay:
        result = replay(args.cold_replay)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    original = {p: sha256_file(ROOT / p) for p in PROTECTED}
    data = sources(ROOT)
    mark(clock, "input_load")
    raw = (args.raw or args.output.parent / "raw" / NAME / str(time.time_ns())).resolve()
    build_receipt = run("cargo_build", cargo("build", release=True), raw / "build", 600)
    require(build_receipt["passed"], "cargo_build_failed")
    result = measure(data, raw)
    require(time.monotonic() - clock["began"] < 3300, "measurement_safety_timeout")
    mark(clock, "compute")
    progress("owned_gates_before")
    checks, coverage = qualify(raw / "checks")
    checks.append(
        dict(
            name="nonmutation",
            passed=original == {p: sha256_file(ROOT / p) for p in PROTECTED},
            hashes=original,
        )
    )
    mark(clock, "owned_gates")
    health: Json = dict(ran=[], failed=[], timeouts=[], affects_gate=False)
    candidate = raw / "candidate.json"
    publish(candidate, build(data, result, checks, coverage, health, args.date, clock))
    checks.append(
        run(
            "cold_replay",
            [
                "env",
                "--unset=PYTHONPATH",
                "--chdir=/tmp",
                str(ROOT / ".venv/bin/python"),
                "-u",
                str(ROOT / CLI),
                "--cold-replay",
                str(candidate),
            ],
            raw / "cold",
            330,
        )
    )
    mark(clock, "cold_replay")
    for stage in ["preflight", "qualified"]:
        publish(candidate, build(data, result, checks, coverage, health, args.date, clock))
        checks[:] = [c for c in checks if c["name"] not in QA] + qa(candidate, raw / stage)
    mark(clock, "artifact_gates")
    progress("health_run_before bounded_seconds=300")
    health = health_run(raw / "health")
    mark(clock, "health_run")
    progress("publication_before")
    mark(clock, "publication")
    value = build(data, result, checks, coverage, health, args.date, clock)
    value["work_directory"] = str(raw)
    publish(args.output, value)
    progress(
        "FINAL verdict=" + value["verdict_class"] + " coverage=" + str(coverage["percent_covered"])
    )
    return int(not value["ragtruth_qa_rust_parity_ready_score"])


def health_run(raw: Path) -> Json:
    """Bound old tests and package diagnostics; retain every observed failure."""
    began = time.monotonic()
    receipts = []
    for name, argv, cap in [
        (
            "package_clippy",
            [
                "cargo",
                "clippy",
                "-p",
                "carnot-core",
                "--bin",
                "contrastive_energy_10121",
                "--",
                "-D",
                "warnings",
            ],
            20,
        ),
        (
            "historical_e2e",
            [
                str(ROOT / ".venv/bin/pytest"),
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
                "tests/python/test_restricted_decision_audit_8210.py",
            ],
            100,
        ),
        ("repository_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], 180),
    ]:
        receipts.append(run(name, argv, raw, min(cap, max(1, 300 - (time.monotonic() - began)))))
    failures = [
        line
        for r in receipts
        for key in ["stdout_reference", "stderr_reference"]
        for line in Path(r[key]["path"]).read_text(errors="replace").splitlines()
        if line.startswith(("FAILED ", "ERROR ", "E ", "error:"))
    ]
    return dict(
        ran=[r["argv"] for r in receipts],
        receipts=receipts,
        passed=[r["name"] for r in receipts if r["passed"]],
        failed=[r["name"] for r in receipts if not r["passed"]],
        timeouts=[r["name"] for r in receipts if r["timed_out"]],
        failure_details=failures,
        cap_s=300,
        wall_time_s=time.monotonic() - began,
        affects_gate=False,
    )
