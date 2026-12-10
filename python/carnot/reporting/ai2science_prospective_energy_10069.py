"""REQ-V848-AI2SCIENCE-STATIC-1: seal ARC decisions before TEST annotation access.

Small CPU heads use frozen logits. Balanced cohort diagnostics do not establish deployment guarantees.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import UTC, datetime
import json
import math
import os
from pathlib import Path
import platform
import sys
import threading
import time
from typing import Any

from coverage import Coverage
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import expit

from carnot.reporting.acl_prospective_energy_9987 import probability, raw_score
from carnot.reporting.ai2science_admission_10068 import clock_state, read, verifier_check
from carnot.reporting.current_work_receipt import canonical_hash
from carnot.reporting.dialogue_prospective_energy_9812 import (
    gp_basis,
    matrix,
    metrics,
    publish,
    rbf_kernel,
    ref,
    spline_basis,
    svgp_objective,
    write,
)
from carnot.reporting.halueval_admission_9788 import require
from carnot.reporting.mmlupro_prospective_energy_9958 import touckan_loss
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.prospective_static_v824 import tsl
from carnot.reporting.qa_prospective_energy_9825 import cp_upper
from carnot.reporting.static_energy_v822 import objective, temperature
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = 10069, "exp10069-ai2science-prospective-energy", "2026.12.848"
NAME = "experiment_10069_v848_ai2science_prospective_energy"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v848_ai2science_prospective_energy_10069.py"
SPEC = "openspec/capabilities/v848-ai2science-prospective-energy-10069/spec.md"
OWNED = ["python/carnot/reporting/ai2science_prospective_energy_10069.py", CLI]
POLICY, SEED = "current_milestone_only_v1", 10069
PRIMARY, CONTROL = "localized_contrastive_energy", "probability_length_rich"
TRAINED = [
    PRIMARY,
    CONTROL,
    "cgm_semantic_energy",
    "cgm_prob_control",
    "touckan_energy",
    "kan_tsl_energy",
    "svgp_kan_energy",
    "combined_rich",
    "legacy_raw_energy",
    "length_only",
]
SOURCES = dict(
    codeagent=10040,
    truthfulqa=10026,
    wiki=10012,
    acl=9987,
    mmlupro=9958,
    nlifever=9933,
    tool=9920,
    readme=9907,
    summ=9894,
    gsmplus=9881,
    prmbench=9868,
    fever=9838,
    qa=9825,
    dialogue=9812,
    general=9799,
)
TRANSFERS = {
    **{d + "_localized_transfer": (d, PRIMARY) for d in SOURCES},
    "acl_touckan_transfer": ("acl", "touckan_energy"),
}
ARMS = [*TRAINED, *TRANSFERS]
ALPHAS = [0.1, 0.2, 0.4]
QA = ["cold_replay", "verifier_check", "row_lint"]
REQUIRED = [
    "ast_importers",
    "owned_pytest",
    "ruff",
    "format",
    "mypy",
    "spec",
    "owned_statement_coverage",
    *QA,
]
PINS = dict(
    admission=(
        "results/experiment_10068_v848_ai2science_admission.json",
        "sha256:8575ff6facb7a29624adf5741b951aa84c9b0e4296bb347fb26124f95a52bdbe",
    ),
    authority=(
        "results/experiment_10062_v848_ai2science_cohort_authority.json",
        "sha256:f04d7fe78f6c3868627f4a03781d383be7036a14b9aa014e5301c33f1ab42510",
    ),
    contract=(
        "results/experiment_10061_v848_contract.json",
        "sha256:981156f9a7ce2cfbe6d44e99138d75393331da567a544c1d8da59fc0df816f1a",
    ),
)


def progress(phase: str) -> None:
    """Flush each phase so long calls stay visible."""
    print(f"[exp10069] phase={phase} timestamp={datetime.now(UTC).isoformat()}", flush=True)


def mark(clock: Json, name: str) -> None:
    """Close each disjoint phase once."""
    require(name not in clock["phases"], "duplicate_phase")
    end = time.monotonic() - clock["began"]
    clock["phases"][name] = dict(
        start_s=clock["boundary"], end_s=end, duration_s=end - clock["boundary"]
    )
    clock["boundary"] = end
    progress(name + "_after")


def heartbeat(stop: Any, clock: Json) -> None:
    """Keep native calls and child waits visible every 45 seconds."""
    while not stop.wait(45):
        progress(f"heartbeat elapsed_s={time.monotonic() - clock['began']:.1f}")


def population(rows: list[Json]) -> None:
    """Keep official source splits and independent questions separate."""
    require(
        len(rows)
        == len({r["item_id"] for r in rows})
        == len({r["question_sha256"] for r in rows})
        == 900
        and [r["selection_order"] for r in rows] == list(range(900))
        and [r["static_role"] for r in rows]
        == ["TRAIN360"] * 360 + ["CAL240"] * 240 + ["TEST300"] * 300,
        "population_drift",
    )


def source(root: Path) -> Json:
    """Authenticate static inputs and every retained head without TEST access."""
    progress("input_authentication_before")
    refs = {k: dict(path=str(root / p), sha256=h) for k, (p, h) in PINS.items()}
    admitted, authority, contract = [read(refs[k]) for k in PINS]
    require(
        all(
            type(v["experiment_id"]) is int
            and v["experiment_id"] == n
            and v["milestone"] == MILESTONE
            for v, n in [(admitted, 10068), (authority, 10062), (contract, 10061)]
        ),
        "source_identity_drift",
    )
    require(
        admitted["ai2science_admission_ready_score"] == contract["contract_ready_score"] == 1
        and admitted["label_access_count"] == 0
        and admitted["evaluator_vault_opened"] is False
        and authority["evaluator_vault_unopened"] is True,
        "admission_not_ready",
    )
    refs.update(
        static=admitted["static_view_reference"],
        roster=authority["public_roster_reference"],
        role_seal=authority["role_seal_reference"],
    )
    static, public, sealed = [read(refs[k]) for k in ["static", "roster", "role_seal"]]
    require(
        sealed["public_roster_reference"] == refs["roster"]
        and sealed["roles_sealed_timestamp_ns"]
        == authority["roles_sealed_timestamp_ns"]
        < authority["label_materialization_timestamp_ns"],
        "role_seal_drift",
    )
    rows = [
        deepcopy(r)
        for role in ["TRAIN360", "CAL240", "TEST300"]
        for r in static["splits"][role]["rows"]
    ]
    population(rows)
    population(public["rows"])
    cuts = np.quantile([r["answer_token_count"] for r in rows[:360]], [1 / 3, 2 / 3])
    for row, pub in zip(rows, public["rows"], strict=True):
        require(
            all(
                row[k] == pub[k]
                for k in [
                    "item_id",
                    "static_role",
                    "selection_order",
                    "question_sha256",
                    "answer_token_count",
                ]
            )
            and pub["source_split"]
            == (
                "train"
                if row["selection_order"] < 360
                else "validation"
                if row["selection_order"] < 600
                else "test"
            )
            and all(np.isfinite(v).all() for v in row["features"].values()),
            "alignment_drift",
        )
        row.update({k: pub[k] for k in ["source_split", "source_row_id", "answer", "question"]})
        row["answer_length_tertile"] = ["short", "medium", "long"][
            int(np.searchsorted(cuts, row["answer_token_count"], side="right"))
        ]
    frozen = {}
    for domain, number in SOURCES.items():
        refs[domain + "_authority"] = contract[f"retained_exp{number}_reference"]
        prior = read(refs[domain + "_authority"])
        require(
            type(prior["experiment_id"]) is int
            and prior["experiment_id"] == number
            and prior["verdict_class"] == "positive",
            "retained_authority_drift",
        )
        refs[domain] = prior["fitted_heads_reference"]
        frozen[domain] = read(refs[domain])["heads"]
        progress("authority_authenticated_" + domain)
    progress("input_authentication_after")
    return dict(
        root=str(root),
        rows=rows,
        sources=refs,
        frozen_heads=frozen,
        target_model=admitted["target_model"],
        vault=dict(
            sources={k: authority["source_references"][k] for k in ["train", "validation"]},
            authorized_rows=rows[:600],
        ),
        evaluator_vault_reference=authority["evaluator_vault_reference"],
    )


def authorized_annotations(rows: list[Json], vault: Json) -> Any:
    """Select official TRAIN or CAL Arrow rows before decoding answer keys."""
    require(
        bool(rows)
        and len({r["static_role"] for r in rows}) == 1
        and len({r["item_id"] for r in rows}) == len(rows)
        and all(
            (
                r["static_role"] == "TRAIN360"
                and r["source_split"] == "train"
                and 0 <= r["selection_order"] < 360
            )
            or (
                r["static_role"] == "CAL240"
                and r["source_split"] == "validation"
                and 360 <= r["selection_order"] < 600
            )
            for r in rows
        ),
        "annotation_role_forbidden",
    )
    allowed = {r["item_id"]: r for r in vault["authorized_rows"]}
    require(all(r == allowed.get(r["item_id"]) for r in rows), "annotation_authorization")
    receipt = vault["sources"][rows[0]["source_split"]]
    path = Path(receipt["path"])
    require(ref(path) == receipt, "annotation_source_hash_drift")
    reader: Any = pq.read_table
    table = reader(path, columns=["id", "question", "choices", "answerKey"])
    compute: Any = pc
    selected = table.filter(
        compute.is_in(table.column("id"), value_set=pa.array([r["source_row_id"] for r in rows]))
    ).to_pylist()
    lookup = {r["id"]: r for r in selected}
    labels = []
    for row in rows:
        raw = lookup[row["source_row_id"]]
        choices = raw["choices"]
        require(
            raw["question"] == row["question"]
            and row["answer"] in choices["text"]
            and raw["answerKey"] in choices["label"],
            "annotation_identity_drift",
        )
        correct = choices["text"][choices["label"].index(raw["answerKey"])]
        labels.append(int(row["answer"] != correct))
    return np.asarray(labels, dtype=int)


def train(arm: str, rows: list[Json], y: Any, primary: Json) -> Json:
    """Fit every transform on this TRAIN fold; paired CGM arms share the learner."""
    require(
        arm in TRAINED
        and bool(rows)
        and all(r["static_role"] == "TRAIN360" and r["selection_order"] < 360 for r in rows)
        and np.asarray(y).shape == (len(rows),)
        and np.isin(y, [0, 1]).all(),
        "train_only_required",
    )
    groups = (
        [PRIMARY, CONTROL]
        if arm == "combined_rich"
        else [
            "raw_energy"
            if arm == "legacy_raw_energy"
            else CONTROL
            if arm in [CONTROL, "length_only"]
            else arm
            if arm.startswith("cgm_")
            else PRIMARY
        ]
    )
    groups = [
        {
            "cgm_semantic_energy": "symmetric_cgm_energy",
            "cgm_prob_control": "symmetric_cgm_probability_control",
        }.get(g, g)
        for g in groups
    ]
    x = matrix(rows, groups, arm == "combined_rich")
    if arm == "length_only":
        x = x[:, :1]
    mean, std = x.mean(0), x.std(0)
    std[std == 0] = 1.0
    z = (x - mean) / std
    phi = np.column_stack((np.ones(len(rows)), z))
    head: Json = dict(
        kind="length_only" if arm == "length_only" else "linear",
        feature_groups=groups,
        drop_shared_length=arm == "combined_rich",
        mean=mean.tolist(),
        std=std.tolist(),
    )
    fun: Any = objective
    args: tuple[Any, ...] = (phi, y)
    initial = np.zeros(phi.shape[1])
    bounds: Any = None
    if arm == "touckan_energy":
        head.update(
            kind=arm,
            citation="https://arxiv.org/abs/2610.29909",
            adaptation="Learned tanh branches and degree-three Chebyshev outer binary energy; no moment inference claim",
        )
        initial = np.r_[
            np.random.default_rng(SEED).normal(0, 0.5, size=x.shape[1] * 3), np.zeros(10)
        ]
        fun, args = touckan_loss, (z, y)
    elif arm == "kan_tsl_energy":
        scalar = raw_score(primary, rows)
        center, scale = float(scalar.mean()), float(scalar.std()) or 1.0
        knots = np.r_[np.repeat(-3.0, 3), np.linspace(-3.0, 3.0, 9), np.repeat(3.0, 3)]
        phi = spline_basis((scalar - center) / scale, knots)
        head = dict(
            kind=arm,
            input_head=deepcopy(primary),
            center=center,
            scale=scale,
            knots=knots.tolist(),
            adaptation="Single cubic spline binary energy gap with joint temperature loss",
        )
        initial = np.zeros(phi.shape[1] + 1)
        bounds = [(None, None)] * phi.shape[1] + [(math.log(0.5), math.log(4.0))]
        fun, args = tsl, (phi, y)
    elif arm == "svgp_kan_energy":
        indices = np.linspace(0, len(rows) - 1, 16, dtype=int)
        inducing = z[indices]
        lower = np.linalg.cholesky(rbf_kernel(inducing, inducing) + 1e-6 * np.eye(16))
        head.update(
            kind=arm,
            inducing_points=inducing.tolist(),
            cholesky=lower.tolist(),
            inducing_item_ids=[rows[i]["item_id"] for i in indices],
            adaptation="Additive sparse variational GP Bernoulli loss and KL",
        )
        phi, residual = gp_basis(head, rows)
        initial = np.zeros(33)
        bounds = [(None, None)] * 17 + [(-10.0, 2.0)] * 16
        fun, args = svgp_objective, (phi, residual, y)
    result = minimize(
        fun,
        initial,
        args=args,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options=dict(maxiter=2000, gtol=1e-7, ftol=1e-12),
    )
    require(
        result.success and np.isfinite(result.x).all() and np.isfinite(result.fun),
        "nonconvergence:" + arm,
    )
    if arm == "touckan_energy":
        head.update(
            scales=result.x[:-10].reshape(x.shape[1], 3).tolist(),
            coefficients=result.x[-10:].tolist(),
        )
    elif arm == "kan_tsl_energy":
        head.update(
            coefficients=result.x[:-1].tolist(), training_temperature=float(np.exp(result.x[-1]))
        )
    elif arm == "svgp_kan_energy":
        head.update(
            bias=float(result.x[0]),
            variational_mean=result.x[1:17].tolist(),
            variational_log_variance=result.x[17:].tolist(),
        )
    else:
        head.update(weights=result.x[1:].tolist(), bias=float(result.x[0]))
    head.update(
        fit_role="TRAIN360",
        fit_item_ids=[r["item_id"] for r in rows],
        training_support=len(rows),
        optimizer_success=True,
        optimizer_loss=float(result.fun),
        iterations=int(result.nit),
    )
    return head


def pure_fit(rows: list[Json], y: Any, frozen: Json, clock: Json) -> tuple[Json, Json]:
    """Choose temperatures and ordered candidate cuts using TRAIN360 alone."""
    require(
        len(rows) == 360 and all(r["static_role"] == "TRAIN360" for r in rows), "pure_train_only"
    )
    folds = np.empty(360, dtype=int)
    counts: dict[tuple[int, str], int] = {}
    for i, row in enumerate(rows):
        key = int(y[i]), row["answer_length_tertile"]
        counts[key] = counts.get(key, 0) + 1
        folds[i] = (counts[key] - 1) % 5
    oof = {a: np.empty(360) for a in TRAINED}
    fold_rows = []
    for fold in range(5):
        progress(f"OOF_fold_{fold}_before")
        ti, vi = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        tr, vr = [rows[i] for i in ti], [rows[i] for i in vi]
        local: Json = {}
        for arm in TRAINED:
            progress(f"OOF_fold_{fold}_arm_{arm}_before")
            local[arm] = train(arm, tr, y[ti], local.get(PRIMARY, {}))
            oof[arm][vi] = raw_score(local[arm], vr)
        fold_rows.append(dict(train_indices=ti.tolist(), validation_indices=vi.tolist()))
        progress(f"OOF_fold_{fold}_after")
    heads: Json = {}
    choices: Json = {}
    for arm in TRAINED:
        progress("in_domain_fit_before_" + arm)
        chosen, losses = temperature(oof[arm], y)
        head = train(arm, rows, y, heads.get(PRIMARY, {}))
        head["calibration"] = dict(temperature=chosen, calibration_role="TRAIN360_OOF5")
        p = expit(oof[arm] / chosen)
        heads[arm] = head
        choices[arm] = dict(
            temperature=chosen,
            temperature_logloss=losses,
            oof_raw_logits=oof[arm].tolist(),
            threshold_sequence=np.unique(np.quantile(p, np.arange(4, 19) / 20)).tolist(),
        )
    progress("in_domain_fitting_after")
    progress("10_head_TRAIN360_fit_after")
    progress("15_authority_zero_shot_scoring_before")
    for arm, (domain, name) in TRANSFERS.items():
        heads[arm] = deepcopy(frozen[domain][name])
        p = probability(heads[arm], rows)
        choices[arm] = dict(
            zero_refitting=True,
            calibration_source="unchanged retained source",
            threshold_sequence=np.unique(np.quantile(p, np.arange(4, 19) / 20)).tolist(),
        )
        progress("transfer_scored_" + arm)
    for choice in choices.values():
        choice.update(folds=fold_rows, selection_role="TRAIN360 only", cal240_access=False)
    progress("15_authority_zero_shot_scoring_after heads=16")
    return heads, choices


def tail_statistic(losses: Any, tau: float) -> float:
    """Integrate the upper-tail empirical quantile with exact interval weights."""
    ordered = np.sort(np.asarray(losses, dtype=float))
    require(len(ordered) > 0 and 0 <= tau < 1, "invalid_tail")
    edges = np.maximum(np.arange(len(ordered) + 1) / len(ordered) - tau, 0) / (1 - tau)
    return float(ordered @ np.diff(edges))


def prefix(rows: list[Json], alpha: float, field: str, minimum: int = 0) -> Json:
    """Stop the fixed sequence at its first failed candidate."""
    threshold = None
    for row in rows:
        if row["accepted_count"] < minimum or row[field] is None or row[field] > alpha:
            break
        threshold = row["threshold"]
    return dict(threshold=threshold, grid=rows, fixed_sequence=True)


def betting(scores: Any, labels: Any, alpha: float) -> Json:
    """Use predictable bounded bets in 22 fixed score and random orders."""
    p, y = np.asarray(scores), np.asarray(labels)
    rng = np.random.default_rng(SEED)
    orders = [np.argsort(p, kind="stable"), np.argsort(-p, kind="stable")]
    orders += [rng.permutation(len(y)) for _ in range(20)]
    ordered = np.asarray([y[o] for o in orders])
    prior = (np.cumsum(ordered, axis=1) - ordered) / np.maximum(np.arange(len(y)), 1)
    stakes = np.clip((alpha - prior) / (alpha * (1 - alpha)), 0, 0.5)
    stakes[:, :1] = 0.0
    wealth = np.log1p(stakes * (alpha - ordered)).sum(axis=1)
    return dict(
        final_logwealths=wealth.tolist(),
        minimum_final_logwealth=float(wealth.min()),
        passed=bool(wealth.min() >= math.log(20)),
        maximum_bet=0.5,
        initial_bet=0.0,
        orderings=22,
    )


def bcea_actions(p: Any, threshold: float | None, residual_cut: float) -> list[Json]:
    """Request evidence for at most twenty percent of unresolved items."""
    p = np.asarray(p, dtype=float)
    accepted = p <= threshold if threshold is not None else np.zeros(len(p), dtype=bool)
    unresolved = np.flatnonzero(~accepted)
    order = unresolved[np.argsort(np.abs(p[unresolved] - 0.5), kind="stable")]
    requests = set(order[: len(p) // 5].tolist())
    return [
        dict(
            action="accept" if accepted[i] else "escalate_evidence" if i in requests else "abstain",
            confidence=float(1 - score),
            lower=float(max(0, score - residual_cut)),
            upper=float(min(1, score + residual_cut)),
            evidence_acquired=False,
        )
        for i, score in enumerate(p)
    ]


def calibrate(p: Any, y: Any, cuts: list[float], all_p: Any) -> Json:
    """Freeze CAL-only risk lanes and retain each lane's loss scope."""
    p, y, all_p = np.asarray(p), np.asarray(y), np.asarray(all_p)
    require(
        p.shape == y.shape == (240,)
        and np.isfinite(p).all()
        and np.isin(y, [0, 1]).all()
        and ((p >= 0) & (p <= 1)).all()
        and bool(cuts)
        and cuts == sorted(set(cuts))
        and all(0 <= c <= 1 for c in cuts),
        "invalid_calibration",
    )
    n, delta, tau = 240, 0.05, 0.8
    epsilon = math.sqrt(math.log(2 / delta) / (2 * n))
    stage_cut = float(np.quantile(p, 0.8, method="higher"))
    stage = p <= stage_cut
    rate = float(stage.mean())
    lower = max(0.0, rate - epsilon)
    rng = np.random.default_rng(SEED)
    batches = rng.permutation(n).reshape(24, 10)
    bootstrap = rng.integers(0, 10, size=(24, 32, 10))
    weights = rng.dirichlet(np.ones(10), size=24)
    result: Json = {
        lane: dict(targets={}, calibration_role="CAL240", target_certificate_claimed=False)
        for lane in ["fst_cp", "scrc_i", "ctrc", "ecrc"]
    }
    result["scrc_i"].update(
        selection_threshold=stage_cut,
        selection_rate=rate,
        coverage_lcb=lower,
        dkw_half_width=epsilon,
        citation="https://arxiv.org/abs/2512.12844",
        risk_scope="Augmented error per stage-one selected item; final accepted risk is separate",
    )
    result["ctrc"].update(
        tail_level=tau,
        dkw_half_width=epsilon,
        citation="https://arxiv.org/abs/2502.20285",
        risk_scope="Unconditional error with zero loss on abstention",
    )
    result["bbcrc"] = dict(
        batch_count=24,
        batch_size=10,
        bootstrap_replicates=32,
        batch_indices=batches.tolist(),
        rbwa_weights=weights.tolist(),
        random_seed=SEED,
        bootstrap_indices_checksum=canonical_hash(bootstrap.tolist()),
        bb_crc=dict(targets={}),
        rbwa_crc=dict(targets={}),
        citation="https://arxiv.org/abs/2509.23007",
        target_certificate_claimed=False,
        risk_scope="Unconditional error with zero loss on abstention",
    )
    for alpha in ALPHAS:
        grids: Json = {k: [] for k in ["fst_cp", "scrc_i", "ctrc", "bb_crc", "rbwa_crc", "ecrc"]}
        for cut in cuts:
            accepted = p <= cut
            count, errors = int(accepted.sum()), int(y[accepted].sum())
            base = dict(threshold=cut, accepted_count=count, errors=errors)
            losses = y * accepted
            empirical_tail = tail_statistic(losses, tau)
            batch_losses = losses[batches]
            boot = np.take_along_axis(batch_losses[:, None, :], bootstrap, axis=2).mean(axis=(1, 2))
            weighted = (batch_losses * weights).sum(axis=1)
            grids["fst_cp"].append(dict(base, cp_upper=cp_upper(errors, count, delta)))
            if cut <= stage_cut:
                grids["scrc_i"].append(
                    dict(
                        base,
                        upper=(int((losses * stage).sum()) + 1) / ((n + 1) * lower)
                        if lower
                        else 1.0,
                    )
                )
            grids["ctrc"].append(
                dict(
                    base,
                    l_statistic=empirical_tail,
                    upper=min(1.0, empirical_tail + epsilon / (1 - tau)),
                )
            )
            grids["bb_crc"].append(dict(base, upper=float((boot.sum() + 1) / 25)))
            grids["rbwa_crc"].append(dict(base, upper=float((weighted.sum() + 1) / 25)))
            bet = betting(p[accepted], y[accepted], alpha)
            grids["ecrc"].append(dict(base, betting=bet, upper=0.0 if bet["passed"] else 1.0))
        for lane, field, minimum in [
            ("fst_cp", "cp_upper", 29),
            ("scrc_i", "upper", 0),
            ("ctrc", "upper", 0),
            ("ecrc", "upper", 29),
        ]:
            result[lane]["targets"][str(alpha)] = prefix(grids[lane], alpha, field, minimum)
        for lane in ["bb_crc", "rbwa_crc"]:
            result["bbcrc"][lane]["targets"][str(alpha)] = prefix(grids[lane], alpha, "upper")
    residual = np.abs(y - p)
    q = float(np.sort(residual)[math.ceil((n + 1) * 0.9) - 1])
    result["bcea"] = dict(
        residual_quantile=q,
        conformal_rank=217,
        miscoverage=0.1,
        request_budget_fraction=0.2,
        evidence_acquired=False,
        threshold_source="Pure-CAL240 FST-CP alpha=0.1",
        citation="https://arxiv.org/abs/2606.16667",
        target_certificate_claimed=False,
    )
    positive = np.exp(4 * residual)
    pairs = positive[rng.permutation(n)].reshape(120, 2)
    factors = 2 * pairs[:, 0] / pairs.sum(axis=1)
    scores = np.exp(4 * all_p)
    result["ecrc_and_slice"] = dict(
        ecrc=result.pop("ecrc"),
        kotte=dict(
            citation="https://arxiv.org/abs/2606.29054v3",
            base_risk=float(y.mean()),
            abstention_floor={str(a): max(0.0, (float(y.mean()) - a) / (1 - a)) for a in ALPHAS},
            sampling_assumptions_established=False,
        ),
        slice=dict(
            citation="https://arxiv.org/abs/2610.13855v2",
            paired_factors=factors.tolist(),
            paired_final_logwealth=float(np.log(factors).sum()),
            disjoint_reference_pairs=120,
            marginal_evalues=((n + 1) * scores / (positive.sum() + scores)).tolist(),
            fresh_null_simulations=False,
            anytime_valid_claimed=False,
            target_certificate_claimed=False,
            method="Positive residual score normalization; reused CAL references",
        ),
    )
    result["fst_cp"].update(
        n_min=29,
        delta=delta,
        q_start=0.20,
        threshold_source="TRAIN360 OOF or unchanged transfer TRAIN scores",
    )
    return result


def fit(work: Json, clock: Json) -> Json:
    """Freeze all TRAIN learning before decoding CAL once; never request TEST labels."""
    rows = work["rows"]
    progress("fitting_before")
    y = authorized_annotations(rows[:360], work["vault"])
    audit: list[Json] = [dict(phase="TRAIN360", label_item_ids=[r["item_id"] for r in rows[:360]])]
    heads, choices = pure_fit(rows[:360], y, work["frozen_heads"], clock)
    frozen = canonical_hash(heads)
    audit.append(dict(phase="parameters_frozen", parameter_sha256=frozen, cal240_accessed=False))
    progress("fitting_after")
    progress("calibration_before")
    cy = authorized_annotations(rows[360:600], work["vault"])
    audit.append(dict(phase="CAL240", label_item_ids=[r["item_id"] for r in rows[360:600]]))
    predictions = [dict(item_id=r["item_id"], static_role=r["static_role"], arms={}) for r in rows]
    policies, diagnostics = {}, {}
    for arm, head in heads.items():
        progress("calibration_arm_before_" + arm)
        p = probability(head, rows)
        policy = calibrate(p[360:600], cy, choices[arm]["threshold_sequence"], p)
        policies[arm] = policy
        diagnostics[arm] = metrics(cy, p[360:600])
        threshold = policy["fst_cp"]["targets"]["0.1"]["threshold"]
        actions = [
            a
            for lo, hi in [(0, 360), (360, 600), (600, 900)]
            for a in bcea_actions(p[lo:hi], threshold, policy["bcea"]["residual_quantile"])
        ]
        for i, (row, score, action) in enumerate(zip(predictions, p, actions, strict=True)):
            accepts = {}
            lanes = {k: policy[k] for k in ["fst_cp", "scrc_i", "ctrc"]}
            lanes.update({k: policy["bbcrc"][k] for k in ["bb_crc", "rbwa_crc"]})
            lanes["ecrc"] = policy["ecrc_and_slice"]["ecrc"]
            for lane, control in lanes.items():
                cut = control["targets"]["0.1"]["threshold"]
                accepts[lane] = bool(cut is not None and score <= cut)
            row["arms"][arm] = dict(
                probability=float(score),
                bcea=action,
                accepts=accepts,
                slice_evalue=policy["ecrc_and_slice"]["slice"]["marginal_evalues"][i],
            )
        progress("calibration_arm_after_" + arm)
    require(canonical_hash(heads) == frozen, "calibration_changed_heads")
    progress("calibration_after")
    return dict(
        heads=heads,
        choices=choices,
        policies=policies,
        predictions=predictions,
        diagnostics=diagnostics,
        frozen_parameters_sha256=frozen,
        audit=audit,
        test_label_access_count=0,
        evaluator_vault_opened=False,
    )


def envelope(work: Json, clock: Json) -> Json:
    """Bind task identity and runner-entry clocks to every sidecar."""
    return dict(
        experiment_id=EXPERIMENT,
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        random_seed=SEED,
        target_model=work["target_model"],
        MODEL_SPECS=[],
        inference_substrate="cpu_fitted_selectors_on_authenticated_frozen_logits",
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
        test_label_access_count=0,
        evaluator_vault_opened=False,
        runner_identity=dict(
            cli=CLI,
            executable=sys.executable,
            numpy_version=np.__version__,
            host=platform.node(),
            pid=os.getpid(),
        ),
        phase_timings_s=deepcopy(clock["phases"]),
        task_timestamps=dict(
            started_at_utc=clock["started_at"],
            ended_at_utc=datetime.fromtimestamp(
                datetime.fromisoformat(clock["started_at"]).timestamp() + clock["boundary"], UTC
            ).isoformat(),
            wall_time_s=clock["boundary"],
        ),
        task_clock_reference=dict(
            clock="time.monotonic", origin_s=clock["began"], utc_origin=clock["started_at"]
        ),
    )


def seal(work: Json, data: Json, raw: Path, clock: Json) -> Json:
    """Seal fitted policies and label-free TEST predictions before evaluator access."""
    progress("seal_before")
    meta = envelope(work, clock)
    refs = {}
    for field, filename, payload in [
        (
            "fitted_heads_reference",
            "fitted_heads.json",
            {
                k: data[k]
                for k in ["heads", "choices", "policies", "audit", "frozen_parameters_sha256"]
            },
        ),
        ("full_prediction_reference", "predictions.json", dict(rows=data["predictions"])),
        (
            "static_predictions_reference",
            "sealed_test300_predictions.json",
            dict(rows=data["predictions"][600:]),
        ),
    ]:
        publish(raw / filename, dict(meta, **payload))
        refs[field] = ref(raw / filename)
    publish(
        raw / "prediction_seal.json",
        dict(
            meta,
            **refs,
            source_references=work["sources"],
            evaluator_vault_reference=work["evaluator_vault_reference"],
            sealed_timestamp_ns=time.time_ns(),
            payload_sha256=canonical_hash(data["predictions"]),
            fitted_parameters_sha256=data["frozen_parameters_sha256"],
            test_evaluation_performed=False,
        ),
    )
    refs["prediction_seal_reference"] = ref(raw / "prediction_seal.json")
    progress("seal_after TEST300_labels=0 evaluator_vault_opened=false")
    return refs


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    """Require every owned gate; repository health has no vote."""
    return int(
        len(data["predictions"]) == 900
        and len(data["heads"]) == 26
        and all(len(r["arms"]) == 26 for r in data["predictions"])
        and data["test_label_access_count"] == 0
        and data["evaluator_vault_opened"] is False
        and len(checks) == len(REQUIRED)
        and {r["name"] for r in checks} == set(REQUIRED)
        and all(r["passed"] for r in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("missing") == coverage.get("excluded") == 0
    )


def build(
    work: Json,
    data: Json,
    refs: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    date: str,
    clock: Json,
) -> Json:
    """Publish calibrated policies separately from unmeasured TEST efficacy."""
    score = ready(data, checks, coverage)
    verdict = "positive" if score else "disqualified"
    summaries = {
        name: {a: p[lane] for a, p in data["policies"].items()}
        for name, lane in [
            ("scrc_i_calibration_summary", "scrc_i"),
            ("ctrc_calibration_summary", "ctrc"),
            ("bbcrc_calibration_summary", "bbcrc"),
            ("bcea_calibration_summary", "bcea"),
            ("ecrc_and_slice_calibration_summary", "ecrc_and_slice"),
            ("fst_cp_calibration_summary", "fst_cp"),
        ]
    }
    return dict(
        envelope(work, clock),
        **refs,
        **summaries,
        verdict_class=verdict,
        honest_verdict="complete_" + verdict + "_v848_ai2science_prospective_static",
        ai2science_static_predictions_ready_score=score,
        head_count=26,
        in_domain_head_count=10,
        transfer_head_count=16,
        transfer_authority_count=15,
        label_access_count=600,
        label_access_roles=["TRAIN360", "CAL240"],
        scientific_efficacy_measured=False,
        target_certificate_claimed=False,
        sampling_assumptions_established=False,
        primary_confirmatory_arm=PRIMARY,
        primary_alpha=0.1,
        primary_delta=0.05,
        secondary_targets_diagnostic_only=True,
        source_root=work["root"],
        source_references=work["sources"],
        code_references=[ref(ROOT / p) for p in [*OWNED, TEST, SPEC]],
        run_date=date,
        duration_s=clock["boundary"],
        health_run=health,
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        rows=[
            dict(arm=a, calibration_role="CAL240", heldout_efficacy_evaluated=False, **v)
            for a, v in data["diagnostics"].items()
        ],
        per_unit_rows=[
            dict(
                item_id=r["item_id"],
                static_role=r["static_role"],
                primary_probability=r["arms"][PRIMARY]["probability"],
                primary_action=r["arms"][PRIMARY]["bcea"]["action"],
                prediction_row=i,
            )
            for i, r in enumerate(data["predictions"])
        ],
        access_audit=data["audit"],
        methodology="Ten TRAIN360 heads use five-fold temperatures. Sixteen transfers remain unchanged. CAL240 alone calibrates all policies. SCRC-I uses DKW selection correction and augmented-loss CRC. CTRC uses upper-tail L-statistics and a conservative DKW envelope. BB-CRC and RBWA-CRC use unconditional actionable loss and a batch correction. BCEA requests evidence without acquiring it. Betting and SLICE remain diagnostics. SLICE reuses CAL references and has no anytime guarantee. The balanced cohort does not establish deployment assumptions. TEST300 labels remain unopened.",
    )


def replay(path: Path) -> Json:
    """Refit evidence so rehashed changes cannot validate themselves."""
    progress("cold_replay_before")
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        require(checksum == canonical_hash(value), "artifact_checksum_drift")
        require(
            value["code_references"] == [ref(ROOT / p) for p in [*OWNED, TEST, SPEC]], "code_drift"
        )
        work = source(Path(value["source_root"]))
        require(value["source_references"] == work["sources"], "source_drift")
        data = fit(work, clock_state())
        fitted = read(value["fitted_heads_reference"])
        require(
            all(
                fitted[k] == data[k]
                for k in ["heads", "choices", "policies", "audit", "frozen_parameters_sha256"]
            ),
            "fitted_drift",
        )
        for field, start in [
            ("full_prediction_reference", 0),
            ("static_predictions_reference", 600),
        ]:
            require(read(value[field])["rows"] == data["predictions"][start:], "prediction_drift")
        sealed = read(value["prediction_seal_reference"])
        fields = [
            "fitted_heads_reference",
            "full_prediction_reference",
            "static_predictions_reference",
            "prediction_seal_reference",
        ]
        require(
            all(sealed[k] == value[k] for k in fields[:-1])
            and sealed["payload_sha256"] == canonical_hash(data["predictions"])
            and sealed["fitted_parameters_sha256"] == data["frozen_parameters_sha256"]
            and sealed["source_references"] == work["sources"]
            and sealed["sealed_timestamp_ns"] > 0
            and sealed["evaluator_vault_reference"] == work["evaluator_vault_reference"],
            "seal_drift",
        )
        clock = dict(
            began=value["task_clock_reference"]["origin_s"],
            started_at=value["task_clock_reference"]["utc_origin"],
            boundary=value["duration_s"],
            phases=value["phase_timings_s"],
        )
        expected = build(
            work,
            data,
            {k: value[k] for k in fields},
            value["gate_check_summary"],
            value["owned_statement_coverage"],
            value["health_run"],
            value["run_date"],
            clock,
        )
        require(
            type(value["random_seed"]) is int
            and type(value["experiment_id"]) is int
            and all(value.get(k) == v for k, v in expected.items() if k != "runner_identity")
            and value["health_run"]["affects_gate"] is False,
            "aggregate_drift",
        )
        boundary = 0.0
        for span in sorted(clock["phases"].values(), key=lambda s: s["start_s"]):
            require(
                span["start_s"] == boundary
                and span["end_s"] >= boundary
                and span["duration_s"] == span["end_s"] - boundary,
                "phase_drift",
            )
            boundary = span["end_s"]
        require(boundary == value["duration_s"], "clock_drift")
        for field in fields:
            side = read(value[field])
            side_hash = side.pop("reproducibility_checksum")
            require(
                side_hash == canonical_hash(side)
                and all(
                    side[k] == value[k]
                    for k in [
                        "experiment_id",
                        "task_id",
                        "milestone",
                        "random_seed",
                        "gate_policy",
                        "target_model",
                        "test_label_access_count",
                        "evaluator_vault_opened",
                    ]
                )
                and side["task_clock_reference"] == value["task_clock_reference"]
                and all(
                    value["phase_timings_s"].get(k) == v for k, v in side["phase_timings_s"].items()
                ),
                "sidecar_drift",
            )
        progress("cold_replay_after passed=true")
        return dict(
            passed=True, head_count=26, test_label_access_count=0, evaluator_vault_opened=False
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        progress("cold_replay_after passed=false")
        return dict(passed=False, error=str(error))


def qualify(raw: Path, clock: Json) -> tuple[list[Json], Json]:
    """Run owned/importer tests and count every owned executable statement."""
    raw.mkdir(parents=True, exist_ok=True)
    progress("AST_importers_before")
    consumers = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in consumers if p.startswith("tests/"))})
    progress("AST_importers_after")
    checks = [
        dict(
            name="ast_importers",
            passed=True,
            importers=consumers,
            tested=tests,
            method="Python AST imports and literal dynamic imports",
        )
    ]
    py = str(ROOT / ".venv/bin/python")
    jobs = [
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
        ("spec", [py, "scripts/check_spec_coverage.py", *tests]),
    ]
    for name, argv in jobs:
        progress(name + "_before")
        checks.append(command(name, argv, raw / "logs", 330))
        progress(name + "_after passed=" + str(checks[-1]["passed"]))
    progress("owned_statement_coverage_before")
    cov = Coverage(data_file=str(raw / "coverage"), config_file=False)
    cov.set_option("report:exclude_lines", [])
    cov.load()
    files: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), excluded=excluded, missing=missing)
        )
    total = sum(f["statements"] for f in files)
    missing_total = sum(len(f["missing"]) for f in files)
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


def run_checks(candidate: Path, raw: Path, clock: Json) -> list[Json]:
    """Require loaded clean/info verifier reports and strict row consistency."""
    py = str(ROOT / ".venv/bin/python")
    jobs = [
        ("verifier_check", [py, "scripts/adversarial_verify.py", "--json", str(candidate)]),
        ("row_lint", [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]
    checks = []
    for name, argv in jobs:
        progress(name + "_before")
        result = command(name, argv, raw, 180)
        if name == "verifier_check":
            try:
                reports = json.loads(Path(result["stdout_reference"]["path"]).read_bytes())[
                    "reports"
                ]
                for report in reports:
                    for severity in ["warning", "critical"]:
                        report.setdefault(
                            severity + "_count",
                            sum(f.get("severity") == severity for f in report["flags"]),
                        )
                result["verifier_report"] = dict(reports=reports)
                result["passed"] = bool(reports) and all(
                    verifier_check(r, result["timed_out"], result["exit_code"]) for r in reports
                )
            except (OSError, ValueError, KeyError, TypeError):
                result["passed"] = False
        checks.append(result)
        progress(name + "_after passed=" + str(result["passed"]))
    return checks


def main(argv: list[str] | None = None, clock: Json | None = None) -> int:
    """Fit, seal, gate, run bounded health once, then atomically publish."""
    clock = clock if clock is not None else clock_state()
    progress("runner_start")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261210", choices=["20261210"])
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop, clock), daemon=True)
    thread.start()
    try:
        mark(clock, "launch")
        if args.verify:
            result = replay(args.verify)
            print(json.dumps(result), flush=True)
            return int(not result["passed"])
        work = source(ROOT)
        mark(clock, "input_load")
        data = fit(work, clock)
        require(time.monotonic() - clock["began"] < 3300, "measurement_safety_timeout")
        raw = (args.raw or args.output.parent / "raw" / NAME / str(time.time_ns())).resolve()
        refs = seal(work, data, raw, clock)
        mark(clock, "compute")
        progress("owned_gates_before")
        checks, coverage = qualify(raw / "checks", clock)
        mark(clock, "owned_gates")
        health: Json = dict(ran=[], passed=[], failed=[], timeouts=[], affects_gate=False)
        candidate = raw / "candidate.json"
        publish(candidate, build(work, data, refs, checks, coverage, health, args.date, clock))
        progress("outside_checkout_cold_replay_before")
        checks.append(
            command(
                "cold_replay",
                [
                    "env",
                    "--unset=PYTHONPATH",
                    "--chdir=/tmp",
                    str(ROOT / ".venv/bin/python"),
                    "-u",
                    str(ROOT / CLI),
                    "--verify",
                    str(candidate),
                ],
                raw / "cold",
                330,
            )
        )
        mark(clock, "cold_replay")
        for stage in ["preflight", "qualified"]:
            publish(candidate, build(work, data, refs, checks, coverage, health, args.date, clock))
            checks[:] = [
                r for r in checks if r["name"] not in ["verifier_check", "row_lint"]
            ] + run_checks(candidate, raw / stage, clock)
        mark(clock, "artifact_gates")
        progress("post_gate_health_run_before bounded_seconds=300")
        health = health_run(raw / "health")
        mark(clock, "health_run")
        progress("publication_before")
        mark(clock, "publication")
        value = build(work, data, refs, checks, coverage, health, args.date, clock)
        publish(args.output, value)
        progress(
            f"FINAL {value['honest_verdict']} heads=26 TRAIN=360 CAL=240 TEST300_labels=0 evaluator_vault_opened=False coverage={coverage['percent_covered']}"
        )
        return int(not value["ai2science_static_predictions_ready_score"])
    finally:
        stop.set()
        thread.join()


def health_run(raw: Path) -> Json:
    """Run repository health once after gates; retain failures without a gate vote."""
    began = time.monotonic()
    receipts = []
    for name, argv, timeout in [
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
            120,
        ),
        ("repository_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], 180),
    ]:
        progress(name + "_before")
        receipts.append(
            command(name, argv, raw, min(timeout, max(1, 300 - (time.monotonic() - began))))
        )
        progress(name + "_after")
    failures = [
        line
        for receipt in receipts
        for key in ["stdout_reference", "stderr_reference"]
        for line in Path(receipt[key]["path"]).read_text(errors="replace").splitlines()
        if line.startswith(("FAILED ", "ERROR ", "E "))
    ]
    return dict(
        ran=[r["argv"] for r in receipts],
        receipts=receipts,
        passed=[r["name"] for r in receipts if r["passed"]],
        failed=[r["name"] for r in receipts if not r["passed"]],
        timeouts=[r["name"] for r in receipts if r["timed_out"]],
        failure_details=failures,
        wall_time_s=sum(r["wall_time_s"] for r in receipts),
        cap_s=300,
        affects_gate=False,
    )
