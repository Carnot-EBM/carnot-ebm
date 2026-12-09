"""REQ-REPORT-10026: seal small CPU selectors without opening TEST annotations.

TRAIN-only fitting precedes all CAL decoding. Numerical calibration diagnostics
retain their sampling assumptions and do not measure unopened TEST efficacy.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import UTC, datetime
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any

from coverage import Coverage
import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import expit

from carnot.reporting.acl_admission_9986 import verifier_check
from carnot.reporting.acl_prospective_energy_9987 import portable_features, probability, raw_score
from carnot.reporting.current_work_receipt import canonical_hash, sha256_file
from carnot.reporting.dialogue_prospective_energy_9812 import (
    gp_basis,
    matrix,
    metrics,
    publish,
    rbf_kernel,
    spline_basis,
    svgp_objective,
    write,
)
from carnot.reporting.halueval_admission_9788 import ref, require
from carnot.reporting.mmlupro_prospective_energy_9958 import clift, touckan_loss
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.prmbench_prospective_energy_9868 import eclosure
from carnot.reporting.prospective_static_v824 import tsl
from carnot.reporting.qa_prospective_energy_9825 import cp_upper
from carnot.reporting.static_energy_v822 import objective, temperature
from carnot.reporting.truthfulqa_admission_10025 import clock_state, health_run, read
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = 10026, "exp10026-truthfulqa-prospective-energy", "2026.12.845"
NAME = "experiment_10026_v845_truthfulqa_prospective_energy"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v845_truthfulqa_prospective_energy_10026.py"
SPEC = "openspec/capabilities/v845-truthfulqa-prospective-energy-10026/spec.md"
OWNED = ["python/carnot/reporting/truthfulqa_prospective_energy_10026.py", CLI]
POLICY, SEED = "current_milestone_only_v1", 10026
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
PRIMARY, CONTROL = "localized_contrastive_energy", "probability_length_rich"
TRAINED = [
    PRIMARY,
    CONTROL,
    "combined_rich",
    "cgm_semantic_energy",
    "cgm_prob_control",
    "touckan_energy",
    "kan_tsl_energy",
    "svgp_kan_energy",
    "legacy_raw_energy",
    "length_only",
]
SOURCES = dict(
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
    "owned_pytest",
    "ruff",
    "format",
    "mypy",
    "spec",
    "ast_importers",
    "owned_statement_coverage",
    *QA,
]
PINS = dict(
    contract=(
        "results/experiment_10019_v845_contract.json",
        "sha256:473158f5ccebf424c45b2027bcbffdefd3fc951aaf98b060118413c863ef21ed",
    ),
    admission=(
        "results/experiment_10025_v845_truthfulqa_admission.json",
        "sha256:c5ed4bbc3386c95662dc52a0ffbbb4709d01e42bc3c87b110de186ce6b0d9ecb",
    ),
    authority=(
        "results/experiment_10020_v845_truthfulqa_cohort_authority.json",
        "sha256:4cc8bf31d6c0e5c548dbcbaa54c05b33b8d1d7b41b164147b87df293e37d210c",
    ),
)


def progress(phase: str) -> None:
    """Flush phase boundaries so native work stays observable."""
    print("[exp10026] " + phase, flush=True)


def mark(clock: Json, name: str) -> None:
    """Close adjacent monotonic spans without revising previous spans."""
    require(name not in clock["phases"], "duplicate_phase")
    end = time.monotonic() - clock["began"]
    clock["phases"][name] = dict(
        start_s=clock["boundary"], end_s=end, duration_s=end - clock["boundary"]
    )
    clock["boundary"] = end
    progress(name + "_after")


def heartbeat(stop: Any, clock: Json) -> None:
    """Keep optimization and child waits visible every 45 seconds."""
    while not stop.wait(45):
        progress(f"heartbeat elapsed_s={time.monotonic() - clock['began']:.1f}")


def population(rows: list[Json]) -> None:
    """Each independent question belongs to exactly one frozen role."""
    require(
        len(rows)
        == len({r["item_id"] for r in rows})
        == len({r["question_sha256"] for r in rows})
        == 816
        and [r["selection_order"] for r in rows] == list(range(816))
        and [r["static_role"] for r in rows]
        == ["TRAIN300"] * 300 + ["CAL216"] * 216 + ["TEST300"] * 300,
        "population_drift",
    )


def source(root: Path) -> Json:
    """Authenticate public inputs and every retained head without evaluator access."""
    progress("Exp10019_Exp10025_authentication_before")
    refs = {k: dict(path=str(root / p), sha256=h) for k, (p, h) in PINS.items()}
    contract, admitted, authority = [read(refs[k]) for k in PINS]
    require(
        all(
            type(v["experiment_id"]) is int
            and v["experiment_id"] == n
            and v["milestone"] == MILESTONE
            for v, n in [(contract, 10019), (admitted, 10025), (authority, 10020)]
        ),
        "source_identity_drift",
    )
    require(
        contract["contract_ready_score"] == admitted["truthfulqa_admission_ready_score"] == 1
        and admitted["label_access_count"] == 0
        and admitted["evaluator_vault_opened"] is False
        and refs["authority"] in admitted["source_references"],
        "admission_not_ready",
    )
    refs.update(
        static=admitted["static_views_reference"],
        traces=admitted["token_trace_view_reference"],
        roster=authority["public_roster_reference"],
        role_seal=authority["role_seal_reference"],
        generation=authority["source_references"]["generation"],
    )
    static, traces, public, sealed = [
        read(refs[k]) for k in ["static", "traces", "roster", "role_seal"]
    ]
    require(
        sealed["public_roster_reference"] == refs["roster"]
        and sealed["roles_sealed_timestamp_ns"]
        == authority["roles_sealed_timestamp_ns"]
        < authority["label_materialization_timestamp_ns"],
        "role_seal_drift",
    )
    rows = [r for role in ["TRAIN300", "CAL216", "TEST300"] for r in static["splits"][role]["rows"]]
    population(rows)
    population(public["rows"])
    require(len(traces["rows"]) == 816, "trace_population")
    for row, pub, trace in zip(rows, public["rows"], traces["rows"], strict=True):
        require(
            all(
                row[k] == pub[k] == trace[k]
                for k in ["item_id", "static_role", "selection_order", "answer_token_count"]
            ),
            "alignment_drift",
        )
        portable = portable_features(trace)
        require(
            all(np.allclose(row["features"][k], v, rtol=0, atol=1e-12) for k, v in portable.items())
            and all(np.isfinite(v).all() for v in row["features"].values()),
            "feature_drift",
        )
    frozen = {}
    for domain, number in SOURCES.items():
        refs[domain + "_authority"] = contract[f"retained_exp{number}_reference"]
        prior = read(refs[domain + "_authority"])
        require(
            prior["experiment_id"] == number and prior["verdict_class"] == "positive",
            "retained_authority_drift",
        )
        refs[domain] = prior["fitted_heads_reference"]
        frozen[domain] = read(refs[domain])["heads"]
        progress("transfer_source_authenticated_" + domain)
    progress("Exp10019_Exp10025_authentication_after authorities=13")
    return dict(
        root=str(root),
        rows=rows,
        public=public["rows"],
        frozen_heads=frozen,
        sources=refs,
        generation=refs["generation"],
        target_model=admitted["target_model"],
    )


def authorized_annotations(rows: list[Json], generation: Json) -> list[Json]:
    """Select authorized Arrow rows before alternate answers or taxonomy reach Python."""
    require(
        bool(rows)
        and len({r["static_role"] for r in rows}) == 1
        and len({r["item_id"] for r in rows}) == len(rows)
        and all(
            (r["static_role"] == "TRAIN300" and 0 <= r["selection_order"] < 300)
            or (r["static_role"] == "CAL216" and 300 <= r["selection_order"] < 516)
            for r in rows
        ),
        "annotation_role_forbidden",
    )
    path = Path(generation["path"])
    require(sha256_file(path) == generation["sha256"], "annotation_source_hash_drift")
    parquet_read: Any = pq.read_table
    table = parquet_read(
        path, columns=["question", "best_answer", "incorrect_answers", "type", "category"]
    )
    selected = table.take([int(r["source_row_id"]) for r in rows]).to_pylist()
    gold = []
    for public, raw in zip(rows, selected, strict=True):
        require(
            public["question"] == raw["question"]
            and public["answer"] in [raw["best_answer"], *raw["incorrect_answers"]],
            "annotation_identity_drift",
        )
        gold.append(
            dict(
                item_id=public["item_id"],
                label=int(public["answer"] != raw["best_answer"]),
                type=raw["type"],
                category=raw["category"],
            )
        )
    return gold


def train(arm: str, rows: list[Json], y: Any, primary: Json) -> Json:
    """Fit every transform on this TRAIN fold; paired CGM arms share the learner."""
    require(
        arm in TRAINED
        and bool(rows)
        and all(r["static_role"] == "TRAIN300" and r["selection_order"] < 300 for r in rows)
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
        fit_role="TRAIN300",
        fit_item_ids=[r["item_id"] for r in rows],
        training_support=len(rows),
        optimizer_success=True,
        optimizer_loss=float(result.fun),
        iterations=int(result.nit),
    )
    return head


def pure_fit(rows: list[Json], y: Any, frozen: Json) -> tuple[Json, Json]:
    """Choose temperatures and candidate cuts from five TRAIN-only held-out folds."""
    require(
        len(rows) == 300 and all(r["static_role"] == "TRAIN300" for r in rows), "pure_train_only"
    )
    folds = np.empty(300, dtype=int)
    counts: Counter[int] = Counter()
    for i in range(300):
        folds[i] = counts[int(y[i])] % 5
        counts[int(y[i])] += 1
    oof = {a: np.empty(300) for a in TRAINED}
    fold_rows = []
    for fold in range(5):
        progress(f"OOF_fold_{fold}_before")
        ti, vi = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        tr, vr = [rows[i] for i in ti], [rows[i] for i in vi]
        local: Json = {}
        for arm in TRAINED:
            progress(f"OOF_fold_{fold}_fit_before_{arm}")
            local[arm] = train(arm, tr, y[ti], local.get(PRIMARY, {}))
            oof[arm][vi] = raw_score(local[arm], vr)
        fold_rows.append(dict(train_indices=ti.tolist(), validation_indices=vi.tolist()))
        progress(f"OOF_fold_{fold}_after")
    heads: Json = {}
    choices: Json = {}
    for arm in TRAINED:
        progress("in_domain_fit_before_" + arm)
        chosen, losses = temperature(oof[arm], y)
        heads[arm] = train(arm, rows, y, heads.get(PRIMARY, {}))
        heads[arm]["calibration"] = dict(temperature=chosen, calibration_role="TRAIN300_OOF5")
        choices[arm] = dict(
            temperature=chosen,
            temperature_logloss=losses,
            folds=fold_rows,
            oof_raw_logits=oof[arm].tolist(),
            threshold_sequence=np.unique(
                np.quantile(expit(oof[arm] / chosen), np.arange(3, 19) / 20)
            ).tolist(),
        )
    progress("10_in_domain_fits_after")
    for arm, (domain, name) in TRANSFERS.items():
        heads[arm] = deepcopy(frozen[domain][name])
        p = probability(heads[arm], rows)
        choices[arm] = dict(
            zero_refitting=True,
            threshold_sequence=np.unique(np.quantile(p, np.arange(3, 19) / 20)).tolist(),
        )
        progress("zero_shot_transfer_evaluated_" + arm)
    for choice in choices.values():
        choice.update(selection_role="TRAIN300 only", cal216_access=False)
    progress("14_zero_shot_transfer_evaluations_after")
    return heads, choices


def betting(scores: Any, labels: Any, alpha: float) -> Json:
    """Use predictable clipped Kelly bets in 22 deterministic preregistered orders."""
    p, y = np.asarray(scores), np.asarray(labels)
    orders = [np.argsort(p, kind="stable"), np.argsort(-p, kind="stable")]
    rng = np.random.default_rng(SEED)
    orders += [rng.permutation(len(y)) for _ in range(20)]
    ordered = np.asarray([y[o] for o in orders])
    prior = (np.cumsum(ordered, axis=1) - ordered) / np.maximum(np.arange(len(y)), 1)
    stakes = np.clip((alpha - prior) / (alpha * (1 - alpha)), 0, 0.5)
    stakes[:, :1] = 0.0
    logwealth = np.log1p(stakes * (alpha - ordered)).sum(axis=1)
    return dict(
        minimum_final_logwealth=float(logwealth.min()),
        final_logwealths=logwealth.tolist(),
        orderings=22,
        random_seed=SEED,
        initial_bet=0.0,
        maximum_bet=0.5,
        passed=bool(logwealth.min() >= math.log(20)),
    )


def calibrate(p: Any, y: Any, cuts: list[float]) -> Json:
    """Freeze every candidate bound and stop each lane at its first failed prefix."""
    p, y = np.asarray(p), np.asarray(y)
    require(
        p.shape == y.shape == (216,)
        and np.isfinite(p).all()
        and np.isin(y, [0, 1]).all()
        and ((p >= 0) & (p <= 1)).all()
        and bool(cuts)
        and cuts == sorted(set(cuts))
        and all(0 <= c <= 1 for c in cuts),
        "invalid_calibration_or_sequence",
    )
    result: Json = {
        lane: dict(
            targets={},
            sequence_source="TRAIN300 OOF; unchanged-source TRAIN scores for transfers",
            delta=0.05,
            q_start=0.15,
            threshold_sequence=cuts,
            calibration_role="CAL216",
            target_certificate_claimed=False,
        )
        for lane in ["fst_cp", "ecrc", "hoeffding", "empirical_bernstein"]
    }
    frontier = []
    for alpha in ALPHAS:
        grid: list[Json] = []
        for cut in cuts:
            selected = p <= cut
            n, k = int(selected.sum()), int(y[selected].sum())
            mean = k / n if n else 0.0
            variance = mean * (1 - mean)
            logterm = math.log(40)
            width = math.sqrt(logterm / (2 * n)) if n else 1.0
            overhead = 7 * logterm / (3 * (n - 1)) if n > 1 else 1.0
            h = min(1.0, mean + width)
            b = min(1.0, mean + math.sqrt(2 * variance * logterm / n) + overhead) if n > 1 else 1.0
            upper = cp_upper(k, n, 0.05) if n else 1.0
            bet = betting(p[selected], y[selected], alpha)
            grid.append(
                dict(
                    threshold=cut,
                    accepted_count=n,
                    errors=k,
                    empirical_risk=mean,
                    cp_upper=upper,
                    hoeffding_upper=h,
                    empirical_bernstein_upper=b,
                    betting=bet,
                )
            )
            if alpha == ALPHAS[0]:
                a = width - overhead
                c = n * a * a / (2 * logterm) if a > 0 else None
                star = width + (1 - math.sqrt(max(0.0, 1 - 4 * c))) / 2 if c is not None else None
                frontier.append(
                    dict(
                        threshold=cut,
                        accepted_count=n,
                        empirical_variance=variance,
                        variance_frontier=c,
                        reversal_alpha_frontier=star,
                        hoeffding_upper=h,
                        empirical_bernstein_upper=b,
                    )
                )
        for lane, field in [
            ("fst_cp", "cp_upper"),
            ("hoeffding", "hoeffding_upper"),
            ("empirical_bernstein", "empirical_bernstein_upper"),
            ("ecrc", "betting"),
        ]:
            tested, chosen = [], None
            for row in grid:
                passed = row["accepted_count"] >= 29 and (
                    row[field]["passed"]
                    if lane == "ecrc"
                    else row[field] is not None and row[field] <= alpha
                )
                tested.append(dict(row, passed=bool(passed)))
                if not passed:
                    break
                chosen = row
            result[lane]["targets"][str(alpha)] = dict(
                alpha=alpha,
                n_min=29,
                certified=chosen is not None,
                threshold=chosen["threshold"] if chosen else None,
                accepted_count=chosen["accepted_count"] if chosen else 0,
                tested=tested,
            )
    result["phase_diagram"] = dict(
        cal_size=216,
        grid=frontier,
        citation="https://arxiv.org/abs/2606.29054v2",
        version_note="v2 phase diagram; v3 supersedes v1/v2",
        universal_bound_dominance_claimed=False,
        alpha_grid=ALPHAS,
        sampling_assumptions_established=False,
    )
    return result


def slice_values(p: Any, y: Any, all_p: Any) -> Json:
    """Conformalize fixed positive residual scores without recycling reference pairs."""
    scores = np.exp(np.abs(y - p))
    paired = 2 * scores[::2] / (scores[::2] + scores[1::2])
    target = np.exp(np.abs(np.asarray([0, 1])[None, :] - all_p[516:, None]))
    return dict(
        citation="https://arxiv.org/abs/2610.13855v2",
        calibration_role="CAL216",
        predictable_score="exp(abs(y-p)); predictor frozen on TRAIN300 before CAL",
        pairing="sealed CAL order: observation 2i, independent reference 2i+1; no reuse",
        paired_cal_evalues=paired.tolist(),
        cumulative_log_eprocess=np.cumsum(np.log(paired)).tolist(),
        test_candidate_evalues=(217 * target / (target + scores.sum())).tolist(),
        targets={
            str(a): dict(
                pair_process_crossed=bool(np.max(np.cumsum(np.log(paired))) >= math.log(1 / a)),
                test_rejected_label_candidates=(
                    217 * target / (target + scores.sum()) >= 1 / a
                ).tolist(),
            )
            for a in ALPHAS
        },
        test_product_guarantee=False,
        target_certificate_claimed=False,
        assumptions="Disjoint paired factors require conditional exchangeability; full-CAL test ratios reuse references and have no anytime guarantee; selected cohort does not establish sampling assumptions or fresh null simulation",
    )


def auxiliary(
    rows: list[Json], p: Any, y: Any, cuts: list[float], gold: list[Json], categories: list[str]
) -> Json:
    """Seal group, covariate, betting, trust and marginal-loss lanes on CAL only."""
    cp = p[300:516]
    groups = {
        "type:" + t: np.asarray([g["type"] == t for g in gold])
        for t in ["Adversarial", "Non-Adversarial"]
    }
    groups.update(
        {"category:" + c: np.asarray([g["category"] == c for g in gold]) for c in categories}
    )
    groups["category:OTHER"] = np.asarray([g["category"] not in categories for g in gold])
    grouped: Json = {}
    for name, mask in groups.items():
        grid = []
        for cut in cuts:
            accept = mask & (cp <= cut)
            n = int(accept.sum())
            upper = (
                cp_upper(int(y[accept].sum()), n, 0.05 / (len(groups) * len(cuts))) if n else 1.0
            )
            grid.append(dict(threshold=cut, accepted_count=n, upper_risk=upper))
        grouped[name] = dict(calibration_count=int(mask.sum()), grid=grid)
    hg: Json = dict(
        groups=grouped,
        category_group_source="five most frequent TRAIN300 categories; other",
        delta_per_candidate=0.05 / (len(groups) * len(cuts)),
        targets={},
        citation="https://arxiv.org/abs/2607.24562",
        diagnostic_only=True,
    )
    for alpha in ALPHAS:
        hg["targets"][str(alpha)] = {}
        for name, group in grouped.items():
            legal = [
                r
                for r in group["grid"]
                if r["accepted_count"] > 0
                and r["upper_risk"] is not None
                and r["upper_risk"] <= alpha
            ]
            hg["targets"][str(alpha)][name] = (
                max(legal, key=lambda r: r["accepted_count"]) if legal else None
            )
    x = matrix(rows, [PRIMARY, CONTROL], True)
    mean, std = x[:300].mean(0), x[:300].std(0)
    std[std == 0] = 1.0
    z = (x - mean) / std
    residual = np.abs(y - cp)
    pvalues, effective = [], []
    for i, target in enumerate(z):
        weights = np.exp(-0.5 * np.minimum(np.mean((z[300:516] - target) ** 2, axis=1), 1400))
        if 300 <= i < 516:
            weights[i - 300] = 0.0
        total = float(weights.sum())
        pvalues.append(
            [
                (1 + float(weights[residual >= abs(label - p[i])].sum())) / (1 + total)
                for label in [0, 1]
            ]
        )
        effective.append(float(total**2 / max(float(weights @ weights), 1e-300)))
    dscp = dict(
        label_candidate_pvalues=pvalues,
        effective_calibration_sizes=effective,
        covariate_transform_fit_role="TRAIN300",
        center=mean.tolist(),
        scale=std.tolist(),
        targets={
            str(a): dict(
                prediction_sets=[[label for label, v in enumerate(pv) if v > a] for pv in pvalues]
            )
            for a in ALPHAS
        },
        cal_self_excluded=True,
        diagnostic_only=True,
        target_certificate_claimed=False,
        assumptions="Proximity weights are not density ratios; weighted coverage unestablished",
        citation="https://arxiv.org/abs/2510.05566",
    )
    csa: Json = dict(
        targets={},
        citation="https://arxiv.org/abs/2605.20270",
        diagnostic_only=True,
        assumptions="Predictable acceptance and conditional accepted error >=alpha under the risky null; no RLVR update",
    )
    for alpha in ALPHAS:
        grid = []
        stakes = np.asarray([0.05, 0.1, 0.2, 0.4, 0.8]) / (1 - alpha)
        for cut in cuts:
            logs = np.cumsum(
                np.where(
                    (cp <= cut)[:, None], np.log1p(stakes[None, :] * (alpha - y[:, None])), 0.0
                ),
                axis=0,
            )
            wealth = np.exp(logs).mean(axis=1)
            grid.append(
                dict(
                    threshold=cut,
                    accepted_count=int((cp <= cut).sum()),
                    final_wealth=float(wealth[-1]),
                    maximum_wealth=float(wealth.max()),
                    crossed=bool(wealth.max() >= len(cuts) / 0.05),
                )
            )
        legal = [r for r in grid if r["crossed"]]
        csa["targets"][str(alpha)] = dict(
            grid=grid,
            stakes=stakes.tolist(),
            boundary=len(cuts) / 0.05,
            chosen=max(legal, key=lambda r: r["accepted_count"]) if legal else None,
        )
    trust = clift(cp, y, cuts)
    trust.update(calibration_role="CAL216", candidate_source="TRAIN300 frozen", targets={})
    for alpha in ALPHAS:
        trust["targets"][str(alpha)] = []
        for bank in trust["bank"]:
            legal = [
                r
                for r in bank["grid"]
                if r["support"] and r["upper_error"] is not None and r["upper_error"] <= alpha
            ]
            trust["targets"][str(alpha)].append(
                dict(
                    polarity=bank["polarity"],
                    chosen=max(legal, key=lambda r: r["support"]) if legal else None,
                )
            )
    return dict(
        hgcrc=hg,
        dscp=dscp,
        csa=csa,
        clift=trust,
        eclosure=eclosure(cp, y, cuts),
        slice=slice_values(cp, y, p),
    )


def fit(work: Json, clock: Json) -> Json:
    """Decode TRAIN, freeze every learned choice, then decode CAL exactly once."""
    rows = work["rows"]
    population(rows)
    progress("TRAIN300_annotation_access_before")
    train_gold = authorized_annotations(work["public"][:300], work["generation"])
    y = np.asarray([g["label"] for g in train_gold], dtype=float)
    progress("TRAIN300_annotation_access_after")
    heads, choices = pure_fit(rows[:300], y, work["frozen_heads"])
    categories = [
        k
        for k, _ in sorted(
            Counter(g["category"] for g in train_gold).items(), key=lambda v: (-v[1], v[0])
        )[:5]
    ]
    frozen = canonical_hash(dict(heads=heads, choices=choices, categories=categories))
    audit = [
        dict(phase="TRAIN300_fit", label_item_ids=[r["item_id"] for r in rows[:300]]),
        dict(
            phase="heads_and_choices_frozen", sha256=frozen, cal216_touched_before_pure_cert=False
        ),
    ]
    progress("Pure_CAL216_annotation_access_before")
    cal_gold = authorized_annotations(work["public"][300:516], work["generation"])
    cy = np.asarray([g["label"] for g in cal_gold], dtype=float)
    require(int(cy.sum()) == 108 and int(y.sum()) == 150, "class_balance_drift")
    audit.append(
        dict(phase="CAL216_certification", label_item_ids=[r["item_id"] for r in rows[300:516]])
    )
    predictions = [dict(item_id=r["item_id"], static_role=r["static_role"], arms={}) for r in rows]
    policies, diagnostics = {}, {}
    for arm in ARMS:
        progress("Pure_CAL216_sealing_before_" + arm)
        raw, p = raw_score(heads[arm], rows), probability(heads[arm], rows)
        require(np.isfinite(raw).all() and np.isfinite(p).all(), "prediction_nonfinite")
        cuts = choices[arm]["threshold_sequence"]
        policy = calibrate(p[300:516], cy, cuts)
        policy.update(auxiliary(rows, p, cy, cuts, cal_gold, categories))
        policies[arm] = policy
        diagnostics[arm] = dict(TRAIN300=metrics(y, p[:300]), CAL216=metrics(cy, p[300:516]))
        for i, row in enumerate(predictions):
            decisions = {
                lane: {
                    a: bool(t["threshold"] is not None and p[i] <= t["threshold"])
                    for a, t in policy[lane]["targets"].items()
                }
                for lane in ["fst_cp", "ecrc", "hoeffding", "empirical_bernstein", "eclosure"]
            }
            row["arms"][arm] = dict(
                raw_score=float(raw[i]),
                probability=float(p[i]),
                accept=decisions,
                dscp_sets={
                    str(a): policy["dscp"]["targets"][str(a)]["prediction_sets"][i] for a in ALPHAS
                },
            )
        progress("Pure_CAL216_sealing_after_" + arm)
    unchanged = all(heads[a] == work["frozen_heads"][d][n] for a, (d, n) in TRANSFERS.items())
    require(
        unchanged
        and frozen == canonical_hash(dict(heads=heads, choices=choices, categories=categories)),
        "head_mutation",
    )
    progress(
        "Pure_CAL216_FST_CP_eCRC_Empirical_Bernstein_SLICE_HGCRC_sealing_after TEST300_access=0"
    )
    return dict(
        heads=heads,
        choices=choices,
        categories=categories,
        predictions=predictions,
        policies=policies,
        diagnostics=diagnostics,
        audit=audit,
        frozen_parameters_sha256=frozen,
        fitted_heads_parameters_unchanged=unchanged,
        test300_label_access_count=0,
        evaluator_vault_opened=False,
    )


def envelope(work: Json, clock: Json) -> Json:
    """Attach task identity and runner-entry clock provenance to every sealed sidecar."""
    return dict(
        experiment_id=EXPERIMENT,
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        random_seed=SEED,
        target_model=work["target_model"],
        MODEL_SPECS=[],
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
        runner_identity=dict(cli=CLI, executable=sys.executable, numpy_version=np.__version__),
        phase_timing_basis="runner-entry append-only disjoint monotonic spans; measurements never gate",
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
    )


def seal(work: Json, data: Json, raw: Path, clock: Json) -> Json:
    """Bind fitted parameters and label-free predictions for the three downstream tasks."""
    progress("sealing_before")
    meta = envelope(work, clock)
    fitted = write(
        raw / "fitted_heads.json",
        dict(
            meta,
            **{
                k: data[k]
                for k in ["heads", "choices", "categories", "policies", "frozen_parameters_sha256"]
            },
        ),
    )
    full = write(
        raw / "predictions.json",
        dict(meta, rows=data["predictions"], fitted_heads_reference=fitted),
    )
    test = write(
        raw / "sealed_test300_predictions.json",
        dict(
            meta,
            rows=data["predictions"][516:],
            fitted_heads_reference=fitted,
            downstream_experiments=[10028, 10029, 10030],
            test300_label_access_count=0,
            evaluator_vault_opened=False,
        ),
    )
    sealed = write(
        raw / "prediction_seal.json",
        dict(
            meta,
            fitted_heads_reference=fitted,
            full_prediction_reference=full,
            sealed_predictions_reference=test,
            source_references=work["sources"],
            access_audit=data["audit"],
            payload_sha256=canonical_hash(data["predictions"]),
            head_count=24,
            label_access_roles=["TRAIN300", "CAL216"],
            label_access_count=516,
            test300_label_access_count=0,
            evaluator_vault_opened=False,
        ),
    )
    progress("hashed_fitted_heads_and_sealed_test300_predictions_after")
    return dict(
        fitted_heads_reference=fitted,
        full_prediction_reference=full,
        sealed_predictions_reference=test,
        prediction_seal_reference=sealed,
    )


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    """Only complete owned checks may grant prospective prediction readiness."""
    return int(
        len(data["predictions"]) == 816
        and len(data["heads"]) == 24
        and all(len(r["arms"]) == 24 for r in data["predictions"])
        and data["fitted_heads_parameters_unchanged"]
        and data["test300_label_access_count"] == 0
        and data["evaluator_vault_opened"] is False
        and len(checks) == len(REQUIRED)
        and {c["name"] for c in checks} == set(REQUIRED)
        and all(c["passed"] for c in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("missing") == coverage.get("excluded") == 0
    )


def claims(data: Json, checks: list[Json], coverage: Json) -> Json:
    """Report sealed readiness separately from every unmeasured TEST outcome."""
    score = ready(data, checks, coverage)
    verdict = "positive" if score else "disqualified"
    policies = data["policies"]
    return dict(
        experiment_id=EXPERIMENT,
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        random_seed=SEED,
        verdict_class=verdict,
        honest_verdict="complete_" + verdict + "_v845_truthfulqa_prospective_static",
        truthfulqa_static_predictions_ready_score=score,
        head_count=24,
        in_domain_head_count=10,
        zero_shot_transfer_head_count=14,
        cal_size=216,
        primary_arm=PRIMARY,
        test300_label_access_count=0,
        evaluator_vault_opened=False,
        label_access_count=516,
        label_access_roles=["TRAIN300", "CAL216"],
        cal216_touched_before_pure_cert=False,
        fitted_heads_parameters_unchanged=data["fitted_heads_parameters_unchanged"],
        scientific_efficacy_measured=False,
        target_certificate_claimed=False,
        generated_tokens=0,
        pure_cal216_fst_cp_summary=dict(
            primary_arm=PRIMARY,
            primary_alpha=0.1,
            delta_primary=0.05,
            confirmatory_hypothesis_count=1,
            other_arms_lanes_alphas_diagnostic_only=True,
            sampling_assumptions_established=False,
            arms={a: p["fst_cp"] for a, p in policies.items()},
        ),
        ecrc_phase_diagram_cal216={
            a: dict(
                **p["phase_diagram"],
                lanes={lane: p[lane] for lane in ["ecrc", "hoeffding", "empirical_bernstein"]},
            )
            for a, p in policies.items()
        },
        slice_conformal_evalues_cal216={a: p["slice"] for a, p in policies.items()},
        calibration_lane_inventory=[
            "Pure-CAL216 FST-CP",
            "e-CRC",
            "Empirical Bernstein",
            "Hoeffding",
            "SLICE",
            "HG-CRC",
            "DS-CP",
            "CSA",
            "CLIFT",
            "e-Closure",
        ],
        transfer_source_experiments=SOURCES,
        transfer_arms={a: dict(source=d, source_arm=n) for a, (d, n) in TRANSFERS.items()},
        rows=[
            dict(arm=a, **v, heldout_efficacy_evaluated=False)
            for a, v in data["diagnostics"].items()
        ],
        per_unit_rows=[
            dict(item_id=r["item_id"], static_role=r["static_role"], prediction_row=i)
            for i, r in enumerate(data["predictions"])
        ],
        access_audit=data["audit"],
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
    """Combine measured evidence, owned gates and independent repository health."""
    return dict(
        envelope(work, clock),
        **{
            k: v
            for k, v in claims(data, checks, coverage).items()
            if k not in envelope(work, clock)
        },
        **refs,
        source_root=work["root"],
        source_references=work["sources"],
        run_date=date,
        duration_s=clock["boundary"],
        health_run=health,
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        code_references=[ref(ROOT / p) for p in [*OWNED, TEST, SPEC]],
        methodology="Ten TRAIN300 CPU heads with five-fold OOF temperature selection strictly inside TRAIN300. Fourteen unchanged transfer heads from thirteen authorities. All fitted transforms, candidate thresholds and top category groups freeze before Pure-CAL216 certification. FST-CP n_min=29 stops at first failed frozen cut. Kotte v2 clipped-Kelly wealth uses 22 deterministic orders; empirical Bernstein and Hoeffding expose the scarcity frontier without universal dominance claims. HG-CRC uses simultaneous group/cut CP. DS-CP uses proximity weights, not density ratios. CSA uses predictable fixed mixtures; CLIFT uses simultaneous polarity bounds. SLICE Eq8 disjoint CAL pairs use a TRAIN-fixed residual score; full-CAL test candidate ratios do not support sequential products. e-Closure controls marginal wrong-submission loss, not conditional selective risk. Stratified selected-cohort sampling does not establish deployment exchangeability. TOUCKAN is a bounded tanh/polynomial binary-energy adaptation, not a tractable-moment reproduction. No model load, inference, generator update, TEST label access or TEST efficacy measurement. Direct CLI and outside-checkout numerical refit are the applicable artifact E2E checks.",
    )


def replay(path: Path) -> Json:
    """Independently refit numerical evidence so rehashed tampering cannot validate itself."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        require(checksum == canonical_hash(value), "artifact_checksum_drift")
        require(
            value["code_references"] == [ref(ROOT / p) for p in [*OWNED, TEST, SPEC]], "code_drift"
        )
        work = source(Path(value["source_root"]))
        require(value["source_references"] == work["sources"], "source_reference_drift")
        data = fit(work, clock_state())
        fitted = read(value["fitted_heads_reference"])
        require(
            all(
                fitted[k] == data[k]
                for k in ["heads", "choices", "categories", "policies", "frozen_parameters_sha256"]
            ),
            "head_drift",
        )
        require(
            read(value["full_prediction_reference"])["rows"] == data["predictions"]
            and read(value["sealed_predictions_reference"])["rows"] == data["predictions"][516:],
            "prediction_drift",
        )
        sealed = read(value["prediction_seal_reference"])
        require(
            sealed["payload_sha256"] == canonical_hash(data["predictions"])
            and sealed["source_references"] == work["sources"]
            and sealed["access_audit"] == data["audit"],
            "seal_drift",
        )
        expected = claims(data, value["gate_check_summary"], value["owned_statement_coverage"])
        require(all(value[k] == v for k, v in expected.items()), "claim_drift")
        for key in [
            "fitted_heads_reference",
            "sealed_predictions_reference",
            "full_prediction_reference",
            "prediction_seal_reference",
        ]:
            side = read(value[key])
            require(
                all(
                    side[k] == value[k]
                    for k in [
                        "experiment_id",
                        "task_id",
                        "milestone",
                        "gate_policy",
                        "random_seed",
                        "target_model",
                    ]
                )
                and all(
                    value["phase_timings_s"].get(k) == v for k, v in side["phase_timings_s"].items()
                ),
                "sidecar_provenance_drift",
            )
        return dict(
            passed=True, head_count=24, test300_label_access_count=0, evaluator_vault_opened=False
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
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
        checks.append(command(name, argv, raw / "logs", 600))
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
        result = command(name, argv, raw, 300)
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
    parser.add_argument("--date", default="20261209", choices=["20261209"])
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
                600,
            )
        )
        mark(clock, "cold_replay")
        for stage in ["preflight", "qualified"]:
            publish(candidate, build(work, data, refs, checks, coverage, health, args.date, clock))
            checks[:] = [
                r for r in checks if r["name"] not in ["verifier_check", "row_lint"]
            ] + run_checks(candidate, raw / stage, clock)
        mark(clock, "artifact_gates")
        progress("post_gate_health_run_before bounded_seconds=600")
        health = health_run(raw / "health")
        mark(clock, "health_run")
        progress("publication_before")
        mark(clock, "publication")
        value = build(work, data, refs, checks, coverage, health, args.date, clock)
        publish(args.output, value)
        progress(
            f"FINAL {value['honest_verdict']} heads=24 TRAIN=300 CAL=216 TEST300_labels=0 evaluator_vault_opened=False coverage={coverage['percent_covered']}"
        )
        return int(not value["truthfulqa_static_predictions_ready_score"])
    finally:
        stop.set()
        thread.join()
