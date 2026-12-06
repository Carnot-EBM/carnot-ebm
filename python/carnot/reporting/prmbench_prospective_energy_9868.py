"""REQ-REPORT-9868: freeze reasoning decisions without accessing TEST outcomes.

Small CPU selectors consume authenticated public features. Conditional accepted
risk, expected wrong-submission loss and retrospective CAL reuse remain distinct.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

from coverage import Coverage
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from carnot.reporting import dialogue_prospective_energy_9812 as base
from carnot.reporting.current_work_receipt import canonical_hash
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.qa_prospective_energy_9825 import cp_upper
from carnot.reporting.ragtruth_admission_v824 import require
from carnot.reporting.static_energy_v822 import objective, temperature
from carnot.reporting.v828_contract import verifier_check
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9868_v833_prmbench_prospective_energy"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_prmbench_prospective_energy_9868.py"
OWNED = ["python/carnot/reporting/prmbench_prospective_energy_9868.py", CLI]
POLICY, SEED = "current_milestone_only_v1", 8339868
PRIMARY, CONTROL = base.PRIMARY, base.CONTROL
ROLES = ["TRAIN300", "CAL100", "TEST200"]
TRAINED = [
    PRIMARY,
    CONTROL,
    "combined_rich",
    "legacy_raw_energy",
    "energy_donor",
    "length_only",
    "kan_tsl_energy",
    "svgp_kan_energy",
]
TRANSFERS = {
    "frozen_fever_localized_transfer": ("fever", PRIMARY),
    "frozen_fever_combined_transfer": ("fever", "combined_rich"),
    "frozen_qa_localized_transfer": ("qa", PRIMARY),
    "frozen_dialogue_localized_transfer": ("dialogue", PRIMARY),
    "frozen_general_localized_transfer": ("general", PRIMARY),
}
ARMS = [*TRAINED, *TRANSFERS]
ALPHAS = [0.1, 0.2, 0.4]
QUANTILES = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90]
GRID = np.arange(101) / 100.0
QA = ["cold_replay", "verifier_check", "row_lint"]
REQUIRED = [
    "owned_pytest",
    "ast_importer_check",
    "ruff",
    "format",
    "mypy",
    "spec",
    "owned_statement_coverage",
    *QA,
]
PINS = {
    "contract": (
        "results/experiment_9861_v833_contract.json",
        "sha256:629b451d4f39ec53f2f2de798b110914a7944b8019c560c3f5b9d49717d9636f",
    ),
    "authority": (
        "results/experiment_9862_v833_prmbench_cohort_authority.json",
        "sha256:3a4eb21184d25a8cc42551a3c652b2f65ad6cc6e8892adba1e62b59754bc6e57",
    ),
    "admission": (
        "results/experiment_9867_v833_prmbench_admission.json",
        "sha256:3bdb055c1b03a0c3bab664791a91e19f1a857288a2bd32b6f9d12def81f44479",
    ),
}
VAULT_SHA = "sha256:8948ed465f8d033061de1120cda983f9911493d27888a4ea639d59b5701c2454"
write, publish = base.write, base.publish


def progress(phase: str) -> None:
    """Flushing lets operators distinguish ongoing CPU work from a stalled child."""
    print("[exp9868] " + phase, flush=True)


def read(reference: Json) -> Json:
    """Reject evaluator aliases before hashing, so forbidden bytes never enter memory."""
    require(
        "label" not in str(Path(reference["path"]).resolve()).lower(), "evaluator_access_forbidden"
    )
    return base.read(reference)


def population(rows: list[Json]) -> None:
    """Require sealed order and disjoint roles before any target derivation."""
    require(
        len(rows) == len({r["item_id"] for r in rows}) == 600
        and [r["selection_order"] for r in rows] == list(range(600))
        and [r["static_role"] for r in rows]
        == [ROLES[0]] * 300 + [ROLES[1]] * 100 + [ROLES[2]] * 200
        and all(r["item_id"].startswith("prmbench/preview:") for r in rows),
        "population_drift",
    )


def labels_for(rows: list[Json]) -> Any:
    """The sealed parity rule is permitted only for TRAIN and CAL, never TEST."""
    require(
        bool(rows)
        and len({r["static_role"] for r in rows}) == 1
        and all(
            (r["static_role"] == "TRAIN300" and 0 <= r["selection_order"] < 300)
            or (r["static_role"] == "CAL100" and 300 <= r["selection_order"] < 400)
            for r in rows
        ),
        "label_role_forbidden",
    )
    return np.asarray([r["selection_order"] % 2 for r in rows], dtype=np.float64)


def source(root: Path) -> Json:
    """Authenticate public custody without importing another V833 experiment's state."""
    progress("read_frozen_references_before")
    refs = {k: dict(path=str((root / p).resolve()), sha256=h) for k, (p, h) in PINS.items()}
    inputs = {k: read(r) for k, r in refs.items()}
    authority, admission = inputs["authority"], inputs["admission"]
    refs.update(
        public_seal=authority["seal_reference"],
        roster=authority["public_roster_reference"],
        protocol=authority["protocol_reference"],
        features=admission["static_views_reference"],
    )
    seal, public, sealed, view = [
        read(refs[k]) for k in ["public_seal", "roster", "protocol", "features"]
    ]
    protocol = {
        k: v
        for k, v in sealed.items()
        if k not in {"gate_policy", "phase_timings_s", "runner_identity"}
    }
    require(
        protocol == authority["preregistered_protocol"]
        and seal["public_roster_reference"] == refs["roster"]
        and seal["protocol_reference"] == refs["protocol"]
        and authority["evaluator_labels_reference"]["sha256"] == VAULT_SHA
        and admission["label_access_count"] == 0,
        "protocol_or_seal_drift",
    )
    require(
        protocol["zero_leakage_pure_cal100"]["fst_cp"]["quantiles"] == QUANTILES
        and len({r["question_sha256"] for r in public["rows"]}) == 600,
        "independent_population_drift",
    )
    rows = [r for role in ROLES for r in view["splits"][role]]
    population(rows)
    population(public["rows"])
    keys = ["item_id", "selection_order", "static_role", "answer_token_count", "category"]
    require(
        [{k: r[k] for k in keys} for r in rows]
        == [{k: r[k] for k in keys} for r in public["rows"]],
        "roster_drift",
    )
    names = {
        PRIMARY: protocol[PRIMARY],
        CONTROL: protocol[CONTROL],
        "raw_energy": base.LEGACY_NAMES,
    }
    require(view["feature_names"] == names, "feature_names_drift")
    for row in rows:
        for group, columns in names.items():
            values = np.asarray(row["features"][group], dtype=np.float64)
            require(
                values.shape == (len(columns),) and np.isfinite(values).all(),
                "feature_shape_or_finiteness",
            )
    frozen = {}
    for domain, number in [("fever", 9838), ("qa", 9825), ("dialogue", 9812), ("general", 9799)]:
        retained = inputs["contract"][f"retained_exp{number}_reference"]
        prior = read(retained)
        refs[domain + "_authority"] = retained
        refs[domain] = prior["fitted_heads_reference"]
        frozen[domain] = read(refs[domain])["heads"]
    require(
        all(frozen[d][a]["kind"] == "linear" for d, a in TRANSFERS.values()), "transfer_kind_drift"
    )
    progress("read_frozen_references_after")
    return dict(
        root=str(root),
        rows=[
            dict({k: r[k] for k in keys}, features={g: r["features"][g] for g in names})
            for r in rows
        ],
        protocol=protocol,
        frozen_heads=frozen,
        source_references=refs,
        evaluator_labels_reference=authority["evaluator_labels_reference"],
    )


def raw_score(head: Json, rows: list[Json]) -> Any:
    """Exported TRAIN parameters fully specify portable energy-gap predictions."""
    if head["kind"] == "spline_ridge":
        scalar = (raw_score(head["input_head"], rows) - head["center"]) / head["scale"]
        return base.spline_basis(scalar, head["knots"]) @ head["coefficients"]
    if head["kind"] == "sparse_gp_ridge":
        phi, _ = base.gp_basis(head, rows)
        return head["bias"] + phi @ head["weights"]
    if head["kind"] == "length_only":
        x = base.matrix(rows, [CONTROL])[:, :1]
        return ((x - head["mean"]) / head["std"]) @ head["weights"] + head["bias"]
    return base.raw_score(head, rows)


def train(arm: str, rows: list[Json], y: Any, primary: Json) -> Json:
    """Use the sealed ridge loss for every adaptation, refitting all TRAIN transforms."""
    require(
        bool(rows)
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
            else PRIMARY
        ]
    )
    x = base.matrix(rows, groups, arm == "combined_rich")
    if arm == "length_only":
        x = x[:, :1]
    mean, std = x.mean(0), x.std(0, ddof=0)
    std[std == 0.0] = 1.0
    phi = np.column_stack((np.ones(len(rows)), (x - mean) / std))
    head: Json = dict(
        kind="length_only" if arm == "length_only" else "linear",
        feature_groups=groups,
        drop_shared_length=arm == "combined_rich",
        mean=mean.tolist(),
        std=std.tolist(),
    )
    if arm == "energy_donor":
        indices = np.random.default_rng(SEED).permutation(len(rows))
        head.update(
            donor_indices=indices.tolist(), donor_changed_label_count=int(np.sum(y != y[indices]))
        )
        y = y[indices]
    if arm == "kan_tsl_energy":
        scalar = raw_score(primary, rows)
        center, scale = float(scalar.mean()), float(scalar.std()) or 1.0
        knots = np.r_[np.repeat(-3.0, 3), np.linspace(-3.0, 3.0, 9), np.repeat(3.0, 3)]
        phi = base.spline_basis((scalar - center) / scale, knots)
        head = dict(
            kind="spline_ridge",
            input_head=deepcopy(primary),
            center=center,
            scale=scale,
            knots=knots.tolist(),
            citations=["https://arxiv.org/abs/2503.01195", "https://arxiv.org/abs/2506.14167"],
            adaptation="Fixed cubic spline binary energy-gap ridge; separate temperature, not joint TSL or generative KAEM reproduction",
        )
    elif arm == "svgp_kan_energy":
        z = (x - mean) / std
        indices = np.linspace(0, len(rows) - 1, 16, dtype=int)
        inducing = z[indices]
        lower = np.linalg.cholesky(base.rbf_kernel(inducing, inducing) + 1e-6 * np.eye(16))
        head.update(
            kind="sparse_gp_ridge",
            inducing_points=inducing.tolist(),
            cholesky=lower.tolist(),
            inducing_item_ids=[rows[i]["item_id"] for i in indices],
            citation="https://arxiv.org/abs/2512.05306",
            adaptation="Whitened additive sparse GP features and ridge point coefficients; no variational posterior or ELBO; not full SVGP KAN",
        )
        features, _ = base.gp_basis(head, rows)
        phi = np.column_stack((np.ones(len(rows)), features))
    result = minimize(
        objective,
        np.zeros(phi.shape[1]),
        args=(phi, y),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=2000, gtol=1e-7, ftol=1e-12),
    )
    require(
        result.success and np.isfinite(result.x).all() and np.isfinite(result.fun),
        "nonconvergence:" + arm,
    )
    head.update(
        coefficients=result.x.tolist(),
        weights=result.x[1:].tolist(),
        bias=float(result.x[0]),
        optimizer_success=True,
        optimizer_loss=float(result.fun),
        iterations=int(result.nit),
        training_support=len(rows),
        fit_role="TRAIN300",
        fit_item_ids=[r["item_id"] for r in rows],
        objective="mean binary logloss + 0.005*sum(nonintercept theta**2)",
        optimizer_options=dict(ftol=1e-12, gtol=1e-7, maxiter=2000),
    )
    return head


def pure_fit(rows: list[Json], y: Any, frozen: Json) -> tuple[Json, Json]:
    """Freeze pooled OOF temperatures and quantile cuts before seeing any CAL input."""
    require(
        len(rows) == 300 and all(r["static_role"] == "TRAIN300" for r in rows), "pure_train_only"
    )
    oof = {a: np.empty(300) for a in ARMS}
    folds = []
    assignments = np.arange(300) // 2 % 5
    for fold in range(5):
        progress(f"oof_fold_{fold}_before")
        train_idx, valid_idx = (
            np.flatnonzero(assignments != fold),
            np.flatnonzero(assignments == fold),
        )
        train_rows, valid_rows = [rows[i] for i in train_idx], [rows[i] for i in valid_idx]
        fitted: Json = {}
        for arm in ARMS:
            progress(f"oof_fold_{fold}_arm_{arm}")
            if arm in TRANSFERS:
                domain, prior = TRANSFERS[arm]
                head = deepcopy(frozen[domain][prior])
            else:
                head = train(arm, train_rows, y[train_idx], fitted.get(PRIMARY, {}))
            fitted[arm] = head
            oof[arm][valid_idx] = raw_score(head, valid_rows)
        folds.append(
            dict(fold=fold, train_indices=train_idx.tolist(), validation_indices=valid_idx.tolist())
        )
        progress(f"oof_fold_{fold}_after")
    heads: Json = {}
    choices = {}
    for arm in ARMS:
        progress("full_train_and_freeze_before_" + arm)
        chosen, losses = temperature(oof[arm], y)
        if arm in TRANSFERS:
            domain, prior = TRANSFERS[arm]
            head = deepcopy(frozen[domain][prior])
            head["source_calibration"] = deepcopy(head["calibration"])
        else:
            head = train(arm, rows, y, heads.get(PRIMARY, {}))
        cuts = np.unique(np.quantile(expit(oof[arm] / chosen), QUANTILES, method="linear")).tolist()
        head["calibration"] = dict(
            temperature=chosen, calibration_role="TRAIN300_OOF5", cal100_touched_before_cert=False
        )
        heads[arm] = head
        choices[arm] = dict(
            temperature=chosen,
            temperature_logloss=losses,
            folds=folds,
            oof_raw_logits=oof[arm].tolist(),
            threshold_sequence=cuts,
            quantiles=QUANTILES,
            selection_role="TRAIN300 only",
            cal100_access_for_sequence=False,
            fold_assignment="within parity class round-robin index%5",
            fit_item_ids=[r["item_id"] for r in rows],
        )
        progress("full_train_and_freeze_after_" + arm)
    return heads, choices


def validate_cal(p: Any, y: Any) -> None:
    """Fail closed on wrong supports and invalid probabilities before risk inversion."""
    require(
        p.shape == y.shape == (100,)
        and np.isfinite(p).all()
        and ((p >= 0) & (p <= 1)).all()
        and np.isin(y, [0, 1]).all(),
        "invalid_cal_population",
    )


def fst_cp(probabilities: Any, labels: Any, cuts: list[float], delta: float = 0.05) -> Json:
    """A TRAIN-frozen sequence stops at its first failure, including empty support."""
    p, y = np.asarray(probabilities), np.asarray(labels)
    validate_cal(p, y)
    require(
        bool(cuts) and cuts == sorted(set(cuts)) and all(0 <= t <= 1 for t in cuts),
        "invalid_fixed_sequence",
    )
    targets = {}
    for alpha in ALPHAS:
        tested, chosen, stopped = [], None, None
        for threshold in cuts:
            accepted = p <= threshold
            n, k = int(accepted.sum()), int(y[accepted].sum())
            upper = cp_upper(k, n, delta)
            passed = upper is not None and upper <= alpha
            row = dict(
                threshold=threshold, accepted_count=n, errors=k, upper_risk=upper, passed=passed
            )
            tested.append(row)
            if not passed:
                stopped = threshold
                break
            chosen = row
        targets[str(alpha)] = dict(
            alpha=alpha,
            certified=chosen is not None,
            threshold=chosen["threshold"] if chosen else None,
            accepted_count=chosen["accepted_count"] if chosen else 0,
            upper_risk=chosen["upper_risk"] if chosen else None,
            stopped_at=stopped,
            tested=tested,
        )
    return dict(
        targets=targets,
        delta=delta,
        multiplicity_factor=1,
        threshold_sequence=cuts,
        sequence_source="TRAIN300 OOF only",
        cal100_access_for_sequence=False,
        nonempty_cal_support_guaranteed=False,
        empty_set_certifiable=False,
        citations=["https://arxiv.org/abs/2609.37493", "https://arxiv.org/abs/2606.08969"],
        scope="Per fixed arm/alpha under valid binomial accepted errors; no joint guarantee unless family delta is used",
    )


def eclosure(probabilities: Any, labels: Any, cuts: list[float]) -> Json:
    """Spend Algorithm 1's augmented-sample slack without claiming CP improvement.

    Rank cells cover every possible score for this finite threshold loss family.
    Binary hypothetical labels exhaust the remaining unknown state. Equal-share
    recertification can enlarge e-values while leaving binary decisions equal.
    """
    p, y = np.asarray(probabilities), np.asarray(labels)
    thresholds = np.r_[-1.0, cuts]
    envelope = np.r_[0.0, np.ones(len(cuts))]
    losses = y[:, None] * (p[:, None] <= thresholds)
    counts, size = losses.sum(axis=0), len(y) + 1
    targets = {}
    for alpha in ALPHAS:
        baseline = int(np.flatnonzero(counts + envelope <= size * alpha)[-1])
        feasible = np.ones(len(thresholds), dtype=bool)
        states = []
        for score in sorted(set([*cuts, 1.0])):
            for label in [0, 1]:
                hypothetical = label * (score <= thresholds)
                replacements = counts[None, :] - losses + hypothetical
                legal = replacements + envelope <= size * alpha
                indices = np.where(legal, np.arange(len(thresholds)), 0).max(axis=1)
                total = float(hypothetical[baseline] + losses[np.arange(len(y)), indices].sum())
                slack = size * alpha - total
                require(slack >= -1e-10, "invalid_augmented_crc_budget")
                allowance = max(0.0, slack) / size
                feasible &= hypothetical - hypothetical[baseline] <= allowance + 1e-12
                states.append(
                    dict(
                        score=float(score),
                        label=label,
                        total_loss=total,
                        slack=slack,
                        allowance=allowance,
                        baseline_evalue=float(hypothetical[baseline] / alpha),
                        recertified_evalue=float((hypothetical[baseline] + allowance) / alpha),
                    )
                )
        chosen = int(np.flatnonzero(feasible)[-1])
        require(chosen >= baseline, "recertification_did_not_preserve_baseline")
        targets[str(alpha)] = dict(
            alpha=alpha,
            threshold=float(thresholds[chosen]),
            baseline_threshold=float(thresholds[baseline]),
            accepted_count=int(np.sum(p <= thresholds[chosen])),
            strictly_enlarged_action=chosen > baseline,
            certified=True,
            states=states,
            baseline_crc_corrected_loss=float((counts[baseline] + envelope[baseline]) / size),
        )
    return dict(
        targets=targets,
        citation="https://arxiv.org/abs/2610.35821",
        algorithm="Algorithm 1, Eq3.4-3.7",
        threshold_sequence=cuts,
        loss="y*1(p<=threshold)",
        risk="expected wrong-submission loss",
        safe_endpoint=-1.0,
        conditional_accepted_risk_certificate=False,
        strict_improvement_guaranteed=False,
        validity="Requires finite exchangeability conditional on frozen TRAIN choices; corpus stratification does not prove it",
    )


def score_evalues(p: Any, y: Any) -> Json:
    """SCoRE Eq4.1 controls marginal deployment risk, not risk conditional on accepting."""
    errors = np.asarray([np.sum(y[p <= t]) for t in GRID])
    size = len(y) + 1
    targets = {}
    for alpha in ALPHAS:
        budget = size * alpha
        breaks = budget - np.arange(size)
        breaks = breaks[(breaks >= 0) & (breaks <= 1)]
        losses = np.unique(np.r_[0.0, 1.0, breaks, np.nextafter(breaks[breaks < 1], 1.0)])
        values = []
        for score in GRID:
            candidates = []
            for loss in losses:
                legal = np.flatnonzero(errors + loss * (score <= GRID) <= budget)
                j = int(legal[-1]) if len(legal) else -1
                denominator = float(errors[j] + loss)
                candidates.append(
                    (size / denominator if denominator else math.inf)
                    if j >= 0 and score <= GRID[j]
                    else 0.0
                )
            values.append(float(min(candidates)))
        targets[str(alpha)] = dict(evalues=values, deploy=[v >= 1 / alpha for v in values])
    return dict(
        targets=targets,
        grid=GRID.tolist(),
        citation="https://arxiv.org/abs/2603.24704",
        risk="expected marginal deployment risk; not conditional accepted risk",
    )


def certify(probabilities: Any, labels: Any) -> Json:
    """CAL-temperature reuse is descriptive even when a numerical bound is small."""
    p, y = np.asarray(probabilities), np.asarray(labels)
    validate_cal(p, y)
    policies: Json = {}
    for method in ["safer_clopper_pearson_cal100", "scrc_hoeffding_cal100"]:
        grid: list[Json] = []
        for threshold in GRID:
            accepted = p <= threshold
            n, k = int(accepted.sum()), int(y[accepted].sum())
            upper = (
                cp_upper(k, n, 0.05 / 101)
                if method.startswith("safer")
                else (min(1.0, k / n + math.sqrt(math.log(101 / 0.05) / (2 * n))) if n else None)
            )
            grid.append(
                dict(threshold=float(threshold), accepted_count=n, errors=k, upper_risk=upper)
            )
        targets = {}
        for alpha in ALPHAS:
            legal = [r for r in grid if r["accepted_count"] and r["upper_risk"] <= alpha]
            chosen = (
                min(legal, key=lambda r: (-r["accepted_count"], r["threshold"])) if legal else None
            )
            targets[str(alpha)] = dict(
                alpha=alpha,
                certified=chosen is not None,
                threshold=chosen["threshold"] if chosen else None,
                accepted_count=chosen["accepted_count"] if chosen else 0,
                upper_risk=chosen["upper_risk"] if chosen else None,
            )
        policies[method] = dict(
            targets=targets,
            grid=grid,
            delta=0.05,
            grid_delta=0.05 / 101,
            calibration_role="CAL100",
            empty_set_certifiable=False,
        )
    policies.update(
        score_evalue_cal100=score_evalues(p, y),
        descriptive_only=True,
        target_certificate_claimed=False,
    )
    return policies


def prediction(head: Json, rows: list[Json], policy: Json) -> list[Json]:
    """Portable predictions contain policy decisions and never correctness outcomes."""
    raw = raw_score(head, rows)
    cal = head["calibration"]
    p = expit(
        cal.get("platt_slope", 1.0) * raw / cal["temperature"] + cal.get("platt_intercept", 0.0)
    )
    require(np.isfinite(raw).all() and np.isfinite(p).all(), "nonfinite_predictions")
    output = []
    for logit, value in zip(raw, p, strict=True):
        selected = {}
        for method, settings in policy.items():
            if not isinstance(settings, dict) or "targets" not in settings:
                continue
            selected[method] = {
                a: bool(target["deploy"][min(100, int(np.ceil(value * 100)))])
                if method == "score_evalue_cal100"
                else target["threshold"] is not None and bool(value <= target["threshold"])
                for a, target in settings["targets"].items()
            }
        output.append(
            dict(
                raw_logit=float(logit),
                probability=float(value),
                decision=base.decision(float(value)),
                selective_accept=selected,
            )
        )
    return output


def fit(work: Json) -> Json:
    """Freeze every Lane B choice before deriving permitted CAL labels."""
    rows = work["rows"]
    population(rows)
    y = labels_for(rows[:300])
    audit: list[Json] = [
        dict(phase="train300_fit", label_item_ids=[r["item_id"] for r in rows[:300]])
    ]
    pure, choices = pure_fit(rows[:300], y, work["frozen_heads"])
    audit.append(
        dict(
            phase="pure_heads_temperatures_and_sequences_frozen",
            sha256=canonical_hash(dict(heads=pure, choices=choices)),
            cal100_touched_before_cert=False,
        )
    )
    progress("cal100_label_derivation_before")
    cy = labels_for(rows[300:400])
    audit.append(
        dict(phase="cal100_certification", label_item_ids=[r["item_id"] for r in rows[300:400]])
    )
    progress("cal100_label_derivation_after")
    heads: Json = {}
    lane_a, lane_b, diagnostics = {}, {}, {}
    predictions = [
        dict(item_id=r["item_id"], static_role=r["static_role"], arms={}, pure_arms={})
        for r in rows
    ]
    for arm in ARMS:
        progress("calibrate_and_predict_before_" + arm)
        if arm in TRANSFERS:
            domain, prior = TRANSFERS[arm]
            head = deepcopy(work["frozen_heads"][domain][prior])
        else:
            head = deepcopy(pure[arm])
            chosen, losses = temperature(raw_score(head, rows[300:400]), cy)
            head["calibration"] = dict(
                temperature=chosen,
                temperature_logloss=losses,
                calibration_role="CAL100",
                temperature_item_ids=[r["item_id"] for r in rows[300:400]],
            )
        heads[arm] = head
        cal = head["calibration"]
        p = expit(
            cal.get("platt_slope", 1.0) * raw_score(head, rows) / cal["temperature"]
            + cal.get("platt_intercept", 0.0)
        )
        lane_a[arm] = certify(p[300:400], cy)
        bp = expit(raw_score(pure[arm], rows[300:400]) / pure[arm]["calibration"]["temperature"])
        cuts = choices[arm]["threshold_sequence"]
        lane_b[arm] = dict(
            fst_cp_cal100=fst_cp(bp, cy, cuts),
            fst_cp_family_cal100=fst_cp(bp, cy, cuts, 0.05 / (len(ARMS) * len(ALPHAS))),
            eclosure_cal100=eclosure(bp, cy, cuts),
            descriptive_only=False,
            sampling_assumptions_established=False,
            cal100_touched_before_cert=False,
        )
        diagnostics[arm] = {
            "TRAIN300": base.metrics(y, p[:300]),
            "CAL100": base.metrics(cy, p[300:400]),
        }
        for field, current, policy in [
            ("arms", head, lane_a[arm]),
            ("pure_arms", pure[arm], lane_b[arm]),
        ]:
            for row, value in zip(predictions, prediction(current, rows, policy), strict=True):
                row[field][arm] = value
        progress("calibrate_and_predict_after_" + arm)
    return dict(
        heads=dict(
            heads=heads,
            pure_heads=pure,
            lane_a_policies=lane_a,
            lane_b_policies=lane_b,
            protocol=work["protocol"],
            donor_seed=SEED,
            dtype="float64",
            donor_indices=heads["energy_donor"]["donor_indices"],
            donor_changed_label_count=heads["energy_donor"]["donor_changed_label_count"],
        ),
        predictions=predictions,
        pure_cal100_oof_temperatures=choices,
        train_cal_diagnostics=diagnostics,
        access_audit=audit,
        test200_label_access_count=0,
    )


def metadata(date: str, phases: Json) -> Json:
    """Current CPU work must not inherit a retained generator's model activity."""
    return dict(
        experiment_id=9868,
        task_id="exp9868-prmbench-prospective-energy",
        milestone="2026.12.833",
        run_date=date,
        gate_policy=POLICY,
        inference_substrate="no_model_load_v833_prmbench_static",
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        target_model="not_applicable_no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        random_seed=SEED,
        runner_identity=dict(cli=CLI, executable=sys.executable, numpy_version=np.__version__),
        phase_timings_s=dict(phases),
        phase_timing_basis="measured cumulative seconds from monotonic start; timings never gate",
    )


def seal(data: Json, raw: Path, meta: Json, work: Json) -> Json:
    """Bind portable parameters and both label-free prediction lanes before evaluation."""
    progress("prediction_sealing_before")
    heads = write(
        raw / "fitted_heads.json",
        dict(
            meta, **data["heads"], pure_cal100_oof_temperatures=data["pure_cal100_oof_temperatures"]
        ),
    )
    full = write(
        raw / "full600_predictions.json",
        dict(meta, rows=data["predictions"], fitted_heads_reference=heads),
    )
    test = write(
        raw / "test200_predictions.json",
        dict(meta, rows=data["predictions"][400:], fitted_heads_reference=heads),
    )
    refs = dict(
        fitted_heads_reference=heads, full_prediction_reference=full, test_prediction_reference=test
    )
    sealed = write(
        raw / "prediction_seal.json",
        dict(
            meta,
            **refs,
            full_item_count=600,
            test_item_count=200,
            predictions_per_item=13,
            pure_predictions_per_item=13,
            test200_label_access_count=0,
            cal100_touched_before_pure_cert=False,
            evaluator_vault_opened=False,
            access_audit=data["access_audit"],
            source_references=work["source_references"],
            evaluator_labels_reference=work["evaluator_labels_reference"],
            payload_sha256=canonical_hash(refs),
        ),
    )
    progress("prediction_sealing_after")
    return dict(refs, prediction_seal_reference=sealed)


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Current gates include every AST-importing test and every owned statement."""
    raw.mkdir(parents=True, exist_ok=True)
    consumers = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in consumers if p.startswith("tests/"))})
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
    checks = []
    for name, argv in jobs:
        progress(name + "_before")
        checks.append(command(name, argv, raw / "logs", 300.0))
        progress(name + "_after")
    checks.append(
        dict(
            name="ast_importer_check",
            passed=True,
            importers=consumers,
            tested=tests,
            method="Python AST static imports and literal dynamic imports",
        )
    )
    cov = Coverage(data_file=str(raw / "coverage"), config_file=False)
    cov.set_option("report:exclude_lines", [])
    cov.load()
    files: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), excluded=excluded, missing=missing)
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
            passed=bool(total) and missing_total == 0 and coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    return checks, coverage


def health_run(raw: Path) -> Json:
    """The full suite is bounded repository health and cannot change current readiness."""
    progress("repository_health_before")
    receipt = command(
        "repository_python", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], raw, 180.0
    )
    failures = [
        line
        for key in ["stdout_reference", "stderr_reference"]
        for line in Path(receipt[key]["path"]).read_text(errors="replace").splitlines()
        if any(marker in line for marker in ["FAILED", "ERROR", "E   "])
    ]
    progress("repository_health_after")
    return dict(
        ran=[receipt],
        passed=[receipt["name"]] if receipt["passed"] else [],
        failed=[] if receipt["passed"] else [receipt["name"]],
        timeouts=[receipt["name"]] if receipt["timed_out"] else [],
        wall_time_s=receipt["wall_time_s"],
        failure_details=failures,
        affects_gate=False,
    )


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    """Absent checks fail closed; measured speed and historical health never gate."""
    return int(
        len(data.get("predictions", [])) == 600
        and set(REQUIRED) <= {r["name"] for r in checks}
        and all(r["passed"] for r in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("excluded") == 0
        and coverage.get("missing") == 0
    )


def build(
    work: Json,
    data: Json,
    refs: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    date: str,
    duration: float,
    phases: Json,
) -> Json:
    """Readiness means sealed predictions passed checks, never demonstrated TEST efficacy."""
    score = ready(data, checks, coverage)
    verdict = "positive" if score else "disqualified"
    lane_a, lane_b = data["heads"]["lane_a_policies"], data["heads"]["lane_b_policies"]
    summaries = {
        method + "_summary": dict(
            descriptive_only=True,
            target_certificate_claimed=False,
            arms={a: p[method] for a, p in lane_a.items()},
        )
        for method in [
            "safer_clopper_pearson_cal100",
            "score_evalue_cal100",
            "scrc_hoeffding_cal100",
        ]
    }
    return dict(
        metadata(date, phases),
        **refs,
        **summaries,
        root=work["root"],
        duration_s=duration,
        honest_verdict="complete_" + verdict + "_v833_prmbench_prospective_static",
        verdict_class=verdict,
        prmbench_static_predictions_ready_score=score,
        arm_count=13,
        primary_arm=PRIMARY,
        test200_label_access_count=0,
        test200_labels_accessed=False,
        evaluator_vault_opened=False,
        cal100_touched_before_pure_cert=False,
        label_access_count=400,
        label_access_roles=ROLES[:2],
        evaluator_labels_reference=work["evaluator_labels_reference"],
        source_references=work["source_references"],
        code_references=[base.ref(ROOT / p) for p in [*OWNED, TEST]],
        pure_cal100_oof_temperatures=data["pure_cal100_oof_temperatures"],
        pure_cal100_oof_quantile_fst_cp_summary=dict(
            arms={a: p["fst_cp_cal100"] for a, p in lane_b.items()},
            family_adjusted_arms={a: p["fst_cp_family_cal100"] for a, p in lane_b.items()},
            delta=0.05,
            family_delta=0.05 / 39,
            multiplicity_factor=1,
            cal100_access_for_sequence=False,
            nonempty_cal_support_guaranteed=False,
            sampling_assumptions_established=False,
            target_certificate_claimed=False,
            validity="Binomial accepted errors required; factor one per arm/alpha, separate family delta=.05/(13*3); no threshold-grid penalty",
        ),
        pure_cal100_eclosure_summary_2610_35821=dict(
            arms={a: p["eclosure_cal100"] for a, p in lane_b.items()},
            citation="https://arxiv.org/abs/2610.35821",
            risk="expected wrong-submission loss",
            cp_slack_improvement_claimed=False,
            target_certificate_claimed=False,
            sampling_assumptions_established=False,
            strict_action_improvement_guaranteed=False,
        ),
        train_cal_diagnostics=data["train_cal_diagnostics"],
        rows=[
            dict(arm=a, **v, heldout_efficacy_evaluated=False)
            for a, v in data["train_cal_diagnostics"].items()
        ],
        per_unit_rows=[
            dict(item_id=r["item_id"], static_role=r["static_role"], prediction_row=i)
            for i, r in enumerate(data["predictions"])
        ],
        access_audit=data["access_audit"],
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        health_run=health,
        preconditions_checked=dict(
            authenticated_exp9861_exp9862_exp9867=True,
            public_features_authenticated=True,
            independent_question_count=600,
            authorized_train_cal_derivations_only=True,
            cal100_touched_before_pure_cert=False,
            test200_labels_accessed=False,
            source_transfer_parameters_unchanged=True,
            exp9869_imports=False,
            model_loaded=False,
        ),
        sample_size_budget=dict(
            TRAIN300=300,
            CAL100=100,
            TEST200=200,
            label_access_count=400,
            test_labels_decoded=0,
            independent_test_efficacy_evaluated=False,
        ),
        current_work_receipts=[
            dict(
                scope="current",
                operation="cpu_prmbench_head_fit_oof_calibrate_seal",
                state="completed",
                model_loaded=False,
                generated_tokens=0,
                trained_prmbench_heads=8,
                frozen_transfer_heads=5,
                pure_cal_heads=13,
                fitted_heads_reference=refs["fitted_heads_reference"],
                source_seal_reference=work["source_references"]["public_seal"],
            )
        ],
        methodology="Authenticated Exp9861/9862/9867 public features. Eight TRAIN300 ridge-logloss heads; five source-frozen transfer heads retain source calibration in Lane A. KAN spline energy-gap adaptation cites KAN-TSL2503.01195 and KAEM2506.14167; separate temperature, not joint TSL or generative KAEM. Sparse GP2512.05306 uses fixed additive whitened features, ridge point coefficients, no variational posterior/ELBO. Lane A CAL temperatures for target fits plus SAFER CP101 and SCRC Hoeffding101 are descriptive; SCoRE Eq4.1 controls marginal risk, distinct from accepted-risk CP. Lane B deterministic parity-class round-robin OOF5 refits all transforms and input heads; TRAIN temperatures and quantile sequences freeze before CAL outcomes. Fixed-sequence CP stops on first failure including empty support: TRAIN quantiles cannot guarantee CAL support. Report factor-one per-arm/alpha and sealed family delta .05/39 separately, no grid divisor. E-closure Algorithm1 enumerates every hypothetical score-rank cell/binary label and replacement calibration sample, spends augmented slack, and preserves baseline CRC. It controls expected wrong-submission loss under finite exchangeability, not CP slack; deterministic binary actions may remain equal. Balanced selection proves neither iid binomial errors nor exchangeability; no unconditional certificate or TEST efficacy/superiority claim. TEST vault never opened or hashed; generator weights untouched.",
    )


def replay(path: Path) -> Json:
    """Refit from authenticated public operands so rehashed claims cannot verify themselves."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        require(checksum == canonical_hash(value), "artifact_checksum_drift")
        require(
            value["code_references"] == [base.ref(ROOT / p) for p in [*OWNED, TEST]], "code_drift"
        )
        work = source(Path(value["root"]))
        data = fit(work)
        heads = read(value["fitted_heads_reference"])
        require(
            all(heads[k] == v for k, v in data["heads"].items())
            and heads["pure_cal100_oof_temperatures"] == data["pure_cal100_oof_temperatures"],
            "head_drift",
        )
        for key, expected in [
            ("full_prediction_reference", data["predictions"]),
            ("test_prediction_reference", data["predictions"][400:]),
        ]:
            actual = read(value[key])
            require(
                actual["rows"] == expected
                and actual["fitted_heads_reference"] == value["fitted_heads_reference"],
                "prediction_drift",
            )
        refs = {
            k: value[k]
            for k in [
                "fitted_heads_reference",
                "full_prediction_reference",
                "test_prediction_reference",
            ]
        }
        sealed = read(value["prediction_seal_reference"])
        expected_seal = dict(
            **refs,
            payload_sha256=canonical_hash(refs),
            access_audit=data["access_audit"],
            source_references=work["source_references"],
            evaluator_labels_reference=work["evaluator_labels_reference"],
            full_item_count=600,
            test_item_count=200,
            predictions_per_item=13,
            pure_predictions_per_item=13,
            test200_label_access_count=0,
            cal100_touched_before_pure_cert=False,
            evaluator_vault_opened=False,
        )
        require(all(sealed[k] == v for k, v in expected_seal.items()), "seal_drift")
        refs["prediction_seal_reference"] = value["prediction_seal_reference"]
        expected_value = build(
            work,
            data,
            refs,
            value["gate_check_summary"],
            value["owned_statement_coverage"],
            value["health_run"],
            value["run_date"],
            value["duration_s"],
            value["phase_timings_s"],
        )
        require(
            all(value.get(k) == v for k, v in expected_value.items() if k != "runner_identity"),
            "aggregate_drift",
        )
        return dict(passed=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def run_checks(candidate: Path, raw: Path) -> list[Json]:
    """Check a concrete candidate outside the checkout before canonical publication."""
    py = str(ROOT / ".venv/bin/python")
    jobs = [
        ("cold_replay", ["env", "--chdir=/tmp", py, str(ROOT / CLI), "--verify", str(candidate)]),
        ("verifier_check", [py, "scripts/adversarial_verify.py", "--json", str(candidate)]),
        ("row_lint", [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]
    checks = []
    for name, argv in jobs:
        progress(name + "_before")
        receipt = command(name, argv, raw, 300.0)
        checks.append(verifier_check(receipt) if name == "verifier_check" else receipt)
        progress(name + "_after")
    return checks


def main(argv: list[str] | None = None) -> int:
    """Measure, qualify and record bounded health before publishing exactly one deliverable."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261206")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    if args.verify:
        result = replay(args.verify)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    if args.date != "20261206":
        parser.error("date must be20261206")
    began = time.monotonic()
    raw = args.raw or ROOT / "results/raw" / NAME / str(time.time_ns())
    phases: Json = {}
    progress("authentication_before")
    work = source(ROOT)
    phases["01_authentication_complete"] = time.monotonic() - began
    progress("authentication_after fitting_before")
    data = fit(work)
    phases["02_fit_complete"] = time.monotonic() - began
    require(phases["02_fit_complete"] <= 3300, "measurement_process_safety_deadline")
    progress("fitting_after")
    refs = seal(data, raw, metadata(args.date, phases), work)
    progress("owned_gates_before")
    checks, coverage = qualify(raw / "checks")
    phases["03_owned_gates_complete"] = time.monotonic() - began
    health: Json = dict(
        ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
    )
    candidate = raw / "candidate.json"

    def candidate_write(path: Path) -> None:
        publish(
            path,
            build(
                work,
                data,
                refs,
                checks,
                coverage,
                health,
                args.date,
                time.monotonic() - began,
                phases,
            ),
        )

    for stage in ["preflight", "qualified"]:
        progress(stage + "_candidate_before")
        candidate_write(candidate)
        checks[:] = [r for r in checks if r["name"] not in QA] + run_checks(
            candidate, raw / "checks" / stage
        )
        progress(stage + "_candidate_after")
    phases["04_gates_complete"] = time.monotonic() - began
    progress("owned_gates_after")
    health = health_run(raw / "health")
    phases["05_health_complete"] = time.monotonic() - began
    progress("publication_before")
    candidate_write(args.output)
    progress("publication_after ready=" + str(ready(data, checks, coverage)))
    return int(not ready(data, checks, coverage))
