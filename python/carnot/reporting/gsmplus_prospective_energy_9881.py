"""REQ-REPORT-9881: seal GSM-Plus decisions while TEST300 outcomes stay private.

Small CPU heads learn from authorized scalar labels. Conditional accepted risk,
marginal wrong-submission loss and descriptive calibration reuse stay distinct.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import mmap
from pathlib import Path
import sys
import time
from typing import Any

from coverage import Coverage
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from carnot.reporting import dialogue_prospective_energy_9812 as base
from carnot.reporting import gsmplus_admission_9880 as admission
from carnot.reporting import prmbench_prospective_energy_9868 as reference
from carnot.reporting.current_work_receipt import canonical_hash
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.qa_prospective_energy_9825 import cp_upper
from carnot.reporting.ragtruth_admission_v824 import require
from carnot.reporting.static_energy_v822 import objective, temperature
from carnot.reporting.v828_contract import verifier_check
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9881_v834_gsmplus_prospective_energy"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_gsmplus_prospective_energy_9881.py"
SPEC = "openspec/capabilities/gsmplus-prospective-energy-9881/spec.md"
OWNED = ["python/carnot/reporting/gsmplus_prospective_energy_9881.py", CLI]
POLICY, SEED = "current_milestone_only_v1", 9881
PRIMARY, CONTROL = base.PRIMARY, base.CONTROL
ROLES = ["TRAIN450", "CAL150", "TEST300"]
TRAINED = reference.TRAINED
TRANSFERS = {
    "frozen_prmbench_localized_transfer": ("prmbench", PRIMARY),
    "frozen_prmbench_combined_transfer": ("prmbench", "combined_rich"),
    "frozen_fever_localized_transfer": ("fever", PRIMARY),
    "frozen_qa_localized_transfer": ("qa", PRIMARY),
    "frozen_dialogue_localized_transfer": ("dialogue", PRIMARY),
    "frozen_general_localized_transfer": ("general", PRIMARY),
}
ARMS = [*TRAINED, *TRANSFERS]
ALPHAS = [0.1, 0.2, 0.4]
QUANTILES = [j / 20 for j in range(5, 19)]
GRID = np.arange(101) / 100.0
FAMILY_DELTA = 0.05 / (len(ARMS) * len(ALPHAS))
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
        "results/experiment_9874_v834_contract.json",
        "sha256:9d33fd3641c654fecb0a2d872818055f96ade4e950ad48779c6d4c838f458378",
    ),
    "authority": (
        "results/experiment_9875_v834_gsmplus_cohort_authority.json",
        "sha256:ef379aa44f675767ee4b59d9499b6686b0da16ffcb960d843546f7a93ef7b7c6",
    ),
    "admission": (
        "results/experiment_9880_v834_gsmplus_admission.json",
        "sha256:cd56da6050b4c0cbb1acfad3eca90ac93544844cdb87c51348622555911e0bdf",
    ),
}
VAULT_SHA = "sha256:a663b1d49b7892a93e709d7fd31bfbdb54579c7d6dab7356903e86bd04fa467c"
write, publish, read = base.write, base.publish, reference.read
raw_score = reference.raw_score


def progress(phase: str) -> None:
    """Flushing lets operators distinguish ongoing CPU work from a stalled child."""
    print("[exp9881] " + phase, flush=True)


def population(rows: list[Json]) -> None:
    """Require unique seed families and sealed role order before releasing labels."""
    require(
        len(rows)
        == len({r["item_id"] for r in rows})
        == len({r["seed_question_sha256"] for r in rows})
        == 900
        and [r["selection_order"] for r in rows] == list(range(900))
        and [r["static_role"] for r in rows]
        == [ROLES[0]] * 450 + [ROLES[1]] * 150 + [ROLES[2]] * 300
        and all(r["item_id"].startswith("gsmplus/test:") for r in rows),
        "population_drift",
    )


def labels_for(rows: list[Json], reference: Json) -> Any:
    """Authenticate opaque vault bytes and decode only authorized one-byte scalars.

    Hashing does not decode outcomes. No JSON decoder receives the vault and no
    TEST item is searched or sliced. CAL is requested only after TRAIN choices freeze.
    """
    require(
        bool(rows)
        and len({r["static_role"] for r in rows}) == 1
        and all(
            (r["static_role"] == "TRAIN450" and 0 <= r["selection_order"] < 450)
            or (r["static_role"] == "CAL150" and 450 <= r["selection_order"] < 600)
            for r in rows
        ),
        "label_role_forbidden",
    )
    path = Path(reference["path"])
    require(base.ref(path) == reference, "evaluator_hash_drift")
    labels = []
    with (
        path.open("rb") as stream,
        mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as memory,
    ):
        for row in rows:
            token = b'"item_id": ' + json.dumps(row["item_id"]).encode()
            start = memory.find(token)
            require(
                start >= 0 and memory.find(token, start + 1) == -1, "missing_or_duplicate_label"
            )
            end = memory.find(b"}", start)
            offset = memory.find(b'"label": ', start, end)
            require(offset >= 0, "missing_label_scalar")
            offset += len(b'"label": ')
            value = memory[offset : offset + 1]
            require(
                value in (b"0", b"1") and not memory[offset + 1 : end].strip(),
                "nonbinary_training_label",
            )
            labels.append(int(value))
    return np.asarray(labels, dtype=np.float64)


def source(root: Path) -> Json:
    """Authenticate new cohort custody and all five retained frozen head authorities."""
    progress("read_frozen_references_before")
    refs = {k: dict(path=str((root / p).resolve()), sha256=h) for k, (p, h) in PINS.items()}
    inputs = {k: read(r) for k, r in refs.items()}
    authority, admitted = inputs["authority"], inputs["admission"]
    require(
        all(
            type(inputs[k]["experiment_id"]) is int
            and inputs[k]["experiment_id"] == n
            and inputs[k]["milestone"] == "2026.12.834"
            for k, n in [("contract", 9874), ("authority", 9875), ("admission", 9880)]
        ),
        "artifact_identity_drift",
    )
    refs.update(
        public_seal=authority["seal_reference"],
        roster=authority["public_roster_reference"],
        protocol=authority["protocol_reference"],
        role_seal=authority["role_seal_reference"],
        roles=authority["role_roster_reference"],
        features=admitted["static_view_reference"],
    )
    seal, public, sealed, view, roles, role_seal = [
        read(refs[k])
        for k in ["public_seal", "roster", "protocol", "features", "roles", "role_seal"]
    ]
    protocol = {
        k: v
        for k, v in sealed.items()
        if k not in {"gate_policy", "phase_timings_s", "runner_identity"}
    }
    require(
        protocol == authority["preregistered_protocol"]
        and seal["public_roster_reference"] == refs["roster"]
        and seal["protocol_reference"] == role_seal["protocol_reference"] == refs["protocol"]
        and role_seal["role_roster_reference"] == refs["roles"]
        and role_seal["sealed_monotonic_ns"]
        == seal["roles_sealed_monotonic_ns"]
        < seal["label_assignment_monotonic_ns"]
        and authority["evaluator_labels_reference"]["sha256"] == VAULT_SHA
        and admitted["label_access_count"] == authority["exposure_overlap_count"] == 0,
        "protocol_or_seal_drift",
    )
    require(
        protocol["zero_leakage_pure_cal150"]["fst_cp"]["support_plans"]
        == {str(a): support_plan(a, 0.05) for a in ALPHAS}
        and authority["target_model"]["hf_id"] == admission.MODEL_ID
        and authority["target_model"]["sha256"] == admission.MODEL_HASH
        and admitted["target_model"]["inference_invoked"] is False,
        "design_or_model_drift",
    )
    rows = [r for role in ROLES for r in view["splits"][role]]
    population(rows)
    population(public["rows"])
    keys = [
        "item_id",
        "selection_order",
        "static_role",
        "answer_token_count",
        "perturbation_type",
        "seed_question_sha256",
    ]
    require(
        [{k: r[k] for k in keys} for r in rows] == [{k: r[k] for k in keys} for r in public["rows"]]
        and roles["rows"] == [{k: r[k] for k in admission.ROLE_FIELDS} for r in public["rows"]],
        "roster_drift",
    )
    names = {
        PRIMARY: protocol["features"][PRIMARY],
        CONTROL: protocol["features"][CONTROL],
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
    for domain, number in [
        ("prmbench", 9868),
        ("fever", 9838),
        ("qa", 9825),
        ("dialogue", 9812),
        ("general", 9799),
    ]:
        retained = inputs["contract"][f"retained_exp{number}_reference"]
        prior = read(retained)
        require(prior["experiment_id"] == number, "retained_identity_drift")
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
        target_model=admitted["target_model"],
        evaluator_labels_reference=authority["evaluator_labels_reference"],
    )


def support_plan(alpha: float, delta: float) -> Json:
    """Set the support design floor using mathematics alone, before CAL access."""
    n_min = math.ceil(math.log(delta) / math.log1p(-alpha))
    tick = max(5, math.ceil((n_min + 5) * 20 / 150))
    return dict(n_min=n_min, q_start=tick / 20, quantiles=[j / 20 for j in range(tick, 19)])


def train(arm: str, rows: list[Json], y: Any, primary: Json) -> Json:
    """Use the sealed ridge loss for every adaptation, refitting all TRAIN transforms."""
    require(
        bool(rows)
        and all(r["static_role"] == "TRAIN450" and r["selection_order"] < 450 for r in rows)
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
        fit_role="TRAIN450",
        fit_item_ids=[r["item_id"] for r in rows],
        objective="mean binary logloss + 0.005*sum(nonintercept theta**2)",
        optimizer_options=dict(ftol=1e-12, gtol=1e-7, maxiter=2000),
    )
    return head


def pure_fit(rows: list[Json], y: Any, frozen: Json) -> tuple[Json, Json]:
    """Freeze pooled OOF temperatures and quantile cuts before seeing any CAL input."""
    require(
        len(rows) == 450 and all(r["static_role"] == "TRAIN450" for r in rows), "pure_train_only"
    )
    oof = {a: np.empty(450) for a in ARMS}
    folds = []
    assignments = np.empty(450, dtype=int)
    counts: dict[tuple[int, str], int] = {}
    for i, row in enumerate(rows):
        key = (int(y[i]), row["perturbation_type"])
        counts[key] = counts.get(key, 0) + 1
        assignments[i] = (counts[key] - 1) % 5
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
        probabilities = expit(oof[arm] / chosen)
        sequences = {
            str(a): np.unique(
                np.quantile(probabilities, support_plan(a, 0.05)["quantiles"], method="linear")
            ).tolist()
            for a in ALPHAS
        }
        family = {
            str(a): np.unique(
                np.quantile(
                    probabilities, support_plan(a, FAMILY_DELTA)["quantiles"], method="linear"
                )
            ).tolist()
            for a in ALPHAS
        }
        cuts = np.unique(np.quantile(expit(oof[arm] / chosen), QUANTILES, method="linear")).tolist()
        head["calibration"] = dict(
            temperature=chosen, calibration_role="TRAIN450_OOF5", cal150_touched_before_cert=False
        )
        heads[arm] = head
        choices[arm] = dict(
            temperature=chosen,
            temperature_logloss=losses,
            folds=folds,
            oof_raw_logits=oof[arm].tolist(),
            threshold_sequence=cuts,
            threshold_sequences=sequences,
            family_threshold_sequences=family,
            support_plans={str(a): support_plan(a, 0.05) for a in ALPHAS},
            family_support_plans={str(a): support_plan(a, FAMILY_DELTA) for a in ALPHAS},
            quantiles=QUANTILES,
            selection_role="TRAIN450 only",
            cal150_access_for_sequence=False,
            fold_assignment="within TRAIN label and perturbation type round-robin index%5",
            fit_item_ids=[r["item_id"] for r in rows],
        )
        progress("full_train_and_freeze_after_" + arm)
    return heads, choices


def validate_cal(p: Any, y: Any) -> None:
    """Fail closed on wrong supports and invalid probabilities before risk inversion."""
    require(
        p.shape == y.shape == (150,)
        and np.isfinite(p).all()
        and ((p >= 0) & (p <= 1)).all()
        and np.isin(y, [0, 1]).all(),
        "invalid_cal_population",
    )


def fst_cp(
    probabilities: Any, labels: Any, cuts: dict[str, list[float]], delta: float = 0.05
) -> Json:
    """A TRAIN-frozen sequence stops at its first failure, including empty support."""
    p, y = np.asarray(probabilities), np.asarray(labels)
    validate_cal(p, y)
    require(
        set(cuts) == {str(a) for a in ALPHAS}
        and all(seq == sorted(set(seq)) and all(0 <= t <= 1 for t in seq) for seq in cuts.values()),
        "invalid_fixed_sequence",
    )
    targets = {}
    for alpha in ALPHAS:
        tested, chosen, stopped = [], None, None
        for threshold in cuts[str(alpha)]:
            accepted = p <= threshold
            n, k = int(accepted.sum()), int(y[accepted].sum())
            upper = cp_upper(k, n, delta) if n else 1.0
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
            **support_plan(alpha, delta),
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
        threshold_sequences=cuts,
        risk="P(error | accept)",
        conditional_accepted_risk_certificate=True,
        sequence_source="TRAIN450 OOF only",
        cal150_access_for_sequence=False,
        nonempty_cal_support_guaranteed=False,
        empty_set_certifiable=False,
        citations=["https://arxiv.org/abs/2609.37493", "https://arxiv.org/abs/2606.08969"],
        scope="Per fixed arm/alpha under valid binomial accepted errors; no joint guarantee unless family delta is used",
    )


def certify(probabilities: Any, labels: Any) -> Json:
    """CAL-temperature reuse is descriptive even when a numerical bound is small."""
    p, y = np.asarray(probabilities), np.asarray(labels)
    validate_cal(p, y)
    policies: Json = {}
    for method in ["safer_clopper_pearson_cal150", "scrc_hoeffding_cal150"]:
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
            calibration_role="CAL150",
            empty_set_certifiable=False,
        )
    policies.update(
        score_evalue_cal150=reference.score_evalues(p, y),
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
                if method == "score_evalue_cal150"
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
    y = labels_for(rows[:450], work["evaluator_labels_reference"])
    audit: list[Json] = [
        dict(phase="train450_fit", label_item_ids=[r["item_id"] for r in rows[:450]])
    ]
    pure, choices = pure_fit(rows[:450], y, work["frozen_heads"])
    audit.append(
        dict(
            phase="pure_heads_temperatures_and_sequences_frozen",
            sha256=canonical_hash(dict(heads=pure, choices=choices)),
            cal150_touched_before_cert=False,
        )
    )
    progress("cal150_label_derivation_before")
    cy = labels_for(rows[450:600], work["evaluator_labels_reference"])
    audit.append(
        dict(phase="cal150_certification", label_item_ids=[r["item_id"] for r in rows[450:600]])
    )
    progress("cal150_label_derivation_after")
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
            chosen, losses = temperature(raw_score(head, rows[450:600]), cy)
            head["calibration"] = dict(
                temperature=chosen,
                temperature_logloss=losses,
                calibration_role="CAL150",
                temperature_item_ids=[r["item_id"] for r in rows[450:600]],
            )
        heads[arm] = head
        cal = head["calibration"]
        p = expit(
            cal.get("platt_slope", 1.0) * raw_score(head, rows) / cal["temperature"]
            + cal.get("platt_intercept", 0.0)
        )
        lane_a[arm] = certify(p[450:600], cy)
        bp = expit(raw_score(pure[arm], rows[450:600]) / pure[arm]["calibration"]["temperature"])
        cuts = choices[arm]["threshold_sequence"]
        progress("lane_a_complete_lane_b_before_" + arm)
        lane_b[arm] = dict(
            fst_cp_cal150=fst_cp(bp, cy, choices[arm]["threshold_sequences"]),
            fst_cp_family_cal150=fst_cp(
                bp, cy, choices[arm]["family_threshold_sequences"], FAMILY_DELTA
            ),
            eclosure_cal150=reference.eclosure(bp, cy, cuts),
            descriptive_only=False,
            sampling_assumptions_established=False,
            cal150_touched_before_cert=False,
        )
        progress("lane_b_complete_" + arm)
        diagnostics[arm] = {
            "TRAIN450": base.metrics(y, p[:450]),
            "CAL150": base.metrics(cy, p[450:600]),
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
        pure_cal150_oof_temperatures=choices,
        train_cal_diagnostics=diagnostics,
        access_audit=audit,
        conformal_thinking_dual_threshold_summary_2602_03814=dual_thresholds(
            predictions[450:600], cy
        ),
        test300_label_access_count=0,
        test300_labels_accessed=False,
    )


def dual_thresholds(rows: list[Json], labels: Any) -> Json:
    """Summarize static accept/reject/continue decisions without a compute claim."""
    arms = {}
    for arm in ARMS:
        p = np.asarray([r["pure_arms"][arm]["probability"] for r in rows])
        accept, reject = p <= 0.1, p >= 0.9
        arms[arm] = dict(
            accept_threshold=0.1,
            reject_threshold=0.9,
            accept_count=int(accept.sum()),
            reject_count=int(reject.sum()),
            continue_count=int((~(accept | reject)).sum()),
            wrong_accept_count=int(labels[accept].sum()),
            premature_reject_count=int((1 - labels[reject]).sum()),
            calibration_role="CAL150 diagnostic only",
        )
    return dict(
        arms=arms,
        citation="https://arxiv.org/abs/2602.03814",
        diagnostic_only=True,
        compute_savings_measured=False,
        adaptive_reasoning_measured=False,
        scope="Static binary error-probability analogue of confidence and unsolvability stopping; no token trajectory or theorem reproduction",
    )


def metadata(date: str, phases: Json) -> Json:
    """Attribute only current CPU work, retaining pinned upstream GGUF provenance."""
    return dict(
        experiment_id=9881,
        task_id="exp9881-gsmplus-prospective-energy",
        milestone="2026.12.834",
        run_date=date,
        gate_policy=POLICY,
        inference_substrate="no_model_load_v834_gsmplus_prospective_energy",
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        target_model=dict(
            hf_id=admission.MODEL_ID,
            sha256=admission.MODEL_HASH,
            inference_invoked=False,
            inference_weights_loaded=False,
            role="pinned_upstream_gguf_provenance",
            authority_reference=dict(
                path=str(ROOT / PINS["authority"][0]), sha256=PINS["authority"][1]
            ),
        ),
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
            meta, **data["heads"], pure_cal150_oof_temperatures=data["pure_cal150_oof_temperatures"]
        ),
    )
    full = write(
        raw / "full_predictions.json",
        dict(meta, rows=data["predictions"], fitted_heads_reference=heads),
    )
    test = write(
        raw / "test300_predictions.json",
        dict(meta, rows=data["predictions"][600:], fitted_heads_reference=heads),
    )
    refs = dict(
        fitted_heads_reference=heads, full_prediction_reference=full, test_prediction_reference=test
    )
    sealed = write(
        raw / "test_predictions_seal.json",
        dict(
            meta,
            **refs,
            full_item_count=900,
            test_item_count=300,
            predictions_per_item=14,
            pure_predictions_per_item=14,
            test300_label_access_count=0,
            test300_labels_accessed=False,
            cal150_touched_before_pure_cert=False,
            evaluator_vault_opened=True,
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
        len(data.get("predictions", [])) == 900
        and set(REQUIRED) == {r["name"] for r in checks}
        and len(checks) == len(REQUIRED)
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
    """Readiness covers sealed static predictions, without implying TEST efficacy."""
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
            "safer_clopper_pearson_cal150",
            "score_evalue_cal150",
            "scrc_hoeffding_cal150",
        ]
    }
    return dict(
        metadata(date, phases),
        **refs,
        **summaries,
        root=work["root"],
        duration_s=duration,
        honest_verdict="complete_" + verdict + "_v834_gsmplus_prospective_static",
        verdict_class=verdict,
        gsmplus_static_predictions_ready_score=score,
        arm_count=len(ARMS),
        primary_arm=PRIMARY,
        test300_label_access_count=0,
        test300_labels_accessed=False,
        cal150_touched_before_pure_cert=False,
        evaluator_vault_opened=True,
        label_access_count=600,
        label_access_roles=ROLES[:2],
        evaluator_labels_reference=work["evaluator_labels_reference"],
        source_references=work["source_references"],
        code_references=[base.ref(ROOT / p) for p in [*OWNED, TEST, SPEC]],
        pure_cal150_oof_temperatures=data["pure_cal150_oof_temperatures"],
        pure_cal150_min_support_oof_fst_cp_summary=dict(
            arms={a: p["fst_cp_cal150"] for a, p in lane_b.items()},
            family_adjusted_arms={a: p["fst_cp_family_cal150"] for a, p in lane_b.items()},
            delta=0.05,
            family_delta=FAMILY_DELTA,
            multiplicity_factor=1,
            support_plans={str(a): support_plan(a, 0.05) for a in ALPHAS},
            family_support_plans={str(a): support_plan(a, FAMILY_DELTA) for a in ALPHAS},
            cal150_access_for_sequence=False,
            nonempty_cal_support_guaranteed=False,
            sampling_assumptions_established=False,
            target_certificate_claimed=False,
            risk="P(error | accept)",
            validity="Binomial accepted errors required; factor one per arm/alpha, separate family delta .05/42; no threshold-grid penalty",
        ),
        pure_cal150_eclosure_summary_2610_35821=dict(
            arms={a: p["eclosure_cal150"] for a, p in lane_b.items()},
            citation="https://arxiv.org/abs/2610.35821",
            risk="E[y*1(accept)]",
            cp_slack_improvement_claimed=False,
            target_certificate_claimed=False,
            sampling_assumptions_established=False,
            strict_action_improvement_guaranteed=False,
        ),
        conformal_thinking_dual_threshold_summary_2602_03814=data[
            "conformal_thinking_dual_threshold_summary_2602_03814"
        ],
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
            authenticated_exp9874_exp9875_exp9880=True,
            public_features_authenticated=True,
            independent_seed_question_count=900,
            authorized_train_cal_scalar_reads_only=True,
            cal150_touched_before_pure_cert=False,
            test300_labels_accessed=False,
            source_transfer_parameters_unchanged=True,
            model_loaded=False,
        ),
        sample_size_budget=dict(
            TRAIN450=450,
            CAL150=150,
            TEST300=300,
            label_access_count=600,
            test_labels_decoded=0,
            independent_test_efficacy_evaluated=False,
        ),
        current_work_receipts=[
            dict(
                scope="current",
                operation="cpu_gsmplus_head_fit_oof_calibrate_seal",
                state="completed",
                model_loaded=False,
                generated_tokens=0,
                trained_gsmplus_heads=8,
                frozen_transfer_heads=6,
                frozen_source_authorities=5,
                pure_cal_heads=14,
                fitted_heads_reference=refs["fitted_heads_reference"],
                source_seal_reference=work["source_references"]["public_seal"],
            )
        ],
        methodology="Authenticated Exp9874/9875/9880 static features and five retained source authorities. Eight TRAIN450 ridge-logloss heads; six source-frozen transfers preserve source calibration in Lane A. KAN spline energy-gap adaptation cites KAN-TSL2503.01195 and KAEM2506.14167: separate temperature, not joint TSL or generative KAEM reproduction. Sparse GP2512.05306 uses fixed additive whitened features, ridge point coefficients, no variational posterior/ELBO. Lane A CAL150 temperatures plus SAFER CP101 and SCRC Hoeffding101 are descriptive because of CAL reuse; SCoRE2603.24704 Eq4.1 controls marginal deployment risk. Lane B stratified OOF5 refits all transforms and input heads strictly inside TRAIN450. Pooled OOF temperatures and per-alpha minimum-support quantile sequences freeze before CAL150 scalar decoding. FST-CP2609.37493/CARE2606.08969 stops at first failure including empty support; TRAIN quantiles cannot guarantee CAL support. Report per-arm/alpha delta=.05 and family delta=.05/42 with separately recomputed support floors; no grid divisor or CAL repair. Bai/Ramdas2610.35821 e-closure enumerates hypothetical score-rank cells and binary labels, recertifies augmented-sample slack and controls marginal wrong-submission loss under finite exchangeability, not CP slack; binary actions may remain equal. ConformalThinking2602.03814 dual thresholds are static diagnostics without a compute-savings claim. Stratified selection proves neither binomial sampling nor exchangeability: no unconditional target guarantee or TEST superiority claim. Authenticate vault hash as opaque bytes, decode only TRAIN450 and CAL150 scalar slices in that order; no TEST300 scalar access, no generator load or weight update.",
    )


def replay(path: Path) -> Json:
    """Refit from authenticated public operands so rehashed claims cannot verify themselves."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        require(checksum == canonical_hash(value), "artifact_checksum_drift")
        require(
            value["code_references"] == [base.ref(ROOT / p) for p in [*OWNED, TEST, SPEC]],
            "code_drift",
        )
        work = source(Path(value["root"]))
        data = fit(work)
        heads = read(value["fitted_heads_reference"])
        require(
            all(heads[k] == v for k, v in data["heads"].items())
            and heads["pure_cal150_oof_temperatures"] == data["pure_cal150_oof_temperatures"],
            "head_drift",
        )
        for key, expected in [
            ("full_prediction_reference", data["predictions"]),
            ("test_prediction_reference", data["predictions"][600:]),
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
            full_item_count=900,
            test_item_count=300,
            predictions_per_item=14,
            pure_predictions_per_item=14,
            test300_label_access_count=0,
            test300_labels_accessed=False,
            cal150_touched_before_pure_cert=False,
            evaluator_vault_opened=True,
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
        if name == "verifier_check":
            receipt = verifier_check(receipt)
            receipt["max_severity"] = max(
                [
                    0,
                    *[
                        r["max_severity"]
                        for r in receipt.get("verifier_report", {}).get("reports", [])
                    ],
                ]
            )
        checks.append(receipt)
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
