"""REQ-REPORT-9730-V822: fit frozen small energy heads without model inference.

Only TRAIN/CAL label projections enter fitting. TEST predictions are sealed
without opening the evaluator artifact, so a later audit can assess the policy.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from carnot.reporting.current_work_receipt import atomic_json, canonical_hash
from carnot.reporting.logit_methods_9126 import check, protocol, ref
from carnot.reporting.logits_shard_v822 import read

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME, TASK = "experiment_9730_v822_static_energy", "exp9730-static-energy"
POLICY, SEED = "current_milestone_only_v1", 8229730
CLI, TEST = f"scripts/experiments/{NAME}.py", "tests/python/test_static_energy_v822.py"
OWNED = [
    "python/carnot/reporting/static_energy_v822.py",
    "python/carnot/reporting/static_energy_runner_v822.py",
    CLI,
]
MODEL_SPECS: list[Json] = []
AUTHORITY_NAME = "experiment_9097_v776_human_authority.json"
PINS = {
    "results/experiment_9729_v822_logit_admission.json": (
        "sha256:c874541b21cb496b33c629fbe1a8d8427fecbf1f78275720830bd9a0f91d56c5",
        "admission_ready_score",
    ),
    "results/experiment_9723_v822_contract.json": (
        "sha256:a1b1d2075aff98255e579cd8c95a224b027f7b4d1c5c61df5153019f7f3fa503",
        "static_methods_ready_score",
    ),
    "results/experiment_9126_v778_logit_methods.json": (
        "sha256:16cd3742f2ec4dea0d67b6503e3d9e4dd84f7a3898fdbe15087065208ed1a1fb",
        "methods_ready_score",
    ),
}


def progress(phase: str) -> None:
    """Flush each boundary because silent fitting must not resemble a stuck load."""
    print("[exp9730] phase=" + phase, flush=True)


def operand(path: Path, field: str, expected: Any, observed: Any) -> Json:
    """Name the exact failed operand rather than turning absence into a zero."""
    return dict(check(path, field, expected, observed, field), upstream=path.stem)


def inspect(root: Path) -> Json:
    """Authenticate upstream gates and project only TRAIN/CAL labels for fitting."""
    work: Json = dict(root=str(root), checks=[], sources=[], rows=[], labels={})
    values = []
    for name, (digest, field) in PINS.items():
        path = root / name
        observed = ref(path)["sha256"] or "missing_file"
        work["checks"].append(operand(path, "sha256", digest, observed))
        value = json.loads(path.read_bytes()) if observed == digest else {}
        work["checks"].append(
            operand(
                path,
                field,
                1,
                value.get(field, "missing_file" if observed == "missing_file" else "missing_field"),
            )
        )
        work["sources"].append(dict(ref(path), imported_fields=[field]))
        values.append(value)
    if not all(c["passed"] for c in work["checks"]):
        return work
    try:
        admission, _, methods = values
        references = [
            admission["static_features_reference"],
            methods["static_protocol_reference"],
            next(
                r for r in admission["source_references"] if Path(r["path"]).name == AUTHORITY_NAME
            ),
        ]
        work["sources"].extend(references)
        for reference in references:
            path = Path(reference["path"])
            work["checks"].append(
                operand(path, "sha256", reference["sha256"], ref(path)["sha256"] or "missing_file")
            )
        if not all(c["passed"] for c in work["checks"]):
            return work
        static, frozen, authority = [read(r) for r in references]
        if frozen != protocol() or static["fit_role"] != "TRAIN150":
            raise ValueError("frozen_protocol_or_fit_role")
        work["rows"] = static["rows"]
        if static["fit_qids"] != sorted({r["qid"] for r in work["rows"] if r["role"] == "TRAIN"}):
            raise ValueError("training_roster_drift")
        # The original authority is already exposed development evidence. TEST
        # targets are never projected, and the evaluator file is never opened.
        work["labels"] = {
            r["unit_id"]: r["annotator1"]
            for r in authority["rows"]
            if r["role"] in {"TRAIN", "CAL"}
        }
        work["checks"].append(operand(root, "transitive_custody", True, True))
    except (OSError, ValueError, KeyError, TypeError, StopIteration) as error:
        work["checks"].append(operand(root, "transitive_custody", True, str(error)))
    return work


def objective(theta: Any, phi: Any, labels: Any) -> tuple[float, Any]:
    """Leave the intercept unpenalized so prevalence remains an honest baseline."""
    logits = phi @ theta
    penalty = theta.copy()
    penalty[0] = 0
    return (
        float(np.mean(np.logaddexp(0, logits) - labels * logits) + 0.005 * (penalty @ penalty)),
        phi.T @ (expit(logits) - labels) / len(labels) + 0.01 * penalty,
    )


def temperature(logits: Any, labels: Any) -> tuple[float, list[Json]]:
    """Ascending candidates make equal CAL losses choose the smaller temperature."""
    losses = [
        dict(
            temperature=t, logloss=float(np.mean(np.logaddexp(0, logits / t) - labels * logits / t))
        )
        for t in [0.5, 1.0, 2.0, 4.0]
    ]
    return float(min(losses, key=lambda r: r["logloss"])["temperature"]), losses


def typed(probability: float, empty: bool) -> str:
    """Empty answers retain an escalation slot even if imputation looks confident."""
    return (
        "escalate"
        if empty
        else "accept"
        if probability <= 0.1
        else "reject"
        if probability >= 0.9
        else "escalate"
    )


def donors(rows: list[Json], labels: Json) -> list[Json]:
    """Move whole questions together without pretending equal labels have changed."""
    train = sorted(
        (r for r in rows if r["role"] == "TRAIN"), key=lambda r: (r["qid"], r["sibling"])
    )
    qids = sorted({r["qid"] for r in train})
    successor = dict(zip(qids, qids[1:] + qids[:1], strict=True))
    units = {(r["qid"], r["sibling"]): r["unit_id"] for r in train}
    result = []
    for r in train:
        donor = units[successor[r["qid"]], r["sibling"]]
        result.append(
            dict(
                unit_id=r["unit_id"],
                qid=r["qid"],
                sibling=r["sibling"],
                donor_qid=successor[r["qid"]],
                donor_unit_id=donor,
                original_label=labels[r["unit_id"]],
                donor_label=labels[donor],
                changed=labels[r["unit_id"]] != labels[donor],
            )
        )
    return result


def train(rows: list[Json], labels: Json, raw: Path) -> Json:
    """Fit on nonempty TRAIN answers and seal every TEST slot before evaluation."""
    roles = {
        role: [i for i, r in enumerate(rows) if r["role"] == role]
        for role in ["TRAIN", "CAL", "TEST"]
    }
    qids = {r["qid"] for r in rows}
    siblings = {r["sibling"] for r in rows}
    if (
        len(rows) != 900
        or len({r["unit_id"] for r in rows}) != 900
        or len(qids) != 300
        or len(siblings) != 3
        or any(len(roles[k]) != n for k, n in [("TRAIN", 450), ("CAL", 150), ("TEST", 300)])
        or any(
            len({r["role"] for r in rows if r["qid"] == q}) != 1
            or {r["sibling"] for r in rows if r["qid"] == q} != siblings
            for q in qids
        )
    ):
        raise ValueError("population_or_role_drift")
    expected_labels = {r["unit_id"] for r in rows if r["role"] != "TEST"}
    if set(labels) != expected_labels or any(
        type(y) is not int or y not in (0, 1) for y in labels.values()
    ):
        raise ValueError("training_calibration_labels")
    x = np.asarray([r["features"] for r in rows], dtype=float)
    if x.shape != (900, 7) or np.isinf(x).any() or np.isnan(x[roles["TRAIN"]]).all(axis=0).any():
        raise ValueError("feature_shape_or_missing_training_feature")
    median = np.nanmedian(x[roles["TRAIN"]], axis=0)
    filled = np.where(np.isnan(x), median, x)
    mean, scale = filled[roles["TRAIN"]].mean(0), filled[roles["TRAIN"]].std(0)
    scale[scale == 0] = 1
    z = (filled - mean) / scale
    fit = dict(
        median=median.tolist(),
        mean=mean.tolist(),
        scale=scale.tolist(),
        fit_qids=sorted({rows[i]["qid"] for i in roles["TRAIN"]}),
        fit_role="TRAIN150",
    )
    donor_rows = donors(rows, labels)
    donor_labels = {r["unit_id"]: r["donor_label"] for r in donor_rows}
    active = {k: [i for i in v if rows[i]["token_count"] > 0] for k, v in roles.items()}
    if not active["TRAIN"] or not active["CAL"]:
        raise ValueError("empty_training_or_calibration_support")
    heads: Json = dict(protocol=protocol(), transform=fit, heads={})
    predictions = []
    for arm, columns in protocol()["arms"].items():
        progress("fit_before_" + arm)
        phi = np.column_stack((np.ones(len(rows)), z[:, columns]))
        target = donor_labels if arm == "combined_donor" else labels
        y = np.asarray([target[rows[i]["unit_id"]] for i in active["TRAIN"]], dtype=float)
        result = minimize(
            objective,
            np.zeros(phi.shape[1]),
            args=(phi[active["TRAIN"]], y),
            method="L-BFGS-B",
            jac=True,
            options=dict(maxiter=2000, gtol=1e-7, ftol=1e-12),
        )
        loss, gradient = objective(result.x, phi[active["TRAIN"]], y)
        residual = float(np.max(np.abs(gradient)))
        if (
            not result.success
            or not np.isfinite(result.x).all()
            or not np.isfinite(loss)
            or not np.isfinite(residual)
            or residual > 1e-6
        ):
            raise ValueError("nonconvergence:" + arm)
        logits = phi @ result.x
        cal_labels = np.asarray([labels[rows[i]["unit_id"]] for i in active["CAL"]])
        selected, cal_losses = temperature(logits[active["CAL"]], cal_labels)
        heads["heads"][arm] = dict(
            coefficients=result.x.tolist(),
            feature_indices=columns,
            temperature=selected,
            cal_losses=cal_losses,
            loss=loss,
            gradient_inf=residual,
            optimizer_success=bool(result.success),
            iterations=int(result.nit),
            message=str(result.message),
            training_support=len(y),
            calibration_support=len(cal_labels),
        )
        for i in roles["TEST"]:
            r = rows[i]
            probability = float(expit(logits[i] / selected))
            predictions.append(
                dict(
                    unit_id=r["unit_id"],
                    qid=r["qid"],
                    group_id=r["group_id"],
                    sibling=r["sibling"],
                    role="TEST",
                    arm=arm,
                    condition="frozen_binary_gibbs",
                    seed=SEED,
                    raw_logit=float(logits[i]),
                    probability=probability,
                    decision=typed(probability, r["token_count"] == 0),
                    token_count=r["token_count"],
                    loss_eligible=r["token_count"] > 0,
                    absolute_metric=1,
                    numerator=1,
                    denominator=1,
                    status="completed",
                    exclusion_reason=None,
                    censor_reason=None,
                )
            )
        progress("fit_after_" + arm)
    seal = canonical_hash(dict(rows=predictions, heads=heads))
    prediction_path, heads_path = raw / "static_predictions.json", raw / "fitted_heads.json"
    atomic_json(heads_path, heads)
    atomic_json(
        prediction_path,
        dict(
            rows=predictions,
            prediction_seal=seal,
            fitted_heads_sha256=ref(heads_path)["sha256"],
            evaluator_accessed=False,
        ),
    )
    progress("test_predictions_sealed_no_evaluator_access")
    return dict(
        rows=predictions,
        heads=heads,
        donor_change_rows=donor_rows,
        donor_changed_label_count=sum(r["changed"] for r in donor_rows),
        prediction_seal=seal,
        static_prediction_reference=ref(prediction_path),
        fitted_heads_reference=ref(heads_path),
    )
