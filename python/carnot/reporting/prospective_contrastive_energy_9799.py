"""REQ-REPORT-9799: freeze small energy heads before any held-out outcome access.

Only approved evaluator scalars become labels. Exported heads and predictions
let later service and Rust work use the same fitted parameters without refitting.
"""

from __future__ import annotations

import argparse
import json
import math
import mmap
import os
from pathlib import Path
import sys
import time
from typing import Any

from coverage import Coverage
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file
from carnot.reporting.halueval_general_cohort_9763 import protocol
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.prospective_static_v824 import tsl
from carnot.reporting.ragtruth_admission_v824 import require
from carnot.reporting.static_energy_v822 import objective, temperature
from carnot.reporting.v828_contract import verifier_check
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9799_v828_prospective_contrastive_energy"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_prospective_contrastive_energy_9799.py"
OWNED = ["python/carnot/reporting/prospective_contrastive_energy_9799.py", CLI]
POLICY = "current_milestone_only_v1"
ROLES = ["TRAIN450", "CAL150", "TEST300"]
PRIMARY = "localized_contrastive_energy"
ARMS = [
    PRIMARY,
    "probability_length_rich",
    "energy_donor",
    "legacy_raw_energy",
    "combined_rich",
    "prevalence",
    "kan_tsl_energy",
    "svgp_kan_energy",
]
PINS = {
    "results/experiment_9796_v828_contract.json": "sha256:f170b580a3c5659f8e6d286363f652e7bd9d79000fd6fd884d951c5a97f2254a",
    "results/experiment_9763_v825_halueval_general_cohort_authority.json": "sha256:73010f146c68a226ad63a199a4f3bf627fde7ad975b9b58f827439e7f3bd93da",
    "results/experiment_9797_v828_halueval_admission.json": "sha256:2f89297229a9ea661e05d88ca297049b0c2bda2bb41c01c7a6805e55aa16cc4a",
}
QA = ["cold_replay", "verifier_check", "row_lint"]
REQUIRED = [
    "owned_pytest",
    "zero_preexisting_importers",
    "ruff",
    "format",
    "mypy",
    "spec",
    "owned_statement_coverage",
    "nonmutation",
    *QA,
]
GH_X, GH_W = np.polynomial.hermite.hermgauss(16)
GH_X, GH_W = GH_X * np.sqrt(2.0), GH_W / np.sqrt(np.pi)


def progress(phase: str) -> None:
    """Make phase boundaries visible even when stdout is redirected."""
    print("[exp9799] " + phase, flush=True)


def ref(path: Path) -> Json:
    """Bind a reference to exact file bytes rather than a path alone."""
    return dict(path=str(path.resolve()), sha256=sha256_file(path))


def write(path: Path, value: Json) -> Json:
    """Publish complete JSON bytes before returning their identity."""
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, value)
    return ref(path)


def read(reference: Json) -> Json:
    """The generic reader cannot deserialize an evaluator vault."""
    path = Path(reference["path"])
    require("label" not in path.name.lower(), "evaluator_json_decode_forbidden")
    require(sha256_file(path) == reference["sha256"], "evidence_hash_drift")
    return dict(json.loads(path.read_bytes()))


def population(rows: list[Json]) -> dict[str, list[int]]:
    """Keep every independent item in exactly one public split."""
    roles = {
        role: [i for i, row in enumerate(rows) if row["static_role"] == role] for role in ROLES
    }
    require(
        len(rows) == len({r["item_id"] for r in rows}) == 900
        and [len(roles[k]) for k in ROLES] == [450, 150, 300],
        "population_drift",
    )
    return roles


def training_labels(reference: Json, rows: list[Json]) -> Json:
    """Hash opaque vault bytes, then slice only authorized one-byte scalar values.

    Public identities are searched without decoding their surrounding objects.
    No TEST identity is requested, and no JSON parser receives vault contents.
    """
    roles = population(rows)
    path = Path(reference["path"])
    require(sha256_file(path) == reference["sha256"], "evaluator_hash_drift")
    labels: Json = {}
    with (
        path.open("rb") as stream,
        mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as memory,
    ):
        for i in roles["TRAIN450"] + roles["CAL150"]:
            item = rows[i]["item_id"]
            token = b'"item_id": ' + json.dumps(item).encode()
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
                value in (b"0", b"1") and memory.find(b",", offset, end) == offset + 1,
                "nonbinary_training_label",
            )
            labels[item] = int(value)
    return labels


def source(root: Path) -> Json:
    """Authenticate public authority and feature ordering before accessing labels."""
    references = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    contract, cohort, admission = [read(r) for r in references]
    require(
        contract["contract_ready_score"]
        == cohort["cohort_authority_ready_score"]
        == admission["admission_ready_score"]
        == 1
        and cohort["independent_cohort_verified"] is True
        and admission["label_access_count"] == 0
        and admission["admitted_question_count"] == 900,
        "upstream_not_ready",
    )
    require(contract["retained_exp9763_reference"] == references[1], "retention_drift")
    seal = read(cohort["seal_reference"])
    require(
        seal["public_roster_reference"] == cohort["public_roster_reference"]
        and read(seal["protocol_reference"]) == cohort["preregistered_protocol"] == protocol(),
        "preregistered_protocol_drift",
    )
    public = read(cohort["public_roster_reference"])["rows"]
    view = read(admission["static_feature_view_reference"])
    require(
        all(
            view["feature_names"][k] == protocol()[k] for k in [PRIMARY, "probability_length_rich"]
        ),
        "feature_names_drift",
    )
    require(
        view["feature_names"]["raw_energy"]
        == [
            "log1p_answer_length",
            "mean_marginal_energy",
            "mean_absolute_spill",
            "no_adjacent_pair",
        ],
        "legacy_feature_drift",
    )
    rows = [r for role in ROLES for r in view["splits"][role]]
    population(rows)
    identity = ["item_id", "static_role", "selection_order", "answer_tokens"]
    require(
        [{k: r[k] for k in identity} for r in rows]
        == [{k: r[k] for k in identity} for r in public],
        "public_roster_drift",
    )
    for row in rows:
        for arm, count in [(PRIMARY, 16), ("probability_length_rich", 14), ("raw_energy", 4)]:
            values = np.asarray(row["features"][arm], dtype=np.float64)
            require(
                values.shape == (count,) and np.isfinite(values).all(),
                "feature_shape_or_finiteness",
            )
    references += [
        cohort["seal_reference"],
        cohort["public_roster_reference"],
        seal["protocol_reference"],
        admission["static_feature_view_reference"],
        *admission["source_references"],
    ]
    for reference in references:
        read(reference)
    progress("public_authentication_after permitted_labels_before")
    labels = training_labels(cohort["evaluator_label_reference"], rows)
    return dict(
        root=str(root),
        rows=rows,
        labels=labels,
        source_references=references,
        evaluator_label_reference=cohort["evaluator_label_reference"],
        label_access_roles=ROLES[:2],
        label_access_item_ids=list(labels),
        test300_labels_accessed=False,
    )


def basis(scalar: Any, knots: Any) -> Any:
    """Clipping defines portable behavior outside the TRAIN-fixed spline grid."""
    return np.column_stack(
        (np.ones(len(scalar)), BSpline.design_matrix(np.clip(scalar, -3, 3), knots, 3).toarray())
    )


def svgp_objective(theta: Any, phi: Any, y: Any) -> tuple[float, Any]:
    """Use a finite-rank spline GP with interdomain inducing coefficients.

    Gaussian quadrature integrates Bernoulli loss over epistemic variance and
    learned input-dependent noise. Gaussian KL keeps the posterior identified.
    """
    m, rho, h = np.split(theta, 3)
    variance, noise = np.exp(rho), np.exp(phi @ h)
    total = phi**2 @ variance + noise
    sd = np.sqrt(total)
    samples = (phi @ m)[:, None] + sd[:, None] * GH_X
    residual = expit(samples) - y[:, None]
    loss = np.mean((np.logaddexp(0, samples) - y[:, None] * samples) @ GH_W)
    kl = 0.5 * np.sum(m * m + variance - rho - 1)
    dv = (residual * GH_X / (2 * sd[:, None])) @ GH_W
    gm = phi.T @ (residual @ GH_W) / len(y) + m / len(y)
    gr = ((phi**2).T @ dv) * variance / len(y) + 0.5 * (variance - 1) / len(y)
    gh = phi.T @ (dv * noise) / len(y) + 0.01 * h
    return float(loss + kl / len(y) + 0.005 * (h @ h)), np.r_[gm, gr, gh]


def matrix(rows: list[Json], groups: list[str]) -> Any:
    """Preserve feature order, including the shared length feature in combined."""
    return np.asarray(
        [[v for g in groups for v in r["features"][g]] for r in rows], dtype=np.float64
    )


def raw_score(head: Json, rows: list[Json]) -> tuple[Any, Any]:
    """Evaluate exported parameters only, with no labels or optimizer state."""
    if head["kind"] in ["kan_tsl_energy", "svgp_kan_energy"]:
        raw, _ = raw_score(head["input_head"], rows)
        phi = basis((raw - head["center"]) / head["scale"], head["knots"])
        if head["kind"] == "svgp_kan_energy":
            mean = phi @ np.asarray(head["variational_mean"])
            variance = phi**2 @ np.exp(head["variational_log_variance"]) + np.exp(
                phi @ head["noise_weights"]
            )
            p = expit(
                mean[:, None] + np.sqrt(variance)[:, None] * np.asarray(head["quadrature_nodes"])
            ) @ np.asarray(head["quadrature_weights"])
            return logit(np.clip(p, 1e-15, 1 - 1e-15)), variance
        return (phi @ head["coefficients"]) / head["training_temperature"], np.ones(len(rows))
    x = matrix(rows, head["feature_groups"])
    z = (x - head["mean"]) / head["std"]
    return z @ head["weights"] + head["bias"], np.ones(len(rows))


def score(head: Json, rows: list[Json]) -> tuple[Any, Any]:
    """The binary Gibbs probability is sigmoid of the calibrated energy gap."""
    raw, variance = raw_score(head, rows)
    cal = head["calibration"]
    p = expit(cal["platt_slope"] * raw / cal["temperature"] + cal["platt_intercept"])
    spread = (
        np.maximum(0.05, p * (1 - p) * np.sqrt(variance) / cal["temperature"])
        if head["kind"] == "svgp_kan_energy"
        else np.ones(len(rows))
    )
    return p, spread


def conformal_radius(residuals: Any, alpha: float) -> tuple[float | None, int]:
    """The n+1 rank protects future marginal coverage under exchangeability."""
    rank = math.ceil((len(residuals) + 1) * (1 - alpha))
    return (float(np.sort(residuals)[rank - 1]) if rank <= len(residuals) else None), rank


def decision(p: float, lower: float, upper: float) -> str:
    """Only commit when the probability cut and calibrated interval agree."""
    return (
        "accept"
        if p <= 0.1 and upper < 0.5
        else "reject"
        if p >= 0.9 and lower > 0.5
        else "abstain"
    )


def metrics(y: Any, p: Any) -> Json:
    """Keep single-class AUROC undefined instead of inventing discrimination."""
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(
        float(np.sum(bins == b) / len(y) * abs(np.mean(y[bins == b]) - np.mean(p[bins == b])))
        for b in range(10)
        if np.any(bins == b)
    )
    return dict(
        brier=float(np.mean((p - y) ** 2)),
        ece=ece,
        auroc=float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        logloss=float(
            np.mean(
                np.logaddexp(0, logit(np.clip(p, 1e-15, 1 - 1e-15)))
                - y * logit(np.clip(p, 1e-15, 1 - 1e-15))
            )
        ),
    )


def separability(y: Any, p: Any) -> Json:
    """Compare confidence survival on correct and incorrect CAL predictions.

    This is the paper's empirical separability criterion in a binary setting,
    not evidence for a chain-of-thought aggregation or TEST guarantee.
    """
    correct, confidence = (p >= 0.5) == y, np.maximum(p, 1 - p)
    rows = []
    if np.any(correct) and np.any(~correct):
        for cut in sorted(set(confidence.tolist())):
            good = float(np.mean(confidence[correct] > cut))
            bad = float(np.mean(confidence[~correct] > cut))
            rows.append(
                dict(
                    threshold=cut,
                    correct_survival=good,
                    error_survival=bad,
                    survival_gap=good - bad,
                )
            )
    maximum = max((r["survival_gap"] for r in rows), default=None)
    return dict(
        max_survival_gap=maximum,
        separable_on_calibration=maximum is not None and maximum > 0,
        rows=rows,
        citation="https://arxiv.org/abs/2605.14098",
        scope="CAL150 descriptive binary adaptation",
    )


def float_hex(value: Any) -> Any:
    """Hexadecimal floats preserve every exported IEEE-754 bit across parsers."""
    if isinstance(value, float):
        return value.hex()
    if isinstance(value, dict):
        return {k: float_hex(v) for k, v in value.items()}
    if isinstance(value, list):
        return [float_hex(v) for v in value]
    return value


def fit(work: Json) -> Json:
    """Fit TRAIN-only heads, then independently calibrate temperature and radius."""
    rows, labels = work["rows"], work["labels"]
    roles = population(rows)
    train, cal = roles["TRAIN450"], roles["CAL150"]
    require(
        set(labels) == {rows[i]["item_id"] for i in train + cal}
        and all(type(v) is int and v in (0, 1) for v in labels.values()),
        "training_calibration_labels",
    )
    y = np.asarray([labels[rows[i]["item_id"]] for i in train], dtype=np.float64)
    cy = np.asarray([labels[rows[i]["item_id"]] for i in cal], dtype=np.float64)
    require(len(np.unique(y)) == 2, "training_requires_both_classes")
    temp_ix, conf_ix = cal[::2], cal[1::2]
    donor = np.random.default_rng(9763).permutation(y)
    heads: Json = {}
    diagnostics: Json = {}
    intervals: Json = {}
    pause: Json = {}
    predictions = [dict(item_id=r["item_id"], static_role=r["static_role"], arms={}) for r in rows]
    for arm in ARMS:
        progress("fit_before_" + arm)
        group = (
            PRIMARY
            if arm in [PRIMARY, "energy_donor"]
            else "raw_energy"
            if arm == "legacy_raw_energy"
            else arm
        )
        groups = (
            [PRIMARY, "probability_length_rich"]
            if arm == "combined_rich"
            else []
            if arm == "prevalence"
            else [group]
        )
        extra: Json = {}
        bounds: Any = None
        fun: Any = objective
        if arm in ["kan_tsl_energy", "svgp_kan_energy"]:
            primary_logits, _ = raw_score(heads[PRIMARY], rows)
            center = float(primary_logits[train].mean())
            scale = float(primary_logits[train].std()) or 1.0
            knots = np.r_[np.repeat(-3.0, 3), np.linspace(-3, 3, 9), np.repeat(3.0, 3)]
            phi = basis((primary_logits - center) / scale, knots)
            extra = dict(
                input_head=heads[PRIMARY],
                center=center,
                scale=scale,
                knots=knots.tolist(),
                degree=3,
                grid_intervals=8,
                extrapolation="clip",
            )
            fun = tsl if arm == "kan_tsl_energy" else svgp_objective
            initial = (
                np.zeros(phi.shape[1] + 1)
                if arm == "kan_tsl_energy"
                else np.r_[
                    np.zeros(phi.shape[1]), np.full(phi.shape[1], -2.0), np.zeros(phi.shape[1])
                ]
            )
            bounds = (
                [(None, None)] * phi.shape[1] + [(float(np.log(0.5)), float(np.log(4.0)))]
                if arm == "kan_tsl_energy"
                else [(None, None)] * phi.shape[1]
                + [(-10.0, 2.0)] * phi.shape[1]
                + [(-6.0, 2.0)] * phi.shape[1]
            )
            head = dict(kind=arm, **extra)
        else:
            x = matrix(rows, groups)
            mean, std = x[train].mean(0), x[train].std(0)
            std[std == 0] = 1
            phi = np.column_stack((np.ones(900), (x - mean) / std))
            initial = np.zeros(phi.shape[1])
            head = dict(kind="linear", feature_groups=groups, mean=mean.tolist(), std=std.tolist())
        result = minimize(
            fun,
            initial,
            args=(phi[train], donor if arm == "energy_donor" else y),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options=dict(maxiter=2000, gtol=1e-7, ftol=1e-12),
        )
        require(
            result.success and np.isfinite(result.x).all() and np.isfinite(result.fun),
            "nonconvergence:" + arm,
        )
        if arm == "kan_tsl_energy":
            head.update(
                coefficients=result.x[:-1].tolist(),
                training_temperature=float(np.exp(result.x[-1])),
            )
        elif arm == "svgp_kan_energy":
            m, rho, h = np.split(result.x, 3)
            head.update(
                variational_mean=m.tolist(),
                variational_log_variance=rho.tolist(),
                noise_weights=h.tolist(),
                quadrature_nodes=GH_X.tolist(),
                quadrature_weights=GH_W.tolist(),
                kernel="finite_rank_cubic_spline k(x,xprime)=phi(x)@phi(xprime)",
                inducing_variables="independent Gaussian interdomain spline coefficients; identity prior",
                posterior="diagonal Gaussian; Bernoulli expected loglikelihood + KL; learned log noise spline",
            )
        else:
            head.update(
                weights=result.x[1:].tolist(),
                bias=float(logit(y.mean())) if arm == "prevalence" else float(result.x[0]),
            )
        head.update(
            optimizer_success=bool(result.success),
            optimizer_loss=float(result.fun),
            gradient_inf=float(np.max(np.abs(result.jac))),
            iterations=int(result.nit),
            parameter_count=len(result.x),
            fit_role="TRAIN450",
            training_support=450,
        )
        raw, _ = raw_score(head, rows)
        chosen, losses = temperature(raw[temp_ix], cy[::2])
        head["calibration"] = dict(
            temperature=chosen,
            platt_slope=1.0,
            platt_intercept=0.0,
            method="preregistered_temperature_grid",
            temperature_logloss=losses,
            temperature_item_ids=[rows[i]["item_id"] for i in temp_ix],
            conformal_item_ids=[rows[i]["item_id"] for i in conf_ix],
            accept_lte=0.1,
            reject_gte=0.9,
            alpha=0.1,
            interval_accept_upper_lt=0.5,
            interval_reject_lower_gt=0.5,
            abstain="otherwise; escalate encoded as abstain",
        )
        p, spread = score(head, rows)
        radius, rank = conformal_radius(np.abs(cy[1::2] - p[conf_ix]) / spread[conf_ix], 0.1)
        head["calibration"].update(
            conformal_radius=radius,
            conformal_rank=rank,
            conformal_n=75,
            residual="abs(y-p)/spread",
            calibration_role="CAL150",
        )
        lower = np.zeros(900) if radius is None else np.clip(p - radius * spread, 0, 1)
        upper = np.ones(900) if radius is None else np.clip(p + radius * spread, 0, 1)
        head["float64_hex"] = float_hex(head)
        heads[arm] = head
        diagnostics[arm] = dict(
            TRAIN450=metrics(y, p[train]),
            CAL150=metrics(cy, p[cal]),
            fitted_parameter_count=len(result.x),
            posthoc_temperature_parameter_count=1,
            shared_primary_input_parameter_count=heads[PRIMARY]["parameter_count"]
            if arm in ["kan_tsl_energy", "svgp_kan_energy"]
            else 0,
        )
        intervals[arm] = dict(
            cal150_coverage=float(np.mean((cy >= lower[cal]) & (cy <= upper[cal]))),
            cal150_mean_width=float(np.mean(upper[cal] - lower[cal])),
            conformal75_coverage=float(
                np.mean((cy[1::2] >= lower[conf_ix]) & (cy[1::2] <= upper[conf_ix]))
            ),
            conformal75_mean_width=float(np.mean(upper[conf_ix] - lower[conf_ix])),
            rank=rank,
            calibration_n=75,
            alpha=0.1,
            scope="CAL coverage is apparent; future marginal binary-label coverage requires exchangeability; no conditional or TEST coverage claim",
        )
        pause[arm] = separability(cy, p[cal])
        for i in range(900):
            predictions[i]["arms"][arm] = dict(
                raw_logit=float(raw[i]),
                probability=float(p[i]),
                lower=float(lower[i]),
                upper=float(upper[i]),
                spread=float(spread[i]),
                decision=decision(float(p[i]), float(lower[i]), float(upper[i])),
            )
        progress("fit_after_" + arm)
    return dict(
        heads=dict(
            primary_arm=PRIMARY,
            random_seed=9763,
            dtype="float64",
            heads=heads,
            protocol=protocol(),
            donor_permutation="numpy.default_rng(9763).permutation(TRAIN450 labels)",
            donor_changed_label_count=int(np.sum(y != donor)),
            donor_item_ids=[
                rows[train[i]]["item_id"] for i in np.random.default_rng(9763).permutation(450)
            ],
            energy_convention="E(y=0)=0; E(y=1)=-calibrated_logit; binary Gibbs p(y=1)=sigmoid(calibrated_logit)",
        ),
        predictions=predictions,
        train_cal_diagnostics=diagnostics,
        kan_vs_linear_summary_2611_02856=dict(
            citation="https://arxiv.org/abs/2611.02856",
            scope="CAL150 descriptive comparison; no paper benchmark or held-out superiority claim",
            arms={
                k: diagnostics[k]
                for k in [PRIMARY, "probability_length_rich", "kan_tsl_energy", "svgp_kan_energy"]
            },
        ),
        pause_reflect_separability_2605_14098=pause,
        conformalized_kan_intervals_2504_15240=dict(
            citation="https://arxiv.org/abs/2504.15240",
            adaptation="single fitted spline or GP spread; not the paper ensemble; independent temperature75/conformal75",
            arms=intervals,
        ),
    )


def metadata(date: str, phases: Json) -> Json:
    """Every published sidecar declares who ran it and its inference boundary."""
    return dict(
        experiment_id=9799,
        milestone="2026.12.828",
        task_id="exp9799-prospective-contrastive-energy",
        run_date=date,
        random_seed=9763,
        task_classification="synthesis_only",
        MODEL_SPECS=[],
        target_model="not_applicable_no_model_load",
        inference_substrate="cpu_prospective_contrastive_energy_v828",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=POLICY,
        phase_timings_s=dict(phases),
        runner_identity=dict(
            cli=CLI, executable=sys.executable, pid=os.getpid(), numpy_version=np.__version__
        ),
    )


def seal(data: Json, raw: Path, meta: Json) -> Json:
    """Hash complete population predictions and their exact fitted parameters."""
    heads = write(raw / "fitted_heads.json", dict(meta, **data["heads"]))
    all_rows = data["predictions"]
    full = write(
        raw / "full900_predictions.json", dict(meta, rows=all_rows, fitted_heads_reference=heads)
    )
    test = write(
        raw / "test300_predictions.json",
        dict(
            meta,
            rows=[r for r in all_rows if r["static_role"] == "TEST300"],
            fitted_heads_reference=heads,
        ),
    )
    prediction_seal = write(
        raw / "prediction_seal.json",
        dict(
            meta,
            fitted_heads_reference=heads,
            full_prediction_reference=full,
            test_prediction_reference=test,
            full_item_count=900,
            test_item_count=300,
            predictions_per_item=8,
            test300_labels_accessed=False,
            label_access_roles=ROLES[:2],
        ),
    )
    progress("full900_and_blinded_test300_predictions_sealed")
    return dict(
        fitted_heads_reference=heads,
        prediction_seal_reference=prediction_seal,
        full_prediction_reference=full,
        test_prediction_reference=test,
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Only current production files and their actual AST importers form the gate."""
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
        (
            "nonmutation",
            ["git", "diff", "--exit-code", "--", "python/carnot", "scripts/research_conductor.py"],
        ),
    ]
    checks = [command(name, argv, raw / "logs", 300) for name, argv in jobs]
    checks.append(dict(name="zero_preexisting_importers", passed=not consumers, observed=consumers))
    cov = Coverage(data_file=str(raw / "coverage"), config_file=False)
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
        percent_covered=100 * (total - missing_total) / total if total else 0.0,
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
    """Run historical tests once under a safety cap without changing readiness."""
    receipt = command(
        "repository_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], raw, 600
    )
    failures = [
        line
        for key in ["stdout_reference", "stderr_reference"]
        for line in Path(receipt[key]["path"]).read_text(errors="replace").splitlines()
        if any(marker in line for marker in ["FAILED", "ERROR", "E   "])
    ]
    return dict(
        ran=[receipt],
        passed=["repository_health"] if receipt["passed"] else [],
        failed=[] if receipt["passed"] else ["repository_health"],
        timeouts=["repository_health"] if receipt["timed_out"] else [],
        failure_details=failures,
        wall_time_s=receipt["wall_time_s"],
        affects_gate=False,
    )


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    """A missing or unexecuted current check fails; historical health is separate."""
    return int(
        len(data.get("predictions", [])) == 900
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
    root: Path,
    date: str,
    duration: float,
    phases: Json,
) -> Json:
    """Readiness is a prospective export result, never a held-out efficacy claim."""
    score_value = ready(data, checks, coverage)
    verdict = "positive" if score_value else "null"
    return dict(
        metadata(date, phases),
        **refs,
        root=str(root),
        duration_s=duration,
        honest_verdict="complete_" + verdict + "_v828_prospective_static",
        verdict_class=verdict,
        static_predictions_ready_score=score_value,
        primary_arm=PRIMARY,
        test300_labels_accessed=False,
        test_label_access_count=0,
        label_access_roles=work["label_access_roles"],
        label_access_item_ids=work["label_access_item_ids"],
        label_access_count=len(work["labels"]),
        source_references=work["source_references"],
        evaluator_label_reference=work["evaluator_label_reference"],
        code_references=[ref(ROOT / p) for p in [*OWNED, TEST]],
        train_cal_diagnostics=data["train_cal_diagnostics"],
        kan_vs_linear_summary_2611_02856=data["kan_vs_linear_summary_2611_02856"],
        pause_reflect_separability_2605_14098=data["pause_reflect_separability_2605_14098"],
        conformalized_kan_intervals_2504_15240=data["conformalized_kan_intervals_2504_15240"],
        rows=data["predictions"],
        per_unit_rows=data["predictions"],
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        health_run=health,
        preconditions_checked=dict(
            authenticated_exp9796_exp9763_exp9797=True,
            public_roles_and_features_authenticated=True,
            restricted_label_projection=True,
            frozen_generator_untouched=True,
            model_loaded=False,
        ),
        sample_size_budget=dict(
            TRAIN450=450,
            CAL150=150,
            temperature75=75,
            conformal75=75,
            TEST300=300,
            test_labels_decoded=0,
            independent_test_efficacy_evaluated=False,
        ),
        current_work_receipts=[
            dict(
                scope="current",
                operation="deterministic_cpu_binary_head_fit_and_seal",
                state="completed",
                generated_tokens=0,
                model_loaded=False,
                source_references=work["source_references"],
                fitted_heads_reference=refs["fitted_heads_reference"],
            )
        ],
        methodology="CPU synthesis over authenticated retained features. TRAIN450-only ridge binary Gibbs heads; "
        "CAL150 alternates temperature75 and conformal75 to keep residual calibration independent. "
        "Temperature grid [.5,1,2,4]; identity Platt scalars. Cubic spline TSL and finite-rank "
        "heteroscedastic variational spline GP are binary paper adaptations. "
        "Only 600 authorized evaluator scalar slices decoded. TEST300 labels stay opaque. "
        "Prospective prediction readiness only; no held-out efficacy or superiority claim.",
    )


def publish(path: Path, value: Json) -> None:
    """Hash the complete payload, excluding only its own checksum field."""
    value = {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    write(path, dict(value, reproducibility_checksum=canonical_hash(value)))


def replay(path: Path) -> Json:
    """Refit and compare public results instead of trusting attacker-rehashed JSON."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        require(checksum == canonical_hash(value), "artifact_checksum_drift")
        for reference in value["code_references"]:
            require(ref(Path(reference["path"])) == reference, "source_code_drift")
        work = source(Path(value["root"]))
        data = fit(work)
        require(value["source_references"] == work["source_references"], "source_reference_drift")
        require(
            value["evaluator_label_reference"] == work["evaluator_label_reference"],
            "vault_reference_drift",
        )
        heads = read(value["fitted_heads_reference"])
        require(all(heads[k] == v for k, v in data["heads"].items()), "head_drift")
        full, test = (
            read(value["full_prediction_reference"]),
            read(value["test_prediction_reference"]),
        )
        require(
            full["rows"] == data["predictions"]
            and test["rows"] == [r for r in data["predictions"] if r["static_role"] == "TEST300"],
            "prediction_drift",
        )
        seal_value = read(value["prediction_seal_reference"])
        require(
            all(
                seal_value[k] == value[k]
                for k in [
                    "fitted_heads_reference",
                    "full_prediction_reference",
                    "test_prediction_reference",
                ]
            )
            and seal_value["full_item_count"] == 900
            and seal_value["test_item_count"] == 300
            and seal_value["test300_labels_accessed"] is False,
            "seal_drift",
        )
        expected = build(
            work,
            data,
            {
                k: value[k]
                for k in [
                    "fitted_heads_reference",
                    "prediction_seal_reference",
                    "full_prediction_reference",
                    "test_prediction_reference",
                ]
            },
            value["gate_check_summary"],
            value["owned_statement_coverage"],
            value["health_run"],
            Path(value["root"]),
            value["run_date"],
            value["duration_s"],
            value["phase_timings_s"],
        )
        ignored = {"runner_identity", "code_references", "current_work_receipts"}
        require(
            all(value.get(k) == v for k, v in expected.items() if k not in ignored),
            "aggregate_or_methodology_drift",
        )
        require(
            list(value["phase_timings_s"].values()) == sorted(value["phase_timings_s"].values()),
            "phase_order_drift",
        )
        return dict(passed=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None) -> int:
    """Run owned gates, check a sealed candidate, then record bounded health."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261204")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    if args.verify:
        result = replay(args.verify)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    if args.date != "20261204":
        parser.error("date must be 20261204")
    began = time.monotonic()
    raw = args.raw or ROOT / "results/raw" / NAME / str(time.time_ns())
    phases: Json = {}
    progress("authentication_before")
    work = source(ROOT)
    phases["01_authentication_complete"] = time.monotonic() - began
    progress("authentication_after fit_before")
    data = fit(work)
    phases["02_fit_complete"] = time.monotonic() - began
    refs = seal(data, raw, metadata(args.date, phases))
    progress("owned_gates_before")
    checks, coverage = qualify(raw / "checks")
    phases["03_owned_gates_complete"] = time.monotonic() - began
    candidate = raw / "candidate.json"
    health: Json = dict(
        ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
    )

    def candidate_write() -> None:
        publish(
            candidate,
            build(
                work,
                data,
                refs,
                checks,
                coverage,
                health,
                ROOT,
                args.date,
                time.monotonic() - began,
                phases,
            ),
        )

    py = str(ROOT / ".venv/bin/python")
    qa_jobs = [
        ("cold_replay", [py, str(ROOT / CLI), "--verify", str(candidate)]),
        ("verifier_check", [py, "scripts/adversarial_verify.py", "--json", str(candidate)]),
        ("row_lint", [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]
    for stage in ["preflight", "qualified"]:
        progress(stage + "_candidate_before")
        candidate_write()
        for name, arguments in qa_jobs:
            check = command(name, arguments, raw / "checks" / stage, 300)
            checks[:] = [row for row in checks if row["name"] != name]
            checks.append(verifier_check(check) if name == "verifier_check" else check)
    phases["04_gating_complete"] = time.monotonic() - began
    progress("gating_after historical_health_before")
    health = health_run(raw / "health")
    phases["05_health_complete"] = time.monotonic() - began
    progress("historical_health_after publication_before")
    value = build(
        work,
        data,
        refs,
        checks,
        coverage,
        health,
        ROOT,
        args.date,
        time.monotonic() - began,
        phases,
    )
    publish(args.output, value)
    progress("publication_after " + value["honest_verdict"])
    return int(not value["static_predictions_ready_score"])
