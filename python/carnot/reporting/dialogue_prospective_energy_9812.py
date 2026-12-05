"""REQ-REPORT-9812: seal dialogue decisions while held-out labels remain opaque.

Small CPU heads consume admitted features. Calibration and descriptive paper
adaptations do not establish held-out accuracy or source-to-target guarantees.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import mmap
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any

from coverage import Coverage
import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file
from carnot.reporting.halueval_dialogue_cohort_9804 import protocol
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.prospective_static_v824 import tsl
from carnot.reporting.ragtruth_admission_v824 import require
from carnot.reporting.static_energy_v822 import objective, temperature
from carnot.reporting.v828_contract import verifier_check
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9812_v829_dialogue_prospective_energy"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_dialogue_prospective_energy_9812.py"
OWNED = ["python/carnot/reporting/dialogue_prospective_energy_9812.py", CLI]
POLICY = "current_milestone_only_v1"
PRIMARY, CONTROL = "localized_contrastive_energy", "probability_length_rich"
ROLES = ["TRAIN450", "CAL150", "TEST300"]
TRANSFERS = {
    "frozen_general_localized_transfer": PRIMARY,
    "frozen_general_combined_transfer": "combined_rich",
}
ARMS = [
    PRIMARY,
    CONTROL,
    "energy_donor",
    "legacy_raw_energy",
    "combined_rich",
    "prevalence",
    "kan_tsl_energy",
    "svgp_kan_energy",
    *TRANSFERS,
]
LEGACY_NAMES = [
    "log1p_answer_length",
    "mean_marginal_energy",
    "mean_absolute_spill",
    "no_adjacent_pair",
]
PINS = {
    "results/experiment_9804_v828_halueval_dialogue_cohort_authority.json": "sha256:0197fbdeccca2614899da9be4fdc6c0684eaf26f44c29619ac48aa31544bf341",
    "results/experiment_9810_v829_dialogue_admission.json": "sha256:fe599f175cc4f47a506b35b33e5c61855b57342da10d1e5055bc5bd195807748",
    "results/experiment_9799_v828_prospective_contrastive_energy.json": "sha256:0070d4773bd0c21d769c082194e700b7fae1e43ad5389dc48829fd9f8f1f113d",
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
    *QA,
]
GH_X, GH_W = np.polynomial.hermite.hermgauss(16)
GH_X, GH_W = GH_X * np.sqrt(2.0), GH_W / np.sqrt(np.pi)


def progress(phase: str) -> None:
    """Flushed boundaries keep long-running subprocesses observable."""
    print("[exp9812] " + phase, flush=True)


def ref(path: Path) -> Json:
    """Bind an operand to bytes so later path reuse cannot silently change it."""
    return dict(path=str(path.resolve()), sha256=sha256_file(path))


def write(path: Path, value: Json) -> Json:
    """Publish complete files before calculating their cryptographic identity."""
    atomic_json(path, value)
    return ref(path)


def read(reference: Json) -> Json:
    """Evaluator vaults must never reach a general JSON decoder."""
    path = Path(reference["path"])
    require("label" not in path.name.lower(), "evaluator_json_decode_forbidden")
    require(ref(path) == reference, "evidence_hash_drift")
    return dict(json.loads(path.read_bytes()))


def population(rows: list[Json]) -> dict[str, list[int]]:
    """Public identity and order determine authority, never labels or scores."""
    roles = {role: [i for i, r in enumerate(rows) if r["static_role"] == role] for role in ROLES}
    require(
        len(rows) == len({r["item_id"] for r in rows}) == 900
        and [len(roles[k]) for k in ROLES] == [450, 150, 300]
        and [r["selection_order"] for r in rows] == list(range(900))
        and all(r["item_id"].startswith("halueval/dialogue:") for r in rows),
        "population_drift",
    )
    return roles


def training_labels(reference: Json, rows: list[Json]) -> Json:
    """Only authorized one-byte scalar slices leave an otherwise opaque vault."""
    roles = population(rows)
    path = Path(reference["path"])
    require(ref(path) == reference, "evaluator_hash_drift")
    labels: Json = {}
    with (
        path.open("rb") as stream,
        mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as memory,
    ):
        for i in roles[ROLES[0]] + roles[ROLES[1]]:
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
                value in (b"0", b"1")
                and (
                    memory.find(b",", offset, end) == offset + 1
                    or not memory[offset + 1 : end].strip()
                ),
                "nonbinary_training_label",
            )
            labels[item] = int(value)
    require(
        len(labels) == 600 and not set(labels) & {rows[i]["item_id"] for i in roles[ROLES[2]]},
        "label_isolation_failure",
    )
    return labels


def source(root: Path) -> Json:
    """Authenticate admitted public features and retained transfer parameters first."""
    references = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    cohort, admission, general = [read(r) for r in references]
    require(
        cohort["dialogue_cohort_authority_ready_score"]
        == admission["dialogue_admission_ready_score"]
        == general["static_predictions_ready_score"]
        == 1
        and admission["label_access_count"] == 0
        and admission["admitted_question_count"] == 900,
        "upstream_not_ready",
    )
    seal_value = read(cohort["seal_reference"])
    require(
        seal_value["public_roster_reference"] == cohort["public_roster_reference"]
        and read(seal_value["protocol_reference"])
        == cohort["preregistered_protocol"]
        == protocol(),
        "preregistered_protocol_drift",
    )
    public = read(cohort["public_roster_reference"])["rows"]
    view = read(admission["static_feature_view_reference"])
    names = {PRIMARY: protocol()[PRIMARY], CONTROL: protocol()[CONTROL], "raw_energy": LEGACY_NAMES}
    require(view["feature_names"] == names, "feature_names_drift")
    rows = [r for role in ROLES for r in view["splits"][role]]
    population(rows)
    keys = ["item_id", "static_role", "selection_order", "answer_token_count"]
    require(
        [{k: r[k] for k in keys} for r in rows] == [{k: r[k] for k in keys} for r in public],
        "public_roster_drift",
    )
    for row in rows:
        for group, count in [(PRIMARY, 16), (CONTROL, 14), ("raw_energy", 4)]:
            values = np.asarray(row["features"][group], dtype=np.float64)
            require(
                values.shape == (count,) and np.isfinite(values).all(),
                "feature_shape_or_finiteness",
            )
    references += [
        cohort["seal_reference"],
        cohort["public_roster_reference"],
        seal_value["protocol_reference"],
        admission["static_feature_view_reference"],
        general["fitted_heads_reference"],
    ]
    frozen = read(general["fitted_heads_reference"])["heads"]
    require(
        all(frozen[k]["kind"] == "linear" for k in TRANSFERS.values()), "nonlinear_transfer_drift"
    )
    progress("public_authentication_after permitted_scalar_projection_before")
    labels = training_labels(cohort["evaluator_labels_reference"], rows)
    return dict(
        root=str(root),
        rows=rows,
        labels=labels,
        frozen_heads=frozen,
        source_references=references,
        evaluator_labels_reference=cohort["evaluator_labels_reference"],
        label_access_roles=ROLES[:2],
        label_access_item_ids=list(labels),
        test300_labels_accessed=False,
        test_label_access_count=0,
    )


def matrix(rows: list[Json], groups: list[str], drop_shared_length: bool = False) -> Any:
    """The target union counts length once; retained source transforms keep their original columns."""
    return np.asarray(
        [
            [
                v
                for j, g in enumerate(groups)
                for v in r["features"][g][int(drop_shared_length and j > 0) :]
            ]
            for r in rows
        ],
        dtype=np.float64,
    )


def spline_basis(scalar: Any, knots: Any) -> Any:
    """TRAIN-fixed clipping gives portable behavior outside the spline grid."""
    return np.column_stack(
        (
            np.ones(len(scalar)),
            BSpline.design_matrix(np.clip(scalar, -3.0, 3.0), knots, 3).toarray(),
        )
    )


def rbf_kernel(x: Any, inducing: Any) -> Any:
    """Adding one-dimensional RBF functions preserves the KAN additive structure."""
    return np.exp(-0.5 * (x[:, None, :] - np.asarray(inducing)[None, :, :]) ** 2).mean(axis=2)


def gp_basis(head: Json, rows: list[Json]) -> tuple[Any, Any]:
    """Whiten inducing variables so the sparse posterior has an identity Gaussian prior."""
    z = (matrix(rows, [PRIMARY]) - head["mean"]) / head["std"]
    phi = solve_triangular(
        np.asarray(head["cholesky"]), rbf_kernel(z, head["inducing_points"]).T, lower=True
    ).T
    return phi, np.maximum(1.0 - np.sum(phi**2, axis=1), 1e-9)


def svgp_objective(theta: Any, phi: Any, residual_variance: Any, y: Any) -> tuple[float, Any]:
    """Expected Bernoulli loss and Gaussian KL retain uncertainty instead of fitting only a mean."""
    size = phi.shape[1]
    bias, mean, rho = theta[0], theta[1 : size + 1], theta[size + 1 :]
    variance = np.exp(rho)
    sd = np.sqrt(residual_variance + phi**2 @ variance)
    samples = (bias + phi @ mean)[:, None] + sd[:, None] * GH_X
    residual = expit(samples) - y[:, None]
    loss = np.mean((np.logaddexp(0.0, samples) - y[:, None] * samples) @ GH_W)
    kl = 0.5 * np.sum(mean * mean + variance - rho - 1.0)
    expected = residual @ GH_W
    dv = (residual * GH_X / (2.0 * sd[:, None])) @ GH_W
    gradient = np.r_[
        expected.mean(),
        phi.T @ expected / len(y) + mean / len(y) + 0.01 * mean,
        ((phi**2).T @ dv) * variance / len(y) + 0.5 * (variance - 1.0) / len(y),
    ]
    return float(loss + kl / len(y) + 0.005 * (mean @ mean)), gradient


def raw_score(head: Json, rows: list[Json]) -> Any:
    """Exported parameters alone determine the raw binary energy gap."""
    if head["kind"] == "kan_tsl_energy":
        raw = raw_score(head["input_head"], rows)
        phi = spline_basis((raw - head["center"]) / head["scale"], head["knots"])
        return phi @ head["coefficients"] / head["training_temperature"]
    if head["kind"] == "svgp_kan_energy":
        phi, residual = gp_basis(head, rows)
        mean = head["bias"] + phi @ head["variational_mean"]
        variance = residual + phi**2 @ np.exp(head["variational_log_variance"])
        probability = expit(mean[:, None] + np.sqrt(variance)[:, None] * GH_X) @ GH_W
        return logit(np.clip(probability, 1e-15, 1.0 - 1e-15))
    z = (
        matrix(rows, head["feature_groups"], head.get("drop_shared_length", False)) - head["mean"]
    ) / head["std"]
    return z @ head["weights"] + head["bias"]


def score(head: Json, rows: list[Json]) -> Any:
    """Positive temperature rescales a frozen raw score without refitting its coefficients."""
    cal = head["calibration"]
    return expit(
        cal.get("platt_slope", 1.0) * raw_score(head, rows) / cal["temperature"]
        + cal.get("platt_intercept", 0.0)
    )


def decision(probability: float) -> str:
    """The preregistered probability cuts avoid the symmetric-interval dead zone."""
    return "accept" if probability <= 0.1 else "reject" if probability >= 0.9 else "abstain"


def scrc(probabilities: Any, labels: Any) -> Json:
    """Seal a separate CAL-only risk sweep; empty accepted sets carry no certificate."""
    grid: list[Json] = []
    for j in range(101):
        threshold = j / 100.0
        accepted = probabilities <= threshold
        count = int(np.sum(accepted))
        risk = float(np.mean(labels[accepted])) if count else None
        upper = (
            min(1.0, risk + math.sqrt(math.log(101 / 0.05) / (2 * count)))
            if risk is not None
            else None
        )
        grid.append(
            dict(threshold=threshold, accepted_count=count, empirical_risk=risk, upper_risk=upper)
        )
    targets = {}
    for alpha in [0.1, 0.2, 0.4]:
        candidates = [r for r in grid if r["accepted_count"] and r["upper_risk"] <= alpha]
        chosen = (
            min(candidates, key=lambda r: (-r["accepted_count"], r["threshold"]))
            if candidates
            else None
        )
        targets[str(alpha)] = dict(
            alpha=alpha,
            certified=chosen is not None,
            threshold=chosen["threshold"] if chosen else None,
            accepted_count=chosen["accepted_count"] if chosen else 0,
            empirical_risk=chosen["empirical_risk"] if chosen else None,
            upper_risk=chosen["upper_risk"] if chosen else None,
        )
    return dict(
        calibration_role="CAL150",
        delta=0.05,
        threshold_count=101,
        targets=targets,
        grid=grid,
        selection="maximum accepted count, then smallest threshold",
        empty_set_certifiable=False,
    )


def metrics(y: Any, p: Any) -> Json:
    """Unobserved risk stays null rather than becoming an invented zero."""
    accepted = p <= 0.1
    logits = logit(np.clip(p, 1e-15, 1.0 - 1e-15))
    return dict(
        auroc=float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        brier=float(np.mean((p - y) ** 2)),
        logloss=float(np.mean(np.logaddexp(0.0, logits) - y * logits)),
        accepted_count=int(accepted.sum()),
        accepted_coverage=float(accepted.mean()),
        accepted_risk=float(y[accepted].mean()) if accepted.any() else None,
        rejected_count=int(np.sum(p >= 0.9)),
        abstained_count=int(np.sum((p > 0.1) & (p < 0.9))),
    )


def float_hex(value: Any) -> Any:
    """Hexadecimal companions preserve all IEEE-754 bits for downstream consumers."""
    if isinstance(value, float):
        return value.hex()
    if isinstance(value, dict):
        return {k: float_hex(v) for k, v in value.items()}
    if isinstance(value, list):
        return [float_hex(v) for v in value]
    return value


def paper_diagnostics(rows: list[Json], labels: Json) -> Json:
    """Describe entropy and energy proxies without touching any prospective head."""
    visible = rows[:600]
    y = np.asarray([labels[r["item_id"]] for r in visible], dtype=np.float64)
    entropy = matrix(visible, [CONTROL])[:, 6]
    center, scale = float(entropy[:450].mean()), float(entropy[:450].std()) or 1.0
    phi = np.column_stack((np.ones(600), (entropy - center) / scale))
    result = minimize(
        objective,
        np.zeros(2),
        args=(phi[:450], y[:450]),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=2000, ftol=1e-12, gtol=1e-7),
    )
    require(result.success, "entropy_diagnostic_nonconvergence")
    p = expit(phi @ result.x)
    conformity = 1.0 - np.where(y[450:] == 1.0, p[450:], 1.0 - p[450:])
    rank = math.ceil(151 * 0.9)
    cut = float(np.sort(conformity)[rank - 1])
    coverage = {
        role: float(np.mean((1.0 - np.where(y[a:b] == 1.0, p[a:b], 1.0 - p[a:b])) <= cut))
        for role, a, b in [(ROLES[0], 0, 450), (ROLES[1], 450, 600)]
    }
    proxies = []
    for row in visible:
        energy, probability = row["features"][PRIMARY], row["features"][CONTROL]
        transitions = max(1, row["answer_token_count"] - 1)
        proxies.append(
            dict(
                item_id=row["item_id"],
                static_role=row["static_role"],
                epr_proxy=float(probability[10] / transitions),
                energy_trajectory_proxy=float(energy[7]),
                entropy_dispersion=float(probability[10]),
                contextual_energy_entropy_contrast=float(energy[13] - probability[13]),
            )
        )
    return dict(
        tecp_diagnostic_2509_00461=dict(
            citation="https://arxiv.org/abs/2509.00461",
            adaptation="binary entropy-only TRAIN head and CAL split-conformal prediction sets; no sampled-generation reproduction",
            calibration_count=150,
            rank=rank,
            alpha=0.1,
            threshold=cut,
            apparent_coverage=coverage,
            train_entropy_transform=dict(mean=center, std=scale),
            entropy_head=result.x.tolist(),
            cal_mean_set_size=float(
                np.mean((p[450:] <= cut).astype(int) + ((1.0 - p[450:]) <= cut))
            ),
            changes_primary_heads=False,
            test_coverage_claimed=False,
        ),
        epr_hallufield_diagnostics=dict(
            citations=["https://arxiv.org/abs/2509.04492", "https://arxiv.org/abs/2509.10753"],
            scope="TRAIN450/CAL150 admitted-feature proxies; ordered token trajectories and top-k entropic contributions unavailable",
            formulas=dict(
                epr_proxy="std_entropy/max(1,T-1)",
                energy_trajectory_proxy="mean_abs_D",
                contextual_energy_entropy_contrast="mean_delta_M_ctx-mean_delta_ent_ctx",
            ),
            diagnostic_item_count=600,
            rows=proxies,
            changes_primary_heads=False,
        ),
    )


def train_head(arm: str, rows: list[Json], y: Any, primary: Json) -> Json:
    """All transforms and nonlinear bases are fixed using TRAIN features alone."""
    groups = (
        [PRIMARY, CONTROL]
        if arm == "combined_rich"
        else []
        if arm == "prevalence"
        else [
            "raw_energy"
            if arm == "legacy_raw_energy"
            else PRIMARY
            if arm in [PRIMARY, "energy_donor"]
            else CONTROL
        ]
    )
    x = matrix(rows, groups, arm == "combined_rich")
    mean, std = x[:450].mean(0), x[:450].std(0, ddof=0)
    std[std == 0.0] = 1.0
    phi = np.column_stack((np.ones(900), (x - mean) / std))
    head = dict(
        kind="linear",
        feature_groups=groups,
        drop_shared_length=arm == "combined_rich",
        mean=mean.tolist(),
        std=std.tolist(),
    )
    fun: Any = objective
    arguments: tuple[Any, ...] = (phi[:450], y)
    initial = np.zeros(phi.shape[1])
    bounds: Any = None
    if arm == "kan_tsl_energy":
        raw = raw_score(primary, rows)
        center, scale = float(raw[:450].mean()), float(raw[:450].std()) or 1.0
        knots = np.r_[np.repeat(-3.0, 3), np.linspace(-3.0, 3.0, 9), np.repeat(3.0, 3)]
        phi = spline_basis((raw - center) / scale, knots)
        head = dict(
            kind=arm,
            input_head=deepcopy(primary),
            center=center,
            scale=scale,
            knots=knots.tolist(),
            degree=3,
            extrapolation="clip",
            citation="https://arxiv.org/abs/2503.01195",
        )
        initial = np.zeros(phi.shape[1] + 1)
        bounds = [(None, None)] * phi.shape[1] + [(float(np.log(0.5)), float(np.log(4.0)))]
        fun, arguments = tsl, (phi[:450], y)
    elif arm == "svgp_kan_energy":
        x = matrix(rows, [PRIMARY])
        mean, std = x[:450].mean(0), x[:450].std(0, ddof=0)
        std[std == 0.0] = 1.0
        z = (x - mean) / std
        indices = np.linspace(0, 449, 16, dtype=int)
        inducing = z[indices]
        lower = np.linalg.cholesky(rbf_kernel(inducing, inducing) + 1e-6 * np.eye(16))
        head = dict(
            kind=arm,
            mean=mean.tolist(),
            std=std.tolist(),
            inducing_points=inducing.tolist(),
            inducing_item_ids=[rows[i]["item_id"] for i in indices],
            cholesky=lower.tolist(),
            kernel="mean_d exp(-.5*(x_d-z_d)^2); additive unit-lengthscale RBF KAN",
            posterior="whitened diagonal Gaussian; expected Bernoulli logloss + KL/N + .005*mean^2",
            citation="https://arxiv.org/abs/2512.05306",
            adaptation="single additive sparse GP binary head; no deep architecture reproduction",
        )
        phi, residual = gp_basis(head, rows)
        initial = np.r_[np.zeros(17), np.zeros(16)]
        bounds = [(None, None)] * 17 + [(-10.0, 2.0)] * 16
        fun, arguments = svgp_objective, (phi[:450], residual[:450], y)
    heartbeat = time.monotonic()

    def callback(theta: Any) -> None:
        nonlocal heartbeat
        if time.monotonic() - heartbeat >= 30.0:
            progress("optimizer_heartbeat_" + arm)
            heartbeat = time.monotonic()

    result = minimize(
        fun,
        initial,
        args=arguments,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        callback=callback,
        options=dict(maxiter=2000, gtol=1e-7, ftol=1e-12),
    )
    require(
        result.success and np.isfinite(result.x).all() and np.isfinite(result.fun),
        "nonconvergence:" + arm,
    )
    if arm == "kan_tsl_energy":
        head.update(
            coefficients=result.x[:-1].tolist(), training_temperature=float(np.exp(result.x[-1]))
        )
    elif arm == "svgp_kan_energy":
        head.update(
            bias=float(result.x[0]),
            variational_mean=result.x[1:17].tolist(),
            variational_log_variance=result.x[17:].tolist(),
            quadrature_nodes=GH_X.tolist(),
            quadrature_weights=GH_W.tolist(),
        )
    else:
        head.update(weights=result.x[1:].tolist(), bias=float(result.x[0]))
    head.update(
        optimizer_success=True,
        optimizer_loss=float(result.fun),
        iterations=int(result.nit),
        gradient_inf=float(np.max(np.abs(result.jac))),
        parameter_count=len(result.x),
        fit_role=ROLES[0],
        dialogue_fit_label_count=450,
        training_support=450,
    )
    return head


def fit(work: Json) -> Json:
    """Fit eight target heads, retain two source heads, then seal CAL-only policies."""
    rows, labels = work["rows"], work["labels"]
    roles = population(rows)
    require(
        set(labels) == {rows[i]["item_id"] for i in roles[ROLES[0]] + roles[ROLES[1]]}
        and all(type(v) is int and v in (0, 1) for v in labels.values())
        and work["test300_labels_accessed"] is False
        and work["test_label_access_count"] == 0,
        "training_calibration_labels",
    )
    y = np.asarray([labels[r["item_id"]] for r in rows[:450]], dtype=np.float64)
    cy = np.asarray([labels[r["item_id"]] for r in rows[450:600]], dtype=np.float64)
    require(len(np.unique(y)) == 2, "training_requires_both_classes")
    permutation = np.random.default_rng(9804).permutation(450)
    heads: Json = {}
    train_core: Json = {}
    diagnostics: Json = {}
    predictions = [dict(item_id=r["item_id"], static_role=r["static_role"], arms={}) for r in rows]
    for arm in ARMS:
        progress("fit_or_transfer_before_" + arm)
        if arm in TRANSFERS:
            original = work["frozen_heads"][TRANSFERS[arm]]
            head = {
                k: deepcopy(original[k])
                for k in [
                    "kind",
                    "feature_groups",
                    "mean",
                    "std",
                    "weights",
                    "bias",
                    "parameter_count",
                ]
            }
            head.update(
                dialogue_fit_label_count=0,
                fit_role="frozen_general_TRAIN450",
                source_head_sha256=canonical_hash(original),
                source_arm=TRANSFERS[arm],
            )
            head["calibration"] = {
                k: original["calibration"][k]
                for k in ["temperature", "platt_slope", "platt_intercept"]
            }
            head["calibration"].update(
                method="unchanged_general_temperature",
                dialogue_temperature_label_count=0,
                accept_lte=0.1,
                reject_gte=0.9,
            )
        else:
            head = train_head(arm, rows, y[permutation] if arm == "energy_donor" else y, train_core)
            if arm == PRIMARY:
                train_core = deepcopy(head)
            chosen, losses = temperature(raw_score(head, rows)[450:600], cy)
            head["calibration"] = dict(
                temperature=chosen,
                temperature_logloss=losses,
                calibration_role=ROLES[1],
                temperature_item_ids=[r["item_id"] for r in rows[450:600]],
                method="minimum_logloss_ascending_ties",
                accept_lte=0.1,
                reject_gte=0.9,
                platt_slope=1.0,
                platt_intercept=0.0,
            )
        p, raw = score(head, rows), raw_score(head, rows)
        head["scrc"] = scrc(p[450:600], cy)
        head["float64_hex"] = float_hex(head)
        heads[arm] = head
        diagnostics[arm] = {ROLES[0]: metrics(y, p[:450]), ROLES[1]: metrics(cy, p[450:600])}
        for i, row in enumerate(predictions):
            row["arms"][arm] = dict(
                raw_logit=float(raw[i]),
                probability=float(p[i]),
                decision=decision(float(p[i])),
                scrc_accept={
                    alpha: target["threshold"] is not None and bool(p[i] <= target["threshold"])
                    for alpha, target in head["scrc"]["targets"].items()
                },
            )
        progress("fit_or_transfer_after_" + arm)
    summary = {
        arm: dict(
            head_parameters=h["parameter_count"],
            shared_input_parameters=heads[PRIMARY]["parameter_count"]
            if arm == "kan_tsl_energy"
            else 0,
            total_parameters=h["parameter_count"]
            + (heads[PRIMARY]["parameter_count"] if arm == "kan_tsl_energy" else 0),
            calibration_parameters=1,
            cal150_logloss=diagnostics[arm][ROLES[1]]["logloss"],
        )
        for arm, h in heads.items()
    }
    progress("non_interfering_train_cal_diagnostics_before")
    extra = paper_diagnostics(rows, labels)
    progress("non_interfering_train_cal_diagnostics_after")
    return dict(
        heads=dict(
            heads=heads,
            primary_arm=PRIMARY,
            dtype="float64",
            protocol=protocol(),
            donor_seed=9804,
            donor_item_ids=[rows[i]["item_id"] for i in permutation],
            donor_changed_label_count=int(np.sum(y != y[permutation])),
            decision_rule="accept iff p<=0.1; reject iff p>=0.9; otherwise abstain",
            energy_convention="E(y=0)=0; E(y=1)=-calibrated_logit; p(y=1)=sigmoid(calibrated_logit)",
        ),
        predictions=predictions,
        train_cal_diagnostics=diagnostics,
        scrc_cal150_certification_2512_12844=dict(
            citation="https://arxiv.org/abs/2512.12844",
            adaptation="CAL-only threshold Hoeffding sweep prescribed by Exp9804, not exact SCRC-T",
            scope="per-arm CAL descriptive certification; temperature reuses CAL; no joint-across-arms or TEST guarantee",
            target_certificate_claimed=False,
            min_zero_error_count_alpha_0_1=math.ceil(math.log(101 / 0.05) / (0.02)),
            arms={k: h["scrc"] for k, h in heads.items()},
        ),
        kan_vs_linear_summary_2611_02856=dict(
            citation="https://arxiv.org/abs/2611.02856",
            scope="TRAIN/CAL descriptive binary parameter accounting, no clinical benchmark or TEST claim",
            arms=summary,
        ),
        **extra,
    )


def metadata(date: str, phases: Json) -> Json:
    """Every sidecar carries current-run provenance instead of inheriting upstream model activity."""
    return dict(
        experiment_id=9812,
        milestone="2026.12.829",
        task_id="exp9812-dialogue-prospective-energy",
        run_date=date,
        random_seed=829812,
        task_classification="synthesis_only",
        MODEL_SPECS=[],
        target_model="not_applicable_no_model_load",
        inference_substrate="cpu_dialogue_prospective_energy_v829",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=POLICY,
        phase_timings_s=dict(phases),
        phase_timing_basis="cumulative monotonic elapsed seconds",
        runner_identity=dict(
            cli=CLI,
            executable=sys.executable,
            pid=os.getpid(),
            hostname=platform.node(),
            numpy_version=np.__version__,
        ),
    )


def seal(data: Json, raw: Path, meta: Json) -> Json:
    """Seal exact parameters and both prediction populations before downstream evaluation."""
    heads = write(raw / "fitted_heads.json", dict(meta, **data["heads"]))
    full = write(
        raw / "full900_predictions.json",
        dict(meta, rows=data["predictions"], fitted_heads_reference=heads),
    )
    test = write(
        raw / "test300_predictions.json",
        dict(
            meta,
            rows=[r for r in data["predictions"] if r["static_role"] == ROLES[2]],
            fitted_heads_reference=heads,
        ),
    )
    refs = dict(
        fitted_heads_reference=heads, full_prediction_reference=full, test_prediction_reference=test
    )
    prediction_seal = write(
        raw / "prediction_seal.json",
        dict(
            meta,
            **refs,
            full_item_count=900,
            test_item_count=300,
            predictions_per_item=10,
            test300_labels_accessed=False,
            test_label_access_count=0,
            label_access_roles=ROLES[:2],
            downstream_experiments=[9814, 9816],
            payload_sha256=canonical_hash(refs),
        ),
    )
    progress("full900_and_unopened_test300_predictions_sealed")
    return dict(refs, prediction_seal_reference=prediction_seal)


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Only owned production statements and actual AST consumers determine the current gate."""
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
    checks = [command(name, argv, raw / "logs", 300.0) for name, argv in jobs]
    checks.append(
        dict(name="zero_preexisting_importers", passed=not consumers, importers=consumers)
    )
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
    """Historical suites have a shared 600-second safety budget and cannot change readiness."""
    began = time.monotonic()
    py = str(ROOT / ".venv/bin/pytest")
    static = [
        "tests/python/test_static_energy_v822.py",
        "tests/python/test_prospective_static_v824_9755.py",
        "tests/python/test_prospective_contrastive_energy_9799.py",
    ]
    runs = [
        command(
            "older_static_energy",
            [py, "-n0", "-o", "addopts=", "--no-cov", "-q", *static],
            raw,
            120.0,
        )
    ]
    runs.append(
        command(
            "repository_python",
            [py, "tests/python", "-q"],
            raw,
            max(0.001, 600.0 - (time.monotonic() - began)),
        )
    )
    failures = [
        line
        for receipt in runs
        for key in ["stdout_reference", "stderr_reference"]
        for line in Path(receipt[key]["path"]).read_text(errors="replace").splitlines()
        if any(marker in line for marker in ["FAILED", "ERROR", "E   "])
    ]
    return dict(
        ran=runs,
        passed=[r["name"] for r in runs if r["passed"]],
        failed=[r["name"] for r in runs if not r["passed"]],
        timeouts=[r["name"] for r in runs if r["timed_out"]],
        wall_time_s=time.monotonic() - began,
        failure_details=failures,
        affects_gate=False,
    )


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    """Unexecuted or incomplete current checks fail even if historical health is clean."""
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
    date: str,
    duration: float,
    phases: Json,
) -> Json:
    """Readiness means sealed predictions are usable, without claiming TEST efficacy."""
    score_value = ready(data, checks, coverage)
    verdict = "positive" if score_value else "null"
    extras = {
        k: data[k]
        for k in [
            "train_cal_diagnostics",
            "scrc_cal150_certification_2512_12844",
            "tecp_diagnostic_2509_00461",
            "epr_hallufield_diagnostics",
            "kan_vs_linear_summary_2611_02856",
        ]
    }
    return dict(
        metadata(date, phases),
        **refs,
        **extras,
        root=work["root"],
        duration_s=duration,
        honest_verdict="complete_" + verdict + "_v829_dialogue_prospective_static",
        verdict_class=verdict,
        dialogue_static_predictions_ready_score=score_value,
        primary_arm=PRIMARY,
        label_access_count=len(work["labels"]),
        label_access_item_ids=work["label_access_item_ids"],
        label_access_roles=ROLES[:2],
        test300_labels_accessed=False,
        test_label_access_count=0,
        evaluator_labels_reference=work["evaluator_labels_reference"],
        source_references=work["source_references"],
        code_references=[ref(ROOT / p) for p in [*OWNED, TEST]],
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        health_run=health,
        rows=[
            dict(arm=arm, **diagnostic, heldout_efficacy_evaluated=False)
            for arm, diagnostic in data["train_cal_diagnostics"].items()
        ],
        per_unit_rows=[
            dict(item_id=r["item_id"], static_role=r["static_role"], prediction_row=i)
            for i, r in enumerate(data["predictions"])
        ],
        preconditions_checked=dict(
            authenticated_exp9804_exp9810_exp9799=True,
            public_roles_and_features_authenticated=True,
            restricted_label_projection=True,
            frozen_transfer_parameters_unchanged=True,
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
                operation="cpu_dialogue_head_fit_calibrate_and_seal",
                state="completed",
                model_loaded=False,
                generated_tokens=0,
                fitted_heads_reference=refs["fitted_heads_reference"],
            )
        ],
        methodology="CPU synthesis from authenticated admitted features. Eight TRAIN450 dialogue heads; "
        "L-BFGS-B ridge binary loss, cubic spline joint TSL and additive RBF sparse variational "
        "Bernoulli GP adaptations. CAL150 temperature grid [.5,1,2,4], ascending ties. Two general "
        "transforms, weights, biases and temperatures remain unchanged. Primary p<=.1 accepts, "
        "p>=.9 rejects, else abstains. Secondary CAL-only Hoeffding SCRC sweep is sealed separately. "
        "Entropy and trajectory diagnostics do not alter heads or seals. Only 600 authorized scalar "
        "slices decoded. TEST labels remain opaque. No held-out efficacy or superiority claim.",
    )


def publish(path: Path, value: Json) -> None:
    """Checksum every claim while keeping the primary artifact small enough to audit."""
    payload = {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    require(len(json.dumps(payload).encode()) < 10_000_000, "primary_artifact_size")
    write(path, dict(payload, reproducibility_checksum=canonical_hash(payload)))


def replay(path: Path) -> Json:
    """Refit in a fresh process so attacker-rehashed claims cannot validate themselves."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        require(checksum == canonical_hash(value), "artifact_checksum_drift")
        require(
            value["code_references"] == [ref(ROOT / p) for p in [*OWNED, TEST]], "source_code_drift"
        )
        work = source(Path(value["root"]))
        data = fit(work)
        require(
            value["source_references"] == work["source_references"]
            and value["evaluator_labels_reference"] == work["evaluator_labels_reference"],
            "source_reference_drift",
        )
        heads = read(value["fitted_heads_reference"])
        require(all(heads[k] == v for k, v in data["heads"].items()), "head_drift")
        full, test = (
            read(value["full_prediction_reference"]),
            read(value["test_prediction_reference"]),
        )
        require(
            full["rows"] == data["predictions"]
            and test["rows"] == [r for r in data["predictions"] if r["static_role"] == ROLES[2]]
            and full["fitted_heads_reference"]
            == test["fitted_heads_reference"]
            == value["fitted_heads_reference"],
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
        seal_value = read(value["prediction_seal_reference"])
        require(
            all(seal_value[k] == v for k, v in refs.items())
            and seal_value["payload_sha256"] == canonical_hash(refs)
            and seal_value["full_item_count"] == 900
            and seal_value["test_item_count"] == 300
            and seal_value["predictions_per_item"] == 10
            and seal_value["test300_labels_accessed"] is False,
            "seal_drift",
        )
        refs["prediction_seal_reference"] = value["prediction_seal_reference"]
        expected = build(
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
            all(value.get(k) == v for k, v in expected.items() if k != "runner_identity"),
            "aggregate_or_methodology_drift",
        )
        timings = list(value["phase_timings_s"].values())
        require(timings == sorted(timings), "phase_order_drift")
        return dict(passed=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None) -> int:
    """Publish only after owned gates; historical health stays a separate measured receipt."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261205")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    if args.verify:
        result = replay(args.verify)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    if args.date != "20261205":
        parser.error("date must be 20261205")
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

    py = str(ROOT / ".venv/bin/python")
    for stage in ["preflight", "qualified"]:
        progress(stage + "_candidate_before")
        candidate_write(candidate)
        jobs = [
            ("cold_replay", [py, str(ROOT / CLI), "--verify", str(candidate)]),
            ("verifier_check", [py, "scripts/adversarial_verify.py", "--json", str(candidate)]),
            (
                "row_lint",
                [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
            ),
        ]
        for name, arguments in jobs:
            receipt = command(name, arguments, raw / "checks" / stage, 300.0)
            checks[:] = [row for row in checks if row["name"] != name]
            checks.append(verifier_check(receipt) if name == "verifier_check" else receipt)
    phases["04_gating_complete"] = time.monotonic() - began
    progress("gating_after historical_health_before")
    health = health_run(raw / "health")
    phases["05_health_complete"] = time.monotonic() - began
    progress("historical_health_after publication_before")
    candidate_write(args.output)
    for name, arguments in [
        ("verifier_check", [py, "scripts/adversarial_verify.py", "--json", str(args.output)]),
        ("row_lint", [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(args.output)]),
    ]:
        receipt = command(name, arguments, raw / "checks" / "published", 300.0)
        checks[:] = [row for row in checks if row["name"] != name]
        checks.append(verifier_check(receipt) if name == "verifier_check" else receipt)
    phases["06_publication_validated"] = time.monotonic() - began
    candidate_write(args.output)
    progress("publication_after " + str(ready(data, checks, coverage)))
    return int(not ready(data, checks, coverage))
