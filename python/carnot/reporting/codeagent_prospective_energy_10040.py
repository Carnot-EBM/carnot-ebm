"""REQ-REPORT-10040: seal code-agent decisions before TEST annotation access.

Small CPU heads learn from admitted logits. Calibration diagnostics retain their
sampling assumptions and provide no evidence of effectiveness on unopened TEST.
"""

from __future__ import annotations

import argparse
import hashlib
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

from carnot.reporting.codeagent_admission_10039 import clock_state, read, verifier_check, health_run
from carnot.reporting.acl_prospective_energy_9987 import (
    portable_features,
    raw_score,
    probability,
)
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
from carnot.reporting.mmlupro_prospective_energy_9958 import (
    clift,
    monotonicity,
    touckan_loss,
)
from carnot.reporting.nlifever_prospective_energy_9933 import csa, hgcrc
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.prmbench_prospective_energy_9868 import eclosure
from carnot.reporting.prospective_static_v824 import tsl
from carnot.reporting.qa_prospective_energy_9825 import cp_upper
from carnot.reporting.readme_prospective_energy_9907 import (
    tail_p,
    token_labels,
    token_matrix,
)
from carnot.reporting.static_energy_v822 import objective, temperature
from carnot.reporting.summ_prospective_energy_9894 import bh
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = 10040, "exp10040-codeagent-prospective-energy", "2026.12.846"
NAME = "experiment_10040_v846_codeagent_prospective_energy"
CLI, TEST = (
    f"scripts/experiments/{NAME}.py",
    "tests/python/test_v846_codeagent_prospective_energy_10040.py",
)
SPEC = "openspec/capabilities/v846-codeagent-prospective-energy-10040/spec.md"
OWNED = ["python/carnot/reporting/codeagent_prospective_energy_10040.py", CLI]
POLICY, SEED = "current_milestone_only_v1", 10040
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
TOKEN_FEATURES = dict(
    token_contrastive_energy=["delta_E_tok_ctx_t", "delta_M_ctx_t"],
    token_prob_entropy=["nll_cond_t", "entropy_cond_t"],
    token_combined=["delta_E_tok_ctx_t", "delta_M_ctx_t", "nll_cond_t", "entropy_cond_t"],
)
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
ALPHAS = [0.1, 0.2, 0.4]
PINS = dict(
    admission=(
        "results/experiment_10039_v846_codeagent_admission.json",
        "sha256:f24f1a438339d0307924c132f1b5bb7acc68e4c356637e118286901e0926bb2d",
    ),
    authority=(
        "results/experiment_10034_v846_codeagent_cohort_authority.json",
        "sha256:6bf942cf4b03f02503bc93e31e71aac36c7b858cc0751554b420231bf4b11abb",
    ),
    contract=(
        "results/experiment_10033_v846_contract.json",
        "sha256:46def2cb279b20186e3482e83bc982971e6765bbc592646ab95fdaa8e80d10ff",
    ),
)


def progress(phase: str) -> None:
    """Flush boundaries so fitting remains visible to the operator."""
    print("[exp10040] " + phase, flush=True)


def mark(clock: Json, name: str) -> None:
    """Append adjacent closed spans without revising published measurements."""
    require(name not in clock["phases"], "duplicate_phase")
    end = time.monotonic() - clock["began"]
    clock["phases"][name] = dict(
        start_s=clock["boundary"], end_s=end, duration_s=end - clock["boundary"]
    )
    clock["boundary"] = end
    progress(name + "_after")


def heartbeat(stop: Any, clock: Json) -> None:
    """Keep native optimization and child waits visible every 45 seconds."""
    while not stop.wait(45):
        progress(f"heartbeat elapsed_s={time.monotonic() - clock['began']:.1f}")


def population(rows: list[Json]) -> None:
    """Independent contexts cannot leak between fitting, calibration and TEST."""
    require(
        len(rows)
        == len({r["item_id"] for r in rows})
        == len({r["context_sha256"] for r in rows})
        == 510
        and [r["selection_order"] for r in rows] == list(range(510))
        and [r["static_role"] for r in rows]
        == ["TRAIN180"] * 180 + ["CAL150"] * 150 + ["TEST180"] * 180
        and all(r["item_id"].startswith("lettucedetect-code-agent:") for r in rows),
        "population_drift",
    )


def source(root: Path) -> Json:
    """Authenticate public receipts; the TEST evaluator reference stays opaque."""
    progress("Exp10039_views_14_authorities_authentication_before")
    refs = {k: dict(path=str(root / p), sha256=h) for k, (p, h) in PINS.items()}
    admitted, authority, contract = [read(refs[k]) for k in PINS]
    require(
        all(
            type(v["experiment_id"]) is int
            and v["experiment_id"] == n
            and v["milestone"] == MILESTONE
            for v, n in [(admitted, 10039), (authority, 10034), (contract, 10033)]
        ),
        "source_identity_drift",
    )
    require(
        admitted["codeagent_admission_ready_score"] == contract["contract_ready_score"] == 1
        and admitted["label_access_count"] == 0
        and admitted["evaluator_vault_opened"] is False
        and authority["evaluator_vault_unopened"] is True
        and authority["prior_exposure_overlap_count"] == 0,
        "admission_not_ready",
    )
    refs.update(
        static=admitted["split_views_reference"],
        traces=admitted["admitted_token_traces_reference"],
        roster=authority["public_roster_reference"],
        role_seal=authority["role_seal_reference"],
        training_annotations_train2=authority["source_references"]["train2"],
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
    rows = [r for role in ["TRAIN180", "CAL150", "TEST180"] for r in static["splits"][role]["rows"]]
    population(rows)
    population(public["rows"])
    require(len(traces["rows"]) == 510, "trace_population")
    cuts = np.quantile([r["answer_token_count"] for r in rows[:180]], [1 / 3, 2 / 3])
    for row, pub, trace in zip(rows, public["rows"], traces["rows"], strict=True):
        require(
            all(
                row[k] == pub[k] == trace[k]
                for k in [
                    "item_id",
                    "static_role",
                    "selection_order",
                    "context_sha256",
                    "answer_token_count",
                ]
            ),
            "alignment_drift",
        )
        portable = portable_features(trace)
        require(
            all(np.allclose(row["features"][k], v, rtol=0, atol=1e-12) for k, v in portable.items())
            and all(np.isfinite(v).all() for v in row["features"].values()),
            "feature_drift",
        )
        row.update(
            source_row_id=pub["source_row_id"],
            source_split=pub["source_split"],
            answer=pub["answer"],
            context=pub["context"],
        )
        row["answer_length_tertile"] = row["evidence_length_tertile"] = ["short", "medium", "long"][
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
    progress("Exp10039_views_14_authorities_authentication_after")
    return dict(
        root=str(root),
        rows=rows,
        public=public["rows"],
        traces=traces["rows"],
        frozen_heads=frozen,
        sources=refs,
        target_model=admitted["target_model"],
        vault=dict(train2=authority["source_references"]["train2"], authorized_rows=rows[:330]),
        evaluator_vault_reference=authority["evaluator_vault_reference"],
        length_tertile_cuts=cuts.tolist(),
    )


def authorized_annotations(rows: list[Json], vault: Json) -> list[Json]:
    """Select TRAIN/CAL Arrow rows before labels become Python or JSON values.

    The evaluator vault contains TEST only and stays unopened. Unselected
    training-parquet rows never reach an annotation decoder."""
    require(
        bool(rows)
        and len({r["static_role"] for r in rows}) == 1
        and all(
            (r["static_role"] == "TRAIN180" and 0 <= r["selection_order"] < 180)
            or (r["static_role"] == "CAL150" and 180 <= r["selection_order"] < 330)
            for r in rows
        ),
        "annotation_role_forbidden",
    )
    require(
        all(
            r["source_split"] in ["train1", "train2"]
            and r["item_id"]
            == "lettucedetect-code-agent:" + r["source_split"] + ":" + r["source_row_id"]
            for r in rows
        ),
        "annotation_identity",
    )
    allowed = {r["item_id"]: r for r in vault["authorized_rows"]}
    require(all(r == allowed.get(r["item_id"]) for r in rows), "annotation_authorization")
    found: Json = {}
    require(len({r["item_id"] for r in rows}) == len(rows), "duplicate_annotation_request")
    for split in sorted({r["source_split"] for r in rows}):
        path = Path(vault[split]["path"])
        require(
            path.name == f"train-0000{split[-1]}-of-00003.parquet" and ref(path) == vault[split],
            "training_source_hash_drift",
        )
        requested = {int(r["source_row_id"]): r for r in rows if r["source_split"] == split}
        parquet_factory: Any = pq.ParquetFile
        parquet = parquet_factory(path)
        offset = 0
        for group in range(parquet.num_row_groups):
            count = parquet.metadata.row_group(group).num_rows
            indices = sorted(i for i in requested if offset <= i < offset + count)
            if indices:
                table = parquet.read_row_group(
                    group, columns=["dataset", "labels", "metadata", "answer", "context"]
                )
                # Arrow selection keeps unrequested annotations out of Python.
                selected = table.take([i - offset for i in indices]).to_pylist()
                for index, raw in zip(indices, selected, strict=True):
                    label = json.loads(raw["metadata"])["is_hallucinated"]
                    require(
                        raw["dataset"] == "lettucedetect-code-agent"
                        and raw["answer"] == requested[index]["answer"]
                        and raw["context"] == requested[index]["context"]
                        and type(label) is bool
                        and label == bool(raw["labels"]),
                        "annotation_shape",
                    )
                    item_id = requested[index]["item_id"]
                    found[item_id] = dict(
                        item_id=item_id,
                        label=int(label),
                        character_spans=[
                            dict(start=s["start"], end=s["end"]) for s in raw["labels"]
                        ],
                    )
            offset += count
    require(len(found) == len(rows), "annotation_population")
    return [found[r["item_id"]] for r in rows]


def train(arm: str, rows: list[Json], y: Any, primary: Json) -> Json:
    """Fit every transform on this TRAIN fold; paired CGM arms share the learner."""
    require(
        arm in TRAINED
        and bool(rows)
        and all(r["static_role"] == "TRAIN180" and r["selection_order"] < 180 for r in rows)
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
        fit_role="TRAIN180",
        fit_item_ids=[r["item_id"] for r in rows],
        training_support=len(rows),
        optimizer_success=True,
        optimizer_loss=float(result.fun),
        iterations=int(result.nit),
    )
    return head


def pure_fit(rows: list[Json], y: Any, frozen: Json, clock: Json) -> tuple[Json, Json]:
    """Choose temperatures and ordered candidate cuts using TRAIN180 alone."""
    require(
        len(rows) == 180 and all(r["static_role"] == "TRAIN180" for r in rows), "pure_train_only"
    )
    folds = np.empty(180, dtype=int)
    counts: dict[tuple[int, str], int] = {}
    for i, row in enumerate(rows):
        key = int(y[i]), row["answer_length_tertile"]
        counts[key] = counts.get(key, 0) + 1
        folds[i] = (counts[key] - 1) % 5
    oof = {a: np.empty(180) for a in TRAINED}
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
        head["calibration"] = dict(temperature=chosen, calibration_role="TRAIN180_OOF5")
        p = expit(oof[arm] / chosen)
        heads[arm] = head
        choices[arm] = dict(
            temperature=chosen,
            temperature_logloss=losses,
            oof_raw_logits=oof[arm].tolist(),
            threshold_sequence=np.unique(np.quantile(p, np.arange(4, 19) / 20)).tolist(),
        )
    progress("in_domain_fitting_after")
    progress("10_head_TRAIN180_fit_after")
    progress("14_authority_zero_shot_scoring_before")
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
        choice.update(folds=fold_rows, selection_role="TRAIN180 only", cal150_access=False)
    progress("14_authority_zero_shot_scoring_after heads=15")
    return heads, choices


def token_fit(work: Json, gold: list[Json]) -> tuple[Json, list[Json]]:
    """True TRAIN spans supervise answer tokens; no CAL annotation enters fitting."""
    y = np.concatenate(
        [
            token_labels(r, t, g["character_spans"])
            for r, t, g in zip(work["public"][:180], work["traces"][:180], gold, strict=True)
        ]
    )
    heads: Json = {}
    predictions = [
        dict(
            item_id=r["item_id"],
            static_role=r["static_role"],
            answer_byte_offsets=t["answer_byte_offsets"],
            arms={},
        )
        for r, t in zip(work["rows"], work["traces"], strict=True)
    ]
    for arm, fields in TOKEN_FEATURES.items():
        progress("token_head_fit_before_" + arm)
        x = np.concatenate([token_matrix(t, fields) for t in work["traces"][:180]])
        mean, std = x.mean(0), x.std(0)
        std[std == 0] = 1.0
        phi = np.column_stack((np.ones(len(x)), (x - mean) / std))
        result = minimize(
            objective,
            np.zeros(phi.shape[1]),
            args=(phi, y),
            method="L-BFGS-B",
            jac=True,
            options=dict(maxiter=2000, ftol=1e-12, gtol=1e-7),
        )
        require(result.success and np.isfinite(result.x).all(), "token_nonconvergence")
        heads[arm] = dict(
            features=fields,
            mean=mean.tolist(),
            std=std.tolist(),
            weights=result.x[1:].tolist(),
            bias=float(result.x[0]),
            fit_role="TRAIN180",
            training_context_count=180,
            training_token_count=len(y),
            positive_token_count=int(y.sum()),
            optimizer_success=True,
        )
        for row, t in zip(predictions, work["traces"], strict=True):
            row["arms"][arm] = dict(
                probability=expit(
                    ((token_matrix(t, fields) - mean) / std) @ result.x[1:] + result.x[0]
                ).tolist()
            )
        progress("token_head_fit_after_" + arm)
    progress("token_span_head_fitting_after")
    return heads, predictions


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
        p.shape == y.shape == (150,)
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
            sequence_source="TRAIN180 OOF; unchanged-source TRAIN scores for transfers",
            delta=0.05,
            q_start=0.20,
            threshold_sequence=cuts,
            calibration_role="CAL150",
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
        cal_size=150,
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
    target = np.exp(np.abs(np.asarray([0, 1])[None, :] - all_p[330:, None]))
    return dict(
        citation="https://arxiv.org/abs/2610.13855v2",
        calibration_role="CAL150",
        predictable_score="exp(abs(y-p)); predictor frozen on TRAIN180 before CAL",
        pairing="sealed CAL order: observation 2i, independent reference 2i+1; no reuse",
        paired_cal_evalues=paired.tolist(),
        cumulative_log_eprocess=np.cumsum(np.log(paired)).tolist(),
        test_candidate_evalues=(151 * target / (target + scores.sum())).tolist(),
        targets={
            str(a): dict(
                pair_process_crossed=bool(np.max(np.cumsum(np.log(paired))) >= math.log(1 / a)),
                test_rejected_label_candidates=(
                    151 * target / (target + scores.sum()) >= 1 / a
                ).tolist(),
            )
            for a in ALPHAS
        },
        test_product_guarantee=False,
        target_certificate_claimed=False,
        assumptions="Disjoint paired factors require conditional exchangeability; full-CAL test ratios reuse references and have no anytime guarantee; selected cohort does not establish sampling assumptions or fresh null simulation",
    )


def smoothed_p(null: Any, scores: Any, ids: list[str]) -> list[float]:
    """Seeded ID draws fill whole tie blocks without allocating by score order."""
    n, s = np.asarray(null, dtype=float), np.asarray(scores, dtype=float)
    require(
        n.ndim == s.ndim == 1
        and len(n) > 0
        and len(s) == len(ids) == len(set(ids))
        and np.isfinite(n).all()
        and np.isfinite(s).all(),
        "invalid_smoothing_inputs",
    )
    ordered = np.sort(n)
    greater = len(n) - np.searchsorted(ordered, s, side="right")
    equal = np.searchsorted(ordered, s, side="right") - np.searchsorted(ordered, s, side="left")
    u = np.asarray(
        [
            (int(hashlib.sha256(f"{SEED}:{key}".encode()).hexdigest()[:13], 16) + 0.5) / 16**13
            for key in ids
        ]
    )
    return list(map(float, (greater + (equal + 1) * u) / (len(n) + 1)))


def fdr_decisions(pvalues: list[float], q: float) -> Json:
    """Store discovery indices once instead of repeating long boolean arrays."""
    result = bh(pvalues, q)
    result["rejected_indices"] = np.flatnonzero(result.pop("accepted")).tolist()
    result["rejection_count"] = len(result["rejected_indices"])
    return result


def ebh(evalues: list[float], q: float) -> Json:
    """The largest valid step-up rank controls discoveries for valid marginal e-values."""
    e = np.asarray(evalues, dtype=float)
    require(e.ndim == 1 and np.isfinite(e).all() and (e >= 0).all() and 0 < q < 1, "invalid_ebh")
    ordered = np.sort(e)[::-1]
    legal = np.flatnonzero(ordered >= len(e) / (q * np.arange(1, len(e) + 1)))
    k = int(legal[-1]) + 1 if len(legal) else 0
    threshold = len(e) / (q * k) if k else None
    rejected = np.flatnonzero(e >= threshold).tolist() if threshold is not None else []
    return dict(
        q=q,
        threshold=threshold,
        rejected_indices=rejected,
        rejection_count=len(rejected),
        hypothesis_count=len(e),
        rule="largest k with e_(k) >= m/(q*k)",
        target_certificate_claimed=False,
    )


def token_calibrate(predictions: list[Json], cy: Any) -> Json:
    """Context maxima preserve a 75-context null instead of treating tokens as iid."""
    policies = {}
    for arm in TOKEN_FEATURES:
        progress("token_calibration_before_" + arm)
        faithful = [
            r["arms"][arm]["probability"]
            for r, y in zip(predictions[180:330], cy, strict=True)
            if y == 0
        ]
        require(len(faithful) == 75, "faithful_null_population")
        null = np.concatenate(faithful)
        maxima = [max(v) for v in faithful]
        targets, windows, smooth_tokens, smooth_windows = [], [], [], []
        null_sum = float(np.exp(8 * np.asarray(maxima)).sum())
        for row in predictions:
            values = row["arms"][arm]["probability"]
            pv = tail_p(maxima, values)
            spans = [
                dict(
                    start=i,
                    end=min(i + 8, len(values)),
                    start_byte=row["answer_byte_offsets"][i][0],
                    end_byte=row["answer_byte_offsets"][min(i + 8, len(values)) - 1][1],
                    score=float(np.mean(values[i : i + 8])),
                )
                for i in range(0, len(values), 8)
            ]
            wp = tail_p(maxima, [s["score"] for s in spans])
            sp = smoothed_p(
                maxima, values, [f"{arm}:{row['item_id']}:token:{i}" for i in range(len(values))]
            )
            sw = smoothed_p(
                maxima,
                [s["score"] for s in spans],
                [f"{arm}:{row['item_id']}:window:{s['start']}" for s in spans],
            )
            eg = np.exp(8 * np.asarray(values))
            wg = np.exp(8 * np.asarray([s["score"] for s in spans]))
            ev = ((len(maxima) + 1) * eg / (eg + null_sum)).tolist()
            wev = ((len(maxima) + 1) * wg / (wg + null_sum)).tolist()
            row["arms"][arm].update(
                evalues=ev,
                pvalues=pv,
                smoothed_pvalues=sp,
                pooled_token_pvalues_diagnostic=tail_p(null, values),
                windows=[
                    dict(s, pvalue=p, smoothed_pvalue=q, evalue=e)
                    for s, p, q, e in zip(spans, wp, sw, wev, strict=True)
                ],
            )
            if row["static_role"] == "TEST180":
                targets.extend(pv)
                windows.extend(wp)
                smooth_tokens.extend(sp)
                smooth_windows.extend(sw)
        comparisons: Json = {}
        test_rows = [r["arms"][arm] for r in predictions[330:]]
        et = [e for r in test_rows for e in r["evalues"]]
        ew = [s["evalue"] for r in test_rows for s in r["windows"]]
        ebets = {str(q): dict(token_ebh=ebh(et, q), window_ebh=ebh(ew, q)) for q in [0.10, 0.20]}
        for name, tokens, spans_p in [
            ("discrete", targets, windows),
            ("smoothed", smooth_tokens, smooth_windows),
        ]:
            comparisons[name] = {}
            for q in [0.10, 0.20]:
                comparisons[name][str(q)] = dict(
                    token_bh=fdr_decisions(tokens, q),
                    token_by=fdr_decisions(
                        tokens, q / float(np.sum(1 / np.arange(1, len(tokens) + 1)))
                    ),
                    window_bh=fdr_decisions(spans_p, q),
                    window_by=fdr_decisions(
                        spans_p, q / float(np.sum(1 / np.arange(1, len(spans_p) + 1)))
                    ),
                )
        policies[arm] = dict(
            null_context_count=75,
            faithful_cal_token_count=len(null),
            minimum_context_pvalue=1 / 76,
            null_context_maxima=maxima,
            faithful_token_null_sha256=canonical_hash(null.tolist()),
            **comparisons,
            betting_ebh=ebets,
            betting_evalues=dict(
                score_rule="exp(8*p); fixed before CAL150",
                formula="(n+1)*g/(g+sum(g_null))",
                reference_reuse_product=False,
                citations=["https://arxiv.org/abs/2509.13130", "https://arxiv.org/abs/2610.13855"],
            ),
            citation="https://arxiv.org/abs/2611.27315",
            formula="(greater + (equal + 1) * U_id) / (n_cal + 1)",
            randomization_seed=SEED,
            randomization="SHA256(seed:hypothesis_id), first 52 bits with midpoint scaling; diagnostic seeded independent-draw adaptation",
            score_ordered_uniforms=False,
            test_token_count=len(targets),
            test_window_count=len(windows),
            calibration_role="CAL150 faithful answer tokens only",
            diagnostic_only=True,
            target_certificate_claimed=False,
            assumptions="Context exchangeability and joint null exchangeability conditional on alternatives unestablished; dependent windows and fixed pseudo-random seed do not establish the paper's randomized FDR guarantee; BY still needs valid marginal p-values",
        )
        progress("token_calibration_after_" + arm)
    return policies


def dscp(rows: list[Json], p: Any, cy: Any) -> Json:
    """Proximity ranks are diagnostics because their weights are not density ratios."""
    x = matrix(rows, [PRIMARY, CONTROL], True)
    mean, std = x[:180].mean(0), x[:180].std(0)
    std[std == 0] = 1.0
    z = (x - mean) / std
    residual = np.abs(cy - p[180:330])
    sets, pvalues, effective = [], [], []
    for i, target in enumerate(z):
        weights = np.exp(-0.5 * np.minimum(np.mean((z[180:330] - target) ** 2, axis=1), 1400))
        if 180 <= i < 330:
            weights[i - 180] = 0.0
        total = float(weights.sum())
        pv = [
            (1 + float(weights[residual >= abs(label - p[i])].sum())) / (1 + total)
            for label in [0, 1]
        ]
        pvalues.append(pv)
        sets.append([label for label, value in enumerate(pv) if value > 0.1])
        effective.append(float(total**2 / max(float(weights @ weights), 1e-180)))
    return dict(
        prediction_sets=sets,
        label_candidate_pvalues=pvalues,
        effective_calibration_sizes=effective,
        covariate_transform_fit_role="TRAIN180",
        center=mean.tolist(),
        scale=std.tolist(),
        cal_self_excluded=True,
        diagnostic_only=True,
        target_certificate_claimed=False,
        citation="https://arxiv.org/abs/2510.05566",
        assumptions="Proximity weights are not density ratios; exchangeability and weighted coverage are unestablished",
    )


def fit(work: Json, clock: Json) -> Json:
    """Freeze all TRAIN learning before CAL decoding; never request TEST gold."""
    rows = work["rows"]
    population(rows)
    progress("TRAIN180_annotation_access_before")
    gold = authorized_annotations(rows[:180], work["vault"])
    y = np.asarray([g["label"] for g in gold], dtype=float)
    progress("TRAIN180_annotation_access_after")
    progress("10_head_TRAIN180_fit_before")
    heads, choices = pure_fit(rows[:180], y, work["frozen_heads"], clock)
    progress("3_head_token_span_fit_before")
    token_heads, token_predictions = token_fit(work, gold)
    progress("3_head_token_span_fit_after")
    frozen = canonical_hash(dict(heads=heads, token_heads=token_heads, choices=choices))
    events = [
        dict(
            phase="TRAIN180_fit",
            label_item_ids=[r["item_id"] for r in rows[:180]],
            span_item_ids=[r["item_id"] for r in rows[:180]],
        ),
        dict(
            phase="all_heads_and_choices_frozen",
            sha256=frozen,
            cal150_touched_before_pure_cert=False,
        ),
    ]
    progress("Pure_CAL150_item_SpanFDR_eCRC_SLICE_eBH_SmoothedCT_CiteGuard_before")
    cg = authorized_annotations(rows[180:330], work["vault"])
    cy = np.asarray([g["label"] for g in cg], dtype=float)
    require(int(cy.sum()) == 75 and int(y.sum()) == 90, "class_balance_drift")
    events.append(
        dict(
            phase="CAL150_certification",
            label_item_ids=[r["item_id"] for r in rows[180:330]],
            span_item_ids=[r["item_id"] for r in rows[180:330]],
        )
    )
    predictions = [dict(item_id=r["item_id"], static_role=r["static_role"], arms={}) for r in rows]
    policies, diagnostics = {}, {}
    for arm in ARMS:
        progress("CAL150_arm_before_" + arm)
        raw, p = raw_score(heads[arm], rows), probability(heads[arm], rows)
        require(np.isfinite(raw).all() and np.isfinite(p).all(), "prediction_nonfinite")
        cp, cuts = p[180:330], choices[arm]["threshold_sequence"]
        policy = calibrate(cp, cy, cuts)
        policy.update(
            hgcrc=hgcrc(rows[180:330], cp, cy, cuts),
            dscp=dscp(rows, p, cy),
            csa=csa(cp, cy, cuts),
            clift=clift(cp, cy, cuts),
            eclosure=eclosure(cp, cy, cuts),
            slice=slice_values(cp, cy, p),
        )
        policy["csa"]["order"] = "sealed CAL150 selection_order"
        policy["clift"]["candidate_source"] = "TRAIN180 frozen"
        policy["multialpha"] = monotonicity(p, policy["fst_cp"])
        policies[arm] = policy
        diagnostics[arm] = dict(TRAIN180=metrics(y, p[:180]), CAL150=metrics(cy, cp))
        for i, row in enumerate(predictions):
            row["arms"][arm] = dict(
                raw_score=float(raw[i]),
                probability=float(p[i]),
                fst_cp_accept={
                    a: bool(t["threshold"] is not None and p[i] <= t["threshold"])
                    for a, t in policy["fst_cp"]["targets"].items()
                },
            )
        progress("CAL150_arm_after_" + arm)
    token_policies = token_calibrate(token_predictions, cy)
    unchanged = all(heads[a] == work["frozen_heads"][d][n] for a, (d, n) in TRANSFERS.items())
    require(
        unchanged
        and frozen == canonical_hash(dict(heads=heads, token_heads=token_heads, choices=choices)),
        "head_mutation",
    )
    # Rehash retained files after scoring to prove unchanged bytes, not merely equal objects.
    require(
        all(
            ref(Path(v["path"])) == v
            for k, v in work["sources"].items()
            if k in SOURCES or k.endswith("_authority")
        ),
        "upstream_sha256_changed",
    )
    progress("Pure_CAL150_item_SpanFDR_eCRC_SLICE_eBH_SmoothedCT_CiteGuard_after TEST180_access=0")
    return dict(
        heads=heads,
        choices=choices,
        token_heads=token_heads,
        predictions=predictions,
        token_predictions=token_predictions,
        policies=policies,
        token_policies=token_policies,
        diagnostics=diagnostics,
        audit=events,
        frozen_parameters_sha256=frozen,
        fitted_heads_parameters_unchanged=unchanged,
        test180_label_access_count=0,
        test180_span_access_count=0,
        evaluator_vault_opened=False,
        multialpha=dict(passed=all(p["multialpha"]["passed"] for p in policies.values())),
    )


def envelope(work: Json, clock: Json) -> Json:
    """Every sidecar carries its own task identity, provenance and clock origin."""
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
        phase_timing_basis="runner-entry append-only disjoint monotonic spans; reported measurements never gate",
        phase_timings_s=deepcopy(clock["phases"]),
        task_timestamps=dict(
            started_at_utc=clock["started_at"],
            ended_at_utc=datetime.now(UTC).isoformat(),
            wall_time_s=clock["boundary"],
            started_at=clock["started_at"],
            ended_at=datetime.now(UTC).isoformat(),
            started_monotonic_s=clock["began"],
            ended_monotonic_s=clock["began"] + clock["boundary"],
        ),
        task_clock_reference=dict(
            clock="time.monotonic", origin_s=clock["began"], utc_origin=clock["started_at"]
        ),
    )


def seal(work: Json, data: Json, raw: Path, clock: Json) -> Json:
    """Bind every fitted quantity and label-free prediction before TEST evaluation."""
    progress("seal_hashing_before")
    meta = envelope(work, clock)
    fields = [
        "heads",
        "choices",
        "policies",
        "token_heads",
        "token_policies",
        "frozen_parameters_sha256",
    ]
    fitted = write(raw / "fitted_heads.json", dict(meta, **{k: data[k] for k in fields}))
    full = write(
        raw / "predictions.json",
        dict(meta, rows=data["predictions"], fitted_heads_reference=fitted),
    )
    tokens = write(
        raw / "token_predictions.json",
        dict(meta, rows=data["token_predictions"], fitted_heads_reference=fitted),
    )
    test = write(
        raw / "sealed_test180_predictions.json",
        dict(meta, rows=data["predictions"][330:], fitted_heads_reference=fitted),
    )
    test_tokens = write(
        raw / "sealed_test180_token_predictions.json",
        dict(meta, rows=data["token_predictions"][330:], fitted_heads_reference=fitted),
    )
    refs = dict(
        fitted_heads_reference=fitted,
        full_prediction_reference=full,
        token_prediction_reference=tokens,
        sealed_predictions_reference=test,
        sealed_token_predictions_reference=test_tokens,
        token_heads_reference=fitted,
    )
    sealed = write(
        raw / "prediction_seal.json",
        dict(
            meta,
            **refs,
            full_item_count=510,
            predictions_per_item=25,
            token_head_count=3,
            test180_label_access_count=0,
            test180_span_access_count=0,
            label_access_count=330,
            label_access_roles=["TRAIN180", "CAL150"],
            access_audit=data["audit"],
            source_references=work["sources"],
            item_payload_sha256=canonical_hash(data["predictions"]),
            token_payload_sha256=canonical_hash(data["token_predictions"]),
        ),
    )
    progress("seal_hashing_after TEST180_labels=0 TEST180_spans=0")
    return dict(refs, prediction_seal_reference=sealed)


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    """Only complete owned checks can certify prospective prediction readiness."""
    return int(
        len(data.get("predictions", [])) == len(data.get("token_predictions", [])) == 510
        and all(len(r["arms"]) == 25 for r in data["predictions"])
        and len(data["token_heads"]) == 3
        and data["multialpha"]["passed"]
        and data["fitted_heads_parameters_unchanged"]
        and data["test180_label_access_count"] == data["test180_span_access_count"] == 0
        and len(checks) == len(REQUIRED)
        and {c["name"] for c in checks} == set(REQUIRED)
        and all(c["passed"] for c in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("missing") == coverage.get("excluded") == 0
    )


def claims(work: Json, data: Json, checks: list[Json], coverage: Json) -> Json:
    """Readiness certifies sealed execution; unopened TEST efficacy stays unmeasured."""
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
        honest_verdict="complete_" + verdict + "_v846_codeagent_prospective_static",
        codeagent_static_predictions_ready_score=score,
        item_head_count=25,
        in_domain_head_count=10,
        zero_shot_transfer_head_count=15,
        token_head_count=3,
        primary_arm=PRIMARY,
        test180_label_access_count=0,
        test180_span_access_count=0,
        evaluator_vault_opened=False,
        label_access_count=330,
        span_access_count=330,
        label_access_roles=["TRAIN180", "CAL150"],
        cal150_touched_before_pure_cert=False,
        fitted_heads_parameters_unchanged=data["fitted_heads_parameters_unchanged"],
        scientific_efficacy_measured=False,
        target_certificate_claimed=False,
        generated_tokens=0,
        pure_cal150_calibration_summary=dict(
            primary_arm=PRIMARY,
            primary_alpha=0.1,
            delta_primary=0.05,
            n_min=29,
            q_start=0.20,
            confirmatory_hypothesis_count=1,
            primary_delta_recycled=False,
            other_arms_lanes_alphas_diagnostic_only=True,
            sampling_assumptions_established=False,
            arms={a: p["fst_cp"] for a, p in policies.items()},
        ),
        ecrc_calibration_summary={
            a: dict(
                **p["phase_diagram"],
                lanes={lane: p[lane] for lane in ["ecrc", "hoeffding", "empirical_bernstein"]},
            )
            for a, p in policies.items()
        },
        slice_calibration_summary={a: p["slice"] for a, p in policies.items()},
        span_fdr_ebh_vs_smoothed_ct_calibration_summary=data["token_policies"],
        transfer_source_experiments=SOURCES,
        transfer_arms={a: dict(source=d, source_arm=n) for a, (d, n) in TRANSFERS.items()},
        length_tertile_fit_role="TRAIN180",
        length_tertile_cuts=work["length_tertile_cuts"],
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
    """Publish measurements and independent health without giving health a gate vote."""
    return dict(
        envelope(work, clock),
        **{
            k: v
            for k, v in claims(work, data, checks, coverage).items()
            if k not in envelope(work, clock)
        },
        **refs,
        source_root=work["root"],
        source_references=work["sources"],
        run_date=date,
        duration_s=clock["boundary"],
        random_seed=SEED,
        health_run=health,
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        code_references=[ref(ROOT / p) for p in [*OWNED, TEST, SPEC]],
        methodology="Ten TRAIN180 CPU heads with five-fold OOF temperatures; fifteen unchanged transfers from fourteen authorities. Three TRAIN180 span heads. Pure-CAL150 FST-CP n_min=29 q_start=.20; e-CRC, Bernstein, Hoeffding, SLICE, HG-CRC, DS-CP, CSA, CLIFT and marginal e-Closure. CAL faithful context maxima support discrete CiteGuard, deterministic whole-tie-block Smoothed-CT and normalized positive-score conformal e-values with e-BH. These are diagnostic adaptations; stratified sampling, dependence and fixed randomization do not establish deployment guarantees. Kotte phase diagrams pin v2; v3 supersedes it. No TEST annotations, TEST efficacy, generator load or weight updates. Direct CLI and outside-checkout numerical refit are applicable artifact E2E.",
    )


def replay(path: Path) -> Json:
    """Independently refit so rehashed parameter and prediction tampering cannot self-certify."""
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
                for k in [
                    "heads",
                    "choices",
                    "policies",
                    "token_heads",
                    "token_policies",
                    "frozen_parameters_sha256",
                ]
            ),
            "head_drift",
        )
        for field, key, start in [
            ("full_prediction_reference", "predictions", 0),
            ("token_prediction_reference", "token_predictions", 0),
            ("sealed_predictions_reference", "predictions", 330),
            ("sealed_token_predictions_reference", "token_predictions", 330),
        ]:
            require(read(value[field])["rows"] == data[key][start:], "prediction_drift")
        sealed = read(value["prediction_seal_reference"])
        require(
            sealed["item_payload_sha256"] == canonical_hash(data["predictions"])
            and sealed["token_payload_sha256"] == canonical_hash(data["token_predictions"])
            and sealed["source_references"] == work["sources"]
            and sealed["access_audit"] == data["audit"]
            and sealed["test180_label_access_count"] == sealed["test180_span_access_count"] == 0
            and sealed["full_item_count"] == 510
            and sealed["predictions_per_item"] == 25,
            "seal_drift",
        )
        fields = [
            "fitted_heads_reference",
            "full_prediction_reference",
            "token_prediction_reference",
            "sealed_predictions_reference",
            "sealed_token_predictions_reference",
            "token_heads_reference",
        ]
        require(all(sealed[k] == value[k] for k in fields), "seal_reference_drift")
        expected = claims(
            work, data, value["gate_check_summary"], value["owned_statement_coverage"]
        )
        require(
            type(value["experiment_id"]) is int
            and type(value["random_seed"]) is int
            and all(value.get(k) == v for k, v in expected.items())
            and value["health_run"]["affects_gate"] is False,
            "aggregate_drift",
        )
        boundary = 0.0
        for span in sorted(value["phase_timings_s"].values(), key=lambda s: s["start_s"]):
            require(
                span["start_s"] == boundary
                and span["end_s"] >= boundary
                and span["duration_s"] == span["end_s"] - boundary,
                "phase_drift",
            )
            boundary = span["end_s"]
        require(
            boundary == value["duration_s"] == value["task_timestamps"]["wall_time_s"]
            and value["task_clock_reference"]["clock"] == "time.monotonic",
            "clock_drift",
        )
        for field in fields + ["prediction_seal_reference"]:
            side = read(value[field])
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
                )
                and side["task_clock_reference"] == value["task_clock_reference"],
                "sidecar_provenance_drift",
            )
        return dict(
            passed=True,
            item_head_count=25,
            token_head_count=3,
            test180_label_access_count=0,
            test180_span_access_count=0,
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
        progress("post_gate_health_run_before bounded_seconds=600")
        health = health_run(raw / "health")
        mark(clock, "health_run")
        progress("publication_before")
        mark(clock, "publication")
        value = build(work, data, refs, checks, coverage, health, args.date, clock)
        publish(args.output, value)
        progress(
            f"FINAL {value['honest_verdict']} heads=25 TRAIN=180 CAL=150 TEST180_labels=0 evaluator_vault_opened=False coverage={coverage['percent_covered']}"
        )
        return int(not value["codeagent_static_predictions_ready_score"])
    finally:
        stop.set()
        thread.join()
