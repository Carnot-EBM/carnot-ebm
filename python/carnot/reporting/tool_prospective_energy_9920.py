"""REQ-REPORT-9920: seal tool-output decisions while TEST annotations remain private.

Only small CPU heads learn; pinned generator weights are provenance, never loaded.
Calibration diagnostics do not establish exchangeability or held-out effectiveness.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import mmap
from pathlib import Path
import sys
import threading
import time
from typing import Any, cast

from coverage import Coverage
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from carnot.reporting import summ_prospective_energy_9894 as reference
from carnot.reporting import dialogue_prospective_energy_9812 as base
from carnot.reporting import prmbench_prospective_energy_9868 as methods
from carnot.reporting import tool_admission_9919 as admission
from carnot.reporting.current_work_receipt import canonical_hash
from carnot.reporting.static_energy_v822 import objective, temperature
from carnot.reporting.prospective_static_v824 import tsl
from carnot.reporting.qa_prospective_energy_9825 import cp_upper, log_bet
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.ragtruth_admission_v824 import require
from carnot.reporting.v828_contract import verifier_check
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9920_v837_tool_prospective_energy"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v837_tool_prospective_energy_9920.py"
SPEC = "openspec/capabilities/v837-tool-static-9920/spec.md"
OWNED = ["python/carnot/reporting/tool_prospective_energy_9920.py", CLI]
POLICY, SEED = "current_milestone_only_v1", 9920
PRIMARY, CONTROL = reference.PRIMARY, reference.CONTROL
ALPHAS = [0.1, 0.2, 0.4]
ROLES = ["TRAIN360", "CAL240", "TEST300"]
TERTILES = ["short", "medium", "long"]
TRAINED = reference.TRAINED
TRANSFERS = {
    "readme_localized_transfer": ("readme", PRIMARY),
    "readme_combined_transfer": ("readme", "combined_rich"),
    "summ_transfer": ("summ", PRIMARY),
    "gsmplus_transfer": ("gsmplus", PRIMARY),
    "prmbench_transfer": ("prmbench", PRIMARY),
    "fever_transfer": ("fever", PRIMARY),
    "qa_transfer": ("qa", PRIMARY),
    "dialogue_transfer": ("dialogue", PRIMARY),
    "general_transfer": ("general", PRIMARY),
}
ARMS = [*TRAINED, *TRANSFERS]
ENERGY_FEATURES = admission.ENERGY_FEATURES
PROBABILITY_FEATURES = admission.PROBABILITY_FEATURES
TOKEN_FEATURES = {
    "token_contrastive_energy_temporal": ENERGY_FEATURES,
    "token_prob_entropy_temporal": PROBABILITY_FEATURES,
    "token_combined_temporal": [*ENERGY_FEATURES, *PROBABILITY_FEATURES],
    "legacy_token_contrastive_energy": ["delta_E_tok_ctx_t", "delta_M_ctx_t"],
}
QA = ["cold_replay", "verifier_check", "row_lint"]
REQUIRED = [
    "owned_pytest",
    "ruff",
    "format",
    "mypy",
    "spec",
    "ast_importer_check",
    "owned_statement_coverage",
    *QA,
]
PINS = {
    "contract": (
        "results/experiment_9913_v837_contract.json",
        "sha256:480ad2627fe82ec3cf5032c2bbc2a3a222e866e59e9358cad1b38188744baea9",
    ),
    "admission": (
        "results/experiment_9919_v837_tool_admission.json",
        "sha256:d3ca80e498d4b5c4c57b8f517bf56f8e1fd76a95e9ea8f31a0ef9f13e1c1ec3d",
    ),
    "authority": (
        "results/experiment_9914_v837_tool_cohort_authority.json",
        "sha256:41c4e78298f94a126b471d696b6e736e48fe4c171985acc56cc16639e2963c1d",
    ),
}
read, write, publish = reference.read, reference.write, reference.publish
raw_score = reference.raw_score
health_run = reference.health_run


def progress(phase: str) -> None:
    """Flush boundaries so supervision can distinguish CPU work from a stall."""
    print("[exp9920] " + phase, flush=True)


def population(rows: list[Json]) -> None:
    """Reject duplicate contexts and role drift before any annotation request."""
    require(
        len(rows)
        == len({r["item_id"] for r in rows})
        == len({r["instance_id"] for r in rows})
        == len({r["context_sha256"] for r in rows})
        == 900
        and [r["selection_order"] for r in rows] == list(range(900))
        and [r["static_role"] for r in rows]
        == [ROLES[0]] * 360 + [ROLES[1]] * 240 + [ROLES[2]] * 300
        and all(r["item_id"].startswith("lettucedetect-tool-output:") for r in rows),
        "population_drift",
    )


def source(root: Path) -> Json:
    """Authenticate public operands and retained heads without decoding the vault."""
    progress("source_before")
    refs = {k: dict(path=str(root / p), sha256=h) for k, (p, h) in PINS.items()}
    contract, admitted, authority = [read(refs[k]) for k in PINS]
    require(
        all(
            v["milestone"] == "2026.12.837"
            and type(v["experiment_id"]) is int
            and v["experiment_id"] == n
            for v, n in [(contract, 9913), (admitted, 9919), (authority, 9914)]
        ),
        "identity_drift",
    )
    refs.update(
        static=admitted["static_view_reference"],
        traces=admitted["token_traces_admitted_reference"],
        roster=authority["public_roster_reference"],
        protocol=authority["protocol_reference"],
        role_seal=authority["role_seal_reference"],
    )
    static, traces, public, protocol, role_seal = [
        read(refs[k]) for k in ["static", "traces", "roster", "protocol", "role_seal"]
    ]
    rows = [r for role in ROLES for r in static["splits"][role]]
    population(rows)
    population(public["rows"])
    require(
        protocol["primary"] == PRIMARY
        and protocol["pure_cal240"]["fst_cp"]["q_start"] == 0.15
        and protocol["item_arms"] == ARMS
        and protocol["localization"]["heads"] == list(TOKEN_FEATURES)
        and protocol["pure_cal240"]["fst_cp"]["n_min"] == 29
        and protocol["pure_cal240"]["fst_cp"]["delta_primary"] == 0.05
        and protocol["pure_cal240"]["fst_cp"]["primary_alpha"] == 0.10
        and role_seal["public_roster_reference"] == refs["roster"]
        and role_seal["protocol_reference"] == refs["protocol"]
        and authority["roles_sealed_timestamp_ns"] < authority["label_materialization_timestamp_ns"]
        and authority["exposure_overlap_count"] == 0,
        "protocol_or_custody_drift",
    )
    require(len(traces["rows"]) == 900, "trace_population")
    for row, pub, trace in zip(rows, public["rows"], traces["rows"], strict=True):
        require(
            all(
                row[k] == pub[k]
                for k in [
                    "item_id",
                    "selection_order",
                    "static_role",
                    "context_sha256",
                    "answer_token_count",
                    "answer_length_tertile",
                ]
            )
            and trace["item_id"] == row["item_id"]
            and trace["selection_order"] == row["selection_order"],
            "alignment_drift",
        )
        for group in [PRIMARY, CONTROL, "raw_energy"]:
            values = np.asarray(row["features"][group])
            require(
                values.shape == (len(static["feature_names"][group]),)
                and np.isfinite(values).all(),
                "feature_drift",
            )
        n = row["answer_token_count"]
        offsets = trace["answer_byte_offsets"]
        require(
            len(offsets) == len(trace["answer_token_ids"]) == n
            and n > 0
            and offsets[0][0] == 0
            and offsets[-1][1] == len(pub["answer"].encode())
            and all(0 <= a < b for a, b in offsets)
            and all(a[1] == b[0] for a, b in zip(offsets, offsets[1:])),
            "offset_drift",
        )
        temporal = admission.temporal(trace)
        require(
            all(
                np.allclose(trace["temporal_features"][k], v, rtol=0, atol=1e-12)
                for k, v in temporal.items()
            ),
            "temporal_feature_drift",
        )
        trace.update(trace["temporal_features"])
        for field in TOKEN_FEATURES["token_combined_temporal"]:
            require(
                np.asarray(trace[field]).shape == (n,) and np.isfinite(trace[field]).all(),
                "token_feature_drift",
            )
    frozen = {}
    for domain, number in [
        ("readme", 9907),
        ("summ", 9894),
        ("gsmplus", 9881),
        ("prmbench", 9868),
        ("fever", 9838),
        ("qa", 9825),
        ("dialogue", 9812),
        ("general", 9799),
    ]:
        refs[domain + "_authority"] = contract[f"retained_exp{number}_reference"]
        prior = read(refs[domain + "_authority"])
        require(
            type(prior["experiment_id"]) is int and prior["experiment_id"] == number,
            "retained_identity",
        )
        refs[domain] = prior["fitted_heads_reference"]
        frozen[domain] = read(refs[domain])["heads"]
    require(
        admitted["target_model"]["sha256"] == admission.MODEL_HASH
        and admitted["target_model"]["inference_invoked"] is False,
        "model_drift",
    )
    progress("source_after")
    return dict(
        root=str(root),
        rows=rows,
        public=public["rows"],
        traces=traces["rows"],
        protocol=protocol,
        frozen_heads=frozen,
        sources=refs,
        vault=authority["evaluator_labels_reference"],
        target_model=admitted["target_model"],
    )


def authorized_annotations(rows: list[Json], vault: Json) -> list[Json]:
    """Decode authorized individual records only; no decoder sees TEST bytes."""
    require(
        bool(rows)
        and len({r["static_role"] for r in rows}) == 1
        and all(
            (r["static_role"] == "TRAIN360" and 0 <= r["selection_order"] < 360)
            or (r["static_role"] == "CAL240" and 360 <= r["selection_order"] < 600)
            for r in rows
        ),
        "annotation_role_forbidden",
    )
    path = Path(vault["path"])
    require(base.ref(path) == vault, "vault_hash_drift")
    result = []
    with (
        path.open("rb") as stream,
        mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as memory,
    ):
        for row in rows:
            token = b'"item_id": ' + json.dumps(row["item_id"]).encode()
            index = memory.find(token)
            require(index >= 0 and memory.find(token, index + 1) == -1, "annotation_identity")
            start = memory.rfind(b"\n    {", 0, index) + 1
            end = memory.find(b"\n    }", index) + 6
            require(start > 0 and end > index, "annotation_record_boundary")
            value = json.loads(memory[start:end])
            require(
                value["item_id"] == row["item_id"]
                and type(value["label"]) is int
                and value["label"] in [0, 1]
                and bool(value["character_spans"]) == bool(value["label"]),
                "annotation_shape",
            )
            result.append(value)
    return result


def token_labels(row: Json, trace: Json, spans: list[Json]) -> Any:
    """Character offsets must pass through UTF-8 to align non-ASCII answer tokens."""
    answer = row["answer"]
    require(
        all(
            type(s["start"]) is int
            and type(s["end"]) is int
            and 0 <= s["start"] < s["end"] <= len(answer)
            for s in spans
        ),
        "span_bounds",
    )
    intervals = [
        (len(answer[: s["start"]].encode()), len(answer[: s["end"]].encode())) for s in spans
    ]
    return np.asarray(
        [int(any(a < d and c < b for c, d in intervals)) for a, b in trace["answer_byte_offsets"]],
        dtype=float,
    )


def train(arm: str, rows: list[Json], y: Any, primary: Json) -> Json:
    """Fit TRAIN-only transforms; donor labels move while generator weights stay frozen."""
    require(
        arm in TRAINED
        and bool(rows)
        and all(r["static_role"] == "TRAIN360" for r in rows)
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
    mean, std = x.mean(0), x.std(0)
    std[std == 0] = 1.0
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
            donor_seed=SEED,
            donor_indices=indices.tolist(),
            donor_changed_label_count=int(np.sum(y != y[indices])),
        )
        y = y[indices]
    fun: Any = objective
    args: tuple[Any, ...] = (phi, y)
    initial = np.zeros(phi.shape[1])
    bounds: Any = None
    if arm == "kan_tsl_energy":
        scalar = raw_score(primary, rows)
        center, scale = float(scalar.mean()), float(scalar.std()) or 1.0
        knots = np.r_[np.repeat(-3.0, 3), np.linspace(-3.0, 3.0, 9), np.repeat(3.0, 3)]
        phi = base.spline_basis((scalar - center) / scale, knots)
        head = dict(
            kind=arm,
            input_head=deepcopy(primary),
            center=center,
            scale=scale,
            knots=knots.tolist(),
            citations=["https://arxiv.org/abs/2503.01195", "https://arxiv.org/abs/2506.14167"],
            adaptation="Single cubic spline binary energy gap with joint temperature-scaled loss; no generative KAEM reproduction",
        )
        initial = np.zeros(phi.shape[1] + 1)
        bounds = [(None, None)] * phi.shape[1] + [(math.log(0.5), math.log(4.0))]
        fun, args = tsl, (phi, y)
    elif arm == "svgp_kan_energy":
        z = (x - mean) / std
        indices = np.linspace(0, len(rows) - 1, 16, dtype=int)
        inducing = z[indices]
        lower = np.linalg.cholesky(base.rbf_kernel(inducing, inducing) + 1e-6 * np.eye(16))
        head.update(
            kind=arm,
            inducing_points=inducing.tolist(),
            cholesky=lower.tolist(),
            inducing_item_ids=[rows[i]["item_id"] for i in indices],
            citation="https://arxiv.org/abs/2512.05306",
            adaptation="Single additive sparse variational GP binary head with expected Bernoulli loss and KL; no deep architecture reproduction",
        )
        phi, residual = base.gp_basis(head, rows)
        initial = np.zeros(33)
        bounds = [(None, None)] * 17 + [(-10.0, 2.0)] * 16
        fun, args = base.svgp_objective, (phi, residual, y)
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
    if arm == "kan_tsl_energy":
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


def probability(head: Json, rows: list[Json]) -> Any:
    """Preserve source Platt parameters as well as coefficients for zero-shot transfers."""
    cal = head["calibration"]
    return expit(
        cal.get("platt_slope", 1.0) * raw_score(head, rows) / cal["temperature"]
        + cal.get("platt_intercept", 0.0)
    )


def pure_fit(rows: list[Json], y: Any, frozen: Json) -> tuple[Json, Json]:
    """Use five context-disjoint TRAIN folds; all choices freeze before CAL is decoded."""
    require(
        len(rows) == 360 and all(r["static_role"] == "TRAIN360" for r in rows), "pure_train_only"
    )
    folds = np.empty(360, dtype=int)
    counts: dict[tuple[int, str], int] = {}
    for i, row in enumerate(rows):
        key = int(y[i]), row["answer_length_tertile"]
        counts[key] = counts.get(key, 0) + 1
        folds[i] = (counts[key] - 1) % 5
    oof = {arm: np.empty(360) for arm in TRAINED}
    fold_rows = []
    for fold in range(5):
        progress(f"OOF_fold_{fold}_before")
        ti, vi = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        tr, vr = [rows[i] for i in ti], [rows[i] for i in vi]
        heads: Json = {}
        for arm in TRAINED:
            progress(f"OOF_fold_{fold}_arm_{arm}")
            heads[arm] = train(arm, tr, y[ti], heads.get(PRIMARY, {}))
            oof[arm][vi] = raw_score(heads[arm], vr)
        fold_rows.append(dict(train_indices=ti.tolist(), validation_indices=vi.tolist()))
        progress(f"OOF_fold_{fold}_after")
    heads, choices = {}, {}
    for arm in ARMS:
        progress("full_train_before_" + arm)
        if arm in TRANSFERS:
            domain, name = TRANSFERS[arm]
            head = deepcopy(frozen[domain][name])
            p = probability(head, rows)
            choice = dict(
                temperature=head["calibration"]["temperature"],
                calibration_source="unchanged retained source",
                zero_refitting=True,
            )
        else:
            chosen, losses = temperature(oof[arm], y)
            head = train(arm, rows, y, heads.get(PRIMARY, {}))
            head["calibration"] = dict(temperature=chosen, calibration_role="TRAIN360_OOF5")
            p = expit(oof[arm] / chosen)
            choice = dict(
                temperature=chosen, temperature_logloss=losses, oof_raw_logits=oof[arm].tolist()
            )
        heads[arm] = head
        choice.update(
            folds=fold_rows,
            threshold_sequence=np.unique(np.quantile(p, np.arange(3, 19) / 20)).tolist(),
            cfc_thresholds={
                g: float(np.quantile(p[[r["answer_length_tertile"] == g for r in rows]], 0.25))
                for g in TERTILES
            },
            selection_role="TRAIN360 only",
            cal240_access=False,
        )
        choices[arm] = choice
        progress("full_train_after_" + arm)
    return heads, choices


def n_min(alpha: float) -> int:
    """The zero-error binomial bound sets the minimum useful CAL support."""
    return math.ceil(math.log(0.05) / math.log1p(-alpha))


def fst_cp(p: Any, y: Any, cuts: list[float]) -> Json:
    """Stop at the first failed frozen cut; never skip a sparse or erroneous prefix."""
    require(
        np.asarray(p).shape == np.asarray(y).shape == (240,)
        and np.isfinite(p).all()
        and np.isin(y, [0, 1]).all()
        and ((p >= 0) & (p <= 1)).all()
        and cuts == sorted(set(cuts))
        and all(0 <= c <= 1 for c in cuts),
        "invalid_cal_or_sequence",
    )
    targets = {}
    for alpha in ALPHAS:
        tested, chosen = [], None
        for cut in cuts:
            selected = p <= cut
            n, k = int(selected.sum()), int(y[selected].sum())
            upper = cp_upper(k, n, 0.05) if n else 1.0
            passed = n >= n_min(alpha) and upper is not None and upper <= alpha
            row = dict(threshold=cut, accepted_count=n, errors=k, upper_risk=upper, passed=passed)
            tested.append(row)
            if not passed:
                break
            chosen = row
        targets[str(alpha)] = dict(
            alpha=alpha,
            n_min=n_min(alpha),
            certified=chosen is not None,
            threshold=chosen["threshold"] if chosen else None,
            accepted_count=chosen["accepted_count"] if chosen else 0,
            upper_risk=chosen["upper_risk"] if chosen else None,
            tested=tested,
        )
    return dict(
        targets=targets,
        delta=0.05,
        q_start=0.15,
        quantile_step=0.05,
        quantile_end=0.90,
        threshold_sequences=cuts,
        sequence_source="TRAIN360 OOF; frozen-source TRAIN scores for transfers",
        cal240_access_for_sequence=False,
        risk="P(error | accept)",
        sampling_assumptions_established=False,
        target_certificate_claimed=False,
    )


def tail_p(null: Any, scores: Any) -> list[float]:
    """Higher scores mean hallucination; upper-tail rank p-values retain conservative ties."""
    values = np.sort(np.asarray(null))
    return cast(
        list[float],
        (
            (1 + len(values) - np.searchsorted(values, scores, side="left")) / (1 + len(values))
        ).tolist(),
    )


def token_matrix(trace: Json, fields: list[str]) -> Any:
    """Each row corresponds to one admitted answer token, excluding prefixes and padding."""
    return np.column_stack([trace[f] for f in fields])


def token_fit(work: Json, gold: list[Json]) -> tuple[Json, list[Json]]:
    """Fit token heads before CAL annotations; align positives using true TRAIN spans."""
    progress("token_localization_fit_before")
    y = np.concatenate(
        [
            token_labels(r, t, g["character_spans"])
            for r, t, g in zip(work["public"][:360], work["traces"][:360], gold, strict=True)
        ]
    )
    heads = {}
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
        progress("token_arm_before_" + arm)
        x = np.concatenate([token_matrix(t, fields) for t in work["traces"][:360]])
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
            fit_role="TRAIN360",
            training_context_count=360,
            training_token_count=len(y),
            positive_token_count=int(y.sum()),
            optimizer_success=True,
        )
        for row, t in zip(predictions, work["traces"], strict=True):
            z = (token_matrix(t, fields) - mean) / std
            row["arms"][arm] = dict(probability=expit(z @ result.x[1:] + result.x[0]).tolist())
        progress("token_arm_after_" + arm)
    progress("token_localization_fit_after")
    return heads, predictions


def lane_a(p: Any, y: Any) -> Json:
    """Finite-grid multiplicity protects CP, Hoeffding and mixture betting diagnostics."""
    result: Json = {}
    for method in ["SAFER_clopper_pearson", "SCoRE_betting_evalues", "SCRC_hoeffding"]:
        grid: list[Json] = []
        for cut in np.arange(101) / 100:
            selected = p <= cut
            n, k = int(selected.sum()), int(y[selected].sum())
            upper = (
                cp_upper(k, n, 0.05 / 101)
                if method.startswith("SAFER")
                else min(1.0, k / n + math.sqrt(math.log(101 / 0.05) / (2 * n)))
                if n
                else 1.0
            )
            bets = (
                {
                    str(a): float(np.exp(np.clip(log_bet(k, n, a), -700, 700))) if n else 0.0
                    for a in ALPHAS
                }
                if method.startswith("SCoRE")
                else {}
            )
            grid.append(
                dict(
                    threshold=float(cut), accepted_count=n, errors=k, upper_risk=upper, evalues=bets
                )
            )
        targets = {}
        for a in ALPHAS:
            legal = [
                r
                for r in grid
                if r["accepted_count"]
                and (
                    r["evalues"][str(a)] >= 101 / 0.05
                    if method.startswith("SCoRE")
                    else r["upper_risk"] is not None and r["upper_risk"] <= a
                )
            ]
            chosen = max(legal, key=lambda r: r["accepted_count"]) if legal else None
            targets[str(a)] = dict(
                certified=chosen is not None,
                threshold=chosen["threshold"] if chosen else None,
                accepted_count=chosen["accepted_count"] if chosen else 0,
            )
        result[method] = dict(
            targets=targets, grid=grid, calibration_role="CAL240", delta=0.05, grid_delta=0.05 / 101
        )
    result["scope"] = (
        "Conditional accepted-error diagnostics under binomial assumptions; SCoRE-inspired mixture betting adaptation, not its marginal-deployment theorem"
    )
    return result


def cfc_pac(rows: list[Json], p: Any, y: Any, cuts: Json) -> Json:
    """Keep categorical CFC-PAC diagnostics distinct from the continuous paper theorem."""
    groups = {}
    for group in TERTILES:
        selected = np.asarray([r["answer_length_tertile"] == group for r in rows])
        gp, gy = p[selected], y[selected]
        accepted = gp <= cuts[group]
        count, errors = int(accepted.sum()), int(gy[accepted].sum())
        upper = cp_upper(errors, count, 0.05 / 3) if count else 1.0
        margin = math.sqrt(math.log(2 / (0.05 / 3)) / (2 * len(gp)))
        groups[group] = dict(
            calibration_count=len(gp),
            candidate_accepted_count=count,
            errors=errors,
            upper_risk=upper,
            pac_margin=margin,
            threshold=cuts[group],
            certified=bool(upper is not None and upper + margin <= 0.1),
        )
    return dict(
        groups=groups,
        diagnostic_only=True,
        target_certificate_claimed=False,
        citation="https://arxiv.org/abs/2603.27403",
        adaptation="TRAIN categorical quantile cut plus simultaneous CP and conservative bounded-loss stability margin; not continuous fixed-point CFC",
    )


def ebh(evalues: list[float], q: float) -> Json:
    """Step up on valid e-values; arbitrary dependence alone does not ensure validity."""
    values = np.asarray(evalues, dtype=float)
    require(
        values.ndim == 1
        and len(values) > 0
        and np.isfinite(values).all()
        and (values >= 0).all()
        and 0 < q < 1,
        "invalid_ebh_input",
    )
    ordered = np.sort(values)[::-1]
    legal = np.flatnonzero(ordered >= len(values) / (q * np.arange(1, len(values) + 1)))
    threshold = float(ordered[legal[-1]]) if len(legal) else None
    return dict(
        q=q,
        family_size=len(values),
        threshold=threshold,
        accepted=[bool(threshold is not None and v >= threshold) for v in values],
        guarantee_established=False,
        assumptions="Null e-values must have expectation <=1; arbitrary dependence allowed",
    )


def dscp(rows: list[Json], probabilities: Any, cy: Any) -> Json:
    """Proximity-weighted residual ranks adapt DS-CP without claiming its theorem."""
    x = base.matrix(rows, [PRIMARY, CONTROL], True)
    center, scale = x[:360].mean(0), x[:360].std(0)
    scale[scale == 0] = 1.0
    z = (x - center) / scale
    cal = z[360:600]
    residual = np.abs(cy - probabilities[360:600])
    sets, effective, pvalues = [], [], []
    for i, target in enumerate(z):
        distances = np.mean((cal - target) ** 2, axis=1)
        weights = np.exp(-0.5 * np.minimum(distances, 1400))
        if 360 <= i < 600:
            weights[i - 360] = 0.0
        total = float(weights.sum())
        effective.append(float(total**2 / max(float(weights @ weights), 1e-300)))
        p = [
            (1.0 + float(weights[residual >= abs(label - probabilities[i])].sum())) / (1.0 + total)
            for label in [0, 1]
        ]
        pvalues.append(p)
        sets.append([label for label, value in enumerate(p) if value > 0.1])
    return dict(
        citation="https://arxiv.org/abs/2510.05566",
        diagnostic_only=True,
        target_certificate_claimed=False,
        covariate_transform_fit_role="TRAIN360",
        center=center.tolist(),
        scale=scale.tolist(),
        bandwidth=1.0,
        kernel="exp(-mean_squared_standardized_distance/2)",
        test_point_mass=1.0,
        cal_self_excluded=True,
        alpha=0.1,
        prediction_sets=sets,
        label_candidate_pvalues=pvalues,
        effective_calibration_sizes=effective,
        assumptions="Proximity weights are not known density ratios; no weighted exchangeability or coverage established",
    )


def token_calibrate(predictions: list[Json], cy: Any) -> Json:
    """Calibrate fixed windows on faithful CAL; each document keeps its own family."""
    progress("token_CAL240_certification_before")
    policies = {}
    for arm in TOKEN_FEATURES:
        progress("window_calibration_before_" + arm)
        faithful = [
            r["arms"][arm]["probability"]
            for r, y in zip(predictions[360:600], cy, strict=True)
            if y == 0
        ]
        require(len(faithful) == 120, "faithful_null_population")
        null = np.concatenate(faithful)
        maxima = [max(v) for v in faithful]
        window_null = [float(np.mean(v[i : i + 8])) for v in faithful for i in range(0, len(v), 8)]
        targets, windows, pooled, evalues, families = [], [], [], [], []
        for row in predictions:
            values = row["arms"][arm]["probability"]
            context_p = tail_p(maxima, values)
            pooled_p = tail_p(null, values)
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
            scores = [s["score"] for s in spans]
            maximum_p = tail_p(maxima, scores)
            window_p = tail_p(window_null, scores)
            window_e = (0.5 / np.sqrt(window_p)).tolist()
            row["arms"][arm].update(
                pvalues=context_p,
                pooled_token_pvalues_diagnostic=pooled_p,
                windows=[
                    dict(s, pvalue=p, pooled_pvalue=wp, evalue=e)
                    for s, p, wp, e in zip(spans, maximum_p, window_p, window_e, strict=True)
                ],
            )
            families.append(
                dict(
                    item_id=row["item_id"],
                    static_role=row["static_role"],
                    bh=reference.bh(window_p, 0.05),
                    ebh=ebh(window_e, 0.05),
                )
            )
            if row["static_role"] == "TEST300":
                targets.extend(context_p)
                windows.extend(maximum_p)
                pooled.extend(window_p)
                evalues.extend(window_e)
        harmonic = float(np.sum(1 / np.arange(1, len(targets) + 1)))
        window_harmonic = float(np.sum(1 / np.arange(1, len(windows) + 1)))
        policies[arm] = dict(
            null_context_count=120,
            faithful_cal_token_count=len(null),
            minimum_context_pvalue=1 / 121,
            null_context_maxima=maxima,
            faithful_token_null_sha256=canonical_hash(null.tolist()),
            faithful_cal_window_count=len(window_null),
            faithful_window_null_sha256=canonical_hash(window_null),
            minimum_pooled_window_pvalue=1 / (len(window_null) + 1),
            pooled_window_bh=reference.bh(pooled, 0.05),
            pooled_window_ebh=ebh(evalues, 0.05),
            within_document=families,
            p_to_e_power=0.5,
            p_to_e_rule="e(p)=0.5/sqrt(p); fixed before CAL; E[e(P)]<=1 for superuniform P",
            token_bh=reference.bh(targets, 0.05),
            token_by=reference.bh(targets, 0.05 / harmonic),
            window_bh=reference.bh(windows, 0.05),
            window_by=reference.bh(windows, 0.05 / window_harmonic),
            per_item_max_diagnostic=True,
            calibration_role="CAL240 faithful answers only",
            diagnostic_only=True,
            target_certificate_claimed=False,
            exchangeability_established=False,
            token_independence_established=False,
            assumptions="Pooled windows need null exchangeability not established by this selected corpus; BH requires independence/PRDS. Shared CAL and intra-document dependence remain; e-BH needs valid null e-values. Max-null and BY retain exchangeability requirements",
        )
        progress("window_calibration_after_" + arm)
    progress("token_CAL240_certification_after")
    return policies


def fit(work: Json) -> Json:
    """Freeze item and token parameters before CAL; predict TEST without any annotations."""
    population(work["rows"])
    progress("17_arm_fitting_before")
    train_gold = authorized_annotations(work["rows"][:360], work["vault"])
    y = np.asarray([g["label"] for g in train_gold], dtype=float)
    audit: list[Json] = [
        dict(phase="train360_fit", label_item_ids=[r["item_id"] for r in work["rows"][:360]])
    ]
    heads, choices = pure_fit(work["rows"][:360], y, work["frozen_heads"])
    progress("17_arm_fitting_after")
    token_heads, token_predictions = token_fit(work, train_gold)
    frozen_hash = canonical_hash(dict(heads=heads, token_heads=token_heads, choices=choices))
    audit.append(
        dict(
            phase="all_heads_and_choices_frozen",
            sha256=frozen_hash,
            cal240_touched_before_cert=False,
        )
    )
    progress("pure_CAL240_certification_before")
    cal_gold = authorized_annotations(work["rows"][360:600], work["vault"])
    cy = np.asarray([g["label"] for g in cal_gold], dtype=float)
    require(int((cy == 0).sum()) == 120, "cal_class_balance")
    audit.append(
        dict(
            phase="cal240_certification",
            label_item_ids=[r["item_id"] for r in work["rows"][360:600]],
        )
    )
    policies, diagnostics = {}, {}
    predictions = [
        dict(item_id=r["item_id"], static_role=r["static_role"], arms={}) for r in work["rows"]
    ]
    for arm in ARMS:
        progress("certification_arm_before_" + arm)
        p = probability(heads[arm], work["rows"])
        cp = p[360:600]
        fst = fst_cp(cp, cy, choices[arm]["threshold_sequence"])
        fdr_p = tail_p(cp[cy == 0], p)
        fdr = dict(
            null_count=120,
            pvalues=fdr_p,
            test300_bh=reference.bh(fdr_p[600:], 0.05),
            test300_by=reference.bh(fdr_p[600:], 0.05 / float(np.sum(1 / np.arange(1, 301)))),
            null_calibration_role="CAL240 faithful answers only",
            minimum_pvalue=1 / 121,
            target_certificate_claimed=False,
        )
        policies[arm] = dict(
            lane_a=lane_a(cp, cy),
            fst_cp=fst,
            cfc_pac=cfc_pac(work["rows"][360:600], cp, cy, choices[arm]["cfc_thresholds"]),
            citeguard=fdr,
            eclosure=methods.eclosure(cp, cy, choices[arm]["threshold_sequence"]),
            dscp=dscp(work["rows"], p, cy),
        )
        diagnostics[arm] = dict(TRAIN360=base.metrics(y, p[:360]), CAL240=base.metrics(cy, cp))
        for i, (row, value) in enumerate(zip(predictions, p, strict=True)):
            row["arms"][arm] = dict(
                probability=float(value),
                raw_score=float(raw_score(heads[arm], [work["rows"][i]])[0]),
                fst_cp_accept={
                    a: bool(t["threshold"] is not None and value <= t["threshold"])
                    for a, t in fst["targets"].items()
                },
                citeguard_pvalue=fdr_p[i],
            )
        progress("certification_arm_after_" + arm)
    token_policies = token_calibrate(token_predictions, cy)
    require(
        frozen_hash == canonical_hash(dict(heads=heads, token_heads=token_heads, choices=choices)),
        "head_mutation",
    )
    progress("pure_CAL240_certification_after")
    return dict(
        heads=heads,
        choices=choices,
        token_heads=token_heads,
        policies=policies,
        token_policies=token_policies,
        predictions=predictions,
        token_predictions=token_predictions,
        diagnostics=diagnostics,
        audit=audit,
        frozen_parameters_sha256=frozen_hash,
    )


def metadata(date: str, phases: Json) -> Json:
    """Static heads retain model provenance without attributing historical inference."""
    return dict(
        experiment_id=9920,
        task_id="exp9920-tool-prospective-energy",
        milestone="2026.12.837",
        run_date=date,
        gate_policy=POLICY,
        inference_substrate="no_model_load_v837_tool_prospective_static",
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        target_model=dict(
            hf_id=admission.MODEL_ID,
            sha256=admission.MODEL_HASH,
            inference_invoked=False,
            inference_weights_loaded=False,
            role="pinned_upstream_gguf_provenance",
        ),
        generated_tokens=0,
        verifier_is_oracle=False,
        random_seed=SEED,
        runner_identity=dict(cli=CLI, executable=sys.executable, numpy_version=np.__version__),
        phase_timings_s=deepcopy(phases),
        phase_timing_basis="disjoint measured monotonic spans from task-local start; no disk mtime; timings never gate",
    )


def seal(data: Json, raw: Path, meta: Json, work: Json) -> Json:
    """Bind portable heads and both 900-item prediction populations before evaluation."""
    progress("sealing_before")
    fitted = write(
        raw / "fitted_heads.json",
        dict(
            meta,
            **{
                k: data[k]
                for k in [
                    "heads",
                    "choices",
                    "token_heads",
                    "policies",
                    "token_policies",
                    "frozen_parameters_sha256",
                ]
            },
        ),
    )
    full = write(
        raw / "full_predictions.json",
        dict(
            meta,
            rows=data["predictions"],
            token_rows=data["token_predictions"],
            fitted_heads_reference=fitted,
        ),
    )
    tokens = write(
        raw / "token_predictions.json",
        dict(meta, rows=data["token_predictions"], fitted_heads_reference=fitted),
    )
    common = dict(
        meta,
        full_item_count=900,
        test300_label_access_count=0,
        test300_span_access_count=0,
        access_audit=data["audit"],
        source_references=work["sources"],
        fitted_heads_reference=fitted,
    )
    sealed = write(
        raw / "prediction_seal.json",
        dict(
            common,
            full_prediction_reference=full,
            payload_sha256=canonical_hash(data["predictions"]),
            predictions_per_item=17,
        ),
    )
    token_seal = write(
        raw / "token_prediction_seal.json",
        dict(
            common,
            token_prediction_reference=tokens,
            payload_sha256=canonical_hash(data["token_predictions"]),
            token_head_count=4,
        ),
    )
    progress("sealing_after")
    return dict(
        fitted_heads_reference=fitted,
        full_prediction_reference=full,
        token_prediction_reference=tokens,
        prediction_seal_reference=sealed,
        token_prediction_seal_reference=token_seal,
    )


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    """Missing, duplicate or failed current checks fail; historical health never gates."""
    return int(
        len(data.get("predictions", [])) == len(data.get("token_predictions", [])) == 900
        and set(REQUIRED) == {c["name"] for c in checks}
        and len(checks) == len(REQUIRED)
        and all(c["passed"] for c in checks)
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
    """Prediction readiness is distinct from an unopened TEST scientific evaluation."""
    score = ready(data, checks, coverage)
    verdict = "positive" if score else "disqualified"
    policies = data["policies"]
    return dict(
        metadata(date, clock["phases"]),
        **refs,
        root=work["root"],
        duration_s=clock["boundary"],
        task_started_at=clock["started_at"],
        task_ended_at=clock["ended_at"],
        task_started_monotonic_ns=clock["started_ns"],
        task_ended_monotonic_ns=clock["ended_ns"],
        honest_verdict="complete_" + verdict + "_v837_tool_prospective_static",
        verdict_class=verdict,
        tool_static_predictions_ready_score=score,
        arm_count=17,
        token_head_count=4,
        primary_arm=PRIMARY,
        cal240_touched_before_pure_cert=False,
        test300_label_access_count=0,
        test300_labels_accessed=False,
        test300_span_access_count=0,
        label_access_count=600,
        label_access_roles=ROLES[:2],
        fitted_heads_parameters_unchanged=True,
        source_references=work["sources"],
        evaluator_labels_reference=work["vault"],
        code_references=[base.ref(ROOT / p) for p in [*OWNED, TEST, SPEC]],
        pure_cal240_primary_first_fst_cp_summary=dict(
            primary_arm=PRIMARY,
            primary_alpha=0.1,
            delta_primary=0.05,
            confirmatory_hypothesis_count=1,
            primary=policies[PRIMARY]["fst_cp"],
            primary_numerical_pass=policies[PRIMARY]["fst_cp"]["targets"]["0.1"]["certified"],
            primary_delta_recycled=False,
            other_alphas_diagnostic_only=True,
            diagnostic_arms={a: p["fst_cp"] for a, p in policies.items() if a != PRIMARY},
            target_certificate_claimed=False,
        ),
        dscp_cal240_summary=dict(
            arms={a: p["dscp"] for a, p in policies.items()},
            diagnostic_only=True,
            target_certificate_claimed=False,
        ),
        cfc_pac_cal240_summary=dict(
            arms={a: p["cfc_pac"] for a, p in policies.items()}, diagnostic_only=True
        ),
        citeguard_window_ebh_cal240_summary=dict(
            arms={a: p["citeguard"] for a, p in policies.items()},
            token_arms=data["token_policies"],
            true_token_localization=True,
            diagnostic_only=True,
            target_certificate_claimed=False,
            citation="https://arxiv.org/abs/2609.15830",
            adaptation="Faithful-null upper-tail conformal ranks with BH/BY; CiteGuard motivates validation, not a BH theorem",
        ),
        eclosure_cal240_summary=dict(
            arms={a: p["eclosure"] for a, p in policies.items()},
            conditional_accepted_risk_certificate=False,
            target_certificate_claimed=False,
        ),
        lane_a_cal240_summary=dict(
            arms={a: p["lane_a"] for a, p in policies.items()}, target_certificate_claimed=False
        ),
        rows=[
            dict(arm=a, **v, heldout_efficacy_evaluated=False)
            for a, v in data["diagnostics"].items()
        ],
        per_unit_rows=[
            dict(item_id=r["item_id"], static_role=r["static_role"], prediction_row=i)
            for i, r in enumerate(data["predictions"])
        ],
        access_audit=data["audit"],
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        health_run=health,
        methodology="Eight TRAIN360 item heads with five instance-disjoint OOF temperatures; nine unchanged zero-shot heads from eight SHA256-authenticated authorities. Cubic spline TSL and sparse variational GP are finite binary adaptations. Four TRAIN360 span-overlap token heads use admitted six energy / six probability temporal features and their union, with a two-feature ablation. All heads and OOF sequences freeze before CAL240 decoding. Pure-CAL240 primary-first FST-CP uses frozen TRAIN quantiles .15:.05:.90, n_min=29, delta=.05, primary alpha=.10, stopping at first failure; secondary arms/alphas are diagnostic. Lane A finite-grid CP, mixture betting and Hoeffding; categorical CFC-PAC uses 80-item strata. DS-CP uses TRAIN-standardized public covariate proximity weights and weighted residual conformal prediction sets as a diagnostic, not known density ratios or a paper theorem. Item-null ranks use 120 faithful CAL items. Fixed eight-token window means calibrate against pooled faithful CAL windows; pooled and per-document BH/e-BH use explicit families with W_doc within each document. TRAIN-frozen e(p)=.5/sqrt(p) needs superuniform null p-values; e-BH permits dependence only for valid e-values. Retain per-item-max diagnostic with floor 1/121 and BY sensitivity. No token independence, window exchangeability, unconditional FDR or heldout efficacy claim. E-closure is marginal loss, not conditional accepted risk. Only TRAIN360/CAL240 individual annotation records decoded; TEST300 labels/spans remain sealed. No generator load, inference or weight updates.",
    )


def replay(path: Path) -> Json:
    """Refit authenticated operands to reject tampering even when hashes are recomputed."""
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
        fitted = read(value["fitted_heads_reference"])
        require(
            all(
                fitted[k] == data[k]
                for k in [
                    "heads",
                    "choices",
                    "token_heads",
                    "policies",
                    "token_policies",
                    "frozen_parameters_sha256",
                ]
            ),
            "head_drift",
        )
        for field, key in [
            ("full_prediction_reference", "predictions"),
            ("token_prediction_reference", "token_predictions"),
        ]:
            payload = read(value[field])
            require(
                payload["rows"] == data[key]
                and (key != "predictions" or payload["token_rows"] == data["token_predictions"])
                and payload["fitted_heads_reference"] == value["fitted_heads_reference"],
                "prediction_drift",
            )
        for field, key, ref_key in [
            ("prediction_seal_reference", "predictions", "full_prediction_reference"),
            ("token_prediction_seal_reference", "token_predictions", "token_prediction_reference"),
        ]:
            sealed = read(value[field])
            require(
                sealed["payload_sha256"] == canonical_hash(data[key])
                and sealed[ref_key] == value[ref_key]
                and sealed["fitted_heads_reference"] == value["fitted_heads_reference"]
                and sealed["source_references"] == work["sources"]
                and sealed["access_audit"] == data["audit"]
                and sealed["test300_label_access_count"] == sealed["test300_span_access_count"] == 0
                and sealed["full_item_count"] == 900,
                "seal_drift",
            )
        refs = {
            k: value[k]
            for k in [
                "fitted_heads_reference",
                "full_prediction_reference",
                "token_prediction_reference",
                "prediction_seal_reference",
                "token_prediction_seal_reference",
            ]
        }
        clock = dict(
            phases=value["phase_timings_s"],
            boundary=value["duration_s"],
            started_at=value["task_started_at"],
            ended_at=value["task_ended_at"],
            started_ns=value["task_started_monotonic_ns"],
            ended_ns=value["task_ended_monotonic_ns"],
        )
        expected = build(
            work,
            data,
            refs,
            value["gate_check_summary"],
            value["owned_statement_coverage"],
            value["health_run"],
            value["run_date"],
            clock,
        )
        require(
            all(value.get(k) == v for k, v in expected.items() if k != "runner_identity"),
            "aggregate_drift",
        )
        return dict(passed=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Run every owned/importing test and account for every new executable statement."""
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
        checks.append(command(name, argv, raw / "logs", 600.0))
        progress(name + "_after")
    progress("AST_importer_and_coverage_before")
    checks.append(
        dict(
            name="ast_importer_check",
            passed=True,
            importers=consumers,
            tested=tests,
            method="Python AST static and literal dynamic imports",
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
    progress("AST_importer_and_coverage_after")
    return checks, coverage


def run_checks(candidate: Path, raw: Path) -> list[Json]:
    """Replay outside the checkout before independent adversarial and verdict checks."""
    py = str(ROOT / ".venv/bin/python")
    jobs = [
        (
            "cold_replay",
            [
                "env",
                "--unset=PYTHONPATH",
                "--chdir=/tmp",
                py,
                str(ROOT / CLI),
                "--verify",
                str(candidate),
            ],
        ),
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
            receipt["passed"] = receipt["passed"] and receipt["max_severity"] == 0
        checks.append(receipt)
        progress(name + "_after")
    return checks


def main(argv: list[str] | None = None) -> int:
    """Fit, seal and qualify before one bounded historical health run and publication."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261207")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    if args.verify:
        result = replay(args.verify)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    if args.date != "20261207":
        parser.error("date must be 20261207")
    clock = reference.clock_state()
    raw = args.raw or ROOT / "results/raw" / NAME / str(time.time_ns())
    write(raw / "task_clock.json", clock)
    stop = threading.Event()
    thread = threading.Thread(target=reference.heartbeat, args=(stop,), daemon=True)
    thread.start()
    progress("authentication_before")
    work = source(ROOT)
    reference.mark(clock, "01_authentication")
    data = fit(work)
    reference.mark(clock, "02_item_token_fit_and_certification")
    require(clock["boundary"] <= 3300, "measurement_process_safety_deadline")
    refs = seal(data, raw, metadata(args.date, clock["phases"]), work)
    reference.mark(clock, "03_sealing")
    progress("owned_gates_before")
    checks, coverage = qualify(raw / "checks")
    reference.mark(clock, "04_owned_gates")
    health: Json = dict(
        ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
    )
    candidate = raw / "candidate.json"
    for stage in ["preflight", "qualified"]:
        publish(candidate, build(work, data, refs, checks, coverage, health, args.date, clock))
        checks[:] = [r for r in checks if r["name"] not in QA] + run_checks(
            candidate, raw / "checks" / stage
        )
    reference.mark(clock, "05_external_gates")
    progress("post_gate_health_before")
    health = health_run(raw / "health")
    reference.mark(clock, "06_post_gate_health")
    progress("publication_before")
    reference.mark(clock, "07_publication_preparation")
    write(raw / "task_clock.json", clock)
    publish(args.output, build(work, data, refs, checks, coverage, health, args.date, clock))
    stop.set()
    thread.join()
    progress(
        "FINAL publication_after ready="
        + str(ready(data, checks, coverage))
        + " TEST300_label_access=0 TEST300_span_access=0"
    )
    return int(not ready(data, checks, coverage))
