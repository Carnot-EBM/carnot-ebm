"""REQ-REPORT-10012: fit and seal Wikipedia decisions before TEST annotation access.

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

from carnot.reporting.acl_admission_9986 import clock_state, read, verifier_check
from carnot.reporting.wiki_admission_10011 import health_run
from carnot.reporting.acl_prospective_energy_9987 import (
    portable_features,
    localization_audit,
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
from carnot.reporting.readme_prospective_energy_9907 import (
    fst_cp as reference_fst,
    lane_a,
    tail_p,
    token_labels,
    token_matrix,
)
from carnot.reporting.static_energy_v822 import objective, temperature
from carnot.reporting.summ_prospective_energy_9894 import bh
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = 10012, "exp10012-wiki-prospective-energy", "2026.12.844"
NAME = "experiment_10012_v844_wiki_prospective_energy"
CLI, TEST = (
    f"scripts/experiments/{NAME}.py",
    "tests/python/test_v844_wiki_prospective_energy_10012.py",
)
SPEC = "openspec/capabilities/v844-wiki-prospective-energy-10012/spec.md"
OWNED = ["python/carnot/reporting/wiki_prospective_energy_10012.py", CLI]
POLICY, SEED = "current_milestone_only_v1", 10012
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
    token_yamada_arase_predictability=["input_unpredictability_t", "input_probability_gain_t"],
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
PINS = dict(
    admission=(
        "results/experiment_10011_v844_wiki_admission.json",
        "sha256:5cd7f2293a4c50af80dde3e3a426fbbac9da1fbe1b6809a67fab9e4eb31178b1",
    ),
    authority=(
        "results/experiment_9994_v843_wiki_cohort_authority.json",
        "sha256:ce30b39e35feedae98119f65e0de282fd0cc67a4f2a48068819f8d234f3b6800",
    ),
    contract=(
        "results/experiment_10006_v844_contract.json",
        "sha256:380c2b8955742f12aaad77f3cd1d5c3ff24838b941aeb7bfb8320d4ea1b45076",
    ),
)


def progress(phase: str) -> None:
    """Flush boundaries so fitting remains visible to the operator."""
    print("[exp10012] " + phase, flush=True)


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
    """One context cannot cross fitting, calibration and evaluation roles."""
    require(
        len(rows)
        == len({r["item_id"] for r in rows})
        == len({r["context_sha256"] for r in rows})
        == 900
        and [r["selection_order"] for r in rows] == list(range(900))
        and [r["static_role"] for r in rows]
        == ["TRAIN360"] * 360 + ["CAL240"] * 240 + ["TEST300"] * 300
        and all(r["item_id"].startswith("lettucedetect-wikipedia:") for r in rows),
        "population_drift",
    )


def source(root: Path) -> Json:
    """Follow authenticated public receipts and all twelve retained authorities."""
    progress("authentication_before")
    refs = {k: dict(path=str(root / p), sha256=h) for k, (p, h) in PINS.items()}
    admitted, authority, contract = [read(refs[k]) for k in PINS]
    require(
        all(
            type(v["experiment_id"]) is int
            and v["experiment_id"] == n
            and v["milestone"] == ("2026.12.843" if n == 9994 else MILESTONE)
            for v, n in [(admitted, 10011), (authority, 9994), (contract, 10006)]
        ),
        "source_identity_drift",
    )
    require(
        admitted["wiki_admission_ready_score"] == 1
        and admitted["label_access_count"] == 0
        and contract["retained_exp9994_reference"] == refs["authority"],
        "admission_not_ready",
    )
    refs.update(
        static=admitted["static_view_reference"],
        traces=admitted["token_trace_view_reference"],
        roster=authority["public_roster_reference"],
        role_seal=authority["role_seal_reference"],
        training_annotations_train1=authority["source_references"]["train1"],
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
    rows = [r for role in ["TRAIN360", "CAL240", "TEST300"] for r in static["splits"][role]["rows"]]
    population(rows)
    population(public["rows"])
    require(
        all(r["source_split"] == "test" for r in public["rows"][600:])
        and authority["prior_exposure_overlap_count"] == 0,
        "official_test_role_drift",
    )
    lengths = np.array([r["answer_token_count"] for r in rows[:360]])
    cuts = np.quantile(lengths, [1 / 3, 2 / 3])
    for row, pub, t in zip(rows, public["rows"], traces["rows"], strict=True):
        require(
            all(
                row[k] == pub[k] == t[k]
                for k in [
                    "item_id",
                    "selection_order",
                    "static_role",
                    "context_sha256",
                    "answer_token_count",
                ]
            ),
            "alignment_drift",
        )
        row.update(source_row_id=pub["source_row_id"], source_split=pub["source_split"])
        row["features"].update(
            portable_features(t),
            cgm_semantic_energy=row["features"]["symmetric_cgm_energy"],
            cgm_prob_control=row["features"]["symmetric_cgm_probability_control"],
        )
        nll = np.asarray(t["nll_cond_t"])
        t["input_unpredictability_t"] = (1 - np.exp(-nll)).tolist()
        t["input_probability_gain_t"] = (np.asarray(t["nll_uncond_t"]) - nll).tolist()
        row["answer_length_tertile"] = row["evidence_length_tertile"] = ["short", "medium", "long"][
            int(np.searchsorted(cuts, row["answer_token_count"], side="right"))
        ]
        require(all(np.isfinite(v).all() for v in row["features"].values()), "nonfinite_features")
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
        progress("transfer_source_loaded_" + domain)
    progress("authentication_after")
    return dict(
        root=str(root),
        rows=rows,
        public=public["rows"],
        traces=traces["rows"],
        frozen_heads=frozen,
        sources=refs,
        vault={k: authority["source_references"][k] for k in ["train1", "train2"]},
        evaluator_vault_reference=authority["evaluator_vault_reference"],
        target_model=admitted["target_model"],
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
            (r["static_role"] == "TRAIN360" and 0 <= r["selection_order"] < 360)
            or (r["static_role"] == "CAL240" and 360 <= r["selection_order"] < 600)
            for r in rows
        ),
        "annotation_role_forbidden",
    )
    require(
        all(
            r["source_split"] in ["train1", "train2"]
            and r["item_id"]
            == "lettucedetect-wikipedia:" + r["source_split"] + ":" + r["source_row_id"]
            for r in rows
        ),
        "annotation_identity",
    )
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
                table = parquet.read_row_group(group, columns=["dataset", "labels", "metadata"])
                # Arrow selection keeps unrequested annotations out of Python.
                selected = table.take([i - offset for i in indices]).to_pylist()
                for index, raw in zip(indices, selected, strict=True):
                    label = json.loads(raw["metadata"])["is_hallucinated"]
                    require(
                        raw["dataset"] == "lettucedetect-wikipedia"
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
            threshold_sequence=np.unique(np.quantile(p, np.arange(3, 19) / 20)).tolist(),
        )
    progress("in_domain_fitting_after")
    for arm, (domain, name) in TRANSFERS.items():
        heads[arm] = deepcopy(frozen[domain][name])
        p = probability(heads[arm], rows)
        choices[arm] = dict(
            zero_refitting=True,
            calibration_source="unchanged retained source",
            threshold_sequence=np.unique(np.quantile(p, np.arange(3, 19) / 20)).tolist(),
        )
        progress("transfer_scored_" + arm)
    for choice in choices.values():
        choice.update(folds=fold_rows, selection_role="TRAIN360 only", cal240_access=False)
    progress("12_source_transfer_scoring_after heads=13")
    return heads, choices


def fst_cp(p: Any, y: Any, cuts: list[float]) -> Json:
    """Keep the reference CP bound while naming the actual frozen TRAIN source."""
    result = reference_fst(p, y, cuts)
    result["sequence_source"] = "TRAIN360 OOF; unchanged-source TRAIN scores for transfers"
    return result


def token_fit(work: Json, gold: list[Json]) -> tuple[Json, list[Json]]:
    """True TRAIN spans supervise answer tokens; no CAL annotation enters fitting."""
    y = np.concatenate(
        [
            token_labels(r, t, g["character_spans"])
            for r, t, g in zip(work["public"][:360], work["traces"][:360], gold, strict=True)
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
        if arm == "token_yamada_arase_predictability":
            heads[arm].update(
                citation="https://arxiv.org/abs/2608.15804",
                trained_masked_encoder=False,
                adaptation="Supervised causal input-conditioned predictability and log-probability gain; no semantic evidence alignment",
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


def token_calibrate(predictions: list[Json], cy: Any) -> Json:
    """Context maxima preserve a 120-context null instead of treating tokens as iid."""
    policies = {}
    for arm in TOKEN_FEATURES:
        progress("token_calibration_before_" + arm)
        faithful = [
            r["arms"][arm]["probability"]
            for r, y in zip(predictions[360:600], cy, strict=True)
            if y == 0
        ]
        require(len(faithful) == 120, "faithful_null_population")
        null = np.concatenate(faithful)
        maxima = [max(v) for v in faithful]
        targets, windows, smooth_tokens, smooth_windows = [], [], [], []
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
            row["arms"][arm].update(
                pvalues=pv,
                smoothed_pvalues=sp,
                pooled_token_pvalues_diagnostic=tail_p(null, values),
                windows=[
                    dict(s, pvalue=p, smoothed_pvalue=q)
                    for s, p, q in zip(spans, wp, sw, strict=True)
                ],
            )
            if row["static_role"] == "TEST300":
                targets.extend(pv)
                windows.extend(wp)
                smooth_tokens.extend(sp)
                smooth_windows.extend(sw)
        comparisons: Json = {}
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
            null_context_count=120,
            faithful_cal_token_count=len(null),
            minimum_context_pvalue=1 / 121,
            null_context_maxima=maxima,
            faithful_token_null_sha256=canonical_hash(null.tolist()),
            **comparisons,
            citation="https://arxiv.org/abs/2611.27315",
            formula="(greater + (equal + 1) * U_id) / (n_cal + 1)",
            randomization_seed=SEED,
            randomization="SHA256(seed:hypothesis_id), first 52 bits with midpoint scaling; diagnostic seeded independent-draw adaptation",
            score_ordered_uniforms=False,
            test_token_count=len(targets),
            test_window_count=len(windows),
            calibration_role="CAL240 faithful answer tokens only",
            diagnostic_only=True,
            target_certificate_claimed=False,
            assumptions="Context exchangeability and joint null exchangeability conditional on alternatives unestablished; dependent windows and fixed pseudo-random seed do not establish the paper's randomized FDR guarantee; BY still needs valid marginal p-values",
        )
        progress("token_calibration_after_" + arm)
    return policies


def dscp(rows: list[Json], p: Any, cy: Any) -> Json:
    """Proximity ranks are diagnostics because their weights are not density ratios."""
    x = matrix(rows, [PRIMARY, CONTROL], True)
    mean, std = x[:360].mean(0), x[:360].std(0)
    std[std == 0] = 1.0
    z = (x - mean) / std
    residual = np.abs(cy - p[360:600])
    sets, pvalues, effective = [], [], []
    for i, target in enumerate(z):
        weights = np.exp(-0.5 * np.minimum(np.mean((z[360:600] - target) ** 2, axis=1), 1400))
        if 360 <= i < 600:
            weights[i - 360] = 0.0
        total = float(weights.sum())
        pv = [
            (1 + float(weights[residual >= abs(label - p[i])].sum())) / (1 + total)
            for label in [0, 1]
        ]
        pvalues.append(pv)
        sets.append([label for label, value in enumerate(pv) if value > 0.1])
        effective.append(float(total**2 / max(float(weights @ weights), 1e-300)))
    return dict(
        prediction_sets=sets,
        label_candidate_pvalues=pvalues,
        effective_calibration_sizes=effective,
        covariate_transform_fit_role="TRAIN360",
        center=mean.tolist(),
        scale=std.tolist(),
        cal_self_excluded=True,
        diagnostic_only=True,
        target_certificate_claimed=False,
        citation="https://arxiv.org/abs/2510.05566",
        assumptions="Proximity weights are not density ratios; exchangeability and weighted coverage are unestablished",
    )


def fit(work: Json, clock: Json) -> Json:
    """Freeze all learned quantities before CAL and never decode TEST annotations."""
    rows = work["rows"]
    population(rows)
    progress("TRAIN360_annotation_access_before")
    gold = authorized_annotations(rows[:360], work["vault"])
    y = np.asarray([g["label"] for g in gold], dtype=float)
    progress("TRAIN360_annotation_access_after")
    heads, choices = pure_fit(rows[:360], y, work["frozen_heads"], clock)
    token_heads, token_predictions = token_fit(work, gold)
    audit = localization_audit(work)
    frozen = canonical_hash(dict(heads=heads, token_heads=token_heads, choices=choices))
    events = [
        dict(
            phase="TRAIN360_fit",
            label_item_ids=[r["item_id"] for r in rows[:360]],
            span_item_ids=[r["item_id"] for r in rows[:360]],
        ),
        dict(
            phase="all_heads_and_choices_frozen",
            sha256=frozen,
            cal240_touched_before_pure_cert=False,
        ),
    ]
    progress("Pure_CAL240_calibration_before")
    cg = authorized_annotations(rows[360:600], work["vault"])
    cy = np.asarray([g["label"] for g in cg], dtype=float)
    require(int((cy == 0).sum()) == 120, "cal_class_balance")
    events.append(
        dict(
            phase="CAL240_certification",
            label_item_ids=[r["item_id"] for r in rows[360:600]],
            span_item_ids=[r["item_id"] for r in rows[360:600]],
        )
    )
    predictions = [dict(item_id=r["item_id"], static_role=r["static_role"], arms={}) for r in rows]
    policies, diagnostics = {}, {}
    for arm in ARMS:
        progress("calibration_arm_before_" + arm)
        raw, p = raw_score(heads[arm], rows), probability(heads[arm], rows)
        require(np.isfinite(raw).all() and np.isfinite(p).all(), "prediction_nonfinite")
        cp, cuts = p[360:600], choices[arm]["threshold_sequence"]
        fst = fst_cp(cp, cy, cuts)
        fdr = tail_p(cp[cy == 0], p)
        policies[arm] = dict(
            lane_a=lane_a(cp, cy),
            fst_cp=fst,
            hgcrc=hgcrc(rows[360:600], cp, cy, cuts),
            dscp=dscp(rows, p, cy),
            csa=csa(cp, cy, cuts),
            clift=clift(cp, cy, cuts),
            eclosure=eclosure(cp, cy, cuts),
            multialpha=monotonicity(p, fst),
            citeguard=dict(
                null_count=120,
                pvalues=fdr,
                test300_bh=bh(fdr[600:], 0.05),
                test300_by=bh(fdr[600:], 0.05 / float(np.sum(1 / np.arange(1, 301)))),
                calibration_role="CAL240 faithful items only",
                minimum_pvalue=1 / 121,
                target_certificate_claimed=False,
            ),
        )
        policies[arm]["clift"]["candidate_source"] = "TRAIN360 frozen"
        diagnostics[arm] = dict(TRAIN360=metrics(y, p[:360]), CAL240=metrics(cy, cp))
        for i, row in enumerate(predictions):
            row["arms"][arm] = dict(
                raw_score=float(raw[i]),
                probability=float(p[i]),
                citeguard_pvalue=fdr[i],
                fst_cp_accept={
                    a: bool(t["threshold"] is not None and p[i] <= t["threshold"])
                    for a, t in fst["targets"].items()
                },
            )
        progress("calibration_arm_after_" + arm)
    token_policies = token_calibrate(token_predictions, cy)
    unchanged = all(heads[a] == work["frozen_heads"][d][n] for a, (d, n) in TRANSFERS.items())
    require(
        unchanged
        and frozen == canonical_hash(dict(heads=heads, token_heads=token_heads, choices=choices)),
        "head_mutation",
    )
    progress(
        "Pure_CAL240_FST_CP_Smoothed_CT_CiteGuard_eClosure_calibration_after TEST300_label_access=0 TEST300_span_access=0"
    )
    return dict(
        heads=heads,
        choices=choices,
        token_heads=token_heads,
        predictions=predictions,
        token_predictions=token_predictions,
        policies=policies,
        token_policies=token_policies,
        diagnostics=diagnostics,
        localization_audit=audit,
        audit=events,
        frozen_parameters_sha256=frozen,
        fitted_heads_parameters_unchanged=unchanged,
        test300_label_access_count=0,
        test300_span_access_count=0,
        multialpha=dict(
            passed=all(p["multialpha"]["passed"] for p in policies.values()),
            arms={a: p["multialpha"] for a, p in policies.items()},
        ),
    )


def envelope(work: Json, clock: Json) -> Json:
    """Every sidecar carries its own task identity, provenance and clock origin."""
    return dict(
        experiment_id=EXPERIMENT,
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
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
    """Bind parameters and both prediction populations before TEST evaluation."""
    progress("sealing_before")
    meta = envelope(work, clock)
    fitted = write(
        raw / "fitted_heads.json",
        dict(
            meta,
            **{k: data[k] for k in ["heads", "choices", "policies", "frozen_parameters_sha256"]},
        ),
    )
    audit = write(raw / "localization_audit.json", dict(meta, **data["localization_audit"]))
    tokens = write(
        raw / "token_heads.json",
        dict(
            meta,
            heads=data["token_heads"],
            policies=data["token_policies"],
            localization_audit_reference=audit,
        ),
    )
    full = write(
        raw / "predictions.json",
        dict(meta, rows=data["predictions"], fitted_heads_reference=fitted),
    )
    tp = write(
        raw / "token_predictions.json",
        dict(meta, rows=data["token_predictions"], token_heads_reference=tokens),
    )
    refs = dict(
        fitted_heads_reference=fitted,
        token_heads_reference=tokens,
        full_prediction_reference=full,
        token_prediction_reference=tp,
        localization_audit_reference=audit,
    )
    sealed = write(
        raw / "prediction_seal.json",
        dict(
            meta,
            **refs,
            full_item_count=900,
            predictions_per_item=23,
            token_head_count=3,
            test300_label_access_count=0,
            test300_span_access_count=0,
            label_access_count=600,
            label_access_roles=["TRAIN360", "CAL240"],
            fitted_heads_parameters_unchanged=data["fitted_heads_parameters_unchanged"],
            access_audit=data["audit"],
            source_references=work["sources"],
            item_payload_sha256=canonical_hash(data["predictions"]),
            token_payload_sha256=canonical_hash(data["token_predictions"]),
        ),
    )
    progress("hashed_seals_after fitted_heads.json predictions.json TEST300_access=0")
    return dict(refs, sealed_predictions_reference=full, prediction_seal_reference=sealed)


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    """Only complete owned checks can certify prospective prediction readiness."""
    return int(
        len(data.get("predictions", [])) == len(data.get("token_predictions", [])) == 900
        and all(len(r["arms"]) == 23 for r in data["predictions"])
        and len(data["token_heads"]) == 3
        and data["multialpha"]["passed"]
        and data["fitted_heads_parameters_unchanged"]
        and data["test300_label_access_count"] == data["test300_span_access_count"] == 0
        and len(checks) == len(REQUIRED)
        and {c["name"] for c in checks} == set(REQUIRED)
        and all(c["passed"] for c in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("missing") == coverage.get("excluded") == 0
    )


def claims(work: Json, data: Json, checks: list[Json], coverage: Json) -> Json:
    """Keep sealed readiness distinct from unopened held-out detection efficacy."""
    score = ready(data, checks, coverage)
    verdict = "positive" if score else "disqualified"
    policies = data["policies"]
    return dict(
        experiment_id=EXPERIMENT,
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        verdict_class=verdict,
        honest_verdict="complete_" + verdict + "_v844_wiki_prospective_static",
        wiki_static_predictions_ready_score=score,
        item_head_count=23,
        arm_count=23,
        token_head_count=3,
        primary_arm=PRIMARY,
        fitted_heads_parameters_unchanged=data["fitted_heads_parameters_unchanged"],
        test300_label_access_count=0,
        test300_span_access_count=0,
        test300_labels_accessed=False,
        label_access_count=600,
        span_access_count=600,
        label_access_roles=["TRAIN360", "CAL240"],
        cal240_touched_before_pure_cert=False,
        scientific_efficacy_measured=False,
        target_certificate_claimed=False,
        generated_tokens=0,
        pure_cal240_calibration_summary=dict(
            primary_arm=PRIMARY,
            primary_alpha=0.1,
            delta_primary=0.05,
            confirmatory_hypothesis_count=1,
            primary_delta_recycled=False,
            other_alphas_diagnostic_only=True,
            primary=policies[PRIMARY]["fst_cp"],
            primary_numerical_pass=policies[PRIMARY]["fst_cp"]["targets"]["0.1"]["certified"],
            arms={a: p["fst_cp"] for a, p in policies.items()},
            sampling_assumptions_established=False,
        ),
        calibration_lane_inventory=dict(
            lane_a=["SAFER", "SCoRE", "SCRC"],
            lane_b1=["Pure-CAL240 Primary-First FST-CP", "Multi-Alpha Monotonicity"],
            lane_b2=[
                "length-tertile HG-CRC",
                "DS-CP",
                "CSA",
                "CLIFT",
                "CiteGuard item/token/span BH/BY",
            ],
            lane_b3=["e-Closure"],
        ),
        multialpha_monotonicity_summary=data["multialpha"],
        token_calibration_summary={
            a: {
                k: p[k]
                for k in [
                    "null_context_count",
                    "faithful_cal_token_count",
                    "minimum_context_pvalue",
                    "discrete",
                ]
            }
            for a, p in data["token_policies"].items()
        },
        smoothed_ct_calibration_summary={
            a: {
                k: p[k]
                for k in [
                    "smoothed",
                    "discrete",
                    "citation",
                    "formula",
                    "randomization_seed",
                    "randomization",
                    "score_ordered_uniforms",
                    "test_token_count",
                    "test_window_count",
                    "assumptions",
                    "target_certificate_claimed",
                ]
            }
            for a, p in data["token_policies"].items()
        },
        transfer_source_experiments=SOURCES,
        transfer_arms={a: dict(source=d, source_arm=n) for a, (d, n) in TRANSFERS.items()},
        regime_vs_family_transfer_test=dict(
            regime="summ_localized_transfer",
            family="readme_localized_transfer",
            status="predictions sealed; TEST comparison unopened",
        ),
        length_tertile_fit_role="TRAIN360",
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
        methodology="Ten TRAIN360 CPU item heads, five context-disjoint OOF temperatures; 13 unchanged transfer heads from 12 retained authorities. Three frozen TRAIN360 token heads align character spans through UTF-8 bytes. All fitted transforms, temperatures and .15-.90 quantile cuts freeze before CAL240. Lane A simultaneous CP, betting and Hoeffding; Lane B1 primary-first FST-CP alpha=.10 delta=.05 n_min=29; .20/.40 diagnostics with nested acceptance. Lane B2 simultaneous length-tertile CP (HG-CRC adaptation), proximity DS-CP (not density ratios), predictable CSA bets, two-polarity confidence-lift CLIFT, 120-null CiteGuard item/token/window BH and BY sensitivity. Lane B3 marginal-loss e-closure, not conditional selective risk. Selected-cohort exchangeability and BH dependence assumptions are unestablished. Frozen cumulative prefix-energy drift is SHARS-inspired; lexical input matches and conditional predictability are a Yamada/Arase-inspired audit, not masked-encoder training. TOUCKAN learns bounded tanh inner branches and polynomial outer binary energy; no tractable moment claim. No generator load, inference, update, TEST annotations or TEST efficacy. Direct CLI and outside-checkout cold refit are the applicable artifact E2E checks.",
    )


def replay(path: Path) -> Json:
    """Refit numerical evidence so attacker-rehashed claims cannot verify themselves."""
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
                for k in ["heads", "choices", "policies", "frozen_parameters_sha256"]
            ),
            "head_drift",
        )
        tokens = read(value["token_heads_reference"])
        require(
            tokens["heads"] == data["token_heads"] and tokens["policies"] == data["token_policies"],
            "token_head_drift",
        )
        for key, field in [
            ("predictions", "full_prediction_reference"),
            ("token_predictions", "token_prediction_reference"),
        ]:
            require(read(value[field])["rows"] == data[key], "prediction_drift")
        audit = read(value["localization_audit_reference"])
        require(
            all(audit[k] == v for k, v in data["localization_audit"].items()),
            "localization_audit_drift",
        )
        sealed = read(value["prediction_seal_reference"])
        require(
            sealed["item_payload_sha256"] == canonical_hash(data["predictions"])
            and sealed["token_payload_sha256"] == canonical_hash(data["token_predictions"])
            and sealed["source_references"] == work["sources"]
            and sealed["access_audit"] == data["audit"]
            and sealed["test300_label_access_count"] == sealed["test300_span_access_count"] == 0
            and sealed["full_item_count"] == 900
            and sealed["predictions_per_item"] == 23,
            "seal_drift",
        )
        for field in [
            "fitted_heads_reference",
            "token_heads_reference",
            "full_prediction_reference",
            "token_prediction_reference",
            "localization_audit_reference",
        ]:
            require(sealed[field] == value[field], "seal_reference_drift")
        expected = claims(
            work, data, value["gate_check_summary"], value["owned_statement_coverage"]
        )
        require(
            type(value["experiment_id"]) is int
            and all(value.get(k) == v for k, v in expected.items())
            and value["health_run"]["affects_gate"] is False,
            "aggregate_drift",
        )
        require(
            type(value["random_seed"]) is int
            and value["random_seed"] == SEED
            and value["sealed_predictions_reference"] == value["full_prediction_reference"],
            "identity_or_prediction_reference_drift",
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
            boundary == value["duration_s"]
            and value["task_clock_reference"]["clock"] == "time.monotonic",
            "clock_drift",
        )
        for receipt in [
            value[k]
            for k in [
                "fitted_heads_reference",
                "token_heads_reference",
                "full_prediction_reference",
                "token_prediction_reference",
                "localization_audit_reference",
                "prediction_seal_reference",
            ]
        ]:
            side = read(receipt)
            require(
                all(
                    side[k] == value[k]
                    for k in [
                        "experiment_id",
                        "task_id",
                        "milestone",
                        "gate_policy",
                        "target_model",
                    ]
                )
                and all(
                    value["phase_timings_s"].get(k) == v for k, v in side["phase_timings_s"].items()
                ),
                "sidecar_provenance_drift",
            )
        return dict(
            passed=True,
            item_head_count=23,
            token_head_count=3,
            test300_label_access_count=0,
            test300_span_access_count=0,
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
    """Use a real outside-checkout refit and independent artifact checkers."""
    py = str(ROOT / ".venv/bin/python")
    jobs = [
        (
            "cold_replay",
            [
                "env",
                "--unset=PYTHONPATH",
                "--chdir=/tmp",
                py,
                "-u",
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
        result = command(name, argv, raw, 600 if name == "cold_replay" else 300)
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
    """Fit, seal, qualify, run bounded health once and atomically publish."""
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
            outcome = replay(args.verify)
            print(json.dumps(outcome), flush=True)
            return int(not outcome["passed"])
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
        health: Json = dict(ran=[], failed=[], timeouts=[], affects_gate=False)
        candidate = raw / "candidate.json"
        for stage in ["preflight", "qualified"]:
            publish(candidate, build(work, data, refs, checks, coverage, health, args.date, clock))
            checks[:] = [r for r in checks if r["name"] not in QA] + run_checks(
                candidate, raw / "qa" / stage, clock
            )
            mark(clock, "cold_replay" if stage == "preflight" else "artifact_gates")
        progress("health_run_before bounded_seconds=600")
        health = health_run(raw / "health")
        mark(clock, "health_run")
        progress("publication_before")
        mark(clock, "publication")
        value = build(work, data, refs, checks, coverage, health, args.date, clock)
        publish(args.output, value)
        progress(
            f"FINAL {value['honest_verdict']} heads=23 token_heads=3 TEST300_labels=0 TEST300_spans=0 coverage={coverage['percent_covered']}"
        )
        return int(not value["wiki_static_predictions_ready_score"])
    finally:
        stop.set()
        thread.join()
