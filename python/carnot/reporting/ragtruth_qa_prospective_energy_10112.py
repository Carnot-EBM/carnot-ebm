"""REQ-V851-STATIC-1: seal QA decisions before TEST annotation access.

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
import hashlib
import re
from scipy.optimize import minimize
from scipy.special import expit

from carnot.reporting.acl_prospective_energy_9987 import probability, raw_score
from carnot.reporting.codeagent_prospective_energy_10040 import (
    TOKEN_FEATURES as BASE_TOKEN_FEATURES,
    ebh,
    fdr_decisions,
)
from carnot.reporting.readme_prospective_energy_9907 import tail_p, token_labels, token_matrix
from carnot.reporting.ragtruth_qa_admission_10111 import (
    clock_state as clock_state,
    critical_tokens,
    read,
    verifier_check,
)
from carnot.reporting.current_work_receipt import canonical_hash, sha256_file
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
EXPERIMENT, TASK, MILESTONE = 10112, "exp10112-ragtruth-qa-prospective-energy", "2026.12.851"
NAME = "experiment_10112_v851_ragtruth_qa_prospective_energy"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v851_ragtruth_qa_prospective_energy_10112.py"
SPEC = "openspec/capabilities/v851-ragtruth-qa-prospective-energy-10112/spec.md"
OWNED = ["python/carnot/reporting/ragtruth_qa_prospective_energy_10112.py", CLI]
POLICY, SEED = "current_milestone_only_v1", 10112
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
    ragtruth_summary=10098,
    ragtruth_data2txt=10084,
    ai2science=10069,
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
CRITICAL_FIELDS = [
    "local_log_prob_drop",
    "entropy_surge",
    "topk_margin_collapse",
    "contrastive_energy_spike",
    "windowed_local_gradient_proxy",
    "critical_token_attribution",
]
RANK_FIELDS = [
    f"{mode}_rank_gap_{rank}_t" for mode in ["conditional", "unconditional"] for rank in range(1, 5)
]
TOKEN_FEATURES = {
    **BASE_TOKEN_FEATURES,
    "token_critical_attribution": CRITICAL_FIELDS,
    "token_rank_gap_attribution": RANK_FIELDS,
}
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
PINS = {
    "admission": (
        "results/experiment_10111_v851_ragtruth_qa_admission.json",
        "sha256:435c611c5b5126210522157b00a10a72e3f7c80668757b4e7cea63ac5dd04d33",
    ),
    "authority": (
        "results/experiment_10104_v851_ragtruth_qa_cohort_authority.json",
        "sha256:5d5e612c8f91308e5eab0645ef6491ec6fea48e612daca87d6ca3f8fdfcc2fc2",
    ),
    "contract": (
        "results/experiment_10103_v851_contract.json",
        "sha256:0414b7424c9247c9036d5718d9370b12f9f183fb46d182a549f28addeb19fc10",
    ),
}


def progress(phase: str) -> None:
    """Flush each phase so long calls stay visible."""
    print(f"[exp10112] phase={phase} timestamp={datetime.now(UTC).isoformat()}", flush=True)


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


def trace_rows(receipt: Json) -> list[Json]:
    """Read one authenticated pretty-JSON row at a time to bound peak memory."""
    path = Path(receipt["path"])
    require(
        not any(word in str(path.resolve()).lower() for word in ["label", "vault", "evaluator"]),
        "private_access_forbidden",
    )
    require(sha256_file(path) == receipt["sha256"], "evidence_hash_drift")
    fields = {
        "item_id",
        "source_id",
        "selection_order",
        "static_role",
        "answer_token_count",
        "context_sha256",
        "answer_byte_offsets",
        *[f for v in BASE_TOKEN_FEATURES.values() for f in v],
        "top1_top2_margin_cond_t",
    }
    rows = []
    buffer = []
    with path.open() as stream:
        for line in stream:
            if line == '  "rows": [\n':
                break
        for line in stream:
            if line == "  ],\n":
                break
            buffer.append(line)
            if line in ["    },\n", "    }\n"]:
                row = json.loads("".join(buffer).rstrip().rstrip(","))
                critical = critical_tokens(row)
                row.update({k: critical[k + "_t"] for k in CRITICAL_FIELDS})
                fields.update(CRITICAL_FIELDS)
                for mode in ["conditional", "unconditional"]:
                    gaps = np.asarray(row[mode + "_rank_gaps_t"])
                    require(
                        gaps.shape == (row["answer_token_count"], 4)
                        and np.isfinite(gaps).all()
                        and (gaps >= -1e-12).all(),
                        "rank_gap_trace_drift",
                    )
                    row.update(
                        {f"{mode}_rank_gap_{j + 1}_t": gaps[:, j].tolist() for j in range(4)}
                    )
                fields.update(RANK_FIELDS)
                rows.append({k: row[k] for k in fields})
                buffer = []
    require(len(rows) == 600 and not buffer, "trace_population_drift")
    return rows


def sidecar_publish(path: Path, payload: Json) -> None:
    """Give large evidence files a checksum without applying the primary size limit."""
    write(path, dict(payload, reproducibility_checksum=canonical_hash(payload)))


def population(rows: list[Json]) -> None:
    """Keep independent source documents in the sealed role order."""
    require(
        len(rows) == len({r["item_id"] for r in rows}) == len({r["source_id"] for r in rows}) == 600
        and [r["selection_order"] for r in rows] == list(range(600))
        and [r["static_role"] for r in rows]
        == ["TRAIN240"] * 240 + ["CAL180"] * 180 + ["TEST180"] * 180,
        "population_drift",
    )


def source(root: Path) -> Json:
    """Authenticate public views and retained selectors without following evaluator paths."""
    progress("input_authentication_before")
    refs = {k: dict(path=str(root / p), sha256=h) for k, (p, h) in PINS.items()}
    admitted, authority, contract = [read(refs[k]) for k in PINS]
    require(
        all(
            type(v["experiment_id"]) is int
            and v["experiment_id"] == n
            and v["milestone"] == MILESTONE
            for v, n in [(admitted, 10111), (authority, 10104), (contract, 10103)]
        ),
        "source_identity_drift",
    )
    require(
        admitted["ragtruth_qa_admission_ready_score"] == contract["contract_ready_score"] == 1
        and admitted["label_access_count"] == 0
        and authority["prior_exposure_overlap_count"] == 0
        and authority["evaluator_vault_unopened"] is True,
        "admission_not_ready",
    )
    refs.update(
        static=admitted["static_view_reference"],
        traces=admitted["token_view_reference"],
        roster=authority["public_roster_reference"],
        role_seal=authority["role_seal_reference"],
    )
    static, public, sealed = [read(refs[k]) for k in ["static", "roster", "role_seal"]]
    traces = dict(rows=trace_rows(refs["traces"]))
    require(
        sealed["public_roster_reference"] == refs["roster"]
        and sealed["roles_sealed_timestamp_ns"]
        == authority["roles_sealed_timestamp_ns"]
        < authority["label_materialization_timestamp_ns"],
        "role_seal_drift",
    )
    rows = [
        deepcopy(r)
        for role in ["TRAIN240", "CAL180", "TEST180"]
        for r in static["splits"][role]["rows"]
    ]
    population(rows)
    population(public["rows"])
    population(traces["rows"])
    cuts = np.quantile([r["answer_token_count"] for r in rows[:240]], [1 / 3, 2 / 3])
    for row, pub, trace in zip(rows, public["rows"], traces["rows"], strict=True):
        require(
            all(
                row[k] == pub[k] == trace[k]
                for k in [
                    "item_id",
                    "source_id",
                    "selection_order",
                    "static_role",
                    "answer_token_count",
                    "context_sha256",
                ]
            )
            and all(np.isfinite(v).all() for v in row["features"].values())
            and not any(k in row for k in ["label", "spans", "severity_tags"]),
            "alignment_drift",
        )
        row.update({k: pub[k] for k in ["source_row_id", "source_split", "answer", "context"]})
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
        traces=[
            {
                k: t[k]
                for k in {
                    "item_id",
                    "static_role",
                    "answer_byte_offsets",
                    *[f for v in TOKEN_FEATURES.values() for f in v],
                }
            }
            for t in traces["rows"]
        ],
        public=rows,
        sources=refs,
        frozen_heads=frozen,
        target_model=admitted["target_model"],
        vault=dict(response=authority["source_references"]["response"], authorized_rows=rows[:420]),
        evaluator_vault_reference=authority["evaluator_vault_reference"],
    )


def decode_record(line: bytes) -> Json:
    """Decode only records whose public source IDs have already passed authorization."""
    value: Json = json.loads(line)
    return value


def authorized_annotations(rows: list[Json], vault: Json) -> list[Json]:
    """Check each ID before JSON decoding so TEST labels and spans stay unopened."""
    require(
        bool(rows)
        and len({r["static_role"] for r in rows}) == 1
        and len({r["item_id"] for r in rows}) == len(rows)
        and all(
            (
                r["static_role"] == "TRAIN240"
                and 0 <= r["selection_order"] < 240
                or r["static_role"] == "CAL180"
                and 240 <= r["selection_order"] < 420
            )
            and r["source_split"] == "train"
            for r in rows
        ),
        "annotation_role_forbidden",
    )
    allowed = {r["item_id"]: r for r in vault["authorized_rows"]}
    require(all(r == allowed.get(r["item_id"]) for r in rows), "annotation_authorization")
    receipt = vault["response"]
    path = Path(receipt["path"])
    require(ref(path) == receipt, "annotation_source_hash_drift")
    requested = {r["source_row_id"]: r for r in rows}
    found = {}
    with path.open("rb") as stream:
        for line in stream:
            match = re.match(rb'\s*\{\s*"id"\s*:\s*"([0-9]+)"', line)
            require(match is not None, "annotation_id_schema")
            identifier = match[1].decode() if match is not None else ""
            if identifier not in requested:
                continue
            raw = decode_record(line)
            row = requested[identifier]
            spans = raw["labels"]
            require(
                raw["split"] == "train"
                and raw["response"] == row["answer"]
                and raw["source_id"] == row["source_id"]
                and identifier not in found,
                "annotation_identity_drift",
            )
            require(
                all(
                    s["label_type"].split()[0] in ["Evident", "Subtle"]
                    and 0 <= s["start"] < s["end"] <= len(row["answer"])
                    and s["text"] == row["answer"][s["start"] : s["end"]]
                    for s in spans
                ),
                "annotation_span_drift",
            )
            found[identifier] = dict(
                item_id=row["item_id"],
                label=int(bool(spans)),
                character_spans=spans,
                severity_tags=sorted({s["label_type"].split()[0] for s in spans}),
            )
    require(len(found) == len(rows), "annotation_population")
    return [found[r["source_row_id"]] for r in rows]


def severity_weights(gold: list[Json]) -> Any:
    """Use the highest source severity per answer so errors have a bounded cost."""
    require(
        all(
            (not g["label"] and not g["severity_tags"])
            or (
                g["label"] == 1
                and bool(g["severity_tags"])
                and set(g["severity_tags"]) <= {"Evident", "Subtle"}
            )
            for g in gold
        ),
        "invalid_severity",
    )
    return np.asarray(
        [0.0 if not g["label"] else 2.0 if "Evident" in g["severity_tags"] else 1.0 for g in gold]
    )


def train(arm: str, rows: list[Json], y: Any, primary: Json) -> Json:
    """Fit every transform on this TRAIN fold; paired CGM arms share the learner."""
    require(
        arm in TRAINED
        and bool(rows)
        and all(r["static_role"] == "TRAIN240" and r["selection_order"] < 240 for r in rows)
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
        fit_role="TRAIN240",
        fit_item_ids=[r["item_id"] for r in rows],
        training_support=len(rows),
        optimizer_success=True,
        optimizer_loss=float(result.fun),
        iterations=int(result.nit),
    )
    return head


def pure_fit(rows: list[Json], y: Any, frozen: Json, clock: Json) -> tuple[Json, Json]:
    """Choose temperatures and ordered candidate cuts using TRAIN240 alone."""
    require(
        len(rows) == 240 and all(r["static_role"] == "TRAIN240" for r in rows), "pure_train_only"
    )
    folds = np.empty(240, dtype=int)
    counts: dict[tuple[int, str], int] = {}
    for i, row in enumerate(rows):
        key = int(y[i]), row["answer_length_tertile"]
        counts[key] = counts.get(key, 0) + 1
        folds[i] = (counts[key] - 1) % 5
    oof = {a: np.empty(240) for a in TRAINED}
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
        head["calibration"] = dict(temperature=chosen, calibration_role="TRAIN240_OOF5")
        p = expit(oof[arm] / chosen)
        heads[arm] = head
        choices[arm] = dict(
            temperature=chosen,
            temperature_logloss=losses,
            oof_raw_logits=oof[arm].tolist(),
            threshold_sequence=np.unique(np.quantile(p, np.arange(4, 19) / 20)).tolist(),
        )
    progress("in_domain_fitting_after")
    progress("10_head_TRAIN240_fit_after")
    progress("18_authority_zero_shot_scoring_before")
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
        choice.update(folds=fold_rows, selection_role="TRAIN240 only", cal180_access=False)
    progress("18_authority_zero_shot_scoring_after heads=19")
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


def calibrate(p: Any, y: Any, cuts: list[float], all_p: Any, severity: Any = None) -> Json:
    """Freeze CAL-only risk lanes and retain each lane's loss scope."""
    p, y, all_p = np.asarray(p), np.asarray(y), np.asarray(all_p)
    require(
        p.shape == y.shape == (180,)
        and np.isfinite(p).all()
        and np.isin(y, [0, 1]).all()
        and ((p >= 0) & (p <= 1)).all()
        and bool(cuts)
        and cuts == sorted(set(cuts))
        and all(0 <= c <= 1 for c in cuts),
        "invalid_calibration",
    )
    n, delta, tau = 180, 0.05, 0.8
    severity = y.astype(float) if severity is None else np.asarray(severity)
    require(
        severity.shape == y.shape
        and np.isin(severity, [0, 1, 2]).all()
        and np.array_equal(severity > 0, y > 0),
        "invalid_severity",
    )
    epsilon = math.sqrt(math.log(2 / delta) / (2 * n))
    stage_cut = float(np.quantile(p, 0.8, method="higher"))
    stage = p <= stage_cut
    rate = float(stage.mean())
    lower = max(0.0, rate - epsilon)
    rng = np.random.default_rng(SEED)
    batches = rng.permutation(n).reshape(18, 10)
    bootstrap = rng.integers(0, 10, size=(18, 32, 10))
    weights = rng.dirichlet(np.ones(10), size=18)
    result: Json = {
        lane: dict(targets={}, calibration_role="CAL180", target_certificate_claimed=False)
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
        loss_range=[0, 2],
        severity_weights=dict(Evident=2.0, Subtle=1.0),
        severity_citation="https://arxiv.org/abs/2612.11636",
        dkw_half_width=epsilon,
        citation="https://arxiv.org/abs/2502.20285",
        risk_scope="Unconditional error with zero loss on abstention",
    )
    result["bbcrc"] = dict(
        batch_count=18,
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
            empirical_tail = tail_statistic(severity * accepted, tau)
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
                    upper=min(2.0, empirical_tail + 2 * epsilon / (1 - tau)),
                )
            )
            grids["bb_crc"].append(dict(base, upper=float((boot.sum() + 1) / 19)))
            grids["rbwa_crc"].append(dict(base, upper=float((weighted.sum() + 1) / 19)))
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
        conformal_rank=163,
        miscoverage=0.1,
        request_budget_fraction=0.2,
        evidence_acquired=False,
        threshold_source="Pure-CAL180 FST-CP alpha=0.1",
        citation="https://arxiv.org/abs/2606.16667",
        target_certificate_claimed=False,
    )
    positive = np.exp(4 * residual)
    pairs = positive[rng.permutation(n)].reshape(90, 2)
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
            disjoint_reference_pairs=90,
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
        threshold_source="TRAIN240 OOF or unchanged transfer TRAIN scores",
    )
    return result


def compcrc(p: Any, span: Any, y: Any, candidates: list[Json], all_p: Any, all_span: Any) -> Json:
    """Keep selection separate from stage checks so certification cannot choose its own policy."""
    p, span, y, all_p, all_span = map(np.asarray, (p, span, y, all_p, all_span))
    require(
        p.shape == span.shape == y.shape == (180,)
        and all_p.ndim == all_span.ndim == 1
        and all_p.shape == all_span.shape
        and all(
            np.isfinite(v).all() and ((v >= 0) & (v <= 1)).all() for v in [p, span, all_p, all_span]
        )
        and np.isin(y, [0, 1]).all()
        and bool(candidates)
        and all(0 <= c["item_cut"] <= 1 and 0 <= c["span_cut"] <= 1 for c in candidates),
        "invalid_compcrc_calibration",
    )
    progress("CompCRC_selection_before")
    targets = {}
    for alpha in ALPHAS:
        grid = []
        for candidate in candidates:
            first = p[:60] <= candidate["item_cut"]
            second = (~first) & (span[:60] <= candidate["span_cut"])
            correct_rate = float(np.mean((first | second) * (1 - y[:60])))
            cost = 1 + 0.25 * float(np.mean(~first))
            for share in [0.25, 0.5, 0.75]:
                grid.append(
                    dict(
                        **candidate,
                        budgets=[alpha * share, alpha * (1 - share)],
                        selection_correct_accept_rate=correct_rate,
                        selection_cost_proxy=cost,
                        cost_efficiency_index=cost / max(correct_rate, 1e-12),
                    )
                )
        chosen_index = min(range(len(grid)), key=lambda i: (grid[i]["cost_efficiency_index"], i))
        chosen = grid[chosen_index]
        chosen_sha256 = canonical_hash(chosen)
        first = p <= chosen["item_cut"]
        second = (~first) & (span <= chosen["span_cut"])
        require(not (first & second).any(), "compcrc_stage_overlap")
        stages = []
        for index, (mask, lo, hi) in enumerate([(first, 60, 120), (second, 120, 180)]):
            errors = int(np.sum(mask[lo:hi] * y[lo:hi]))
            corrected = (errors + 1) / 61
            stages.append(
                dict(
                    stage=index + 1,
                    name=["item", "span"][index],
                    support=60,
                    errors=errors,
                    empirical_risk=errors / 60,
                    corrected_risk=corrected,
                    local_budget=chosen["budgets"][index],
                    passed=bool(corrected <= chosen["budgets"][index]),
                    loss_scope="Accepted item error per full certification population",
                )
            )
        certified = all(s["passed"] for s in stages)
        item_accepts = (all_p <= chosen["item_cut"]) & certified
        span_accepts = (all_p > chosen["item_cut"]) & (all_span <= chosen["span_cut"]) & certified
        require(canonical_hash(chosen) == chosen_sha256, "compcrc_selection_changed")
        targets[str(alpha)] = dict(
            alpha=alpha,
            selected_candidate=chosen,
            selected_candidate_sha256=chosen_sha256,
            candidate_grid=grid,
            selected_index=chosen_index,
            stages=stages,
            certified=certified,
            summed_corrected_risk=sum(s["corrected_risk"] for s in stages),
            selection_stage_error_sum=int(np.sum(y[:60] * (first[:60] | second[:60]))),
            selection_additive_stage_error_sum=int(
                np.sum(y[:60] * first[:60]) + np.sum(y[:60] * second[:60])
            ),
            item_accepts=item_accepts.tolist(),
            span_accepts=span_accepts.tolist(),
            accepts=(item_accepts | span_accepts).tolist(),
        )
    progress("CompCRC_certification_after")
    return dict(
        citation="https://arxiv.org/abs/2611.11114",
        calibration_role="Pure-CAL180",
        candidate_source="TRAIN240 frozen scores",
        candidate_thresholds=candidates,
        selection_indices=list(range(60)),
        stage_certification_indices=[list(range(60, 120)), list(range(120, 180))],
        stage_count=2,
        stage_names=["item_acceptance", "unresolved_span_screen"],
        routing_rule="Stage one accepts low item risk. Stage two screens remaining answers by maximum token risk.",
        stage_loss_formula="Z1=y*I(item<=cut); Z2=y*I(item>cut)*I(span<=cut)",
        certification_formula="(errors+1)/(n_stage+1)<=local_budget",
        budget_shares=[0.25, 0.5, 0.75],
        invocation_cost_proxy=[1.0, 0.25],
        certification_failure_fallback="abstain",
        terminal_fallback="abstain",
        certification_can_reselect=False,
        target_certificate_claimed=False,
        sampling_assumptions_established=False,
        adaptation="Static item and span screening reuse one answer. No new generation or deployment guarantee is claimed.",
        targets=targets,
    )


def entropy_scores(p: Any) -> Any:
    """Use fixed binary entropy for the static judge proxy."""
    p = np.clip(np.asarray(p), 1e-15, 1 - 1e-15)
    return -(p * np.log(p) + (1 - p) * np.log1p(-p))


def selective_policies(p: Any, loss: Any, all_p: Any, cuts: list[float], errors: Any) -> Json:
    """Calibrate generalized risk e-values and the SCOPE linear loss."""
    p, loss, all_p, errors = map(np.asarray, (p, loss, all_p, errors))
    require(
        p.shape == loss.shape == errors.shape == (180,)
        and np.isfinite(p).all()
        and np.isfinite(loss).all()
        and ((loss >= 0) & (loss <= 1)).all()
        and np.isin(errors, [0, 1]).all(),
        "invalid_selective_calibration",
    )
    weight = np.exp(-4 * all_p)
    denominator = float(np.sum(loss * np.exp(-4 * p)))
    evalues = 181 * weight / (denominator + weight)
    score: Json = dict(
        citation="https://arxiv.org/abs/2603.24704",
        adaptation="Fixed positive weights use the risk-adjusted e-value construction in Section 4.1.",
        formula="(n+1)*g_test/(sum(loss_cal*g_cal)+g_test)",
        score_rule="g=exp(-4*p); fixed before CAL180",
        risk_scope="Selective normalized severity loss. Evident=1, Subtle=0.5, clean=0.",
        loss_range=[0, 1],
        calibration_role="CAL180",
        generalized_evalues=evalues.tolist(),
        calibration_weighted_loss_sum=denominator,
        targets={str(a): dict(test_ebh=ebh(evalues[420:].tolist(), a)) for a in ALPHAS},
        target_certificate_claimed=False,
        sampling_assumptions_established=False,
    )
    scope: Json = dict(
        citation="https://arxiv.org/abs/2602.13110",
        score_rule="Binary entropy of frozen item probability",
        risk_scope="Error of binary judge p>=0.5, conditional on accepted judgments",
        formula="sum(accepted*(judge_error-alpha))<=-1",
        adaptation="Static entropy proxy. No pairwise preference prompts were collected.",
        bidirectional_judge_run=False,
        calibration_role="CAL180",
        target_certificate_claimed=False,
        targets={},
    )
    uncertainty = entropy_scores(p)
    for alpha in ALPHAS:
        grid = []
        threshold = None
        for cut in cuts:
            accepted = uncertainty <= cut
            linear = float(np.sum(accepted * (errors - alpha)))
            grid.append(
                dict(threshold=cut, accepted_count=int(accepted.sum()), linearized_sum=linear)
            )
            if linear <= -1:
                threshold = cut
        scope["targets"][str(alpha)] = dict(threshold=threshold, grid=grid, fixed_sequence=False)
    return dict(score=score, scope=scope)


def caelum_scores(rows: list[Json], p: Any, weight: float) -> Any:
    """Use admitted two-context proxies because no clarification ensemble was run."""
    ale = np.asarray([r["features"]["caelum_aleatoric_proxy"][0] for r in rows])
    epi = np.asarray([r["features"]["caelum_epistemic_proxy"][0] for r in rows])
    match = np.asarray([r["features"]["caelum_matchability_proxy"][0] for r in rows])
    odds = np.asarray(p) * (1 + ale + weight * epi) / np.maximum(match, 1e-12)
    return odds / (1 + odds)


def conditional(rows: list[Json], p: Any, y: Any, choice: Json) -> Json:
    """Use fixed TRAIN length strata and simultaneous CAL bounds; no continuous CFC theorem is claimed."""
    groups = {}
    for name in ["short", "medium", "long"]:
        mask = np.asarray([r["answer_length_tertile"] == name for r in rows])
        grid = []
        n = int(mask.sum())
        penalty = math.sqrt(math.log(120) / (2 * max(1, n)))
        for cut in choice["cfc_thresholds"][name]:
            selected = mask & (p <= cut)
            count = int(selected.sum())
            errors = int(y[selected].sum())
            upper = cp_upper(errors, count, 0.05 / 3)
            grid.append(
                dict(
                    threshold=cut,
                    accepted_count=count,
                    errors=errors,
                    cp_upper=upper,
                    upper=min(1.0, upper + penalty) if upper is not None else 1.0,
                )
            )
        groups[name] = dict(support=n, stability_penalty=penalty, **prefix(grid, 0.1, "upper", 29))
    return dict(
        groups=groups,
        calibration_role="CAL180",
        citation="https://arxiv.org/abs/2603.27403",
        adaptation="Categorical feature quantiles with simultaneous CP and stability margin; not continuous fixed-point CFC-PAC",
        target_certificate_claimed=False,
    )


def token_fit(work: Json, gold: list[Json]) -> tuple[Json, list[Json]]:
    """True TRAIN spans supervise answer tokens; no CAL annotation enters fitting."""
    y = np.concatenate(
        [
            token_labels(r, t, g["character_spans"])
            for r, t, g in zip(work["public"][:240], work["traces"][:240], gold, strict=True)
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
        x = np.concatenate([token_matrix(t, fields) for t in work["traces"][:240]])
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
            fit_role="TRAIN240",
            training_context_count=240,
            training_token_count=len(y),
            positive_token_count=int(y.sum()),
            optimizer_success=True,
        )
        if arm == "token_critical_attribution":
            heads[arm].update(
                citation="https://arxiv.org/abs/2612.12952",
                adaptation="Token span classifier on admitted change proxies. No recurrent network, SHAP, or LIME runs.",
            )
        if arm == "token_rank_gap_attribution":
            heads[arm].update(
                citation="https://arxiv.org/abs/2612.12950",
                adaptation="Eight top-five adjacent rank gaps. Static linear token head; no recurrent or top-twenty study.",
                attribution_rule="Absolute standardized linear weights describe local sensitivity only.",
                absolute_standardized_weights=np.abs(result.x[1:]).tolist(),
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


def token_calibrate(predictions: list[Json], cy: Any) -> Json:
    """Context maxima preserve a 90-context null instead of treating tokens as iid."""
    policies = {}
    for arm in TOKEN_FEATURES:
        progress("token_calibration_before_" + arm)
        faithful = [
            r["arms"][arm]["probability"]
            for r, y in zip(predictions[240:420], cy, strict=True)
            if y == 0
        ]
        require(len(faithful) == 90, "faithful_null_population")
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
        test_rows = [r["arms"][arm] for r in predictions[420:]]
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
            null_context_count=90,
            faithful_cal_token_count=len(null),
            minimum_context_pvalue=1 / 91,
            null_context_maxima=maxima,
            faithful_token_null_sha256=canonical_hash(null.tolist()),
            **comparisons,
            betting_ebh=ebets,
            betting_evalues=dict(
                score_rule="exp(8*p); fixed before CAL180",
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
            calibration_role="CAL180 faithful answer tokens only",
            diagnostic_only=True,
            target_certificate_claimed=False,
            assumptions="Context exchangeability and joint null exchangeability conditional on alternatives unestablished; dependent windows and fixed pseudo-random seed do not establish the paper's randomized FDR guarantee; BY still needs valid marginal p-values",
        )
        progress("token_calibration_after_" + arm)
    return policies


def fit(work: Json, clock: Json) -> Json:
    """Freeze all TRAIN parameters before CAL decoding; score TEST without its gold."""
    rows = work["rows"]
    progress("fitting_before")
    gold = authorized_annotations(rows[:240], work["vault"])
    y = np.asarray([g["label"] for g in gold])
    heads, choices = pure_fit(rows[:240], y, work["frozen_heads"], clock)
    token_heads, token_predictions = token_fit(work, gold)
    for arm, head in heads.items():
        tp = probability(head, rows[:240])
        if arm in TRAINED:
            tp = expit(np.asarray(choices[arm]["oof_raw_logits"]) / choices[arm]["temperature"])
        choices[arm]["scope_thresholds"] = np.unique(
            np.quantile(entropy_scores(tp), np.arange(4, 19) / 20)
        ).tolist()
        choices[arm]["cfc_thresholds"] = {}
        for name in ["short", "medium", "long"]:
            mask = np.asarray([r["answer_length_tertile"] == name for r in rows[:240]])
            choices[arm]["cfc_thresholds"][name] = np.unique(
                np.quantile(tp[mask], np.arange(4, 19) / 20)
            ).tolist()
        losses = [
            float(np.mean((caelum_scores(rows[:240], tp, w) - y) ** 2))
            for w in [0.0, 0.5, 1.0, 2.0]
        ]
        weight = [0.0, 0.5, 1.0, 2.0][int(np.argmin(losses))]
        scores = caelum_scores(rows[:240], tp, weight)
        choices[arm]["caelum"] = dict(
            weight=weight,
            train_brier_grid=losses,
            lambda_selection_role="TRAIN240",
            threshold_sequence=np.unique(np.quantile(scores, np.arange(4, 19) / 20)).tolist(),
        )
    train_spans = np.asarray(
        [
            max(r["arms"]["token_rank_gap_attribution"]["probability"])
            for r in token_predictions[:240]
        ]
    )
    for arm, head in heads.items():
        train_p = probability(head, rows[:240])
        if arm in TRAINED:
            train_p = expit(
                np.asarray(choices[arm]["oof_raw_logits"]) / choices[arm]["temperature"]
            )
        choices[arm]["compcrc_candidates"] = [
            dict(
                item_cut=float(np.quantile(train_p, q)), span_cut=float(np.quantile(train_spans, q))
            )
            for q in [0.2, 0.4, 0.6, 0.8]
        ]
    frozen = canonical_hash(dict(heads=heads, token_heads=token_heads, choices=choices))
    audit = [
        dict(phase="TRAIN240", label_item_ids=[r["item_id"] for r in rows[:240]]),
        dict(phase="parameters_frozen", parameter_sha256=frozen, cal180_accessed=False),
    ]
    progress("fitting_after")
    progress("calibration_before")
    cg = authorized_annotations(rows[240:420], work["vault"])
    cy = np.asarray([g["label"] for g in cg])
    audit.append(dict(phase="CAL180", label_item_ids=[r["item_id"] for r in rows[240:420]]))
    severity = severity_weights(cg)
    predictions = [dict(item_id=r["item_id"], static_role=r["static_role"], arms={}) for r in rows]
    span_scores = np.asarray(
        [max(r["arms"]["token_rank_gap_attribution"]["probability"]) for r in token_predictions]
    )
    policies, diagnostics = {}, {}
    for arm, head in heads.items():
        progress("calibration_arm_before_" + arm)
        p = probability(head, rows)
        cp = p[240:420]
        policy = calibrate(cp, cy, choices[arm]["threshold_sequence"], p, severity)
        policy.update(
            selective_policies(
                cp, severity / 2, p, choices[arm]["scope_thresholds"], (cp >= 0.5) != cy
            )
        )
        policy["cfc_pac"] = conditional(rows[240:420], cp, cy, choices[arm])
        cc = choices[arm]["caelum"]
        scores = caelum_scores(rows, p, cc["weight"])
        lane = calibrate(scores[240:420], cy, cc["threshold_sequence"], scores)["fst_cp"]
        policy["caelum"] = dict(
            cc,
            calibration_role="CAL180",
            targets=lane["targets"],
            citation="https://arxiv.org/abs/2611.10738",
            adaptation="Matchability proxy and two-context entropy weighting; no semantic clusters or matchability labels",
            target_certificate_claimed=False,
        )
        progress("Pure_CAL180_CompCRC_before_" + arm)
        policy["compcrc"] = compcrc(
            cp, span_scores[240:420], cy, choices[arm]["compcrc_candidates"], p, span_scores
        )
        progress("Pure_CAL180_CompCRC_after_" + arm)
        policies[arm] = policy
        diagnostics[arm] = metrics(cy, cp)
        threshold = policy["fst_cp"]["targets"]["0.1"]["threshold"]
        actions = [
            a
            for lo, hi in [(0, 240), (240, 420), (420, 600)]
            for a in bcea_actions(p[lo:hi], threshold, policy["bcea"]["residual_quantile"])
        ]
        lanes = {k: policy[k] for k in ["fst_cp", "scrc_i", "ctrc"]}
        lanes.update({k: policy["bbcrc"][k] for k in ["bb_crc", "rbwa_crc"]})
        lanes["ecrc"] = policy["ecrc_and_slice"]["ecrc"]
        score_selected = set(policy["score"]["targets"]["0.1"]["test_ebh"]["rejected_indices"])
        for i, (r, score, action) in enumerate(zip(predictions, p, actions, strict=True)):
            accepts = {
                k: bool(
                    c["targets"]["0.1"]["threshold"] is not None
                    and score <= c["targets"]["0.1"]["threshold"]
                )
                for k, c in lanes.items()
            }
            cut = policy["cfc_pac"]["groups"][rows[i]["answer_length_tertile"]]["threshold"]
            accepts["cfc_pac"] = bool(cut is not None and score <= cut)
            cut = lane["targets"]["0.1"]["threshold"]
            accepts["caelum"] = bool(cut is not None and scores[i] <= cut)
            cut = policy["scope"]["targets"]["0.1"]["threshold"]
            accepts["scope"] = bool(cut is not None and entropy_scores(score) <= cut)
            accepts["compcrc"] = policy["compcrc"]["targets"]["0.1"]["accepts"][i]
            r["arms"][arm] = dict(
                probability=float(score),
                bcea=action,
                accepts=accepts,
                caelum_abstention_score=float(scores[i]),
                slice_evalue=policy["ecrc_and_slice"]["slice"]["marginal_evalues"][i],
                score_generalized_evalue=policy["score"]["generalized_evalues"][i],
                score_test_selected=(i - 420 in score_selected) if i >= 420 else None,
                scope_judge_label=int(score >= 0.5),
            )
        progress("calibration_arm_after_" + arm)
    token_policies = token_calibrate(token_predictions, cy)
    require(
        canonical_hash(dict(heads=heads, token_heads=token_heads, choices=choices)) == frozen,
        "calibration_changed_heads",
    )
    progress("calibration_after")
    return dict(
        heads=heads,
        choices=choices,
        policies=policies,
        predictions=predictions,
        diagnostics=diagnostics,
        token_heads=token_heads,
        token_predictions=token_predictions,
        token_policies=token_policies,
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
        evaluator_vault_unopened=True,
        generated_tokens=0,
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
                for k in [
                    "heads",
                    "token_heads",
                    "choices",
                    "policies",
                    "token_policies",
                    "audit",
                    "frozen_parameters_sha256",
                ]
            },
        ),
        (
            "full_prediction_reference",
            "predictions.json",
            dict(rows=data["predictions"], token_rows=data["token_predictions"]),
        ),
        (
            "static_predictions_reference",
            "sealed_test180_predictions.json",
            dict(rows=data["predictions"][420:], token_rows=data["token_predictions"][420:]),
        ),
        (
            "sealed_token_predictions_reference",
            "sealed_test180_token_predictions.json",
            dict(rows=data["token_predictions"][420:]),
        ),
        (
            "conformal_policy_manifest_reference",
            "conformal_policy_manifest.json",
            dict(policies=data["policies"], token_policies=data["token_policies"]),
        ),
    ]:
        sidecar_publish(raw / filename, dict(meta, **payload))
        refs[field] = ref(raw / filename)
    refs["sealed_test_predictions_reference"] = refs["static_predictions_reference"]
    publish(
        raw / "prediction_seal.json",
        dict(
            meta,
            **refs,
            source_references=work["sources"],
            evaluator_vault_reference=work["evaluator_vault_reference"],
            sealed_timestamp_ns=time.time_ns(),
            payload_sha256=canonical_hash(
                dict(rows=data["predictions"], token_rows=data["token_predictions"])
            ),
            fitted_parameters_sha256=data["frozen_parameters_sha256"],
            test_evaluation_performed=False,
        ),
    )
    refs["prediction_seal_reference"] = ref(raw / "prediction_seal.json")
    progress("seal_after TEST180_labels=0 evaluator_vault_opened=false")
    return refs


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    """Require every owned gate; repository health has no vote."""
    return int(
        len(data["predictions"]) == 600
        and len(data["heads"]) == 29
        and all(len(r["arms"]) == 29 for r in data["predictions"])
        and len(data["token_heads"]) == 5
        and len(data["token_predictions"]) == 600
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
    """Publish execution readiness while keeping unmeasured TEST efficacy explicit."""
    score = ready(data, checks, coverage)
    verdict = "positive" if score else "disqualified"
    return dict(
        envelope(work, clock),
        **refs,
        verdict_class=verdict,
        honest_verdict="complete_" + verdict + "_v851_ragtruth_qa_prospective_static",
        ragtruth_qa_static_predictions_ready_score=score,
        head_count=29,
        token_head_count=5,
        compcrc_calibration_summary={a: p["compcrc"] for a, p in data["policies"].items()},
        item_arm_count=29,
        token_arm_count=5,
        in_domain_head_count=10,
        transfer_head_count=19,
        transfer_authority_count=18,
        label_access_count=420,
        label_access_roles=["TRAIN240", "CAL180"],
        scientific_efficacy_measured=False,
        target_certificate_claimed=False,
        sampling_assumptions_established=False,
        primary_confirmatory_arm=PRIMARY,
        primary_alpha=0.1,
        primary_delta=0.05,
        secondary_targets_diagnostic_only=True,
        source_root=work["root"],
        source_references=work["sources"],
        code_references=[
            ref(ROOT / p)
            for p in [
                *OWNED,
                TEST,
                SPEC,
                "python/carnot/reporting/ai2science_prospective_energy_10069.py",
                "python/carnot/reporting/codeagent_prospective_energy_10040.py",
                "python/carnot/reporting/acl_prospective_energy_9987.py",
                "python/carnot/reporting/readme_prospective_energy_9907.py",
            ]
        ],
        run_date=date,
        duration_s=clock["boundary"],
        health_run=health,
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        rows=[
            dict(arm=a, calibration_role="CAL180", heldout_efficacy_evaluated=False, **v)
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
        methodology=(
            "Ten item heads use TRAIN240 OOF temperatures. Nineteen transfers stay unchanged across eighteen authorities. "
            "Five token heads learn UTF-8 span overlaps on TRAIN240. The critical head uses admitted token change proxies. "
            "Pure-CAL180 sets all risk cuts. Severity loss is 2 for Evident and 1 for Subtle. "
            "SCoRE uses fixed-weight generalized risk e-values and e-BH. SCOPE applies the minus-one judge loss correction. "
            "SCOPE uses static binary entropy. No bidirectional preference prompts were collected. "
            "CTRC integrates the upper tail with a range-2 DKW bound. CFC-PAC uses categorical CP and stability margins. "
            "CAELUM uses two-context proxies with a TRAIN-selected weight. It lacks semantic clusters and matchability labels. "
            "Span-FDR compares Betting e-BH, Smoothed-CT, and CiteGuard with faithful context maxima. "
            "The selected cohort does not establish exchangeability or unconditional FDR guarantees. "
            "SLICE reference reuse has no anytime guarantee. Hashed sidecars retain every policy. "
            "CompCRC selects on CAL60 and certifies each stage on separate CAL60 sets. "
            "It accepts items first, then screens unresolved answers with token score maxima. "
            "The static cascade runs no new model and claims no deployment guarantee. "
            "TEST180 efficacy is unmeasured. TEST180 labels and spans stay unopened."
        ),
    )


def replay(path: Path) -> Json:
    """Refit evidence so rehashed changes cannot validate themselves."""
    progress("cold_replay_before")
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        require(checksum == canonical_hash(value), "artifact_checksum_drift")
        require(all(ref(Path(v["path"])) == v for v in value["code_references"]), "code_drift")
        work = source(Path(value["source_root"]))
        require(value["source_references"] == work["sources"], "source_drift")
        data = fit(work, clock_state())
        fitted = read(value["fitted_heads_reference"])
        require(
            all(
                fitted[k] == data[k]
                for k in [
                    "heads",
                    "token_heads",
                    "choices",
                    "policies",
                    "token_policies",
                    "audit",
                    "frozen_parameters_sha256",
                ]
            ),
            "fitted_drift",
        )
        for field, start in [
            ("full_prediction_reference", 0),
            ("static_predictions_reference", 420),
        ]:
            require(
                read(value[field])["rows"] == data["predictions"][start:]
                and read(value[field])["token_rows"] == data["token_predictions"][start:],
                "prediction_drift",
            )
        sealed = read(value["prediction_seal_reference"])
        require(
            read(value["sealed_token_predictions_reference"])["rows"]
            == data["token_predictions"][420:]
            and read(value["conformal_policy_manifest_reference"])["policies"] == data["policies"]
            and read(value["conformal_policy_manifest_reference"])["token_policies"]
            == data["token_policies"],
            "manifest_drift",
        )
        fields = [
            "fitted_heads_reference",
            "full_prediction_reference",
            "static_predictions_reference",
            "sealed_token_predictions_reference",
            "conformal_policy_manifest_reference",
            "sealed_test_predictions_reference",
            "prediction_seal_reference",
        ]
        require(
            all(sealed[k] == value[k] for k in fields[:-1])
            and sealed["payload_sha256"]
            == canonical_hash(dict(rows=data["predictions"], token_rows=data["token_predictions"]))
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
            passed=True, item_arm_count=29, test_label_access_count=0, evaluator_vault_opened=False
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
        checks.append(command(name, argv, raw / "logs", 420))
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
    parser.add_argument("--date", default="20261211", choices=["20261211"])
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--verify", "--cold-replay", "--replay", type=Path)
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
                420,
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
        require(len(json.dumps(value).encode()) < 10_000_000, "primary_size_limit")
        publish(args.output, value)
        progress(
            f"FINAL {value['honest_verdict']} heads=29 tokens=5 TRAIN=240 CAL=180 TEST180_labels=0 evaluator_vault_opened=False coverage={coverage['percent_covered']}"
        )
        return int(not value["ragtruth_qa_static_predictions_ready_score"])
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
