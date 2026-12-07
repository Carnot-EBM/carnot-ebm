"""REQ-REPORT-9922: audit frozen tool-output predictions after one evaluator opening.

Document pairs provide uncertainty; token observations remain clustered by context.
Calibration policies stay frozen. Sealed taxonomy is retained without inference.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import UTC, datetime
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

from coverage import Coverage
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from carnot.reporting import summ_decision_audit_9896 as prior
from carnot.reporting import tool_prospective_energy_9920 as producer
from carnot.reporting.summ_prospective_energy_9894 import bh
from carnot.reporting.current_work_receipt import build_current_work_receipt, canonical_hash
from carnot.reporting.prospective_decision_audit_9801 import crc_phase, read, reference, require
from carnot.reporting.v828_contract import run, verifier_check
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9922_v837_tool_decision_audit"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v837_tool_decision_audit_9922.py"
OWNED = ["python/carnot/reporting/tool_decision_audit_9922.py", CLI]
POLICY, SEED, DRAWS = "current_milestone_only_v1", 9914, 10000
PRIMARY, CONTROL = prior.PRIMARY, prior.CONTROL
STATIC = producer.ARMS
ONLINE = [
    "frozen_readme_prior",
    "adaptive_localized_energy",
    "adaptive_scale_bias",
    "adaptive_kan_tsl_refit",
    "adaptive_kan_cl_refit",
    "legacy_1d_adaptive_kan_tsl",
    "adaptive_probability_length_rich",
]
SOURCES = ["readme", "summ", "gsmplus", "prmbench", "fever", "qa", "dialogue", "general"]
REQUIRED = prior.REQUIRED
PINS = {
    "results/experiment_9914_v837_tool_cohort_authority.json": "sha256:41c4e78298f94a126b471d696b6e736e48fe4c171985acc56cc16639e2963c1d",
    "results/experiment_9919_v837_tool_admission.json": "sha256:d3ca80e498d4b5c4c57b8f517bf56f8e1fd76a95e9ea8f31a0ef9f13e1c1ec3d",
    "results/experiment_9920_v837_tool_prospective_energy.json": "sha256:76a0c1af8605edb7c839d3e8c1c072b2d41873e206a3434928c1bb26da3ec7d9",
    "results/experiment_9921_v837_tool_shifted_self_learning.json": "sha256:874563d98a3fd8058516a9414707fe58e37beec7468a33001759db9d55101a84",
}
LABEL_PIN = "sha256:3eb0f3cfbac78bcd3f7ec0ab230d3a1723b900cf75ae41204a2dc7950a00ee77"
CATEGORIES = ["contradiction", "fabricated_reference", "unsupported_addition"]
SUBCATEGORIES = ["claim", "value", "identifier", "section", "behavior", "numerical"]
TOOL_TYPES = ["python", "grep", "test_output", "read_file", "git_log", "coverage", "lint_output"]
metrics, compact_json = prior.metrics, prior.compact_json
token_labels = producer.token_labels


def progress(message: str) -> None:
    """Flush phase boundaries and computation heartbeats for the operator."""
    print(f"[exp9922] {message}", flush=True)


def authenticate(root: Path) -> Json:
    """Authenticate both prediction producers without reading evaluator bytes."""
    progress("authentication_before labels_closed")
    refs = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    cohort, admission, static, online = [read(r) for r in refs]
    for obj, number, key in zip(
        [cohort, admission, static, online],
        [9914, 9919, 9920, 9921],
        [
            "tool_cohort_authority_ready_score",
            "tool_admission_ready_score",
            "tool_static_predictions_ready_score",
            "tool_online_predictions_ready_score",
        ],
        strict=True,
    ):
        require(
            type(obj["experiment_id"]) is int
            and obj["experiment_id"] == number
            and obj["milestone"] == "2026.12.837"
            and obj[key] == 1,
            "upstream_identity",
        )
    label_ref = cohort["evaluator_labels_reference"]
    require(
        label_ref["sha256"] == LABEL_PIN and static["evaluator_labels_reference"] == label_ref,
        "evaluator_reference",
    )
    require(
        cohort["evaluator_labels_unopened"]
        and admission["label_access_count"] == 0
        and admission["evaluator_vault_opened"] is False,
        "upstream_exposure",
    )
    for obj in [static, online]:
        require(
            obj["test300_label_access_count"] == 0 and obj["test300_labels_accessed"] is False,
            "producer_exposure",
        )
    require(
        static["test300_span_access_count"] == 0
        and static["cal240_touched_before_pure_cert"] is False,
        "span_or_cal_exposure",
    )
    protocol = read(cohort["protocol_reference"])
    require(
        protocol["item_replication"]["bootstrap"]
        == dict(draws=10000, paired=True, seed=9901, unit="unique context")
        and protocol["primary"] == PRIMARY
        and protocol["comparator"] == CONTROL,
        "protocol_drift",
    )
    fst = protocol["pure_cal240"]["fst_cp"]
    require(
        fst["n_min"] == 29
        and fst["delta_primary"] == 0.05
        and fst["q_start"] == 0.15
        and fst["primary_alpha"] == 0.1,
        "fst_protocol",
    )
    role = read(cohort["role_seal_reference"])
    require(
        role["protocol_reference"] == cohort["protocol_reference"]
        and role["public_roster_reference"] == cohort["public_roster_reference"]
        and role["roles_sealed_timestamp_ns"] < cohort["label_materialization_timestamp_ns"],
        "role_seal_order",
    )
    roster = read(cohort["public_roster_reference"])["rows"]
    test = [r for r in roster if r["static_role"] == "TEST300"]
    wanted = {r["item_id"] for r in test}
    require(
        len(roster) == len({r["context_sha256"] for r in roster}) == 900
        and len(test) == len(wanted) == 300
        and all(r["source_split"] == "train" for r in test),
        "roster_support",
    )
    ss, ts, osr = [
        read(r)
        for r in [
            static["prediction_seal_reference"],
            static["token_prediction_seal_reference"],
            online["online_prediction_seal_reference"],
        ]
    ]
    full, tokens, heads = [
        read(static[k])
        for k in [
            "full_prediction_reference",
            "token_prediction_reference",
            "fitted_heads_reference",
        ]
    ]
    for seal, key, payload in [
        (ss, "full_prediction_reference", full),
        (ts, "token_prediction_reference", tokens),
    ]:
        require(
            seal[key] == static[key]
            and seal["fitted_heads_reference"] == static["fitted_heads_reference"]
            and payload["fitted_heads_reference"] == seal["fitted_heads_reference"]
            and seal["payload_sha256"] == canonical_hash(payload["rows"])
            and seal["test300_label_access_count"] == seal["test300_span_access_count"] == 0
            and seal["full_item_count"] == len(payload["rows"]) == 900,
            "prediction_seal",
        )
    require(ss["predictions_per_item"] == 17 and ts["token_head_count"] == 4, "arm_count")
    require(
        ss["source_references"] == static["source_references"]
        and ss["source_references"]["authority"] == refs[0]
        and ss["source_references"]["admission"] == refs[1],
        "source_link",
    )
    online_payload = read(osr["prediction_reference"])
    require(
        osr["prediction_reference"] == online["online_prediction_reference"]
        and osr["heads_reference"] == online["fitted_online_heads_reference"]
        and online_payload["rows"] == osr["rows"]
        and osr["test300_label_access_count"] == 0
        and osr["test300_labels_accessed"] is False,
        "online_seal",
    )
    for obj in [ss, static]:
        for event in obj["access_audit"]:
            require(not wanted.intersection(event.get("label_item_ids", [])), "test_exposure")
    for obj in [cohort, admission, static, online]:
        for key in [
            "protocol_reference",
            "public_roster_reference",
            "role_seal_reference",
            "full_prediction_reference",
            "token_prediction_reference",
            "fitted_heads_reference",
            "prediction_seal_reference",
            "token_prediction_seal_reference",
            "online_prediction_seal_reference",
            "static_view_reference",
            "token_traces_admitted_reference",
        ]:
            if key in obj:
                refs.append(obj[key])
    refs += [osr["prediction_reference"], osr["heads_reference"], *osr["checkpoint_references"]]
    for obj in [admission, static, online]:
        rr = obj["source_references"]
        refs += list(rr.values()) if isinstance(rr, dict) else rr
    unique = {r["path"]: r for r in refs}
    for ref in unique.values():
        require(
            Path(ref["path"]).resolve() != Path(label_ref["path"]).resolve(),
            "evaluator_in_authentication",
        )
        read(ref)
    work = dict(
        test_rows=test,
        static_rows=[r for r in full["rows"] if r["item_id"] in wanted],
        token_rows=[r for r in tokens["rows"] if r["item_id"] in wanted],
        online_rows=osr["rows"],
        feature_rows=read(admission["static_view_reference"])["splits"]["TEST300"],
        heads=heads,
        protocol=protocol,
        source_references=list(unique.values()),
        label_reference=label_ref,
        seals_authenticated=True,
        labels_opened=False,
        opening_marker=str(root / "results/raw" / NAME / "one_shot_opening.json"),
        target_model=dict(
            static["target_model"], inference_invoked=False, inference_weights_loaded=False
        ),
    )
    panels(work)
    work["authentication_monotonic_ns"] = time.monotonic_ns()
    progress("authentication_after labels_still_closed")
    return work


def open_labels(work: Json) -> Json:
    """Persist an exclusive receipt before the sole authenticated evaluator read."""
    require(work["seals_authenticated"] is True, "seal_authentication_required")
    marker = Path(work["opening_marker"])
    require(not work["labels_opened"] and not marker.exists(), "labels_already_opened")
    marker.parent.mkdir(parents=True, exist_ok=True)
    opened = time.monotonic_ns()
    require(work["authentication_monotonic_ns"] < opened, "opening_order")
    receipt = dict(
        authentication_monotonic_ns=work["authentication_monotonic_ns"],
        label_open_monotonic_ns=opened,
        sources=work["source_references"],
        test300_label_open_count=1,
        owner_pid=os.getpid(),
        gate_policy=POLICY,
        runner_identity=dict(cli=CLI, pid=os.getpid()),
    )
    with marker.open("x") as stream:
        json.dump(receipt, stream)
        stream.flush()
        os.fsync(stream.fileno())
    work.update(labels_opened=True, label_open_monotonic_ns=opened)
    progress("one_shot_label_open_before")
    vault = read(work["label_reference"])
    wanted = {r["item_id"] for r in work["test_rows"]}
    selected = [r for r in vault["rows"] if r["item_id"] in wanted]
    labels = {r["item_id"]: {k: v for k, v in r.items() if k != "item_id"} for r in selected}
    require(
        len(selected) == len(labels) == 300
        and set(labels) == wanted
        and all(
            type(v["label"]) is int
            and v["label"] in (0, 1)
            and bool(v["character_spans"]) == bool(v["label"])
            for v in labels.values()
        ),
        "label_support",
    )
    validate_taxonomy(labels)
    retained = marker.parent / "opened_test_labels.json"
    compact_json(
        retained,
        dict(labels=labels, evaluator_reference=work["label_reference"], gate_policy=POLICY),
    )
    work.update(
        opened_labels_reference=reference(retained), opening_receipt_reference=reference(marker)
    )
    progress("one_shot_label_open_after count=1")
    return labels


def restore_labels(work: Json, value: Json) -> Json:
    """Recover retained scalars without opening the evaluator after a crash."""
    receipt, retained = (
        read(value["opening_receipt_reference"]),
        read(value["opened_labels_reference"]),
    )
    require(
        receipt["sources"] == work["source_references"]
        and receipt["test300_label_open_count"] == 1
        and receipt["authentication_monotonic_ns"] < receipt["label_open_monotonic_ns"],
        "opening_drift",
    )
    require(retained["evaluator_reference"] == work["label_reference"], "evaluator_link_drift")
    work.update(
        authentication_monotonic_ns=receipt["authentication_monotonic_ns"],
        label_open_monotonic_ns=receipt["label_open_monotonic_ns"],
        labels_opened=True,
        opened_labels_reference=value["opened_labels_reference"],
        opening_receipt_reference=value["opening_receipt_reference"],
    )
    labels: Json = retained["labels"]
    return labels


def panels(work: Json) -> tuple[Json, Json]:
    """Keep the exact roster order across every static and shifted learner arm."""
    wanted = [r["item_id"] for r in work["test_rows"]]
    lookups = {}
    for group in ["static_rows", "token_rows", "feature_rows"]:
        rows = work[group]
        lookup = {r["item_id"]: r for r in rows}
        require(
            len(rows) == len(lookup) == len(wanted) == 300 and set(lookup) == set(wanted),
            "panel_support",
        )
        lookups[group] = lookup
    static = {a: [lookups["static_rows"][i]["arms"][a] for i in wanted] for a in STATIC}
    require(
        all(
            set(r["arms"]) == set(STATIC) and r["static_role"] == "TEST300"
            for r in work["static_rows"]
        ),
        "static_support",
    )
    require(
        len(work["online_rows"]) == 2100 and {r["arm"] for r in work["online_rows"]} == set(ONLINE),
        "online_support",
    )
    online = {}
    for arm in ONLINE:
        rows = [r for r in work["online_rows"] if r["arm"] == arm]
        lookup = {r["item_id"]: r for r in rows}
        require(
            len(rows) == len(lookup) == 300
            and set(lookup) == set(wanted)
            and all(r["role"] == "TEST300" and r["block"] == 12 for r in rows),
            "online_arm_support",
        )
        online[arm] = [
            dict(probability=lookup[i]["p_error"], decision=lookup[i]["decision"]) for i in wanted
        ]
    require(
        all(
            type(v["probability"]) in (int, float)
            and math.isfinite(v["probability"])
            and 0 <= v["probability"] <= 1
            for panel in [static, online]
            for values in panel.values()
            for v in values
        ),
        "prediction_support",
    )
    for row in work["token_rows"]:
        n = len(row["answer_byte_offsets"])
        require(
            set(row["arms"]) == set(producer.TOKEN_FEATURES)
            and n > 0
            and all(
                len(v["probability"]) == len(v["pvalues"]) == n
                and np.isfinite(v["probability"]).all()
                and np.isfinite(v["pvalues"]).all()
                and all(0 <= p <= 1 for p in v["probability"] + v["pvalues"])
                for v in row["arms"].values()
            ),
            "token_prediction_support",
        )
    return static, online


def bootstrap_indices(y: Any, draws: int) -> Any:
    """Share the frozen seed stream across every independent-document contrast."""
    y = np.asarray(y)
    require(y.ndim == 1 and set(y) == {0, 1} and draws > 0, "bootstrap_class_support")
    rng = np.random.default_rng(SEED)
    result = rng.integers(len(y), size=(draws, len(y)))
    bad = np.where(np.ptp(y[result], axis=1) == 0)[0]
    while len(bad):
        result[bad] = rng.integers(len(y), size=(len(bad), len(y)))
        bad = bad[np.ptp(y[result[bad]], axis=1) == 0]
    return result


def bootstrap_distribution(p: Any, y: Any, ids: Any) -> Json:
    """Compute each arm once, with tie-correct AUROC and regular heartbeats."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    require(p.shape == y.shape and y.ndim == 1, "bootstrap_support")
    auc, brier = [], []
    for start in range(0, len(ids), 1000):
        ix = ids[start : start + 1000]
        yy, pp = y[ix], p[ix]
        n1 = yy.sum(1)
        auc.extend(
            (
                (np.sum(rankdata(pp, axis=1) * yy, axis=1) - n1 * (n1 + 1) / 2)
                / (n1 * (yy.shape[1] - n1))
            ).tolist()
        )
        brier.extend(np.mean((pp - yy) ** 2, axis=1).tolist())
        progress(f"paired_bootstrap {min(start + 1000, len(ids))}/{len(ids)}")
    return dict(auroc=np.asarray(auc), brier=np.asarray(brier))


def contrast(t: str, c: str, bt: Json, bc: Json, mt: Json, mc: Json, checksum: str) -> Json:
    """Positive paired effects favor treatment for both AUROC and Brier."""
    out: Json = dict(
        treatment=t,
        control=c,
        draws=len(bt["auroc"]),
        seed=SEED,
        replacement=True,
        quantile_method="linear",
        sampling_unit="unique TEST300 context (exchangeability unestablished)",
        direction="positive favors treatment",
        shared_draws_checksum=checksum,
    )
    for key in ("auroc", "brier"):
        sign = 1 if key == "auroc" else -1
        lo, hi = np.quantile(sign * (bt[key] - bc[key]), [0.025, 0.975], method="linear")
        out[key] = dict(
            point=sign * (mt[key] - mc[key]),
            lower=float(lo),
            upper=float(hi),
            ci95=[float(lo), float(hi)],
        )
    return out


def mask_summary(mask: Any, y: Any, ids: Any) -> Json:
    """Keep empty conditional risk undefined and marginal loss explicitly named."""
    mask = np.asarray(mask, dtype=bool)
    n = int(mask.sum())
    counts, errors = mask[ids].sum(1), (mask * y)[ids].sum(1)
    valid = counts > 0
    return dict(
        accepted_count=n,
        accepted_error_count=int(y[mask].sum()),
        accepted_coverage=n / len(y),
        accepted_error=float(y[mask].mean()) if n else "undefined_no_accepted_items",
        expected_wrong_submission_loss=float(np.mean(mask * y)),
        accepted_coverage_ci95=np.quantile(counts / len(y), [0.025, 0.975]).tolist(),
        wrong_submission_loss_ci95=np.quantile(errors / len(y), [0.025, 0.975]).tolist(),
        accepted_error_ci95_nonempty_draws=np.quantile(
            errors[valid] / counts[valid], [0.025, 0.975]
        ).tolist()
        if valid.any()
        else "undefined_no_accepted_draws",
        empty_bootstrap_draws=int((~valid).sum()),
    )


def scientific_scores(fair: Json, online: list[Json]) -> Json:
    """Apply strict prespecified endpoints; distinguish replication from a single gain."""
    gain = (fair["auroc"]["lower"] > 0 and fair["brier"]["upper"] >= 0) or (
        fair["brier"]["lower"] > 0 and fair["auroc"]["upper"] >= 0
    )
    learning = any(
        c["treatment"] in ["adaptive_localized_energy", "adaptive_kan_cl_refit"]
        and c["control"] == "adaptive_probability_length_rich"
        and any(c[m]["lower"] > 0 for m in ["auroc", "brier"])
        for c in online
    )
    return dict(
        prospective_energy_increment_score=int(gain),
        independent_generalization_score=int(all(fair[m]["lower"] > 0 for m in ["auroc", "brier"])),
        shifted_learning_signal_score=int(learning),
    )


def discovery_summary(pvalues: Any, truth: Any, q: float) -> Json:
    """Measure actual discoveries and false discovery proportion, not acceptance risk."""
    family = bh(pvalues, q)
    selected = np.asarray(family["accepted"], dtype=bool)
    gold = np.asarray(truth, dtype=bool)
    require(selected.shape == gold.shape, "discovery_support")
    n, false = int(selected.sum()), int((selected & ~gold).sum())
    return dict(
        family_size=len(gold),
        discovery_count=n,
        false_discovery_count=false,
        empirical_fdp=false / max(1, n),
        q=q,
        threshold=family["threshold"],
        guarantee_established=False,
    )


def certification(work: Json, y: Any, ids: Any) -> Json:
    """Apply sealed CAL240 policies without selecting any cut from TEST300."""
    progress("certification_before frozen_CAL240")
    static, _ = panels(work)
    policies = work["heads"]["policies"]
    out: Json = {
        key: dict(arms={}, target_certificate_claimed=False)
        for key in [
            "pure_cal240_primary_first_fst_cp_test300",
            "pure_cal240_cfc_pac_test300",
            "pure_cal240_citeguard_fdr_test300",
            "pure_cal240_eclosure_test300",
            "lane_a_certification_test300",
        ]
    }
    for arm, values in static.items():
        p = np.asarray([v["probability"] for v in values])
        policy = policies[arm]
        fst: Json = {}
        eclosure: Json = {}
        lanes: Json = {}
        for alpha in ["0.1", "0.2", "0.4"]:
            for key, target in [("fst_cp", fst), ("eclosure", eclosure)]:
                cell = policy[key]["targets"][alpha]
                cut = cell["threshold"]
                mask = p <= cut if cut is not None else np.zeros(len(y), dtype=bool)
                target[alpha] = dict(
                    mask_summary(mask, y, ids),
                    calibration_certified=cell["certified"],
                    threshold=cut,
                    sealed_calibration={k: v for k, v in cell.items() if k != "states"},
                )
                if key == "fst_cp":
                    require(
                        [bool(v["fst_cp_accept"][alpha]) for v in values] == mask.tolist(),
                        "fst_mask_drift",
                    )
        for method in ["SAFER_clopper_pearson", "SCoRE_betting_evalues", "SCRC_hoeffding"]:
            lanes[method] = {}
            for alpha, cell in policy["lane_a"][method]["targets"].items():
                cut = cell["threshold"]
                mask = p <= cut if cut is not None else np.zeros(len(y), dtype=bool)
                lanes[method][alpha] = dict(mask_summary(mask, y, ids), sealed_calibration=cell)
        groups = policy["cfc_pac"]["groups"]
        mask = np.asarray(
            [
                groups[r["answer_length_tertile"]]["certified"]
                and v["probability"] <= groups[r["answer_length_tertile"]]["threshold"]
                for r, v in zip(work["test_rows"], values, strict=True)
            ]
        )
        cfc = dict(mask_summary(mask, y, ids), groups={})
        for group in ["short", "medium", "long"]:
            ix = np.asarray(
                [i for i, r in enumerate(work["test_rows"]) if r["answer_length_tertile"] == group]
            )
            cfc["groups"][group] = dict(
                mask_summary(mask[ix], y[ix], ids[:, : len(ix)] % len(ix)),
                sealed_calibration=groups[group],
            )
        pv = [v["citeguard_pvalue"] for v in values]
        fdr = dict(
            bh=discovery_summary(pv, y, 0.05),
            by=discovery_summary(pv, y, 0.05 / float(np.sum(1 / np.arange(1, 301)))),
        )
        for name, value in zip(out, [fst, cfc, fdr, eclosure, lanes], strict=True):
            out[name]["arms"][arm] = value
    pp = policies[PRIMARY]["fst_cp"]
    require(
        pp["delta"] == 0.05
        and pp["q_start"] == 0.15
        and pp["targets"]["0.1"]["n_min"] == 29
        and pp["cal240_access_for_sequence"] is False,
        "primary_policy_drift",
    )
    cell = out["pure_cal240_primary_first_fst_cp_test300"]["arms"][PRIMARY]["0.1"]
    out["pure_cal_primary_fst_certified_alpha01_score"] = int(
        cell["calibration_certified"]
        and cell["accepted_count"] > 0
        and cell["accepted_error"] <= 0.1
    )
    out["pure_cal240_primary_first_fst_cp_test300"].update(
        primary_arm=PRIMARY,
        n_min=29,
        delta_primary=0.05,
        q_start=0.15,
        primary_alpha=0.1,
        scope="Conditional accepted risk, binomial and exchangeability assumptions unestablished",
    )
    out["pure_cal240_eclosure_test300"]["scope"] = (
        "Marginal expected wrong-submission loss; no conditional accepted-risk certificate"
    )
    out["lane_a_certification_test300"]["scope"] = policy["lane_a"]["scope"]
    out["pure_cal240_dscp_test300"] = dscp_evaluation(work, y, ids)
    progress("certification_after no_TEST_tuning")
    return out


def token_statistics(p: Any, y: Any, windows: list[Json]) -> Json:
    """Score fixed windows with stable answer-order ties and coverage on gold tokens."""
    p, y = np.asarray(p), np.asarray(y, dtype=int)
    result = dict(token_auroc=metrics(p, y, ["abstain"] * len(y))["auroc"])
    wy = np.asarray([bool(y[w["start"] : w["end"]].any()) for w in windows], dtype=int)
    wp = np.asarray([w["score"] for w in windows])
    result["span_auroc"] = metrics(wp, wy, ["abstain"] * len(wy))["auroc"]
    order = np.argsort(-wp, kind="stable")
    for k in [1, 3, 5, 10]:
        selected = order[:k]
        mask = np.zeros(len(y), dtype=bool)
        for i in selected:
            mask[windows[i]["start"] : windows[i]["end"]] = True
        tp = int(y[mask].sum())
        result[f"top_{k}_span_precision"] = float(wy[selected].mean())
        result[f"top_{k}_span_coverage_f1"] = 2 * tp / max(1, int(mask.sum() + y.sum()))
    return result


def localization(work: Json, labels: Json) -> Json:
    """Bootstrap contexts, preserving dependence among every answer's gold tokens."""
    progress("token_span_bootstrap_before")
    lookup = {r["item_id"]: r for r in work["token_rows"]}
    keys = list(producer.TOKEN_FEATURES)
    per_item: list[Json] = []
    all_y: list[int] = []
    all_wy: list[int] = []
    all_p: Json = {}
    all_wp: Json = {}
    all_pv: Json = {}
    all_wpv: Json = {}
    pooled_windows: Json = {k: [] for k in keys}
    document_families: Json = {k: [] for k in keys}
    for key in keys:
        all_p[key], all_wp[key], all_pv[key], all_wpv[key] = [], [], [], []
    for i, row in enumerate(work["test_rows"]):
        item = row["item_id"]
        trace = lookup[item]
        truth = token_labels(row, trace, labels[item]["character_spans"]).astype(int)
        all_y.extend(truth.tolist())
        cells = {}
        for arm in keys:
            values = trace["arms"][arm]
            null = work["heads"]["token_policies"][arm]["null_context_maxima"]
            require(
                values["pvalues"] == producer.tail_p(null, values["probability"]),
                "token_pvalue_drift",
            )
            windows = values["windows"]
            require(
                all(
                    w["start"] == j * 8
                    and w["end"] == min((j + 1) * 8, len(truth))
                    and w["score"] == float(np.mean(values["probability"][w["start"] : w["end"]]))
                    for j, w in enumerate(windows)
                ),
                "window_drift",
            )
            require(
                [w["pvalue"] for w in windows]
                == producer.tail_p(null, [w["score"] for w in windows]),
                "window_pvalue_drift",
            )
            wy = [int(truth[w["start"] : w["end"]].any()) for w in windows]
            pooled_windows[arm].extend(windows)
            document_families[arm].append(dict(item_id=item, **window_discoveries(windows, wy)))
            cells[arm] = token_statistics(values["probability"], truth, windows)
            all_p[arm].extend(values["probability"])
            all_wp[arm].extend(w["score"] for w in windows)
            all_pv[arm].extend(values["pvalues"])
            all_wpv[arm].extend(w["pvalue"] for w in windows)
        all_wy.extend(int(truth[w["start"] : w["end"]].any()) for w in windows)
        if labels[item]["label"]:
            per_item.append(
                dict(
                    item_id=item,
                    positive_token_count=int(truth.sum()),
                    token_count=len(truth),
                    arms=cells,
                )
            )
        if i % 50 == 0:
            progress(f"token_span_items {i}/300")
    require(len(per_item) == 150, "hallucination_support")
    ix = np.random.default_rng(SEED).integers(150, size=(DRAWS, 150))
    checksum = canonical_hash(ix.tolist())
    treatment = "token_contrastive_energy_temporal"
    contrasts: Json = {}
    summaries: Json = {}
    for control in [k for k in keys if k != treatment]:
        cells = {}
        for metric in per_item[0]["arms"][treatment]:
            valid = np.asarray(
                [
                    isinstance(r["arms"][treatment][metric], (int, float))
                    and isinstance(r["arms"][control][metric], (int, float))
                    for r in per_item
                ],
                dtype=bool,
            )
            diff = np.asarray(
                [
                    r["arms"][treatment][metric] - r["arms"][control][metric] if v else 0.0
                    for r, v in zip(per_item, valid, strict=True)
                ]
            )
            counts = valid[ix].sum(1)
            ok = counts > 0
            estimates = diff[ix].sum(1)[ok] / counts[ok]
            bounds = np.quantile(estimates, [0.025, 0.975]).tolist() if len(estimates) else None
            cells[metric] = dict(
                point=float(diff.sum() / valid.sum()) if valid.any() else None,
                ci95=bounds,
                lower=bounds[0] if bounds else None,
                upper=bounds[1] if bounds else None,
                eligible_item_count=int(valid.sum()),
                single_class_omissions=int((~valid).sum()),
                empty_bootstrap_draws=int((~ok).sum()),
                draws=DRAWS,
                seed=SEED,
                shared_draws_checksum=checksum,
            )
        contrasts[control] = dict(treatment=treatment, control=control, metrics=cells)
    for arm in keys:
        family = window_discoveries(pooled_windows[arm], all_wy)
        summaries[arm] = dict(
            pooled_window_bh=family["bh"],
            pooled_window_ebh=family["ebh"],
            within_document=document_families[arm],
            pooled_token_auroc=metrics(all_p[arm], all_y, ["abstain"] * len(all_y))["auroc"],
            pooled_span_auroc=metrics(all_wp[arm], all_wy, ["abstain"] * len(all_wy))["auroc"],
            mean_within_item={
                metric: float(
                    np.mean(
                        [
                            r["arms"][arm][metric]
                            for r in per_item
                            if isinstance(r["arms"][arm][metric], (int, float))
                        ]
                    )
                )
                for metric in per_item[0]["arms"][arm]
            },
            token_bh=discovery_summary(all_pv[arm], all_y, 0.05),
            token_by=discovery_summary(
                all_pv[arm], all_y, 0.05 / float(np.sum(1 / np.arange(1, len(all_y) + 1)))
            ),
            window_bh=discovery_summary(all_wpv[arm], all_wy, 0.05),
            window_by=discovery_summary(
                all_wpv[arm], all_wy, 0.05 / float(np.sum(1 / np.arange(1, len(all_wy) + 1)))
            ),
        )
    primary: Json = contrasts["token_prob_entropy_temporal"]["metrics"]
    score = int(
        any(
            c["eligible_item_count"] == 150 and c["lower"] is not None and c["lower"] > 0
            for k, c in primary.items()
            if k in ["token_auroc", "span_auroc"]
        )
    )
    progress("token_span_bootstrap_after")
    return dict(
        span_localization_signal_score=score,
        token_span_localization_audit=dict(
            temporal_window_size=5,
            frozen_token_features=producer.TOKEN_FEATURES,
            citation="https://arxiv.org/abs/2608.18115",
            paper_reproduction_claimed=False,
            hallucinated_item_count=150,
            family_item_count=300,
            bootstrap_draws=DRAWS,
            sampling_unit="hallucinated context; all tokens retained together",
            shared_draws_checksum=checksum,
            paired_within_item_contrasts=contrasts,
            arms=summaries,
            per_item_rows=per_item,
            span_definition="fixed nonoverlapping 8-token windows, positive iff overlaps gold; final short window retained",
            span_coverage_f1_definition="2*gold_tokens_covered/(selected_window_tokens+gold_tokens), at frozen K=1,3,5,10",
            assumptions="Context exchangeability unestablished; BH additionally needs independence/PRDS, BY sensitivity does not establish exchangeability",
            target_certificate_claimed=False,
        ),
    )


def validate_taxonomy(labels: Json) -> None:
    """Reject missing or invalid sealed annotations instead of inferring taxonomy."""
    require(
        all(
            {"category", "subcategory", "tool_type"} <= set(v)
            and isinstance(v.get("tool_type"), str)
            and bool(v.get("tool_type"))
            and (
                (
                    v["label"] == 1
                    and v["category"] in CATEGORIES
                    and v["subcategory"] in SUBCATEGORIES
                )
                or (v["label"] == 0 and v["category"] is None and v["subcategory"] is None)
            )
            for v in labels.values()
        ),
        "taxonomy_support",
    )


def selected_discoveries(selected: Any, truth: Any) -> Json:
    """Count observed false windows without implying a population FDR guarantee."""
    selected, truth = np.asarray(selected, dtype=bool), np.asarray(truth, dtype=bool)
    require(selected.shape == truth.shape, "discovery_support")
    n, false = int(selected.sum()), int((selected & ~truth).sum())
    return dict(
        family_size=len(truth),
        discovery_count=n,
        false_discovery_count=false,
        empirical_fdp=false / max(1, n),
        guarantee_established=False,
    )


def window_discoveries(windows: list[Json], truth: list[int]) -> Json:
    """Evaluate pooled-window BH and e-BH with the sealed p-to-e calibration."""
    pv = [w["pooled_pvalue"] for w in windows]
    ev = [w["evalue"] for w in windows]
    require(np.allclose(ev, 0.5 / np.sqrt(pv), rtol=0, atol=1e-14), "evalue_drift")
    return dict(
        bh=discovery_summary(pv, truth, 0.05),
        ebh=dict(selected_discoveries(producer.ebh(ev, 0.05)["accepted"], truth), q=0.05),
    )


def taxonomy_slices(rows: list[Json], arrays: Json, y: Any, field: str, values: list[str]) -> Json:
    """Keep empty and one-class descriptive slices visible without inventing AUROC."""
    out = {}
    for value in values:
        ix = np.asarray([i for i, r in enumerate(rows) if r[field] == value], dtype=int)
        out[value] = dict(
            sample_size=len(ix),
            hallucinated_count=int(y[ix].sum()),
            descriptive_only=True,
            arms={a: metrics(p[ix], y[ix], ["abstain"] * len(ix)) for a, p in arrays.items()}
            if len(ix)
            else {},
            status="observed" if len(ix) else "empty_slice",
        )
    return out


def dscp_evaluation(work: Json, y: Any, ids: Any) -> Json:
    """Score sealed candidate label sets without using TEST outcomes to fit them."""
    arms = {}
    for arm in STATIC:
        policy = work["heads"]["policies"][arm]["dscp"]
        sets = policy["prediction_sets"][600:900]
        require(len(sets) == 300 and all(set(s) <= {0, 1} for s in sets), "dscp_support")
        covered = np.asarray([int(label) in s for label, s in zip(y, sets, strict=True)])
        arms[arm] = dict(
            set_coverage=float(covered.mean()),
            set_coverage_ci95=np.quantile(covered[ids].mean(1), [0.025, 0.975]).tolist(),
            mean_set_size=float(np.mean([len(s) for s in sets])),
            singleton_faithful=mask_summary(np.asarray([s == [0] for s in sets]), y, ids),
            prediction_sets=sets,
            effective_calibration_sizes=policy["effective_calibration_sizes"][600:900],
            assumptions=policy["assumptions"],
            target_certificate_claimed=False,
        )
    return dict(
        arms=arms,
        alpha=0.1,
        citation="https://arxiv.org/abs/2510.05566",
        diagnostic_only=True,
        target_certificate_claimed=False,
    )


def audit(work: Json, labels: Json) -> Json:
    """Reduce all prespecified comparisons using a single retained outcome set."""
    validate_taxonomy(labels)
    progress("item_bootstrap_before")
    roster = work["test_rows"]
    require(
        set(labels) == {r["item_id"] for r in roster}
        and all(type(v["label"]) is int and v["label"] in [0, 1] for v in labels.values()),
        "label_support",
    )
    y = np.asarray([labels[r["item_id"]]["label"] for r in roster])
    require(len(y) == 300 and int(y.sum()) == 150, "balanced_label_support")
    static, online = panels(work)
    ids = bootstrap_indices(y, DRAWS)
    checksum = canonical_hash(ids.tolist())
    arrays, absolute, bootstraps = [], [], []
    for panel in [static, online]:
        pp, mm, bb = {}, {}, {}
        for arm, values in panel.items():
            progress("item_arm_before " + arm)
            p = np.asarray([v["probability"] for v in values])
            pp[arm] = p
            mm[arm] = metrics(
                p,
                y,
                [
                    v.get("decision", "accept" if v["probability"] <= 0.1 else "reject")
                    for v in values
                ],
            )
            bb[arm] = bootstrap_distribution(p, y, ids)
        arrays.append(pp)
        absolute.append(mm)
        bootstraps.append(bb)
    bounds: list[Json] = []
    learning: list[Json] = []
    for j, (panel, ctrl, dest) in enumerate(
        [(static, CONTROL, bounds), (online, "adaptive_probability_length_rich", learning)]
    ):
        for arm in panel:
            dest.append(
                contrast(
                    arm,
                    ctrl,
                    bootstraps[j][arm],
                    bootstraps[j][ctrl],
                    absolute[j][arm],
                    absolute[j][ctrl],
                    checksum,
                )
            )
    fair = next(c for c in bounds if c["treatment"] == PRIMARY)
    lengths = {}
    for group in ["short", "medium", "long"]:
        ix = np.asarray([i for i, r in enumerate(roster) if r["answer_length_tertile"] == group])
        lengths[group] = dict(
            sample_size=len(ix),
            descriptive_only=True,
            arms={a: metrics(p[ix], y[ix], ["abstain"] * len(ix)) for a, p in arrays[0].items()},
        )
    features = {r["item_id"]: r for r in work["feature_rows"]}
    margins = np.asarray(
        [features[r["item_id"]]["features"]["concor"]["grounding_margin"] for r in roster]
    )
    token = localization(work, labels)
    cert = certification(work, y, ids)
    per_tokens = {r["item_id"]: r for r in token["token_span_localization_audit"]["per_item_rows"]}
    rows = [
        dict(
            item_id=r["item_id"],
            context_sha256=r["context_sha256"],
            label=int(y[i]),
            answer_token_count=r["answer_token_count"],
            answer_length_tertile=r["answer_length_tertile"],
            character_spans=labels[r["item_id"]]["character_spans"],
            category=labels[r["item_id"]]["category"],
            subcategory=labels[r["item_id"]]["subcategory"],
            tool_type=labels[r["item_id"]]["tool_type"],
            grounding_margin=float(margins[i]),
            static={
                a: dict(
                    static[a][i],
                    decision="accept" if p[i] <= 0.1 else "reject",
                    brier=float((p[i] - y[i]) ** 2),
                )
                for a, p in arrays[0].items()
            },
            online={
                a: dict(online[a][i], brier=float((p[i] - y[i]) ** 2)) for a, p in arrays[1].items()
            },
            token_span=per_tokens.get(
                r["item_id"],
                dict(scope="faithful item contributes to pooled token/window FDR family"),
            ),
        )
        for i, r in enumerate(roster)
    ]
    progress("item_bootstrap_after all_300_rows")
    return dict(
        test_sample_size=300,
        bootstrap_draws=DRAWS,
        bootstrap_tail=0.025,
        shared_draws_checksum=checksum,
        static_arm_metrics=absolute[0],
        online_arm_metrics=absolute[1],
        paired_bootstrap_contrasts=bounds,
        online_bootstrap_contrasts=learning,
        **scientific_scores(fair, learning),
        **token,
        **cert,
        transfer_8source_metrics=dict(
            sources=SOURCES,
            target="lettucedetect-tool-output",
            descriptive_only=True,
            arms={a: v for a, v in absolute[0].items() if "transfer" in a},
            contrasts=[c for c in bounds if "transfer" in c["treatment"]],
            observed_target_columns=1,
        ),
        length_tertile_slices=lengths,
        category_slices=dict(
            available=True,
            descriptive_only=True,
            faithful_unclassified_count=int((y == 0).sum()),
            category=taxonomy_slices(rows, arrays[0], y, "category", CATEGORIES),
            subcategory=taxonomy_slices(rows, arrays[0], y, "subcategory", SUBCATEGORIES),
        ),
        tool_type_slices=taxonomy_slices(
            rows,
            arrays[0],
            y,
            "tool_type",
            sorted(set(TOOL_TYPES) | {r["tool_type"] for r in rows}),
        ),
        pure_cal240_citeguard_window_ebh_test300=dict(
            citation="https://arxiv.org/abs/2609.15830",
            paper_reproduction_claimed=False,
            assumptions="Selected null windows are not established exchangeable; BH needs independence/PRDS; e-BH needs valid null e-values. Shared calibration and within-document dependence remain.",
            arms={
                a: {
                    k: v
                    for k, v in cell.items()
                    if k in ["pooled_window_bh", "pooled_window_ebh", "within_document"]
                }
                for a, cell in token["token_span_localization_audit"]["arms"].items()
            },
            target_certificate_claimed=False,
        ),
        concor_grounding_margin_diagnostic=dict(
            diagnostic_only=True,
            measured=True,
            formula="mean logp(answer|context)-mean logp(answer); fixed error orientation is negative margin",
            metrics=metrics(expit(-margins), y, ["abstain"] * 300),
            per_unit=[
                dict(item_id=r["item_id"], margin=float(margins[i])) for i, r in enumerate(roster)
            ],
        ),
        crc_feasibility_2606_29054=crc_phase(y, arrays[0][PRIMARY]),
        gap_oracle_distinct=dict(
            cheap_executable_oracle_count=0,
            verifier_is_oracle=False,
            fair_comparator=CONTROL,
            same_answer_tokens=True,
            inference_invoked=False,
            domain="Tool-output grounded answer faithfulness",
        ),
        rows=rows,
        per_unit_rows=rows,
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Gate only owned statements and the tests that import changed modules."""
    raw.mkdir(parents=True, exist_ok=True)
    existing = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in existing if p.startswith("tests/"))})
    config = raw / "coverage.ini"
    config.write_text(
        "[run]\ninclude =\n"
        + "".join("    " + str(ROOT / p) + "\n" for p in OWNED)
        + "[report]\nexclude_lines =\n"
    )
    py = str(ROOT / ".venv/bin/python")
    jobs = [
        (
            "owned_pytest",
            [
                "env",
                "--unset=COVERAGE_PROCESS_START",
                "--unset=PYTEST_ADDOPTS",
                "COVERAGE_FILE=" + str(raw / ".coverage"),
                py,
                "-m",
                "coverage",
                "run",
                "--rcfile=" + str(config),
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
        ("spec_coverage", [py, "scripts/check_spec_coverage.py", *tests]),
        (
            "nonmutation",
            [
                "git",
                "diff",
                "--exit-code",
                "--",
                "python/carnot/reporting/summ_decision_audit_9896.py",
                "scripts/experiments/experiment_9896_v835_summ_decision_audit.py",
                "python/carnot/reporting/readme_decision_audit_9909.py",
                "scripts/experiments/experiment_9909_v836_readme_decision_audit.py",
                "scripts/research_conductor.py",
            ],
        ),
    ]
    checks = [
        run(name, argv, raw / "logs", deadline=400 if name == "owned_pytest" else 200)
        for name, argv in jobs
    ]
    checks.append(
        dict(
            name="ast_importer_check",
            passed=all(p in tests for p in existing if p.startswith("tests/")),
            observed=existing,
            importer_tests=tests,
        )
    )
    tracer = Coverage(data_file=str(raw / ".coverage"), config_file=False)
    tracer.set_option("report:exclude_lines", [])
    tracer.load()
    files: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = tracer.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), excluded=excluded, missing=missing)
        )
    total, missing_count = (
        sum(f["statements"] for f in files),
        sum(len(f["missing"]) for f in files),
    )
    coverage = dict(
        percent_covered=100 * (total - missing_count) / max(1, total),
        excluded=sum(len(f["excluded"]) for f in files),
        per_file=files,
        data_reference=reference(raw / ".coverage"),
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and missing_count == 0 and coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    return checks, coverage


def artifact_checks(path: Path, raw: Path) -> list[Json]:
    """Run outside-checkout replay and independent artifact guards before publication."""
    checks = []
    for name, command in [
        (
            "cold_replay",
            [
                "-c",
                "import os,runpy,sys; os.environ.pop('PYTHONPATH',None); os.chdir('/tmp'); sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')",
                str(ROOT / CLI),
                "--cold-replay",
                str(path),
            ],
        ),
        ("verifier_check", ["scripts/adversarial_verify.py", "--json", str(path)]),
        ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(path)]),
    ]:
        receipt = run(name, [str(ROOT / ".venv/bin/python"), *command], raw, deadline=200)
        checked = verifier_check(receipt) if name == "verifier_check" else receipt
        if name == "verifier_check":
            checked["max_severity"] = max(
                (r["max_severity"] for r in checked.get("verifier_report", {}).get("reports", [])),
                default=checked.get("max_severity", 2),
            )
            checked["passed"] = checked["passed"] and checked["max_severity"] == 0
        checks.append(checked)
    return checks


def health_run(raw: Path) -> Json:
    """Bound older E2E and full-repository checks; their results never change gates."""
    began = time.monotonic()
    receipts = [
        run(
            "historical_e2e_018_021",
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
            raw,
            deadline=60,
        )
    ]
    receipts.append(
        run(
            "repository_health",
            [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
            raw,
            deadline=max(0.1, 120 - (time.monotonic() - began)),
        )
    )
    return dict(
        ran=receipts,
        passed=[r["name"] for r in receipts if r["passed"]],
        failed=[r["name"] for r in receipts if not r["passed"] and not r["timed_out"]],
        timeouts=[r["name"] for r in receipts if r["timed_out"]],
        wall_time_s=time.monotonic() - began,
        observed_test_failures=[r for r in receipts if not r["passed"]],
        affects_gate=False,
    )


def build(
    work: Json,
    data: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    date: str,
    phases: Json,
    started: int,
    started_at: str,
) -> Json:
    """Construct the exact V837 identity and an honest verdict from current gates."""
    complete = bool(
        REQUIRED <= {c["name"] for c in checks}
        and all(c["passed"] for c in checks)
        and coverage["percent_covered"] == 100.0
        and coverage["excluded"] == 0
    )
    positive = any(
        data[k] == 1
        for k in [
            "prospective_energy_increment_score",
            "span_localization_signal_score",
            "shifted_learning_signal_score",
        ]
    )
    verdict = ("positive" if positive else "null") if complete else "disqualified"
    ended = time.monotonic_ns()
    return dict(
        data,
        experiment_id=9922,
        task_id="exp9922-tool-decision-audit",
        milestone="2026.12.837",
        run_date=date,
        duration_s=(ended - started) / 1e9,
        task_started_at=started_at,
        task_ended_at=datetime.now(UTC).isoformat(),
        task_started_monotonic_ns=started,
        task_ended_monotonic_ns=ended,
        phase_timings_s=deepcopy(phases),
        phase_timing_basis="disjoint measured monotonic start/end spans; no filesystem mtime; durations do not gate",
        runner_identity=dict(cli=CLI, python=sys.executable, pid=os.getpid()),
        task_classification="synthesis_only",
        random_seed=SEED,
        MODEL_SPECS=[],
        target_model=work["target_model"],
        inference_substrate="no_model_load_v837_tool_decision_audit",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=POLICY,
        health_run=health,
        honest_verdict=f"complete_{verdict}_v837_tool_decision_audit",
        verdict_class=verdict,
        tool_audit_complete_score=int(complete),
        seals_authenticated_before_label_open=bool(
            work["seals_authenticated"]
            and work["authentication_monotonic_ns"] < work["label_open_monotonic_ns"]
        ),
        authentication_monotonic_timestamp_ns=work["authentication_monotonic_ns"],
        label_open_monotonic_timestamp_ns=work["label_open_monotonic_ns"],
        test300_label_open_count=1,
        source_references=work["source_references"],
        opening_receipt_reference=work["opening_receipt_reference"],
        opened_labels_reference=work["opened_labels_reference"],
        code_references=[reference(ROOT / p) for p in [*OWNED, TEST]],
        inspection_root=str(ROOT),
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        verifier_check=next(
            (c for c in checks if c["name"] == "verifier_check"),
            dict(passed=False, max_severity=None),
        ),
        methodology="Authenticate pinned Exp9914/9919/9920/9921 item, token and online seals before one evaluator read. Shared 10,000 paired context bootstrap draws, seed 9914 (operator override of nested copied protocol seed 9901), linear CI95 tail=.025. All token uncertainty uses context clusters. Apply frozen pure CAL240 policies without TEST tuning. Independent replication requires both endpoints, energy increment one endpoint without significant harm; complete positive requires a preregistered primary item, token/span or matched online CI gain. No model inference or refitting. Taxonomy and tool metadata come only from retained authenticated annotations. Health has no gate authority.",
        scientific_limitations=[
            "One balanced selected train-parquet cohort; exchangeability and binomial assumptions are unestablished.",
            "Taxonomy, tool and length slices are descriptive; category labels are present only for hallucinated answers, so category AUROC is undefined.",
            "Token AUROC excludes single-class items; the confirmatory span score requires all 150 hallucinated items to be evaluable.",
            "Temporal windows are a frozen six-feature adaptation, not the cited 33-feature BiGRU reproduction. CiteGuard BH/e-BH is a protocol diagnostic, not the cited RAG system reproduction.",
            "CFC-PAC, CiteGuard and Lane A are frozen adaptations; conditional risk, marginal loss and FDR are distinct.",
            "Auxiliary contrasts and length slices are descriptive, without multiplicity correction; CRC and CONCOR are diagnostics only.",
        ],
        reproducibility_checksum=canonical_hash(data),
        current_work_receipts=build_current_work_receipt(
            run_id=str(started),
            owner_pid=os.getpid(),
            events=[],
            inference_substrate="no_model_load_v837_tool_decision_audit",
            inference_substrate_class="no_model_load",
            inference_substrate_details=dict(operation="authenticated_document_paired_bootstrap"),
            execution_venue="host",
            started_monotonic_ns=started,
            ended_monotonic_ns=ended,
        ),
    )


def replay(path: Path) -> Json:
    """Recompute immutable outcomes and verdict without another evaluator opening."""
    try:
        value: Json = json.loads(path.read_bytes())
        for ref in [*value["source_references"], *value["code_references"]]:
            require(reference(Path(ref["path"])) == ref, "reference_drift")
        work = authenticate(Path(value["inspection_root"]))
        labels = restore_labels(work, value)
        require(
            value["test300_label_open_count"] == 1
            and value["authentication_monotonic_timestamp_ns"]
            == work["authentication_monotonic_ns"]
            and value["label_open_monotonic_timestamp_ns"] == work["label_open_monotonic_ns"],
            "opening_drift",
        )
        data = audit(work, labels)
        require(
            value["reproducibility_checksum"] == canonical_hash(data)
            and all(value[k] == v for k, v in data.items()),
            "scientific_drift",
        )
        for check in value["gate_check_summary"]:
            for key in ("stdout_reference", "stderr_reference"):
                if key in check:
                    require(reference(Path(check[key]["path"])) == check[key], "gate_log_drift")
        rebuilt = build(
            work,
            data,
            value["gate_check_summary"],
            value["owned_statement_coverage"],
            value["health_run"],
            value["run_date"],
            value["phase_timings_s"],
            value["task_started_monotonic_ns"],
            value["task_started_at"],
        )
        identity = [
            "experiment_id",
            "task_id",
            "milestone",
            "gate_policy",
            "honest_verdict",
            "verdict_class",
            "tool_audit_complete_score",
            "target_model",
            "inference_substrate",
            "inference_substrate_class",
            "MODEL_SPECS",
            "generated_tokens",
            "verifier_is_oracle",
            "random_seed",
            "seals_authenticated_before_label_open",
        ]
        require(
            type(value["experiment_id"]) is int and all(value[k] == rebuilt[k] for k in identity),
            "gate_or_identity_drift",
        )
        require(value["health_run"]["affects_gate"] is False, "health_gate_authority")
        return dict(passed=True, evaluator_reopened=False)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None) -> int:
    """Finish owned gates, bounded health and final-byte checks before publication."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261207")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--cold-replay", type=Path)
    args = parser.parse_args(argv)
    if args.cold_replay:
        result = replay(args.cold_replay)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    started, started_at = time.monotonic_ns(), datetime.now(UTC).isoformat()
    raw = args.output.parent / "raw" / NAME / str(started)
    raw.mkdir(parents=True, exist_ok=True)
    phases: Json = {}
    boundary = started
    progress("task_start_before durable_receipt")
    compact_json(
        raw / "task_start.json",
        dict(task_started_at=started_at, task_started_monotonic_ns=started, gate_policy=POLICY),
    )

    def finish(name: str) -> None:
        nonlocal boundary
        ended = time.monotonic_ns()
        phases[name] = dict(
            start_monotonic_ns=boundary, end_monotonic_ns=ended, duration_s=(ended - boundary) / 1e9
        )
        boundary = ended
        compact_json(
            raw / "phase_receipt.json",
            dict(task_started_at=started_at, phase_timings_s=phases, gate_policy=POLICY),
        )
        progress(name + "_after")

    work = authenticate(ROOT)
    finish("01_authentication")
    marker = Path(work["opening_marker"])
    if marker.exists():
        progress("recovery_before evaluator_stays_closed")
        labels = restore_labels(
            work,
            dict(
                opening_receipt_reference=reference(marker),
                opened_labels_reference=reference(marker.parent / "opened_test_labels.json"),
            ),
        )
    else:
        labels = open_labels(work)
    finish("02_label_open_or_recovery")
    progress("scientific_reduction_before")
    data = audit(work, labels)
    finish("03_scientific_reduction")
    require((time.monotonic_ns() - started) / 1e9 < 3300, "measurement_budget_exhausted")
    progress("owned_gates_before")
    checks, coverage = qualify(raw / "checks")
    finish("04_owned_gates")
    health = dict(ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False)
    candidate = raw / "candidate.json"
    compact_json(
        candidate,
        build(work, data, checks, coverage, health, args.date, phases, started, started_at),
    )
    checks += artifact_checks(candidate, raw / "artifact_checks")
    finish("05_artifact_gates")
    require(
        all(c["passed"] for c in checks) and REQUIRED <= {c["name"] for c in checks},
        "owned_gates_failed",
    )
    progress("post_gate_health_before affects_gate=false")
    health = health_run(raw / "health")
    finish("06_health")
    progress("publication_before")
    value = build(work, data, checks, coverage, health, args.date, phases, started, started_at)
    compact_json(candidate, value)
    final_checks = artifact_checks(candidate, raw / "final_checks")
    require(all(c["passed"] for c in final_checks), "final_artifact_checks_failed")
    finish("07_publication_verification")
    value["final_artifact_checks"] = final_checks
    value["phase_timings_s"] = deepcopy(phases)
    ended = time.monotonic_ns()
    value.update(
        task_ended_at=datetime.now(UTC).isoformat(),
        task_ended_monotonic_ns=ended,
        duration_s=(ended - started) / 1e9,
    )
    require((ended - started) / 1e9 < 4800, "publication_budget_exhausted")
    compact_json(
        raw / "task_end.json",
        dict(
            task_ended_at=value["task_ended_at"],
            task_ended_monotonic_ns=ended,
            phase_timings_s=phases,
            gate_policy=POLICY,
        ),
    )
    compact_json(args.output, value)
    progress(
        f"published {args.output} verdict={value['verdict_class']} audit_complete={value['tool_audit_complete_score']} labels_opened=1"
    )
    return int(not value["tool_audit_complete_score"])
