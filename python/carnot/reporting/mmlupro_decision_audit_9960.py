"""REQ-MMLUPRO-9960: reduce sealed MMLU-Pro predictions after one label opening.

The selected cohort tests expert-domain error detection. Calibration remains frozen so
held-out outcomes cannot select a head, threshold, or statistical endpoint.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from coverage import Coverage
import numpy as np
from carnot.reporting.nlifever_decision_audit_9935 import (
    bootstrap_distribution,
    contrast as reference_contrast,
    mask_summary,
)

from carnot.reporting.current_work_receipt import build_current_work_receipt, canonical_hash
from carnot.reporting.prospective_decision_audit_9801 import metrics, read, reference, require
from carnot.reporting.summ_decision_audit_9896 import compact_json
from carnot.reporting.v828_contract import run
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9960_v840_mmlupro_decision_audit"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v840_mmlupro_decision_audit_9960.py"
SPEC = "openspec/capabilities/v840-mmlupro-decision-audit-9960/spec.md"
OWNED = ["python/carnot/reporting/mmlupro_decision_audit_9960.py", CLI]
POLICY, SEED, DRAWS = "current_milestone_only_v1", 9940, 10000
PRIMARY, CONTROL = "localized_contrastive_energy", "probability_length_rich"
ONLINE_CONTROL = "adaptive_probability_length_rich"
TRANSFERS = [
    "tool_localized_transfer",
    "tool_combined_transfer",
    "readme_localized_transfer",
    "summ_transfer",
    "gsmplus_transfer",
    "prmbench_transfer",
    "fever_contradiction_transfer",
    "qa_transfer",
    "dialogue_transfer",
    "general_transfer",
    "nlifever_transfer",
]
STATIC = [
    PRIMARY,
    CONTROL,
    "combined_rich",
    "semantic_residual_energy",
    "semantic_residual_prob_control",
    "touckan_energy",
    "kan_tsl_energy",
    "svgp_kan_energy",
    "legacy_raw_energy",
    "length_only",
    *TRANSFERS,
]
ONLINE = [
    "frozen_nlifever_prior",
    "frozen_prmbench_prior",
    "adaptive_localized_energy",
    "adaptive_nlifever_warm_localized_energy",
    "adaptive_nlifever_probability_length_rich",
    "adaptive_nlifever_kan_cl_refit",
    "adaptive_kan_cl_refit",
    ONLINE_CONTROL,
]
DOMAINS = [
    "biology",
    "business",
    "economics",
    "health",
    "history",
    "law",
    "philosophy",
    "psychology",
]
REQUIRED = {
    "owned_pytest",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "ast_importer_check",
    "owned_statement_coverage",
    "cold_replay",
    "verifier_check",
    "row_lint",
    "nonmutation",
}
PINS = {
    "results/experiment_9940_v839_mmlupro_cohort_authority.json": "sha256:0d079174c6e4559be2fcb7deb499ef1c956e33a845245613952926142c72cd4a",
    "results/experiment_9957_v840_mmlupro_admission.json": "sha256:50b24f2d4f81ee750e2c1cf9cce3eb6803b5bde54cba1c29b2baaa26377747c8",
    "results/experiment_9958_v840_mmlupro_prospective_energy.json": "sha256:5564f133af1104643b812570fc8d794255f317605d3e2d597dfe1dc0fb0a2c8c",
    "results/experiment_9959_v840_mmlupro_shifted_self_learning.json": "sha256:25284d61c7cb23f8ad34b4311149e67ddf876a973c6eb658df804089f821dd30",
}
LABEL_PIN = "sha256:4453cc1773b690ef806c2e21c1e0c15381615c0ca56cbda8116d113ac4e264b7"


def progress(message: str) -> None:
    """Flush boundaries so the operator can distinguish numerical work from a stall."""
    print("[exp9960] " + message, flush=True)


def authenticate(root: Path) -> Json:
    """Validate sealed producer bytes and exposure claims before any evaluator IO."""
    progress("authentication_before labels_closed")
    refs: Json = {}
    cache: Json = {}

    def load(ref: Json) -> Json:
        require("evaluator_labels" not in ref["path"], "evaluator_in_authentication")
        path = ref["path"]
        if path not in cache:
            cache[path] = read(ref)
            refs[path] = ref
        require(refs[path] == ref, "conflicting_reference")
        value: Json = cache[path]
        return value

    top = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    cohort, admission, static, online = [load(r) for r in top]
    for obj, number, milestone, key in zip(
        [cohort, admission, static, online],
        [9940, 9957, 9958, 9959],
        ["2026.12.839", "2026.12.840", "2026.12.840", "2026.12.840"],
        [
            "mmlupro_cohort_authority_ready_score",
            "mmlupro_admission_ready_score",
            "mmlupro_static_predictions_ready_score",
            "mmlupro_online_predictions_ready_score",
        ],
        strict=True,
    ):
        require(
            type(obj["experiment_id"]) is int
            and obj["experiment_id"] == number
            and obj["milestone"] == milestone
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
        and admission["evaluator_labels_unopened"]
        and admission["label_access_count"] == 0
        and static["test300_label_access_count"] == 0
        and static["test300_labels_accessed"] is False
        and static["cal240_touched_before_pure_cert"] is False
        and online["label_access_audit"]["TEST300"] == online["label_access_audit"]["CAL240"] == 0,
        "producer_exposure",
    )
    role = load(cohort["role_seal_reference"])
    require(
        role["public_roster_sha256"] == cohort["public_roster_reference"]["sha256"]
        and role["random_seed"] == SEED
        and role["roles_sealed_timestamp_ns"] == cohort["roles_sealed_timestamp_ns"]
        and role["roles_sealed_timestamp_ns"] < cohort["label_materialization_timestamp_ns"],
        "role_seal_order",
    )
    roster = load(cohort["public_roster_reference"])["rows"]
    require(
        len(roster)
        == len({r["item_id"] for r in roster})
        == len({r["question_id"] for r in roster})
        == 900
        and [r["role"] for r in roster]
        == ["TRAIN360"] * 360 + ["CAL240"] * 240 + ["TEST300"] * 300,
        "roster_support",
    )
    test = [dict(r, cid=r["question_id"]) for r in roster[600:]]
    require(set(r["domain"] for r in test) == set(DOMAINS), "domain_support")
    wanted = {r["item_id"] for r in test}
    ss = load(static["prediction_seal_reference"])
    full, heads = [load(static[k]) for k in ["full_prediction_reference", "fitted_heads_reference"]]
    require(
        ss["full_prediction_reference"] == static["full_prediction_reference"]
        and ss["fitted_heads_reference"]
        == full["fitted_heads_reference"]
        == static["fitted_heads_reference"]
        and ss["payload_sha256"] == canonical_hash(full["rows"])
        and ss["test300_label_access_count"] == 0
        and ss["predictions_per_item"] == 21
        and ss["full_item_count"] == len(full["rows"]) == 900,
        "prediction_seal",
    )
    require(
        heads["frozen_parameters_sha256"]
        == canonical_hash(dict(heads=heads["heads"], choices=heads["choices"])),
        "frozen_parameter_hash",
    )
    require(
        ss["source_references"] == static["source_references"]
        and ss["source_references"]["authority"] == top[0]
        and ss["source_references"]["admission"] == top[1],
        "source_link",
    )
    require(
        [(r["item_id"], r["cid"], r["static_role"]) for r in full["rows"]]
        == [(r["item_id"], r["question_id"], r["role"]) for r in roster],
        "full_roster_alignment",
    )
    for obj in [ss, static]:
        require(
            all(not wanted.intersection(e.get("label_item_ids", [])) for e in obj["access_audit"]),
            "test_exposure",
        )
    osr = load(online["online_seal_reference"])
    require(
        osr["seal_checksum"]
        == canonical_hash({k: v for k, v in osr.items() if k != "seal_checksum"}),
        "online_seal_checksum",
    )
    op = load(osr["prediction_reference"])
    require(
        osr["prediction_reference"] == online["online_prediction_reference"]
        and op["test_labels_accessed"] is False
        and op["label_access_roles"] == ["TRAIN360"],
        "online_seal",
    )
    for obj in [admission, static, online]:
        rr = obj["source_references"]
        for ref in rr.values() if isinstance(rr, dict) else rr:
            load(ref)
    for key in ["heads_reference", "work_reference"]:
        load(osr[key])
    for ref in osr["checkpoint_references"]:
        load(ref)
    work = dict(
        test_rows=test,
        static_rows=full["rows"][600:],
        online_rows=[r for r in op["rows"] if r["role"] == "TEST300"],
        heads=heads,
        source_references=list(refs.values()),
        label_reference=label_ref,
        seals_authenticated=True,
        labels_opened=False,
        opening_marker=str(root / "results/raw" / NAME / "one_shot_opening.json"),
        target_model=dict(
            cohort["target_model"], inference_invoked=False, inference_weights_loaded=False
        ),
    )
    panels(work)
    work["authentication_monotonic_ns"] = time.monotonic_ns()
    progress("authentication_after static_transfer_online_seals_valid labels_closed")
    return work


def open_labels(work: Json) -> Json:
    """Write an exclusive receipt before the sole authenticated evaluator byte read."""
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
        evaluator_reference=work["label_reference"],
        test300_label_open_count=1,
        owner_pid=os.getpid(),
        gate_policy=POLICY,
    )
    with marker.open("x") as stream:
        json.dump(receipt, stream)
        stream.flush()
        os.fsync(stream.fileno())
    work.update(labels_opened=True, label_open_monotonic_ns=opened)
    progress("one_shot_TEST300_label_open_before")
    vault = read(work["label_reference"])
    wanted = {r["item_id"] for r in work["test_rows"]}
    selected = [r for r in vault["rows"] if r["item_id"] in wanted]
    labels = {r["item_id"]: dict(label=r["y"]) for r in selected}
    require(
        len(selected) == len(labels) == 300
        and set(labels) == wanted
        and all(type(v["label"]) is int and v["label"] in (0, 1) for v in labels.values()),
        "label_support",
    )
    retained = marker.parent / "opened_test_labels.json"
    compact_json(
        retained,
        dict(labels=labels, evaluator_reference=work["label_reference"], gate_policy=POLICY),
    )
    work.update(
        opened_labels_reference=reference(retained), opening_receipt_reference=reference(marker)
    )
    progress("one_shot_TEST300_label_open_after count=1")
    return labels


def restore_labels(work: Json, value: Json) -> Json:
    """Use retained outcomes after a crash so evaluation cannot consume another opening."""
    receipt, retained = [
        read(value[k]) for k in ["opening_receipt_reference", "opened_labels_reference"]
    ]
    require(
        receipt["sources"] == work["source_references"]
        and receipt["test300_label_open_count"] == 1
        and receipt["authentication_monotonic_ns"] < receipt["label_open_monotonic_ns"]
        and receipt["evaluator_reference"]
        == retained["evaluator_reference"]
        == work["label_reference"],
        "opening_drift",
    )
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
    """Align every prediction by item ID while keeping unique cid as the bootstrap unit."""
    roster = work["test_rows"]
    wanted = [r["item_id"] for r in roster]
    lookup = {r["item_id"]: r for r in work["static_rows"]}
    require(
        len(roster) == len(set(wanted)) == len({r["cid"] for r in roster}) == len(lookup) == 300
        and len(work["static_rows"]) == 300
        and set(lookup) == set(wanted),
        "static_panel_support",
    )
    require(
        all(
            lookup[r["item_id"]]["cid"] == r["cid"]
            and lookup[r["item_id"]]["static_role"] == "TEST300"
            and set(lookup[r["item_id"]]["arms"]) == set(STATIC)
            for r in roster
        ),
        "static_arm_support",
    )
    static = {a: [lookup[i]["arms"][a] for i in wanted] for a in STATIC}
    require(
        len(work["online_rows"]) == 2400 and {r["arm"] for r in work["online_rows"]} == set(ONLINE),
        "online_panel_support",
    )
    online = {}
    for arm in ONLINE:
        rows = [r for r in work["online_rows"] if r["arm"] == arm]
        by_id = {r["item_id"]: r for r in rows}
        require(
            len(rows) == len(by_id) == 300
            and set(by_id) == set(wanted)
            and all(r["role"] == "TEST300" and r["block"] == 12 for r in rows),
            "online_arm_support",
        )
        online[arm] = [
            dict(probability=by_id[i]["p_error"], decision=by_id[i]["decision"]) for i in wanted
        ]
    require(
        all(
            type(v["probability"]) in (int, float)
            and np.isfinite(v["probability"])
            and 0 <= v["probability"] <= 1
            for panel in [static, online]
            for values in panel.values()
            for v in values
        ),
        "prediction_support",
    )
    return static, online


def bootstrap_indices(y: Any, draws: int) -> Any:
    """Share one prespecified RNG stream; reject one-class resamples for defined AUROC."""
    y = np.asarray(y)
    require(y.ndim == 1 and set(y) == {0, 1} and draws > 0, "bootstrap_class_support")
    rng = np.random.default_rng(SEED)
    ids = rng.integers(len(y), size=(draws, len(y)))
    bad = np.where(np.ptp(y[ids], axis=1) == 0)[0]
    while len(bad):
        ids[bad] = rng.integers(len(y), size=(len(bad), len(y)))
        bad = bad[np.ptp(y[ids[bad]], axis=1) == 0]
    return ids


def contrast(t: str, c: str, bt: Json, bc: Json, mt: Json, mc: Json, checksum: str) -> Json:
    """Use the validated endpoint reduction while binding provenance to this audit's draws."""
    result: Json = reference_contrast(t, c, bt, bc, mt, mc, checksum)
    result["seed"] = SEED
    return result


def scientific_scores(fair: Json, online: list[Json]) -> Json:
    """The confirmatory item score needs both endpoints; auxiliary gains cannot rescue it."""
    primary = all(fair[k]["lower"] > 0 for k in ["auroc", "brier"])
    learning = any(
        (c["treatment"], c["control"])
        in [
            ("adaptive_localized_energy", ONLINE_CONTROL),
            (
                "adaptive_nlifever_warm_localized_energy",
                "adaptive_nlifever_probability_length_rich",
            ),
        ]
        and any(c[k]["lower"] > 0 for k in ["auroc", "brier"])
        for c in online
    )
    return dict(
        prospective_energy_increment_score=int(primary),
        independent_generalization_score=int(primary),
        shifted_learning_signal_score=int(learning),
    )


def certification(work: Json, y: Any, ids: Any) -> Json:
    """Evaluate sealed CAL policies; held-out errors never choose a threshold or certificate."""
    progress("calibration_audits_before pure_CAL240_frozen")
    static, _ = panels(work)
    names = ["primary_first_fst_cp", "hgcrc", "dscp", "csa", "clift", "eclosure"]
    out: Json = {
        f"pure_cal240_{k}_test300": dict(arms={}, target_certificate_claimed=False) for k in names
    }
    out["lane_a_certification_test300"] = dict(arms={}, target_certificate_claimed=False)
    out["multialpha_monotonicity_test300"] = dict(arms={}, diagnostic_only=True)
    for arm, values in static.items():
        progress("calibration_arm_before " + arm)
        p = np.asarray([v["probability"] for v in values])
        policy = work["heads"]["policies"][arm]
        fst: Json = {}
        closure: Json = {}
        for key, destination in [("fst_cp", fst), ("eclosure", closure)]:
            for alpha, cell in policy[key]["targets"].items():
                cut = cell["threshold"]
                mask = np.zeros(len(y), dtype=bool) if cut is None else p <= cut
                destination[alpha] = dict(
                    mask_summary(mask, y, ids),
                    threshold=cut,
                    calibration_certified=cell["certified"],
                    sealed_calibration={k: v for k, v in cell.items() if k != "states"},
                )
                if key == "fst_cp":
                    require(
                        [v["fst_cp_accept"][alpha] for v in values] == mask.tolist(),
                        "fst_mask_drift",
                    )
        alphas = sorted(fst, key=float)
        masks = [np.asarray([v["fst_cp_accept"][a] for v in values]) for a in alphas]
        violations = [int(np.sum(a & ~b)) for a, b in zip(masks, masks[1:])]
        out["multialpha_monotonicity_test300"]["arms"][arm] = dict(
            alphas=[float(a) for a in alphas],
            accepted_counts=[int(m.sum()) for m in masks],
            pair_violation_counts=violations,
            violation_count=sum(violations),
            passed=sum(violations) == 0,
            sealed_all900=policy["multialpha"],
            target_certificate_claimed=False,
        )
        clift = policy["clift"]
        bank = []
        for signal in clift["bank"]:
            chosen = signal["chosen"]
            polarity = signal["polarity"]
            selected = (
                np.zeros(len(y), dtype=bool)
                if chosen is None
                else (p <= chosen["threshold"] if polarity == 1 else p >= chosen["threshold"])
            )
            signal_errors = y if polarity == 1 else 1 - y
            bank.append(
                dict(
                    polarity=polarity,
                    signed_trust_weight=signal["signed_trust_weight"],
                    sealed_calibration=chosen,
                    test300=mask_summary(selected, signal_errors, ids),
                    correctness_scope="faithful signal" if polarity == 1 else "error signal",
                )
            )
        out["pure_cal240_clift_test300"]["arms"][arm] = dict(
            bank=bank,
            assumptions=clift["assumptions"],
            adaptation=clift["adaptation"],
            diagnostic_only=True,
            target_certificate_claimed=False,
        )
        hg = policy["hgcrc"]
        hgmask = np.asarray(
            [
                hg["groups"][r["domain"]]["threshold"] is not None
                and v["probability"] <= hg["groups"][r["domain"]]["threshold"]
                for r, v in zip(work["test_rows"], values, strict=True)
            ]
        )
        require(hgmask.tolist() == [v["hgcrc_accept"] for v in values], "hgcrc_mask_drift")
        groups = {
            g: dict(
                mask_summary(
                    hgmask,
                    y,
                    ids,
                    np.asarray([r["domain"] == g for r in work["test_rows"]]),
                ),
                sealed_calibration=hg["groups"][g],
            )
            for g in DOMAINS
        }
        out["pure_cal240_hgcrc_test300"]["arms"][arm] = dict(
            mask_summary(hgmask, y, ids),
            groups=groups,
            assumptions=hg["assumptions"],
            delta_per_group=hg["delta_per_group"],
            diagnostic_only=True,
        )
        ds = policy["dscp"]
        sets = ds["prediction_sets"][600:900]
        require(len(sets) == 300 and all(set(s) <= {0, 1} for s in sets), "dscp_support")
        covered = np.asarray([int(label) in s for label, s in zip(y, sets, strict=True)])
        out["pure_cal240_dscp_test300"]["arms"][arm] = dict(
            set_coverage=float(covered.mean()),
            set_coverage_ci95=np.quantile(covered[ids].mean(1), [0.025, 0.975]).tolist(),
            mean_set_size=float(np.mean([len(s) for s in sets])),
            prediction_sets=sets,
            effective_calibration_sizes=ds["effective_calibration_sizes"][600:900],
            singleton_faithful=mask_summary(np.asarray([s == [0] for s in sets]), y, ids),
            assumptions=ds["assumptions"],
            target_certificate_claimed=False,
        )
        csa = policy["csa"]
        crossed = [cell["threshold"] for cell in csa["grid"] if cell["crossed"]]
        cut = max(crossed) if crossed else None
        out["pure_cal240_csa_test300"]["arms"][arm] = dict(
            mask_summary(np.zeros(len(y), dtype=bool) if cut is None else p <= cut, y, ids),
            threshold=cut,
            calibration_crossed=bool(crossed),
            alpha=csa["alpha"],
            delta=csa["delta"],
            crossing_boundary=csa["crossing_boundary"],
            assumptions=csa["assumptions"],
            frozen_grid=[
                dict(
                    threshold=c["threshold"],
                    calibration_crossed=c["crossed"],
                    final_evalue=c["eprocess"][-1],
                    running_max=max(c["running_max"]),
                    test300=mask_summary(p <= c["threshold"], y, ids),
                )
                for c in csa["grid"]
            ],
        )
        lanes: Json = {}
        for method in ["SAFER_clopper_pearson", "SCoRE_betting_evalues", "SCRC_hoeffding"]:
            lanes[method] = {}
            for alpha, cell in policy["lane_a"][method]["targets"].items():
                cut = cell["threshold"]
                lanes[method][alpha] = dict(
                    mask_summary(np.zeros(len(y), dtype=bool) if cut is None else p <= cut, y, ids),
                    sealed_calibration=cell,
                )
        out["lane_a_certification_test300"]["arms"][arm] = lanes
        out["pure_cal240_primary_first_fst_cp_test300"]["arms"][arm] = fst
        out["pure_cal240_eclosure_test300"]["arms"][arm] = closure
        progress("calibration_arm_after " + arm)
    pp = work["heads"]["policies"][PRIMARY]["fst_cp"]
    require(
        pp["delta"] == 0.05
        and pp["q_start"] == 0.15
        and pp["targets"]["0.1"]["n_min"] == 29
        and pp["cal240_access_for_sequence"] is False,
        "primary_policy_drift",
    )
    out["pure_cal_primary_fst_certified_alpha01_score"] = int(pp["targets"]["0.1"]["certified"])
    out["pure_cal240_primary_first_fst_cp_test300"].update(
        primary_arm=PRIMARY,
        primary_alpha=0.1,
        n_min=29,
        delta_primary=0.05,
        q_start=0.15,
        certification_score_basis="CAL240 only; TEST error never changes CAL certification",
        assumptions="Selected class-balanced cohorts do not establish binomial sampling or target exchangeability",
    )
    out["pure_cal240_csa_test300"].update(
        diagnostic_only=True,
        scope="Frozen betting-mixture selective-risk adaptation; no FDR or RLVR claim",
    )
    out["pure_cal240_eclosure_test300"].update(
        conditional_accepted_risk_certificate=False,
        scope="Marginal expected wrong-submission loss; empirical conditional risk reported separately",
    )
    out["lane_a_certification_test300"]["scope"] = policy["lane_a"]["scope"]
    out["multialpha_monotonicity_test300"]["passed"] = all(
        cell["passed"] for cell in out["multialpha_monotonicity_test300"]["arms"].values()
    )
    progress("calibration_audits_after no_TEST_tuning")
    return out


def audit(work: Json, labels: Json) -> Json:
    """Reduce every prespecified arm on one aligned outcome vector and shared draws."""
    progress("paired_reduction_before")
    roster = work["test_rows"]
    require(
        set(labels) == {r["item_id"] for r in roster}
        and all(type(v["label"]) is int and v["label"] in (0, 1) for v in labels.values()),
        "label_support",
    )
    y = np.asarray([labels[r["item_id"]]["label"] for r in roster])
    require(len(y) == 300 and int(y.sum()) == 150, "balanced_label_support")
    static, online = panels(work)
    ids = bootstrap_indices(y, DRAWS)
    checksum = canonical_hash(ids.tolist())
    arrays, absolute, boots = [], [], []
    for panel in [static, online]:
        pp, mm, bb = {}, {}, {}
        for arm, values in panel.items():
            progress("paired_arm_before " + arm)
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
            mm[arm]["auroc_ci95"] = np.quantile(bb[arm]["auroc"], [0.025, 0.975]).tolist()
            mm[arm]["brier_ci95"] = np.quantile(bb[arm]["brier"], [0.025, 0.975]).tolist()
            progress("paired_arm_after " + arm)
        arrays.append(pp)
        absolute.append(mm)
        boots.append(bb)

    def paired(j: int, treatment: str, control: str) -> Json:
        return contrast(
            treatment,
            control,
            boots[j][treatment],
            boots[j][control],
            absolute[j][treatment],
            absolute[j][control],
            checksum,
        )

    contrasts = [paired(0, a, CONTROL) for a in STATIC]
    semantic = paired(0, "semantic_residual_energy", "semantic_residual_prob_control")
    touckan = paired(0, "touckan_energy", "kan_tsl_energy")
    transfer = paired(0, "prmbench_transfer", "nlifever_transfer")
    learning = [
        paired(1, a, c)
        for c in [
            ONLINE_CONTROL,
            "adaptive_nlifever_probability_length_rich",
            "frozen_prmbench_prior",
            "frozen_nlifever_prior",
        ]
        for a in ONLINE
    ]
    progress("10000_draw_paired_bootstrap_contrasts_after")
    slices = {}
    for group in DOMAINS:
        ix = np.asarray([i for i, r in enumerate(roster) if r["domain"] == group])
        slices[group] = dict(
            sample_size=len(ix),
            error_count=int(y[ix].sum()),
            descriptive_only=True,
            static_arm_metrics={
                a: metrics(p[ix], y[ix], ["abstain"] * len(ix)) for a, p in arrays[0].items()
            },
            online_arm_metrics={
                a: metrics(p[ix], y[ix], ["abstain"] * len(ix)) for a, p in arrays[1].items()
            },
        )
    cert = certification(work, y, ids)
    rows = [
        dict(
            item_id=r["item_id"],
            cid=r["cid"],
            label=int(y[i]),
            domain=r["domain"],
            answer_token_count=r["token_counts"]["answer"],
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
        )
        for i, r in enumerate(roster)
    ]
    result = dict(
        test_sample_size=300,
        bootstrap_draws=DRAWS,
        shared_draws_checksum=checksum,
        bootstrap_sampling_unit="unique TEST300 cid",
        static_arm_metrics=absolute[0],
        online_arm_metrics=absolute[1],
        paired_bootstrap_contrasts=[*contrasts, semantic, touckan],
        online_bootstrap_contrasts=learning,
        reasoning_vs_factual_transfer_contrast=transfer,
        semantic_residual_secondary_contrast=dict(
            semantic,
            diagnostic_only=True,
            paper_reproduction_claimed=False,
            adaptation="Symmetric seven-value frozen residual transforms; identical linear optimization",
        ),
        touckan_vs_kantsl_contrast=dict(
            touckan,
            diagnostic_only=True,
            paper_reproduction_claimed=False,
            adaptation="Bounded tanh scales and Chebyshev outer coefficients versus cubic spline TSL; no moment-operator claim",
        ),
        transfer_10source_metrics=dict(
            sources=[
                "tool",
                "readme",
                "summ",
                "gsmplus",
                "prmbench",
                "fever_contradiction",
                "qa",
                "dialogue",
                "general",
                "nlifever",
            ],
            head_count=11,
            source_count=10,
            arms={a: absolute[0][a] for a in TRANSFERS},
            contrasts=[c for c in contrasts if c["treatment"] in TRANSFERS],
            diagnostic_only=True,
            target_certificate_claimed=False,
            target="Retained Exp9940 MMLU-Pro Expert-Domain TEST300",
        ),
        per_domain_slices_8=slices,
        **scientific_scores(next(c for c in contrasts if c["treatment"] == PRIMARY), learning),
        **cert,
        rows=rows,
        per_unit_rows=rows,
    )
    progress("eight_domain_and_pure_CAL240_tables_after 21_static_8_online_300_units")
    return result


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Gate all new statements and discovered test consumers; historical health is separate."""
    raw.mkdir(parents=True, exist_ok=True)
    progress("ast_importer_check_before")
    existing = code_importers(ROOT, OWNED, TEST)
    progress("ast_importer_check_after")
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
                "python/carnot/reporting/nlifever_decision_audit_9935.py",
                "scripts/experiments/experiment_9935_v838_nlifever_decision_audit.py",
                "tests/python/test_v838_nlifever_decision_audit_9935.py",
                "scripts/research_conductor.py",
            ],
        ),
    ]
    checks = []
    for name, argv in jobs:
        progress(name + "_before")
        checks.append(
            run(name, argv, raw / "logs", deadline=400 if name == "owned_pytest" else 200)
        )
        progress(name + "_after")
    checks.append(
        dict(
            name="ast_importer_check",
            passed=all(p in tests for p in existing if p.startswith("tests/")),
            observed=existing,
            importer_tests=tests,
            method="Python AST static and literal dynamic imports",
        )
    )
    progress("owned_statement_coverage_before")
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
        missing=missing_count,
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
    progress("owned_statement_coverage_after")
    return checks, coverage


def verifier_check(receipt: Json) -> Json:
    """Accept clean or info-only loaded reports; all malformed/crash outcomes fail closed."""
    result = dict(receipt)
    try:
        payload = read(receipt["stdout_reference"])
        reports = payload["reports"]
        passed = (
            (not receipt["timed_out"])
            and receipt["exit_code"] in (0, 1)
            and len(reports) >= 1
            and all(
                bool(r.get("loaded"))
                and int(r.get("max_severity", 99)) <= 0
                and all(f.get("severity") == "info" for f in r.get("flags", []))
                for r in reports
            )
        )
        result.update(
            verifier_report=payload,
            passed=bool(passed),
            max_severity=max((int(r.get("max_severity", 99)) for r in reports), default=99),
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        result.update(passed=False, error=str(error))
    return result


def artifact_checks(path: Path, raw: Path) -> list[Json]:
    """Run cold replay and independent artifact guards before canonical publication."""
    checks = []
    py = str(ROOT / ".venv/bin/python")
    for name, argv in [
        (
            "cold_replay",
            [
                "env",
                "--unset=PYTHONPATH",
                "--chdir=/tmp",
                py,
                str(ROOT / CLI),
                "--cold-replay",
                str(path),
            ],
        ),
        ("verifier_check", [py, "scripts/adversarial_verify.py", "--json", str(path)]),
        ("row_lint", [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(path)]),
    ]:
        progress(name + "_before")
        receipt = run(name, argv, raw, deadline=200)
        if name == "verifier_check":
            receipt = verifier_check(receipt)

        checks.append(receipt)
        progress(name + "_after")
    return checks


def health_run(raw: Path) -> Json:
    """Bound old E2E and full-suite runs; retain logs of every failure and timeout."""
    began = time.monotonic()
    receipts = []
    for name, argv, deadline in [
        (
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
            60,
        ),
        ("repository_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], 120),
    ]:
        progress(name + "_before affects_gate=false")
        receipts.append(run(name, argv, raw, deadline=deadline))
        progress(name + "_after affects_gate=false")
    return dict(
        ran=receipts,
        passed=[r["name"] for r in receipts if r["passed"]],
        failed=[r["name"] for r in receipts if not r["passed"] and not r["timed_out"]],
        timeouts=[r["name"] for r in receipts if r["timed_out"]],
        observed_test_failures=[r for r in receipts if not r["passed"]],
        wall_time_s=time.monotonic() - began,
        affects_gate=False,
    )


def metadata(date: str) -> Json:
    """Pin this audit's identity before any artifact may claim completion."""
    return dict(
        experiment_id=9960,
        task_id="exp9960-mmlupro-decision-audit",
        milestone="2026.12.840",
        run_date=date,
        gate_policy=POLICY,
        inference_substrate="no_model_load_v840_mmlupro_decision_audit",
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        generated_tokens=0,
        verifier_is_oracle=False,
        random_seed=SEED,
    )


def new_clock(started: int, started_at: str) -> Json:
    """Start a fresh execution clock from runner entry, independent of files on disk."""
    return dict(started_ns=started, started_at=started_at, boundary_ns=started, phases={})


def finish(clock: Json, name: str, raw: Path) -> None:
    """Append one disjoint measured span; closed phases can never be overwritten."""
    require(name not in clock["phases"], "duplicate_phase")
    ended = time.monotonic_ns()
    cell = dict(
        start_monotonic_ns=clock["boundary_ns"],
        end_monotonic_ns=ended,
        duration_s=(ended - clock["boundary_ns"]) / 1e9,
    )
    clock["phases"][name] = cell
    clock["boundary_ns"] = ended
    with (raw / "phase_timings.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(phase=name, **cell)) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    progress(name + "_after")


def build(
    work: Json, data: Json, checks: list[Json], coverage: Json, health: Json, date: str, clock: Json
) -> Json:
    """A fully measured null is complete; only the joint primary endpoint yields positive."""
    complete = bool(
        REQUIRED <= {c["name"] for c in checks}
        and all(c["passed"] for c in checks)
        and coverage["percent_covered"] == 100.0
        and coverage["excluded"] == 0
    )
    verdict = (
        ("positive" if data["prospective_energy_increment_score"] == 1 else "null")
        if complete
        else "disqualified"
    )
    ended = time.monotonic_ns()
    return dict(
        data,
        **metadata(date),
        duration_s=(ended - clock["started_ns"]) / 1e9,
        task_started_at=clock["started_at"],
        task_ended_at=datetime.now(UTC).isoformat(),
        task_started_monotonic_ns=clock["started_ns"],
        task_ended_monotonic_ns=ended,
        phase_timings_s=deepcopy(clock["phases"]),
        phase_timing_basis="append-only disjoint measured monotonic start/end spans since runner entry; no filesystem mtime; durations never gate",
        runner_identity=dict(cli=CLI, python=sys.executable, pid=os.getpid()),
        task_classification="synthesis_only",
        target_model=work["target_model"],
        health_run=health,
        honest_verdict=f"complete_{verdict}_v840_mmlupro_decision_audit",
        verdict_class=verdict,
        mmlupro_audit_complete_score=int(complete),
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
        code_references=[reference(ROOT / p) for p in [*OWNED, TEST, SPEC]],
        inspection_root=str(ROOT),
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        verifier_check=next(
            (c for c in checks if c["name"] == "verifier_check"),
            dict(passed=False, max_severity=None),
        ),
        methodology="Deterministic CPU synthesis over SHA256-authenticated Exp9940/9957/9958/9959 static/transfer and online seals, authenticated before one evaluator read. GAP-ORACLE-DISTINCT error detection on N=300 unique question IDs. All 21 static and eight online arms share 10,000 paired replacement draws, seed 9940, linear percentile CI95, average-rank AUROC and Brier. Positive effects mean AUROC(t)-AUROC(c), Brier(c)-Brier(t). Both primary lower bounds >0 alone yield positive. Online signal requires a matched energy/probability contrast with either lower bound >0; descriptive, uncorrected. Symmetric semantic-residual and TOUCKAN/TSL comparisons, ten source regimes, eight domains, frozen CAL240 methods. No TEST selection or fitting, no model loading or inference. Health has no gate authority.",
        scientific_limitations=[
            "Balanced selected MMLU-Pro cohort; target exchangeability and binomial sampling are unestablished.",
            "Auxiliary transfer, online, semantic, TOUCKAN and domain comparisons have no multiplicity correction.",
            "Ten source regimes provide eleven transfer heads on one target cohort; independent_generalization_score denotes the primary heldout cohort contrast only.",
            "Semantic residual, TOUCKAN, CLIFT and other methods are sealed adaptations, not full paper reproductions.",
            "Selective risk, marginal loss, prediction-set coverage and FDR are distinct; no target guarantee or RLVR claim.",
        ],
        reproducibility_checksum=canonical_hash(data),
        current_work_receipts=build_current_work_receipt(
            run_id=str(clock["started_ns"]),
            owner_pid=os.getpid(),
            events=[],
            inference_substrate="no_model_load_v840_mmlupro_decision_audit",
            inference_substrate_class="no_model_load",
            inference_substrate_details=dict(operation="authenticated_unique_cid_paired_bootstrap"),
            execution_venue="host",
            started_monotonic_ns=clock["started_ns"],
            ended_monotonic_ns=ended,
        ),
    )


def replay(path: Path) -> Json:
    """Recompute immutable reductions and reject changed bytes without evaluator IO."""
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
            for key in ["stdout_reference", "stderr_reference"]:
                if key in check:
                    require(reference(Path(check[key]["path"])) == check[key], "gate_log_drift")
        clock = new_clock(value["task_started_monotonic_ns"], value["task_started_at"])
        clock["phases"] = value["phase_timings_s"]
        rebuilt = build(
            work,
            data,
            value["gate_check_summary"],
            value["owned_statement_coverage"],
            value["health_run"],
            value["run_date"],
            clock,
        )
        identity = [
            *metadata(value["run_date"]),
            "honest_verdict",
            "verdict_class",
            "mmlupro_audit_complete_score",
            "target_model",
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
    """Measure from runner entry and publish only after owned checks and bounded health."""
    started = time.monotonic_ns()
    started_at = datetime.now(UTC).isoformat()
    progress("runner_entry_before execution_clock_initialized")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261208")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--cold-replay", type=Path)
    args = parser.parse_args(argv)
    if args.cold_replay:
        result = replay(args.cold_replay)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    raw = args.output.parent / "raw" / NAME / str(started)
    raw.mkdir(parents=True, exist_ok=True)
    clock = new_clock(started, started_at)
    compact_json(
        raw / "task_start.json",
        dict(task_started_monotonic_ns=started, task_started_at=started_at, gate_policy=POLICY),
    )
    work = authenticate(ROOT)
    finish(clock, "01_authentication", raw)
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
    finish(clock, "02_label_open_or_recovery", raw)
    progress("scientific_reduction_before")
    data = audit(work, labels)
    finish(clock, "03_scientific_reduction", raw)
    require((time.monotonic_ns() - started) / 1e9 < 3300, "measurement_budget_exhausted")
    progress("owned_gates_before")
    checks, coverage = qualify(raw / "checks")
    finish(clock, "04_owned_gates", raw)
    health = dict(ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False)
    candidate = raw / "candidate.json"
    compact_json(candidate, build(work, data, checks, coverage, health, args.date, clock))
    checks += artifact_checks(candidate, raw / "artifact_checks")
    finish(clock, "05_artifact_gates", raw)
    require(
        all(c["passed"] for c in checks) and REQUIRED <= {c["name"] for c in checks},
        "owned_gates_failed",
    )
    progress("post_gate_health_before affects_gate=false")
    health = health_run(raw / "health")
    finish(clock, "06_health", raw)
    progress("publication_before")
    compact_json(candidate, build(work, data, checks, coverage, health, args.date, clock))
    final_checks = artifact_checks(candidate, raw / "final_checks")
    require(all(c["passed"] for c in final_checks), "final_artifact_checks_failed")
    finish(clock, "07_publication_verification", raw)
    value = build(work, data, checks, coverage, health, args.date, clock)
    value["final_artifact_checks"] = final_checks
    value["phase_timing_log_reference"] = reference(raw / "phase_timings.jsonl")
    compact_json(candidate, value)
    require(value["mmlupro_audit_complete_score"] == 1, "incomplete_publication")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_bytes(candidate.read_bytes())
    temporary.replace(args.output)
    progress(
        "FINAL "
        + json.dumps(
            dict(
                output=str(args.output),
                verdict=value["honest_verdict"],
                complete=value["mmlupro_audit_complete_score"],
                primary=value["prospective_energy_increment_score"],
                online=value["shifted_learning_signal_score"],
                test300_label_open_count=1,
                coverage=coverage["percent_covered"],
            )
        )
    )
    return 0
