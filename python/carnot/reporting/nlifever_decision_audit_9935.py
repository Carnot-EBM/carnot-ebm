"""REQ-NLIFEVER-9935: reduce sealed NLI-FEVER predictions after one label opening.

The selected cohort tests extrinsic grounding. Calibration remains frozen so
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
from scipy.stats import rankdata

from carnot.reporting.current_work_receipt import build_current_work_receipt, canonical_hash
from carnot.reporting.prospective_decision_audit_9801 import metrics, read, reference, require
from carnot.reporting.summ_decision_audit_9896 import compact_json
from carnot.reporting.v828_contract import run, verifier_check
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9935_v838_nlifever_decision_audit"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v838_nlifever_decision_audit_9935.py"
SPEC = "openspec/capabilities/v838-nlifever-audit-9935/spec.md"
OWNED = ["python/carnot/reporting/nlifever_decision_audit_9935.py", CLI]
POLICY, SEED, DRAWS = "current_milestone_only_v1", 9927, 10000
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
]
STATIC = [
    PRIMARY,
    CONTROL,
    "combined_rich",
    "temporal_bipartite_energy",
    "temporal_bipartite_prob_control",
    "kan_tsl_energy",
    "svgp_kan_energy",
    "legacy_raw_energy",
    "length_only",
    *TRANSFERS,
]
ONLINE = [
    "frozen_fever_prior",
    "frozen_summ_prior",
    "adaptive_localized_energy",
    "adaptive_summ_warm_localized_energy",
    "adaptive_scale_bias",
    "adaptive_kan_tsl_refit",
    "adaptive_kan_cl_refit",
    ONLINE_CONTROL,
]
GROUPS = ["short", "medium", "long"]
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
    "results/experiment_9927_v838_nlifever_cohort_authority.json": "sha256:14a03a571c2d6ee1696922e9006bfbdf501072b740758b6a8107eb882934d62f",
    "results/experiment_9932_v838_nlifever_admission.json": "sha256:edcbfbde67334c2ad26f50781d72a0e536e470031142ab0f8db37719dfdba459",
    "results/experiment_9933_v838_nlifever_prospective_energy.json": "sha256:336196c8f8a574c567e585dd8bea1f0bc56b9edf3cbd9ca13f05862e1007f62c",
    "results/experiment_9934_v838_nlifever_shifted_self_learning.json": "sha256:cbdbfff385254d0c438033814196dd23209dfde0abd5cfaf636be2c0f153a618",
}
LABEL_PIN = "sha256:d3594cf540f0f41cc23eac85aa14b4b2d10757c2cf8137a2969edba12b30f6e6"


def progress(message: str) -> None:
    """Flush boundaries so the operator can distinguish numerical work from a stall."""
    print("[exp9935] " + message, flush=True)


def authenticate(root: Path) -> Json:
    """Authenticate exact public bytes without hashing or decoding the evaluator."""
    progress("authentication_before labels_closed")
    refs: Json = {}
    cache: Json = {}

    def load(ref: Json) -> Json:
        require("evaluator_labels" not in ref["path"], "evaluator_in_authentication")
        path = ref["path"]
        if path not in cache:
            cache[path] = read(ref) if Path(path).suffix == ".json" else {}
            require(reference(Path(path)) == ref, "reference_hash")
            refs[path] = ref
        require(refs[path] == ref, "conflicting_reference")
        value: Json = cache[path]
        return value

    top = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    cohort, admission, static, online = [load(r) for r in top]
    for obj, number, key in zip(
        [cohort, admission, static, online],
        [9927, 9932, 9933, 9934],
        [
            "nlifever_cohort_authority_ready_score",
            "nlifever_admission_ready_score",
            "nlifever_static_predictions_ready_score",
            "nlifever_online_predictions_ready_score",
        ],
        strict=True,
    ):
        require(
            type(obj["experiment_id"]) is int
            and obj["experiment_id"] == number
            and obj["milestone"] == "2026.12.838"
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
    protocol = load(cohort["protocol_reference"])
    require(
        protocol["bootstrap"] == dict(draws=10000, paired=True, seed=SEED, unit="unique cid")
        and protocol["primary"] == PRIMARY
        and protocol["comparator"] == CONTROL,
        "protocol_drift",
    )
    fst = protocol["pure_cal240"]["fst_cp"]
    require(
        fst["n_min"] == 29
        and fst["delta_primary"] == 0.05
        and fst["q_start"] == 0.15
        and fst["alpha"] == 0.1,
        "fst_protocol",
    )
    role = load(cohort["role_seal_reference"])
    require(
        role["public_roster_reference"] == cohort["public_roster_reference"]
        and role["protocol_reference"] == cohort["protocol_reference"]
        and role["roles_sealed_timestamp_ns"] < cohort["label_materialization_timestamp_ns"],
        "role_seal_order",
    )
    roster = load(cohort["public_roster_reference"])["rows"]
    require(
        len(roster) == len({r["item_id"] for r in roster}) == len({r["cid"] for r in roster}) == 900
        and [r["static_role"] for r in roster]
        == ["TRAIN360"] * 360 + ["CAL240"] * 240 + ["TEST300"] * 300,
        "roster_support",
    )
    test = roster[600:]
    wanted = {r["item_id"] for r in test}
    require(all(r["source_split"] == "dev" for r in test), "official_dev_support")
    ss = load(static["prediction_seal_reference"])
    full, heads = [load(static[k]) for k in ["full_prediction_reference", "fitted_heads_reference"]]
    require(
        ss["full_prediction_reference"] == static["full_prediction_reference"]
        and ss["fitted_heads_reference"]
        == full["fitted_heads_reference"]
        == static["fitted_heads_reference"]
        and ss["payload_sha256"] == canonical_hash(full["rows"])
        and ss["test300_label_access_count"] == 0
        and ss["predictions_per_item"] == 19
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
    for obj in [ss, static]:
        require(
            all(not wanted.intersection(e.get("label_item_ids", [])) for e in obj["access_audit"]),
            "test_exposure",
        )
    osr = load(online["online_prediction_seal_reference"])
    require(
        osr["seal_checksum"]
        == canonical_hash({k: v for k, v in osr.items() if k != "seal_checksum"}),
        "online_seal_checksum",
    )
    op = load(osr["prediction_reference"])
    require(
        osr["prediction_reference"] == online["online_predictions_reference"]
        and op["test_labels_accessed"] is False
        and op["label_access_roles"] == ["TRAIN360"],
        "online_seal",
    )
    for obj in [cohort, admission, static, online]:
        rr = obj["source_references"]
        for ref in rr.values() if isinstance(rr, dict) else rr:
            load(ref)
    for key in ["heads_reference", "work_reference"]:
        load(osr[key])
    for ref in osr["checkpoint_references"]:
        load(ref)
    for key in ["shard_A_reference", "shard_B_reference", "shard_C_reference"]:
        load(cohort[key])
    work = dict(
        test_rows=test,
        static_rows=full["rows"][600:],
        online_rows=[r for r in op["rows"] if r["role"] == "TEST300"],
        heads=heads,
        protocol=protocol,
        source_references=list(refs.values()),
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
    progress("authentication_after static_and_online_seals_valid labels_closed")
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
    labels = {r["item_id"]: dict(label=r["label"]) for r in selected}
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


def bootstrap_distribution(p: Any, y: Any, ids: Any) -> Json:
    """Compute each arm once using average ranks so repeated scores receive fair ties."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    require(p.shape == y.shape and y.ndim == 1, "bootstrap_support")
    auc, brier = [], []
    for start in range(0, len(ids), 1000):
        yy, pp = y[ids[start : start + 1000]], p[ids[start : start + 1000]]
        n1 = yy.sum(1)
        auc.extend(
            (
                (np.sum(rankdata(pp, axis=1) * yy, axis=1) - n1 * (n1 + 1) / 2)
                / (n1 * (len(y) - n1))
            ).tolist()
        )
        brier.extend(np.mean((pp - yy) ** 2, axis=1).tolist())
        progress(f"paired_bootstrap {min(start + 1000, len(ids))}/{len(ids)}")
    return dict(auroc=np.asarray(auc), brier=np.asarray(brier))


def contrast(t: str, c: str, bt: Json, bc: Json, mt: Json, mc: Json, checksum: str) -> Json:
    """Orient both endpoints toward improvement: higher AUROC and lower Brier."""
    result: Json = dict(
        treatment=t,
        control=c,
        draws=len(bt["auroc"]),
        seed=SEED,
        replacement=True,
        quantile_method="linear",
        direction="positive favors treatment",
        sampling_unit="unique TEST300 cid",
        shared_draws_checksum=checksum,
    )
    for key in ["auroc", "brier"]:
        sign = 1 if key == "auroc" else -1
        lo, hi = np.quantile(sign * (bt[key] - bc[key]), [0.025, 0.975], method="linear")
        result[key] = dict(
            point=sign * (mt[key] - mc[key]),
            lower=float(lo),
            upper=float(hi),
            ci95=[float(lo), float(hi)],
        )
    return result


def mask_summary(mask: Any, y: Any, ids: Any, population: Any = None) -> Json:
    """Separate accepted conditional risk from marginal loss, including empty acceptance."""
    mask, y = np.asarray(mask, dtype=bool), np.asarray(y)
    group = (
        np.ones(len(y), dtype=bool) if population is None else np.asarray(population, dtype=bool)
    )
    mask = mask & group
    require(bool(group.any()), "empty_population")
    n = int(mask.sum())
    counts, errors, denoms = mask[ids].sum(1), (mask * y)[ids].sum(1), group[ids].sum(1)
    valid = counts > 0
    nonempty = denoms > 0
    return dict(
        sample_size=int(group.sum()),
        accepted_count=n,
        accepted_error_count=int(y[mask].sum()),
        accepted_coverage=n / int(group.sum()),
        accepted_error=float(y[mask].mean()) if n else "undefined_no_accepted_items",
        expected_wrong_submission_loss=float(np.sum(mask * y) / group.sum()),
        accepted_coverage_ci95=np.quantile(
            counts[nonempty] / denoms[nonempty], [0.025, 0.975]
        ).tolist(),
        wrong_submission_loss_ci95=np.quantile(
            errors[nonempty] / denoms[nonempty], [0.025, 0.975]
        ).tolist(),
        accepted_error_ci95_nonempty_draws=np.quantile(
            errors[valid] / counts[valid], [0.025, 0.975]
        ).tolist()
        if valid.any()
        else "undefined_no_accepted_draws",
        empty_bootstrap_draws=int((~valid).sum()),
    )


def scientific_scores(fair: Json, online: list[Json]) -> Json:
    """The confirmatory item score needs both endpoints; auxiliary gains cannot rescue it."""
    primary = all(fair[k]["lower"] > 0 for k in ["auroc", "brier"])
    learning = any(
        c["treatment"] in ["adaptive_localized_energy", "adaptive_summ_warm_localized_energy"]
        and c["control"] == ONLINE_CONTROL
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
    names = ["primary_first_fst_cp", "hgcrc", "dscp", "csa", "eclosure"]
    out: Json = {
        f"pure_cal240_{k}_test300": dict(arms={}, target_certificate_claimed=False) for k in names
    }
    out["lane_a_certification_test300"] = dict(arms={}, target_certificate_claimed=False)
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
        hg = policy["hgcrc"]
        hgmask = np.asarray(
            [
                hg["groups"][r["evidence_length_tertile"]]["threshold"] is not None
                and v["probability"] <= hg["groups"][r["evidence_length_tertile"]]["threshold"]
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
                    np.asarray([r["evidence_length_tertile"] == g for r in work["test_rows"]]),
                ),
                sealed_calibration=hg["groups"][g],
            )
            for g in GROUPS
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
        assumptions="Binomial sampling and target exchangeability unestablished; TEST is official-dev, CAL is train",
    )
    out["pure_cal240_csa_test300"].update(
        diagnostic_only=True,
        protocol_scope_difference="Exp9927 CSA text describes faithful-null BH/e-BH; Exp9933 sealed CSA is instead a selective-risk betting-mixture adaptation. This audit evaluates the sealed adaptation and makes no FDR claim.",
    )
    out["pure_cal240_eclosure_test300"].update(
        conditional_accepted_risk_certificate=False,
        scope="Marginal expected wrong-submission loss; empirical conditional risk reported separately",
    )
    out["lane_a_certification_test300"]["scope"] = policy["lane_a"]["scope"]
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
    temporal = paired(0, "temporal_bipartite_energy", "temporal_bipartite_prob_control")
    transfer = paired(0, "summ_transfer", "fever_contradiction_transfer")
    learning = [paired(1, a, c) for c in [ONLINE_CONTROL, "frozen_fever_prior"] for a in ONLINE]
    slices = {}
    for group in GROUPS:
        ix = np.asarray([i for i, r in enumerate(roster) if r["evidence_length_tertile"] == group])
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
            source_split=r["source_split"],
            label=int(y[i]),
            evidence_length_tertile=r["evidence_length_tertile"],
            answer_token_count=r["answer_token_count"],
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
        paired_bootstrap_contrasts=[*contrasts, temporal],
        online_bootstrap_contrasts=learning,
        cross_regime_extrinsic_vs_contradiction_transfer_contrast=transfer,
        physics_enriched_secondary_contrast=dict(
            temporal,
            citations=["https://arxiv.org/abs/2512.05156", "https://arxiv.org/abs/2608.18115"],
            diagnostic_only=True,
            paper_reproduction_claimed=False,
            adaptation="Frozen seven-statistic temporal/bipartite features, not latent-topic convex optimization or a 33-feature BiGRU",
        ),
        transfer_9source_metrics=dict(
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
            ],
            head_count=10,
            source_count=9,
            arms={a: absolute[0][a] for a in TRANSFERS},
            contrasts=[c for c in contrasts if c["treatment"] in TRANSFERS],
            diagnostic_only=True,
            target_certificate_claimed=False,
            target="pietrolesci/nli_fever official-dev SUPPORTS versus NOT ENOUGH INFO",
        ),
        evidence_length_tertile_slices=slices,
        **scientific_scores(next(c for c in contrasts if c["treatment"] == PRIMARY), learning),
        **cert,
        rows=rows,
        per_unit_rows=rows,
    )
    progress("paired_reduction_after 19_static_8_online_300_units")
    return result


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Gate all new statements and discovered test consumers; historical health is separate."""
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
                "python/carnot/reporting/tool_decision_audit_9922.py",
                "scripts/experiments/experiment_9922_v837_tool_decision_audit.py",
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
    return checks, coverage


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
            receipt["max_severity"] = max(
                (r["max_severity"] for r in receipt.get("verifier_report", {}).get("reports", [])),
                default=2,
            )
            receipt["passed"] = receipt["passed"] and receipt["max_severity"] == 0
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
        experiment_id=9935,
        task_id="exp9935-nlifever-decision-audit",
        milestone="2026.12.838",
        run_date=date,
        gate_policy=POLICY,
        inference_substrate="no_model_load_v838_nlifever_decision_audit",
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
        honest_verdict=f"complete_{verdict}_v838_nlifever_decision_audit",
        verdict_class=verdict,
        nlifever_audit_complete_score=int(complete),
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
        methodology="Authenticate pinned Exp9927/9932/9933/9934 plus both prediction seals before one evaluator read. N=300 official-dev unique cids. All 19 static and eight online arms share 10,000 paired replacement draws, seed 9927, percentile CI95, average-rank AUROC and Brier. Positive effects mean AUROC(t)-AUROC(c), Brier(c)-Brier(t). Joint primary lower bounds >0 alone yield a positive verdict. Online signal uses eligible localized arms versus matched adaptive probability, either endpoint lower>0. Frozen CAL240 policies, no TEST selection or fitting, no model loading or inference. Health has no gate authority.",
        scientific_limitations=[
            "Balanced selected official-dev cohort; target exchangeability and binomial sampling are unestablished.",
            "Auxiliary transfer, online, temporal and tertile comparisons have no multiplicity correction.",
            "Nine source regimes provide ten transfer heads, not nine independent target cohorts.",
            "Temporal/bipartite features are frozen adaptations, not reproductions of either cited paper.",
            "CSA sealed implementation differs from protocol prose; selective risk, marginal loss and FDR remain distinct.",
        ],
        reproducibility_checksum=canonical_hash(data),
        current_work_receipts=build_current_work_receipt(
            run_id=str(clock["started_ns"]),
            owner_pid=os.getpid(),
            events=[],
            inference_substrate="no_model_load_v838_nlifever_decision_audit",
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
            "nlifever_audit_complete_score",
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
    parser.add_argument("--date", default="20261207")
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
    require(value["nlifever_audit_complete_score"] == 1, "incomplete_publication")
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
                complete=value["nlifever_audit_complete_score"],
                primary=value["prospective_energy_increment_score"],
                online=value["shifted_learning_signal_score"],
                test300_label_open_count=1,
                coverage=coverage["percent_covered"],
            )
        )
    )
    return 0
