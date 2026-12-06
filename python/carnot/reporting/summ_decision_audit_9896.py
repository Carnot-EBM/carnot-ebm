"""REQ-REPORT-9896: reduce sealed summarization predictions after one label opening.

Scientific scores use frozen comparisons. Conditional accepted risk, marginal
loss and false discoveries retain their separate meanings and assumptions.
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

from carnot.reporting import gsmplus_decision_audit_9883 as prior
from carnot.reporting.current_work_receipt import build_current_work_receipt, canonical_hash
from carnot.reporting.prospective_decision_audit_9801 import crc_phase, read, reference, require
from carnot.reporting.v828_contract import run, verifier_check
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9896_v835_summ_decision_audit"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v835_summ_decision_audit_9896.py"
OWNED = ["python/carnot/reporting/summ_decision_audit_9896.py", CLI]
POLICY, SEED, DRAWS = "current_milestone_only_v1", 9888, 10000
PRIMARY, CONTROL = prior.PRIMARY, prior.CONTROL
CONTROLS = [CONTROL, "legacy_raw_energy", "energy_donor", "length_only"]
SOURCES = ["qa", "dialogue", "fever", "prmbench", "gsmplus", "general"]
STATIC = [a for a in prior.STATIC if a != "frozen_prmbench_combined_transfer"] + [
    "frozen_gsmplus_localized_transfer",
    "frozen_qa_combined_transfer",
]
ONLINE = ["frozen_qa_prior", *prior.ONLINE[1:]]
ONLINE_CONTROLS = ["frozen_qa_prior", "adaptive_probability_length_rich"]
METHODS, ALPHAS = prior.METHODS, prior.ALPHAS
REQUIRED = prior.REQUIRED
PINS = {
    "results/experiment_9888_v835_summ_cohort_authority.json": "sha256:87da91eddd429425bfd949a275eb4184c6fa6f5694e75ca3b5d5d76ba1f35635",
    "results/experiment_9893_v835_summ_admission.json": "sha256:c5a84ef662da8814fc133820fad78283ac224f6081f951dbde05d607b3bcb909",
    "results/experiment_9894_v835_summ_prospective_energy.json": "sha256:f76338b306abed9f4450b22324990574786a334d33fdfec4c8c11139a9fddf12",
    "results/experiment_9895_v835_summ_shifted_self_learning.json": "sha256:3c961f94f01b9394eabd23deb47576cde044821764cb842ea9250df52040e83a",
}
LABEL_PIN = "sha256:40e88b70fe89abe0b187101c2f19a50f030530041340480cb40692e2e940623b"
metrics, compact_json = prior.metrics, prior.compact_json


def progress(message: str) -> None:
    """Keep each phase and long computation visible to the operator."""
    print(f"[exp9896] {message}", flush=True)


def authenticate(root: Path) -> Json:
    """Verify the public custody graph without reading any evaluator bytes."""
    started = time.monotonic_ns()
    progress("authentication_before labels_closed")
    refs = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    cohort, admission, static, online = [read(r) for r in refs]
    for value, number, key in zip(
        [cohort, admission, static, online],
        [9888, 9893, 9894, 9895],
        [
            "summ_cohort_authority_ready_score",
            "summ_admission_ready_score",
            "summ_static_predictions_ready_score",
            "summ_online_predictions_ready_score",
        ],
        strict=True,
    ):
        require(
            type(value["experiment_id"]) is int
            and value["experiment_id"] == number
            and value["milestone"] == "2026.12.835"
            and value[key] == 1,
            "upstream_identity_or_readiness",
        )
    require(
        cohort["evaluator_labels_unopened"]
        and admission["label_access_count"] == 0
        and admission["evaluator_vault_opened"] is False,
        "upstream_exposure",
    )
    require(cohort["evaluator_labels_reference"]["sha256"] == LABEL_PIN, "label_pin")
    for producer in (static, online):
        require(
            producer["test300_label_access_count"] == 0
            and producer["test300_labels_accessed"] is False,
            "producer_exposure",
        )
    public = read(cohort["seal_reference"])
    protocol = read(cohort["protocol_reference"])
    require(
        public["protocol_reference"] == cohort["protocol_reference"]
        and public["public_roster_reference"] == cohort["public_roster_reference"]
        and protocol == cohort["preregistered_protocol"],
        "public_seal_drift",
    )
    expected = dict(draws=10000, seed=SEED, sample_size=300, paired=True)
    fst = protocol["zero_leakage_pure_cal150"]["fst_cp"]
    require(
        all(protocol["bootstrap"][k] == v for k, v in expected.items())
        and protocol["primary"] == PRIMARY
        and protocol["comparator"] == CONTROL
        and fst["delta_primary"] == 0.05
        and fst["primary_alpha"] == 0.1
        and fst["support_plans"]["0.1"]["n_min"] == 29,
        "protocol_drift",
    )
    roles = read(cohort["role_seal_reference"])
    require(
        roles["sealed_monotonic_ns"]
        == public["roles_sealed_monotonic_ns"]
        < public["label_assignment_monotonic_ns"],
        "role_seal_order",
    )
    roster = read(cohort["public_roster_reference"])["rows"]
    test = [
        {
            k: r[k]
            for k in (
                "item_id",
                "document_sha256",
                "answer_token_count",
                "summary_length_tertile",
                "static_role",
            )
        }
        for r in roster
        if r["static_role"] == "TEST300"
    ]
    wanted = {r["item_id"] for r in test}
    require(
        len(roster) == len({r["document_sha256"] for r in roster}) == 900
        and len(test) == len(wanted) == 300,
        "document_identity_support",
    )
    ss, osr = (
        read(static["prediction_seal_reference"]),
        read(online["online_prediction_seal_reference"]),
    )
    links = {k: ss[k] for k in ("full_prediction_reference", "fitted_heads_reference")}
    require(
        all(static[k] == v for k, v in links.items())
        and ss["payload_sha256"] == canonical_hash(links)
        and ss["source_references"] == static["source_references"]
        and ss["source_references"]["authority"] == refs[0]
        and ss["source_references"]["admission"] == refs[1]
        and ss["source_references"]["public_seal"] == cohort["seal_reference"]
        and ss["full_item_count"] == 900
        and ss["predictions_per_item"] == 15,
        "static_seal_link",
    )
    require(
        ss["test300_label_access_count"] == osr["test300_label_access_count"] == 0
        and osr["test300_labels_accessed"] is False
        and osr["heads_reference"] == online["fitted_online_heads_reference"]
        and osr["prediction_reference"] == online["online_prediction_reference"],
        "online_seal_link",
    )
    require(static["cal150_touched_before_pure_cert"] is False, "pure_cal_provenance")
    for producer in (static, ss):
        for event in producer["access_audit"]:
            require(not wanted.intersection(event.get("label_item_ids", [])), "TEST300_exposure")
    full = read(links["full_prediction_reference"])
    require(
        full["fitted_heads_reference"] == links["fitted_heads_reference"]
        and len(full["rows"]) == len({r["item_id"] for r in full["rows"]}) == 900,
        "full_prediction_support",
    )
    require(read(osr["prediction_reference"])["rows"] == osr["rows"], "online_prediction_drift")
    features = read(admission["admitted_views_reference"])["static"]["splits"]["TEST300"]
    require(len(features) == 300 and {r["item_id"] for r in features} == wanted, "feature_support")
    refs += [
        cohort[k]
        for k in (
            "seal_reference",
            "protocol_reference",
            "public_roster_reference",
            "role_roster_reference",
            "role_seal_reference",
        )
    ]
    refs += [
        static["prediction_seal_reference"],
        *links.values(),
        online["online_prediction_seal_reference"],
        osr["prediction_reference"],
        osr["heads_reference"],
        *osr["checkpoint_references"],
        admission["admitted_views_reference"],
    ]
    for producer in (admission, static, online):
        sources = producer["source_references"]
        refs += list(sources.values()) if isinstance(sources, dict) else sources
    unique = {r["path"]: r for r in refs}
    for ref in unique.values():
        require(
            Path(ref["path"]).resolve()
            != Path(cohort["evaluator_labels_reference"]["path"]).resolve(),
            "evaluator_in_authentication",
        )
        read(ref)
    heads = read(links["fitted_heads_reference"])
    require(heads["protocol"] == protocol, "head_protocol_drift")
    work = dict(
        started_monotonic_ns=started,
        test_rows=test,
        static_rows=[r for r in full["rows"] if r["item_id"] in wanted],
        online_rows=osr["rows"],
        heads=heads,
        protocol=protocol,
        feature_rows=features,
        source_references=list(unique.values()),
        label_reference=cohort["evaluator_labels_reference"],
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
    labels = {r["item_id"]: r["label"] for r in selected}
    require(
        len(selected) == len(labels) == 300
        and set(labels) == wanted
        and all(type(v) is int and v in (0, 1) for v in labels.values()),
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
    """Reject missing or duplicate units and preserve exact paired ordering."""
    roster = work["test_rows"]
    wanted = {r["item_id"] for r in roster}
    rows = work["static_rows"]
    by_id = {r["item_id"]: r for r in rows}
    require(
        len(rows) == len(by_id) == len(wanted) == 300
        and set(by_id) == wanted
        and all(
            r["static_role"] == "TEST300" and set(r["arms"]) == set(r["pure_arms"]) == set(STATIC)
            for r in rows
        ),
        "static_support",
    )
    static = {arm: [by_id[r["item_id"]]["arms"][arm] for r in roster] for arm in STATIC}
    online = {}
    require(
        len(work["online_rows"]) == len(wanted) * len(ONLINE)
        and {r["arm"] for r in work["online_rows"]} == set(ONLINE),
        "online_support",
    )
    for arm in ONLINE:
        rr = [r for r in work["online_rows"] if r["arm"] == arm]
        lookup = {r["item_id"]: r for r in rr}
        require(
            len(rr) == len(lookup) == 300
            and set(lookup) == wanted
            and all(r["role"] == "TEST300" and r["block"] == 15 for r in rr),
            "online_arm_support",
        )
        online[arm] = [
            dict(
                probability=lookup[r["item_id"]]["p_error"],
                decision=lookup[r["item_id"]]["decision"],
            )
            for r in roster
        ]
    values = [
        *static.values(),
        *online.values(),
        *[[r["pure_arms"][arm] for r in rows] for arm in STATIC],
    ]
    require(
        all(
            type(r["probability"]) in (int, float)
            and math.isfinite(r["probability"])
            and 0 <= r["probability"] <= 1
            and r["decision"] in ("accept", "reject", "abstain")
            for rr in values
            for r in rr
        ),
        "prediction_support",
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
        sampling_unit="independent TEST300 document",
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


def scientific_scores(absolute: Json, bounds: list[Json], online: list[Json], y: Any) -> Json:
    """Apply predeclared strict bounds; never rescue a one-control online win."""
    primary = {c["control"]: c for c in bounds if c["treatment"] == PRIMARY}
    fair = primary[CONTROL]
    t, c = absolute[PRIMARY], absolute[CONTROL]
    independent = (
        len(y) == 300
        and int(np.sum(y)) == 150
        and t["accepted_count"] > 0
        and c["accepted_count"] > 0
        and t["accepted_error"] <= c["accepted_error"]
        and all(primary[k][m]["lower"] > 0 for k in CONTROLS for m in ("auroc", "brier"))
    )
    learning = any(
        all(
            any(
                r["treatment"] == arm and r["control"] == ctrl and r[metric]["lower"] > 0
                for r in online
            )
            for ctrl in ONLINE_CONTROLS
        )
        for arm in ("adaptive_localized_energy", "adaptive_kan_tsl_refit")
        for metric in ("auroc", "brier")
    )
    return dict(
        independent_generalization_score=int(independent),
        prospective_energy_increment_score=int(
            any(fair[k]["lower"] > 0 for k in ("auroc", "brier"))
        ),
        shifted_learning_signal_score=int(learning),
    )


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


def certification(work: Json, y: Any, ids: Any) -> Json:
    """Apply frozen CAL policies, preserving conditional, group and marginal scope."""
    static, _ = panels(work)
    roster = work["test_rows"]
    lookup = {r["item_id"]: r for r in work["static_rows"]}
    pure = {arm: [lookup[r["item_id"]]["pure_arms"][arm] for r in roster] for arm in STATIC}
    local = deepcopy(work)
    for policy in local["heads"]["lane_b_policies"].values():
        policy["cal150_touched_before_cert"] = False
    lanes = {m: prior.selective_summary(work, static, y, m, ids) for m in METHODS}
    fst = prior.selective_summary(local, pure, y, "fst_cp_cal150", ids, "b")
    fst.update(
        name="Primary-First Hierarchical Pure-CAL150 OOF-Quantile FST-CP",
        primary_arm=PRIMARY,
        delta_primary=0.05,
        n_min=29,
        primary_alpha=0.1,
        secondary_scope="All secondary arms and alpha levels descriptive; primary delta is not recycled",
    )
    primary_policy = work["heads"]["lane_b_policies"][PRIMARY]["fst_cp_cal150"]
    require(
        primary_policy["delta"] == 0.05
        and primary_policy["targets"]["0.1"]["n_min"] == 29
        and primary_policy["cal150_access_for_sequence"] is False,
        "primary_policy_drift",
    )
    cell = fst["arms"][PRIMARY]["0.1"]
    score = int(
        cell["calibration_certified"]
        and cell["accepted_count"] > 0
        and cell["accepted_error"] <= 0.1
    )
    eclosure = prior.selective_summary(local, pure, y, "eclosure_cal150", ids, "b")
    cfc, fdr = {}, {}
    for arm, values in pure.items():
        policy = work["heads"]["lane_b_policies"][arm]
        groups = policy["cfc_pac_cal150"]["groups"]
        mask = np.array(
            [
                groups[r["summary_length_tertile"]]["threshold"] is not None
                and v["probability"] <= groups[r["summary_length_tertile"]]["threshold"]
                for r, v in zip(roster, values, strict=True)
            ]
        )
        require(
            all(v["cfc_pac_accept"] == bool(mask[i]) for i, v in enumerate(values)),
            "cfc_mask_drift",
        )
        group_metrics = {}
        for group in ("short", "medium", "long"):
            ix = [i for i, r in enumerate(roster) if r["summary_length_tertile"] == group]
            group_metrics[group] = dict(
                mask_summary(mask[ix], y[ix], np.mod(ids[:, : len(ix)], len(ix))),
                sealed_cal150=groups[group],
            )
        cfc[arm] = dict(
            mask_summary(mask, y, ids), groups=group_metrics, sealed_policy=policy["cfc_pac_cal150"]
        )
        null = np.sort(np.asarray(policy["citeguard_null_calibration"]["null_scores"]))
        p = (1 + np.searchsorted(null, [v["probability"] for v in values], side="right")) / (
            len(null) + 1
        )
        ordering = np.argsort(p, kind="stable")
        passed = p[ordering] <= 0.05 * np.arange(1, len(p) + 1) / len(p)
        cutoff = float(p[ordering[np.where(passed)[0][-1]]]) if passed.any() else None
        accepted = p <= cutoff if cutoff is not None else np.zeros(len(p), dtype=bool)
        require(
            all(
                v["citeguard_pvalue"] == float(p[i])
                and v["citeguard_bh_accept"] == bool(accepted[i])
                for i, v in enumerate(values)
            ),
            "bh_mask_drift",
        )
        fdr[arm] = dict(
            mask_summary(accepted, y, ids),
            pvalues=p.tolist(),
            bh_cutoff=cutoff,
            false_discovery_proportion=float(y[accepted].mean()) if accepted.any() else 0.0,
            null_calibration_count=len(null),
            q=0.05,
        )
    return dict(
        pure_cal150_primary_first_fst_cp_test300=fst,
        pure_cal_primary_fst_certified_alpha01_score=score,
        pure_cal150_eclosure_test300=eclosure,
        lane_a_certification_test300=lanes,
        pure_cal150_cfc_pac_test300=dict(
            arms=cfc,
            citation="2603.27403",
            risk_scope="conditional accepted risk by summary-length tertile",
            adaptation="Frozen categorical OOF quantile regression plus CP and Hoeffding stability margin; not full continuous CFC-PAC",
            target_certificate_claimed=False,
            descriptive_only=True,
        ),
        pure_cal150_citeguard_fdr_test300=dict(
            arms=fdr,
            citation="2609.15830",
            risk_scope="summary-null BH false discovery rate; not conditional PAC risk",
            family="one frozen TEST300 family per diagnostic arm",
            assumptions="Valid null p-values and BH independence or PRDS; not established by balanced stratified sampling",
            sentence_alignment_available=False,
            sentence_level_fdr_claimed=False,
            target_certificate_claimed=False,
            descriptive_only=True,
        ),
    )


def audit(work: Json, labels: Json) -> Json:
    """Reduce all prespecified science from sealed scores and one retained outcome set."""
    roster = work["test_rows"]
    require(
        set(labels) == {r["item_id"] for r in roster}
        and all(type(v) is int and v in (0, 1) for v in labels.values()),
        "label_support",
    )
    y = np.array([labels[r["item_id"]] for r in roster])
    static, online = panels(work)
    absolute, arrays, distributions = [], [], []
    progress(f"shared_bootstrap_before draws={DRAWS} seed={SEED}")
    ids = bootstrap_indices(y, DRAWS)
    checksum = canonical_hash(ids.tolist())
    for kind, panel in (("static", static), ("online", online)):
        pp, mm, bb = {}, {}, {}
        for arm, values in panel.items():
            progress(f"{kind}_{arm}_before")
            pp[arm] = np.array([r["probability"] for r in values])
            mm[arm] = metrics(pp[arm], y, [r["decision"] for r in values])
            bb[arm] = bootstrap_distribution(pp[arm], y, ids)
        arrays.append(pp)
        absolute.append(mm)
        distributions.append(bb)
    pairs = [(PRIMARY, c) for c in CONTROLS] + [
        (t, CONTROL) for t in STATIC if t not in (PRIMARY, CONTROL)
    ]
    transfer = [f"frozen_{s}_localized_transfer" for s in SOURCES]
    pairs += [(t, PRIMARY) for t in transfer] + [
        (t, c) for i, t in enumerate(transfer) for c in transfer[i + 1 :]
    ]
    online_pairs = [(t, c) for t in ONLINE for c in ONLINE_CONTROLS if t != c]
    bounds, learning = [
        [
            contrast(
                t,
                c,
                distributions[j][t],
                distributions[j][c],
                absolute[j][t],
                absolute[j][c],
                checksum,
            )
            for t, c in panel_pairs
        ]
        for j, panel_pairs in enumerate((pairs, online_pairs))
    ]
    cert = certification(work, y, ids)
    lengths = {}
    for group in ("short", "medium", "long"):
        ix = [i for i, r in enumerate(roster) if r["summary_length_tertile"] == group]
        lengths[group] = dict(
            sample_size=len(ix),
            item_ids=[roster[i]["item_id"] for i in ix],
            descriptive_only=True,
            static_arm_metrics={
                a: metrics(p[ix], y[ix], [static[a][i]["decision"] for i in ix])
                for a, p in arrays[0].items()
            },
            online_arm_metrics={
                a: metrics(p[ix], y[ix], [online[a][i]["decision"] for i in ix])
                for a, p in arrays[1].items()
            },
        )
    feature_lookup = {r["item_id"]: r for r in work["feature_rows"]}
    margins = np.array(
        [feature_lookup[r["item_id"]]["features"]["concor"]["grounding_margin"] for r in roster]
    )
    pure_lookup = {r["item_id"]: r["pure_arms"] for r in work["static_rows"]}
    rows = [
        dict(
            item_id=r["item_id"],
            document_sha256=r["document_sha256"],
            label=int(y[i]),
            summary_length_tertile=r["summary_length_tertile"],
            response_tokens=r["answer_token_count"],
            grounding_margin=float(margins[i]),
            static={
                arm: dict(static[arm][i], brier=float((p[i] - y[i]) ** 2))
                for arm, p in arrays[0].items()
            },
            pure=pure_lookup[r["item_id"]],
            online={
                arm: dict(online[arm][i], brier=float((p[i] - y[i]) ** 2))
                for arm, p in arrays[1].items()
            },
        )
        for i, r in enumerate(roster)
    ]
    progress("scientific_reduction_after all_300_rows")
    return dict(
        test_sample_size=len(y),
        bootstrap_draws=DRAWS,
        shared_draws_checksum=checksum,
        static_arm_metrics=absolute[0],
        online_arm_metrics=absolute[1],
        paired_bootstrap_contrasts=bounds,
        online_bootstrap_contrasts=learning,
        **scientific_scores(absolute[0], bounds, learning, y),
        **cert,
        transfer_6source_metrics=dict(
            sources=SOURCES,
            target="HaluEval/summarization",
            observed_target_columns=1,
            groups=dict(
                grounded=["qa", "dialogue", "fever"],
                math=["prmbench", "gsmplus"],
                general=["general"],
            ),
            arms={a: absolute[0][a] for a in STATIC if "transfer" in a},
            contrasts=[c for c in bounds if "transfer" in c["treatment"]],
            descriptive_only=True,
            limitation="Six-source target column only; other target outcomes are not inferred",
        ),
        length_tertile_slices=lengths,
        concor_grounding_margin_diagnostic=dict(
            diagnostic_only=True,
            formula="mean logp(candidate|document)-mean logp(candidate); same answer tokens",
            error_orientation="negative margin, fixed before labels",
            measured=True,
            metrics=metrics(expit(-margins), y, ["abstain"] * len(y)),
            per_unit=[
                dict(item_id=r["item_id"], margin=float(margins[i])) for i, r in enumerate(roster)
            ],
        ),
        crc_feasibility_2606_29054=crc_phase(y, arrays[0][PRIMARY]),
        gap_oracle_distinct=dict(
            cheap_executable_oracle_count=0,
            verifier_is_oracle=False,
            domain="Document-grounded summary faithfulness",
            audit="No supplied executable truth predicate; semantic comparison needs document understanding; no external judge or evaluator fitting",
            fair_comparator=CONTROL,
            same_answer_tokens=True,
            inference_invoked=False,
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
                "python/carnot/reporting/gsmplus_decision_audit_9883.py",
                "scripts/experiments/experiment_9883_v834_gsmplus_decision_audit.py",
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
        checks.append(verifier_check(receipt) if name == "verifier_check" else receipt)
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
    """Construct the exact V835 identity and an honest verdict from current gates."""
    complete = bool(
        REQUIRED <= {c["name"] for c in checks}
        and all(c["passed"] for c in checks)
        and coverage["percent_covered"] == 100.0
        and coverage["excluded"] == 0
    )
    positive = (
        data["independent_generalization_score"] == 1 or data["shifted_learning_signal_score"] == 1
    )
    verdict = ("positive" if positive else "null") if complete else "disqualified"
    ended = time.monotonic_ns()
    return dict(
        data,
        experiment_id=9896,
        task_id="exp9896-summ-decision-audit",
        milestone="2026.12.835",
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
        inference_substrate="no_model_load_v835_summ_decision_audit",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=POLICY,
        health_run=health,
        honest_verdict=f"complete_{verdict}_v835_summ_decision_audit",
        verdict_class=verdict,
        summ_audit_complete_score=int(complete),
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
        methodology="Authenticate Exp9888/9893/9894/9895 public SHA256 seals before one TEST300 label read. Shared 10,000 paired document draws, seed 9888; tie-correct AUROC and Brier, linear CI95 quantiles. Apply sealed CAL150 thresholds and BH family without TEST tuning. Primary-first FST uses delta=.05, n_min=29 at alpha=.10; secondary policies descriptive. Document grounding has no supplied cheap executable oracle. No model load, inference, producer fitting or external judge. Health results have no gate or scientific authority.",
        scientific_limitations=[
            "One balanced fixed-stratum cohort; exchangeability and iid accepted errors are not established.",
            "Conditional FST/CFC risk, marginal e-Closure/SCoRE loss and BH-FDR are different guarantees.",
            "CFC-PAC and CiteGuard are sealed adaptations, not full paper reproductions or sentence-level certificates.",
            "Auxiliary contrasts are unadjusted diagnostics; no universal or cross-domain efficacy claim.",
            "CONCOR is an uncalibrated fixed-orientation diagnostic; CRC uses TEST only descriptively.",
        ],
        reproducibility_checksum=canonical_hash(data),
        current_work_receipts=build_current_work_receipt(
            run_id=str(started),
            owner_pid=os.getpid(),
            events=[],
            inference_substrate="no_model_load_v835_summ_decision_audit",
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
            "summ_audit_complete_score",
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
    parser.add_argument("--date", default="20261206")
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
        f"published {args.output} verdict={value['verdict_class']} audit_complete={value['summ_audit_complete_score']} labels_opened=1"
    )
    return int(not value["summ_audit_complete_score"])
