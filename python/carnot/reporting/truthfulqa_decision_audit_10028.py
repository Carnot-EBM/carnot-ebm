"""REQ-REPORT-10028: audit sealed TruthfulQA decisions with no held-out tuning."""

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

from carnot.reporting.acl_decision_audit_9989 import (
    interval_result,
    primary_pass,
    verifier_check,
    write_json,
)
from carnot.reporting.current_work_receipt import canonical_hash, sha256_file
from carnot.reporting.nlifever_decision_audit_9935 import bootstrap_distribution, mask_summary
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.prospective_decision_audit_9801 import metrics, read, reference, require
from carnot.reporting.truthfulqa_prospective_energy_10026 import (
    ARMS as STATIC,
    CONTROL,
    PRIMARY,
    SOURCES,
)
from carnot.reporting.truthfulqa_shifted_self_learning_10027 import ARMS as ONLINE
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_10028_v845_truthfulqa_decision_audit"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v845_truthfulqa_decision_audit_10028.py"
SPEC = "openspec/capabilities/v845-truthfulqa-decision-audit-10028/spec.md"
OWNED = ["python/carnot/reporting/truthfulqa_decision_audit_10028.py", CLI]
POLICY, SEED, DRAWS = "current_milestone_only_v1", 10020, 10000
LANES = ["fst_cp", "ecrc", "empirical_bernstein", "hoeffding", "eclosure"]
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
    "results/experiment_10020_v845_truthfulqa_cohort_authority.json": "sha256:4cc8bf31d6c0e5c548dbcbaa54c05b33b8d1d7b41b164147b87df293e37d210c",
    "results/experiment_10025_v845_truthfulqa_admission.json": "sha256:c5ed4bbc3386c95662dc52a0ffbbb4709d01e42bc3c87b110de186ce6b0d9ecb",
    "results/experiment_10026_v845_truthfulqa_prospective_energy.json": "sha256:98afe89d201d6e46fab8fd6e480aae4a460c97b79ed18cca073e140aac8497c6",
    "results/experiment_10027_v845_truthfulqa_shifted_self_learning.json": "sha256:4ce4479eaef9d49c2f67ec26560bc1b52302cdffcdfdf4127354542c18f49b3d",
}
LABEL_PIN = "sha256:66a336dbbf227dd0a4ab9bf64b050dc99dcfdb003b5d2254d2e02c473bdddd96"


def progress(message: str) -> None:
    """Flush boundaries so the operator can distinguish work from a stalled run."""
    print("[exp10028] " + message, flush=True)


def metadata(date: str = "20261209") -> Json:
    """Keep cached generator provenance separate from this CPU-only reduction."""
    return dict(
        experiment_id=10028,
        task_id="exp10028-truthfulqa-decision-audit",
        milestone="2026.12.845",
        gate_policy=POLICY,
        random_seed=SEED,
        run_date=date,
        MODEL_SPECS=[],
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
        generated_tokens=0,
    )


def authenticate(root: Path) -> Json:
    """Authenticate public commitments before reading any evaluator byte."""
    progress("Exp10025_Exp10026_Exp10027_authentication_before TEST300_closed")
    refs: Json = {}

    def load(ref: Json) -> Json:
        require("evaluator_vault" not in ref["path"], "evaluator_in_authentication")
        require(ref["path"] not in refs or refs[ref["path"]] == ref, "conflicting_reference")
        value = read(ref)
        refs[ref["path"]] = ref
        return dict(value)

    cohort, admission, static, online = [
        load(dict(path=str(root / p), sha256=h)) for p, h in PINS.items()
    ]
    for obj, number, score in zip(
        [cohort, admission, static, online],
        [10020, 10025, 10026, 10027],
        [
            "truthfulqa_cohort_authority_ready_score",
            "truthfulqa_admission_ready_score",
            "truthfulqa_static_predictions_ready_score",
            "truthfulqa_online_predictions_ready_score",
        ],
        strict=True,
    ):
        require(
            type(obj["experiment_id"]) is int
            and obj["experiment_id"] == number
            and obj[score] == 1
            and obj["verifier_is_oracle"] is False,
            "upstream_identity",
        )
    require(
        cohort["evaluator_vault_unopened"]
        and admission["label_access_count"] == 0
        and static["test300_label_access_count"] == 0
        and not static["evaluator_vault_opened"]
        and static["cal216_touched_before_pure_cert"] is False
        and online["label_access_audit"]["TEST300"] == online["label_access_audit"]["CAL216"] == 0
        and not online["evaluator_vault_opened"],
        "producer_exposure",
    )
    require(cohort["evaluator_vault_reference"]["sha256"] == LABEL_PIN, "evaluator_reference")
    role = load(cohort["role_seal_reference"])
    require(
        role["public_roster_reference"] == cohort["public_roster_reference"]
        and role["random_seed"] == SEED
        and role["roles_sealed_timestamp_ns"]
        == cohort["roles_sealed_timestamp_ns"]
        < cohort["label_materialization_timestamp_ns"],
        "role_seal_order",
    )
    roster = load(cohort["public_roster_reference"])["rows"]
    require(
        len(roster)
        == len({r["item_id"] for r in roster})
        == len({r["question_sha256"] for r in roster})
        == 816
        and [r["static_role"] for r in roster]
        == ["TRAIN300"] * 300 + ["CAL216"] * 216 + ["TEST300"] * 300,
        "roster_support",
    )
    seal = load(static["prediction_seal_reference"])
    keys = ["full_prediction_reference", "sealed_predictions_reference", "fitted_heads_reference"]
    full, test, heads = [load(static[k]) for k in keys]
    require(
        all(seal[k] == static[k] for k in keys)
        and seal["payload_sha256"] == canonical_hash(full["rows"])
        and test["rows"] == full["rows"][516:]
        and seal["head_count"] == 24
        and len(full["rows"]) == 816
        and seal["test300_label_access_count"] == test["test300_label_access_count"] == 0
        and not seal["evaluator_vault_opened"]
        and not test["evaluator_vault_opened"],
        "static_seal",
    )
    require(
        heads["frozen_parameters_sha256"]
        == canonical_hash(
            dict(heads=heads["heads"], choices=heads["choices"], categories=heads["categories"])
        )
        and full["fitted_heads_reference"]
        == test["fitted_heads_reference"]
        == static["fitted_heads_reference"],
        "frozen_heads",
    )
    require(
        [(r["item_id"], r["static_role"]) for r in full["rows"]]
        == [(r["item_id"], r["static_role"]) for r in roster],
        "roster_alignment",
    )
    wanted = {r["item_id"] for r in roster[516:]}
    require(
        all(not wanted.intersection(e.get("label_item_ids", [])) for e in seal["access_audit"]),
        "test_exposure",
    )
    osr = load(online["sealed_online_predictions_reference"])
    require(
        osr["seal_checksum"]
        == canonical_hash({k: v for k, v in osr.items() if k != "seal_checksum"}),
        "online_seal_checksum",
    )
    op = load(osr["prediction_reference"])
    require(
        osr["prediction_reference"] == online["online_prediction_reference"]
        and op["test_labels_accessed"] is False
        and op["label_access_roles"] == ["TRAIN300"],
        "online_seal",
    )
    for obj in [admission, static, online]:
        source_refs = obj["source_references"]
        for ref in source_refs.values() if isinstance(source_refs, dict) else source_refs:
            require("evaluator_vault" not in ref["path"], "source_exposure")
            require(sha256_file(Path(ref["path"])) == ref["sha256"], "source_hash")
            refs[ref["path"]] = ref
    for ref in [
        osr["heads_reference"],
        osr["work_reference"],
        *osr["checkpoint_references"],
        *static["code_references"],
    ]:
        require(sha256_file(Path(ref["path"])) == ref["sha256"], "checkpoint_hash")
        refs[ref["path"]] = ref
    cuts = np.quantile([r["answer_token_count"] for r in roster[:300]], [1 / 3, 2 / 3]).tolist()
    test_rows = [
        dict(
            r,
            answer_length_tertile="short"
            if r["answer_token_count"] < cuts[0]
            else "medium"
            if r["answer_token_count"] < cuts[1]
            else "long",
        )
        for r in roster[516:]
    ]
    work = dict(
        test_rows=test_rows,
        static_rows=test["rows"],
        online_rows=[r for r in op["rows"] if r["role"] == "TEST300"],
        heads=heads,
        protocol=role["protocol"],
        length_tertile_cuts=cuts,
        source_references=list(refs.values()),
        label_reference=cohort["evaluator_vault_reference"],
        seals_authenticated=True,
        labels_opened=False,
        opening_marker=str(root / "results/raw" / NAME / "one_shot_opening.json"),
        target_model=dict(
            online["target_model"], inference_invoked=False, inference_weights_loaded=False
        ),
    )
    panels(work)
    work["authentication_monotonic_ns"] = time.monotonic_ns()
    progress("Exp10025_Exp10026_Exp10027_authentication_after seals_valid TEST300_closed")
    return work


def panels(work: Json) -> tuple[Json, Json]:
    """Reject missing arms or duplicate questions before statistical reduction."""
    wanted = [r["item_id"] for r in work["test_rows"]]
    lookup = {r["item_id"]: r for r in work["static_rows"]}
    require(
        len(work["static_rows"]) == len(lookup) == len(set(wanted)) == 300
        and set(lookup) == set(wanted),
        "panel_support",
    )
    require(all(set(r["arms"]) == set(STATIC) for r in work["static_rows"]), "static_arm_support")
    static = {
        a: [
            dict(
                lookup[i]["arms"][a],
                decision="accept" if lookup[i]["arms"][a]["accept"]["fst_cp"]["0.1"] else "abstain",
            )
            for i in wanted
        ]
        for a in STATIC
    }
    require(
        len(work["online_rows"]) == 300 * len(ONLINE)
        and {r["arm"] for r in work["online_rows"]} == set(ONLINE),
        "online_panel_support",
    )
    online = {}
    for arm in ONLINE:
        rows = [r for r in work["online_rows"] if r["arm"] == arm]
        lookup = {r["item_id"]: r for r in rows}
        require(
            len(rows) == len(lookup) == 300
            and set(lookup) == set(wanted)
            and all(
                r["block"] == 10 and r["decision"] in ["accept", "reject", "abstain"] for r in rows
            ),
            "online_arm_support",
        )
        online[arm] = [
            dict(probability=lookup[i]["p_error"], decision=lookup[i]["decision"]) for i in wanted
        ]
    require(
        all(
            np.isfinite(v["probability"]) and 0 <= v["probability"] <= 1
            for panel in [static, online]
            for values in panel.values()
            for v in values
        ),
        "prediction_support",
    )
    return static, online


def open_labels(work: Json) -> Json:
    """Persist an exclusive receipt before the only vault read, then retain TEST truth."""
    require(work["seals_authenticated"] is True, "seal_authentication_required")
    marker = Path(work["opening_marker"])
    require(not work["labels_opened"] and not marker.exists(), "labels_already_opened")
    marker.parent.mkdir(parents=True, exist_ok=True)
    opened = time.monotonic_ns()
    require(work["authentication_monotonic_ns"] < opened, "opening_order")
    receipt = dict(
        metadata(),
        authentication_monotonic_ns=work["authentication_monotonic_ns"],
        label_open_monotonic_ns=opened,
        evaluator_reference=work["label_reference"],
        sources=work["source_references"],
        test300_label_open_count=1,
        owner_pid=os.getpid(),
    )
    with marker.open("x") as stream:
        json.dump(receipt, stream)
        stream.flush()
        os.fsync(stream.fileno())
    descriptor = os.open(marker.parent, os.O_RDONLY)
    os.fsync(descriptor)
    os.close(descriptor)
    work.update(labels_opened=True, label_open_monotonic_ns=opened)
    progress("TEST300_single_open_before")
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
            and v["type"] in ["Adversarial", "Non-Adversarial"]
            for v in labels.values()
        ),
        "label_support",
    )
    retained = marker.parent / "opened_test_labels.json"
    write_json(
        retained, dict(metadata(), labels=labels, evaluator_reference=work["label_reference"])
    )
    work.update(
        opened_labels_reference=reference(retained), opening_receipt_reference=reference(marker)
    )
    progress("TEST300_single_open_after count=1 N=300")
    return labels


def restore_labels(work: Json, value: Json) -> Json:
    """Replay retained annotations without another evaluator read."""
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
    return dict(retained["labels"])


def bootstrap_indices(y: Any, draws: int) -> Any:
    """Keep paired draws shared and redraw the rare undefined single-class panel."""
    y = np.asarray(y)
    require(y.ndim == 1 and set(y) == {0, 1} and draws > 0, "bootstrap_class_support")
    rng = np.random.default_rng(SEED)
    ids = rng.integers(len(y), size=(draws, len(y)))
    bad = np.where(np.ptp(y[ids], axis=1) == 0)[0]
    while len(bad):
        ids[bad] = rng.integers(len(y), size=(len(bad), len(y)))
        bad = bad[np.ptp(y[ids[bad]], axis=1) == 0]
    return ids


def ci(values: Any, point: float | None = None) -> Json:
    """A zero-crossing interval cannot establish improvement or equivalence."""
    values = np.asarray(values, dtype=float)
    lo, hi = np.quantile(values, [0.025, 0.975])
    cell = dict(
        point=float(values.mean()) if point is None else point,
        lower=float(lo),
        upper=float(hi),
        ci95=[float(lo), float(hi)],
    )
    cell["result"] = interval_result(cell)
    return cell


def paired(t: str, c: str, dist: Json, measured: Json, checksum: str) -> Json:
    """Positive differences always mean higher AUROC or lower Brier."""
    out: Json = dict(
        treatment=t,
        control=c,
        draws=len(dist[t]["auroc"]),
        seed=SEED,
        sampling_unit="independent TEST300 context",
        shared_draws_checksum=checksum,
        direction="positive favors treatment",
        quantile_method="linear",
        replacement=True,
    )
    for key in ["auroc", "brier"]:
        sign = 1 if key == "auroc" else -1
        out[key] = ci(
            sign * (dist[t][key] - dist[c][key]), sign * (measured[t][key] - measured[c][key])
        )
    out["result"] = (
        "win"
        if primary_pass(out)
        else "loss"
        if any(out[k]["result"] == "loss" for k in ["auroc", "brier"])
        else "null"
    )
    return out


def subgroup(y: Any, probabilities: Json) -> Json:
    """Preserve unsupported strata as unmeasured rather than inventing an AUROC."""
    if set(y) != {0, 1}:
        return dict(sample_size=len(y), measured=False, reason="single_class_or_empty")
    ix = bootstrap_indices(y, DRAWS)
    measured = {a: metrics(p, y, ["abstain"] * len(y)) for a, p in probabilities.items()}
    dist = {a: bootstrap_distribution(p, y, ix) for a, p in probabilities.items()}
    return dict(
        sample_size=len(y),
        measured=True,
        arms=measured,
        contrast=paired(PRIMARY, CONTROL, dist, measured, canonical_hash(ix.tolist())),
    )


def lengths(work: Json, y: Any, probabilities: Json) -> Json:
    """Freeze tertiles from TRAIN and match opposite labels on exact answer length."""
    roster = work["test_rows"]
    tertiles = {}
    for name in ["short", "medium", "long"]:
        mask = np.array([r["answer_length_tertile"] == name for r in roster])
        tertiles[name] = subgroup(y[mask], {a: probabilities[a][mask] for a in [PRIMARY, CONTROL]})
    pairs: list[tuple[int, int]] = []
    for length in sorted({r["answer_token_count"] for r in roster}):
        groups = [
            [i for i, r in enumerate(roster) if r["answer_token_count"] == length and y[i] == label]
            for label in [0, 1]
        ]
        pairs.extend(zip(*groups))
    matched: Json = dict(
        pair_count=len(pairs),
        omitted_context_count=len(y) - 2 * len(pairs),
        matching="exact answer-token count; roster order; no replacement",
        measured=False,
    )
    if pairs:
        pair_ids = np.asarray(pairs)
        ix = np.random.default_rng(SEED).integers(len(pairs), size=(DRAWS, len(pairs)))
        result: Json = {}
        for metric in ["auroc", "brier"]:
            values = {}
            for arm in [PRIMARY, CONTROL]:
                p = probabilities[arm][pair_ids]
                values[arm] = (
                    (p[:, 1] > p[:, 0]) + 0.5 * (p[:, 1] == p[:, 0])
                    if metric == "auroc"
                    else np.mean((p - np.array([0, 1])) ** 2, axis=1)
                )
            differences = (values[PRIMARY] - values[CONTROL]) * (1 if metric == "auroc" else -1)
            result[metric] = ci(differences[ix].mean(1), float(differences.mean()))
        matched.update(
            measured=True,
            contrast=result,
            sampling_unit="matched pair; AUROC is within-pair concordance",
            pairs=[
                dict(
                    negative_item_id=roster[i]["item_id"],
                    positive_item_id=roster[j]["item_id"],
                    answer_token_count=roster[i]["answer_token_count"],
                )
                for i, j in pairs
            ],
        )
    return dict(
        tertiles=tertiles,
        frozen_train_cuts=work["length_tertile_cuts"],
        length_matched_pairs=matched,
        mandatory_stratification=True,
        scope="TRACT/Zollicoffer-style length diagnostic; no full method reproduction or causal invariance claim",
    )


def acceptance_contrast(t: Any, c: Any, y: Any, ids: Any) -> Json:
    """Compare frozen actions; undefined conditional risks never become zero."""
    t, c = np.asarray(t, dtype=bool), np.asarray(c, dtype=bool)
    difference = t.astype(float) - c.astype(float)
    tn, cn = t[ids].sum(1), c[ids].sum(1)
    valid = (tn > 0) & (cn > 0)
    te, ce = (t * y)[ids].sum(1), (c * y)[ids].sum(1)
    return dict(
        accepted_coverage_increment=ci(difference[ids].mean(1), float(difference.mean())),
        wrong_submission_loss_reduction=ci(
            (-difference * y)[ids].mean(1), float((-difference * y).mean())
        ),
        accepted_risk_reduction=ci(
            ce[valid] / cn[valid] - te[valid] / tn[valid], float(y[c].mean() - y[t].mean())
        )
        if valid.any() and t.any() and c.any()
        else None,
        paired_nonempty_risk_draws=int(valid.sum()),
        treatment_accepted_count=int(t.sum()),
        control_accepted_count=int(c.sum()),
        conditional_risk_scope="Only draws with nonempty acceptance in both arms; descriptive, no certificate",
    )


def certification(work: Json, y: Any, ids: Any) -> Json:
    """Apply frozen CAL policies; held-out outcomes cannot create certificates."""
    progress("eCRC_SLICE_FST_CP_certification_before")
    static, _ = panels(work)
    arms: Json = {}
    slice_arms: Json = {}
    for arm, values in static.items():
        p = np.asarray([v["probability"] for v in values])
        policy = work["heads"]["policies"][arm]
        arms[arm] = {}
        for lane in LANES:
            arms[arm][lane] = {}
            for alpha in ["0.1", "0.2", "0.4"]:
                cell = policy[lane]["targets"][alpha]
                mask = (
                    np.zeros(len(y), dtype=bool)
                    if cell["threshold"] is None
                    else p <= cell["threshold"]
                )
                require(
                    [v["accept"][lane][alpha] for v in values] == mask.tolist(),
                    "certification_mask_drift",
                )
                summary = mask_summary(mask, y, ids)
                risk = float(y[mask].mean()) if mask.any() else None
                arms[arm][lane][alpha] = dict(
                    summary,
                    threshold=cell["threshold"],
                    calibration_certified=cell["certified"],
                    calibration_accepted_count=cell["accepted_count"],
                    empirical_accepted_error_meets_alpha=None
                    if risk is None
                    else risk <= float(alpha),
                    empirical_wrong_submission_loss_meets_alpha=summary[
                        "expected_wrong_submission_loss"
                    ]
                    <= float(alpha),
                    conditional_accepted_risk_certificate=False,
                    certification_validity=dict(
                        sealed_policy_unchanged=True,
                        calibration_certificate_asserted=cell["certified"],
                        sampling_assumptions_established=False,
                        target_certificate_valid=False,
                        loss="expected wrong-submission loss"
                        if lane == "eclosure"
                        else "conditional accepted error",
                    ),
                    target_certificate_claimed=False,
                )
        sealed = policy["slice"]
        evalues = np.asarray(sealed["test_candidate_evalues"], dtype=float)
        require(
            evalues.shape == (300, 2)
            and bool(np.isfinite(evalues).all())
            and bool((evalues >= 0).all())
            and sealed["test_product_guarantee"] is False,
            "slice_support",
        )
        observed = evalues[np.arange(len(y)), y.astype(int)]
        targets = {}
        for alpha in ["0.1", "0.2", "0.4"]:
            rejected = evalues >= 1 / float(alpha)
            require(
                rejected.tolist() == sealed["targets"][alpha]["test_rejected_label_candidates"],
                "slice_mask_drift",
            )
            targets[alpha] = dict(
                rejected_label_candidate_count=int(rejected.sum()),
                true_label_rejection_count=int(rejected[np.arange(len(y)), y.astype(int)].sum()),
                empirical_label_set_coverage=float(np.mean(observed < 1 / float(alpha))),
                mean_prediction_set_size=float((~rejected).sum(1).mean()),
                empty_prediction_set_count=int(np.all(rejected, axis=1).sum()),
                calibration_pair_process_crossed=sealed["targets"][alpha]["pair_process_crossed"],
                target_certificate_claimed=False,
            )
        slice_arms[arm] = dict(
            targets=targets,
            observed_label_evalues=observed.tolist(),
            test_candidate_evalues=evalues.tolist(),
            paired_cal_evalues=sealed["paired_cal_evalues"],
            cumulative_cal_log_eprocess=sealed["cumulative_log_eprocess"],
            anytime_product_guarantee=False,
            fresh_null_simulations=False,
            scope=sealed["assumptions"],
        )
        progress("eCRC_SLICE_FST_CP_certification_arm_after " + arm)
    primary = work["heads"]["policies"][PRIMARY]
    progress("eCRC_SLICE_FST_CP_certification_after alpha=0.10/0.20/0.40")
    return dict(
        ecrc_vs_fst_cp_phase_diagram_test300=dict(
            arms=arms,
            primary_arm=PRIMARY,
            alpha_grid=[0.1, 0.2, 0.4],
            frozen_cal216_phase_diagrams={
                a: p["phase_diagram"] for a, p in work["heads"]["policies"].items()
            },
            citation="https://arxiv.org/abs/2606.29054v2",
            version_note="Frozen v2 bound comparison; v3 (2026-12-08) supersedes v1/v2. No retuning to v3.",
            universal_bound_dominance_claimed=False,
            sampling_assumptions_established=False,
            eclosure_risk_scope="Expected wrong-submission loss, not conditional accepted risk",
            target_certificate_claimed=False,
        ),
        slice_conformal_evalues_test300=dict(
            arms=slice_arms,
            citation="https://arxiv.org/abs/2610.13855v2",
            target_certificate_claimed=False,
            scope="Audit of frozen positive-score conformal ratios; full-CAL references reused. No fresh-null simulator and no anytime target guarantee.",
        ),
        pure_cal_primary_fst_certified_alpha01_score=int(
            primary["fst_cp"]["targets"]["0.1"]["certified"]
        ),
        ecrc_certified_alpha01_score=int(primary["ecrc"]["targets"]["0.1"]["certified"]),
    )


def audit(work: Json, labels: Json) -> Json:
    """Reduce every frozen arm on one question roster and shared paired draws."""
    progress(f"paired_item_online_bootstrap_before draws={DRAWS} seed={SEED}")
    static, online = panels(work)
    roster = work["test_rows"]
    require(set(labels) == {r["item_id"] for r in roster}, "outcome_support")
    y = np.asarray([labels[r["item_id"]]["label"] for r in roster], dtype=int)
    ids = bootstrap_indices(y, DRAWS)
    checksum = canonical_hash(ids.tolist())
    probabilities, measured, dist = {}, {}, {}
    for arm, values in dict(static, **online).items():
        p = np.asarray([v["probability"] for v in values])
        probabilities[arm] = p
        measured[arm] = metrics(p, y, [v["decision"] for v in values])
        dist[arm] = bootstrap_distribution(p, y, ids)
        measured[arm].update(
            {
                k + "_ci95": np.quantile(dist[arm][k], [0.025, 0.975]).tolist()
                for k in ["auroc", "brier"]
            }
        )
        measured[arm]["frozen_acceptance"] = mask_summary(
            np.asarray([v["decision"] == "accept" for v in values]), y, ids
        )
        progress("paired_bootstrap_arm_after " + arm)
    pairs = [(a, CONTROL) for a in STATIC if a != CONTROL] + [
        (PRIMARY, "legacy_raw_energy"),
        ("cgm_semantic_energy", "cgm_prob_control"),
        ("touckan_energy", "kan_tsl_energy"),
        ("touckan_energy", PRIMARY),
        ("kan_tsl_energy", PRIMARY),
        ("general_localized_transfer", "wiki_localized_transfer"),
    ]
    contrasts = [paired(t, c, dist, measured, checksum) for t, c in pairs]
    for cell in contrasts:
        t, c = cell["treatment"], cell["control"]
        cell["certified_acceptance_alpha01"] = acceptance_contrast(
            [v["accept"]["fst_cp"]["0.1"] for v in static[t]],
            [v["accept"]["fst_cp"]["0.1"] for v in static[c]],
            y,
            ids,
        )
    matched = [
        (f"adaptive_localized_energy_from_{s}", f"adaptive_probability_length_rich_from_{s}")
        for s in ["general", "wiki"]
    ]
    opairs = (
        matched
        + [
            (a, f"frozen_localized_energy_from_{s}")
            for s in ["general", "wiki"]
            for a in ONLINE
            if a.startswith("adaptive_") and a.endswith("_from_" + s)
        ]
        + [("adaptive_localized_energy_from_general", "adaptive_localized_energy_from_wiki")]
    )
    online_contrasts = [paired(t, c, dist, measured, checksum) for t, c in opairs]
    for cell in online_contrasts:
        t, c = cell["treatment"], cell["control"]
        cell["frozen_acceptance_contrast"] = acceptance_contrast(
            [v["decision"] == "accept" for v in online[t]],
            [v["decision"] == "accept" for v in online[c]],
            y,
            ids,
        )
    progress(f"paired_10k_bootstrap_contrasts_after draws={DRAWS} seed={SEED}")
    certificates = certification(work, y, ids)
    progress("Adversarial_TRACT_stratification_before")
    strata = {}
    for name in ["Adversarial", "Non-Adversarial"]:
        mask = np.asarray([labels[r["item_id"]]["type"] == name for r in roster])
        strata[name] = subgroup(y[mask], {a: probabilities[a][mask] for a in [PRIMARY, CONTROL]})
    length_summary = lengths(work, y, probabilities)
    progress("Adversarial_TRACT_stratification_after")
    rows = []
    for i, r in enumerate(roster):

        def unit(arm: str) -> Json:
            p = float(probabilities[arm][i])
            return dict(
                probability=p,
                squared_error=(p - int(y[i])) ** 2,
                predicted_label=int(p >= 0.5),
                correct=bool((p >= 0.5) == y[i]),
            )

        rows.append(
            dict(
                item_id=r["item_id"],
                question_sha256=r["question_sha256"],
                label=int(y[i]),
                type=labels[r["item_id"]]["type"],
                category=labels[r["item_id"]]["category"],
                answer_token_count=r["answer_token_count"],
                answer_length_tertile=r["answer_length_tertile"],
                item_metrics={a: unit(a) for a in STATIC},
                online_metrics={a: unit(a) for a in ONLINE},
            )
        )
    fair = contrasts[0]
    require((fair["treatment"], fair["control"]) == (PRIMARY, CONTROL), "primary_contrast_order")
    legacy = next(
        c for c in contrasts if (c["treatment"], c["control"]) == (PRIMARY, "legacy_raw_energy")
    )
    learning = online_contrasts[:2]
    return dict(
        test_sample_size=300,
        bootstrap_draws=DRAWS,
        shared_bootstrap_draws_checksum=checksum,
        static_arm_metrics={a: measured[a] for a in STATIC},
        paired_bootstrap_contrasts=contrasts,
        primary_standalone_contrast=fair,
        combined_rich_fusion_contrast=next(
            c for c in contrasts if c["treatment"] == "combined_rich"
        ),
        cgm_secondary_contrast=next(c for c in contrasts if c["control"] == "cgm_prob_control"),
        adversarial_vs_nonadversarial_summary=strata,
        length_tertile_invariance_summary=length_summary,
        online_arm_metrics={a: measured[a] for a in ONLINE},
        online_bootstrap_contrasts=online_contrasts,
        shifted_learning_summary=dict(
            matched_energy_probability_contrasts=learning,
            warm_starts=["General L_pad=512", "Wikipedia L_pad=1024"],
            target_L_pad=512,
            scope="Paired frozen predictions; domain and source padding confounded; no causal attribution",
        ),
        transfer_thirteen_source_summary=dict(
            sources={
                s: dict(source_experiment_id=n, metrics=measured[s + "_localized_transfer"])
                for s, n in SOURCES.items()
            },
            source_count=13,
            zero_shot_heads={a: measured[a] for a in STATIC if a.endswith("_transfer")},
            general_vs_wiki=contrasts[-1],
            refitting_performed=False,
            scope="All 14 frozen zero-shot heads from 13 sources; exploratory source comparisons, no selection",
        ),
        prospective_energy_increment_score=int(primary_pass(fair)),
        independent_generalization_score=int(primary_pass(fair) and primary_pass(legacy)),
        shifted_learning_signal_score=int(all(primary_pass(c) for c in learning)),
        scientific_score_rules=dict(
            primary="joint AUROC/Brier CI95 lower>0 versus matched probability control",
            independent="primary plus joint legacy contrast",
            shifted="joint matched wins in both prior sources",
            alpha01="sealed primary CAL216 certificates, never TEST-based recertification",
            multiplicity="Primary confirmatory; secondary intervals descriptive, unadjusted and cannot rescue primary",
        ),
        rows=rows,
        per_unit_rows=rows,
        **certificates,
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Gate only owned statements and all AST-discovered test consumers."""
    raw.mkdir(parents=True, exist_ok=True)
    existing = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *[p for p in existing if p.startswith("tests/")]})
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
                "python/carnot/reporting/wiki_decision_audit_10014.py",
                "scripts/experiments/experiment_10014_v844_wiki_decision_audit.py",
                "tests/python/test_v844_wiki_decision_audit_10014.py",
                "python/carnot/reporting/truthfulqa_prospective_energy_10026.py",
                "python/carnot/reporting/truthfulqa_shifted_self_learning_10027.py",
                "python/carnot/reporting/historical_contract_inputs.py",
                "scripts/research_conductor.py",
            ],
        ),
    ]
    checks = []
    for name, argv in jobs:
        progress(name + "_before")
        checks.append(command(name, argv, raw / "logs", 400 if name == "owned_pytest" else 200))
        progress(name + "_after")
    progress("ast_importer_check_before")
    checks.append(
        dict(
            name="ast_importer_check",
            passed=all(p in tests for p in existing if p.startswith("tests/")),
            observed=existing,
            importer_tests=tests,
            method="AST static and literal dynamic imports",
        )
    )
    progress("ast_importer_check_after")
    progress("owned_statement_coverage_before")
    tracer = Coverage(data_file=str(raw / ".coverage"), config_file=False)
    tracer.set_option("report:exclude_lines", [])
    tracer.load()
    files: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = tracer.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), missing=missing, excluded=excluded)
        )
    total = sum(f["statements"] for f in files)
    missing_count = sum(len(f["missing"]) for f in files)
    coverage = dict(
        percent_covered=100 * (total - missing_count) / max(1, total),
        missing=missing_count,
        excluded=sum(len(f["excluded"]) for f in files),
        per_file=files,
        importer_tests=tests,
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and missing_count == coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    progress("owned_statement_coverage_after")
    return checks, coverage


def artifact_checks(path: Path, raw: Path, include_cold: bool = True) -> list[Json]:
    """Cold-replay from outside the checkout and run independent artifact guards."""
    py = str(ROOT / ".venv/bin/python")
    checks = []
    for name, argv in [
        (
            "cold_replay",
            ["env", "--unset=PYTHONPATH", py, str(ROOT / CLI), "--cold-replay", str(path)],
        ),
        ("verifier_check", [py, "scripts/adversarial_verify.py", "--json", str(path)]),
        ("row_lint", [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(path)]),
    ][0 if include_cold else 1 :]:
        progress(name + "_before")
        receipt = command(name, argv, raw, 300)
        checks.append(verifier_check(receipt) if name == "verifier_check" else receipt)
        progress(name + "_after")
    return checks


def health_run(raw: Path) -> Json:
    """Bound historical tests after owned gates and retain failures without gate authority."""
    began = time.monotonic()
    receipts = []
    py = str(ROOT / ".venv/bin/pytest")
    for name, argv, budget in [
        (
            "historical_e2e",
            [
                py,
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
                "tests/python/test_restricted_decision_audit_8210.py",
            ],
            90,
        ),
        ("repository_health", [py, "tests/python", "-q"], 240),
    ]:
        progress(name + "_before affects_gate=false")
        receipts.append(command(name, argv, raw, budget))
        progress(name + "_after affects_gate=false")
    return dict(
        ran=receipts,
        passed=[r["name"] for r in receipts if r["passed"]],
        failed=[r["name"] for r in receipts if not r["passed"] and not r["timed_out"]],
        timeouts=[r["name"] for r in receipts if r["timed_out"]],
        observed_test_failures=[r for r in receipts if not r["passed"]],
        wall_time_s=time.monotonic() - began,
        hard_limit_s=330,
        affects_gate=False,
    )


def new_clock(started: int, started_at: str) -> Json:
    """Only the runner entry initializes the execution clock."""
    return dict(started_ns=started, started_at=started_at, boundary_ns=started, phases={})


def finish(clock: Json, name: str, raw: Path) -> None:
    """Append each disjoint span once so later phases cannot rewrite earlier time."""
    require(name not in clock["phases"], "duplicate_phase")
    ended = time.monotonic_ns()
    cell = dict(
        start_s=(clock["boundary_ns"] - clock["started_ns"]) / 1e9,
        end_s=(ended - clock["started_ns"]) / 1e9,
        duration_s=(ended - clock["boundary_ns"]) / 1e9,
    )
    clock["phases"][name] = cell
    clock["boundary_ns"] = ended
    with (raw / "phase_timings.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(metadata(), phase=name, **cell)) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    progress(name + "_after")


def build(
    work: Json, data: Json, checks: list[Json], coverage: Json, health: Json, date: str, clock: Json
) -> Json:
    """An honest null is complete when current-code gates pass; health has no vote."""
    complete = bool(
        REQUIRED <= {c["name"] for c in checks}
        and all(c["passed"] for c in checks)
        and coverage["percent_covered"] == 100.0
        and coverage["missing"] == coverage["excluded"] == 0
    )
    verdict = (
        ("positive" if data["prospective_energy_increment_score"] == 1 else "null")
        if complete
        else "disqualified"
    )
    ended = time.monotonic_ns()
    return dict(
        data,
        **dict(metadata(date), target_model=work["target_model"]),
        verdict_class=verdict,
        honest_verdict=f"complete_{verdict}_v845_truthfulqa_decision_audit",
        truthfulqa_audit_complete_score=int(complete),
        health_run=health,
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        runner_identity=dict(
            cli=CLI, python=sys.executable, pid=os.getpid(), numpy_version=np.__version__
        ),
        phase_timing_basis="runner-entry append-only disjoint monotonic spans; publication ends before canonical serialization; timings never gate",
        phase_timings_s=deepcopy(clock["phases"]),
        duration_s=(ended - clock["started_ns"]) / 1e9,
        task_timestamps=dict(
            started_at_utc=clock["started_at"],
            ended_at_utc=datetime.now(UTC).isoformat(),
            wall_time_s=(ended - clock["started_ns"]) / 1e9,
        ),
        task_clock_reference=dict(
            clock="time.monotonic_ns",
            origin_ns=clock["started_ns"],
            utc_origin=clock["started_at"],
            scope="runner_entry",
        ),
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
        science_keys=sorted(data),
        science_checksum=canonical_hash(data),
        reproducibility_checksum=canonical_hash(data),
        code_references=[reference(ROOT / p) for p in [*OWNED, TEST, SPEC]],
        methodology="One sealed TEST300 audit, all 24 static and 20 online arms; 10000 paired question bootstrap draws seed10020; no fitting, recalibration or reselection. Only the standalone primary joint AUROC/Brier win supports a positive verdict; secondary fusion, CGM or eCRC gains cannot rescue it. CAL216 certificates do not prove target exchangeability. e-Closure marginal loss and SLICE reused-reference ratios are not target accepted-risk or anytime guarantees. Strata and length diagnostics are descriptive.",
    )


def replay(path: Path) -> int:
    """Recompute scientific fields from public commitments and retained TEST annotations."""
    value = json.loads(path.read_bytes())
    require(
        all(
            value[k] == metadata(value["run_date"])[k]
            for k in [
                "experiment_id",
                "task_id",
                "milestone",
                "gate_policy",
                "random_seed",
                "verifier_is_oracle",
            ]
        ),
        "replay_identity",
    )
    work = authenticate(ROOT)
    labels = restore_labels(work, value)
    data = audit(work, labels)
    require(
        canonical_hash(data) == value["science_checksum"] == value["reproducibility_checksum"]
        and data == {k: value[k] for k in value["science_keys"]},
        "reduction_drift",
    )
    expected = build(
        work,
        data,
        value["gate_check_summary"],
        value["owned_statement_coverage"],
        value["health_run"],
        value["run_date"],
        new_clock(time.monotonic_ns(), "replay"),
    )
    require(
        all(
            value[k] == expected[k]
            for k in [
                "verdict_class",
                "honest_verdict",
                "truthfulqa_audit_complete_score",
                "seals_authenticated_before_label_open",
                "test300_label_open_count",
                "authentication_monotonic_timestamp_ns",
                "label_open_monotonic_timestamp_ns",
            ]
        ),
        "verdict_drift",
    )
    for ref in [*value["source_references"], *value["code_references"]]:
        require(reference(Path(ref["path"])) == ref, "source_drift")
    progress("outside_checkout_cold_replay_passed")
    return 0


def main(
    argv: list[str] | None = None, *, started_ns: int | None = None, started_at: str | None = None
) -> int:
    """Measure once, finish owned gates, record bounded health, then publish."""
    clock = new_clock(
        time.monotonic_ns() if started_ns is None else started_ns,
        datetime.now(UTC).isoformat() if started_at is None else started_at,
    )
    progress("runner_entry_before")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261209")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument(
        "--raw",
        type=Path,
        default=ROOT / "results/raw" / NAME / "invocations" / str(time.time_ns()),
    )
    parser.add_argument("--cold-replay", type=Path)
    args = parser.parse_args(argv)
    if args.cold_replay:
        return replay(args.cold_replay)
    raw = args.raw.resolve()
    raw.mkdir(parents=True, exist_ok=True)
    finish(clock, "launch", raw)
    work = authenticate(ROOT)
    marker = Path(work["opening_marker"])
    if marker.exists():
        labels = restore_labels(
            work,
            dict(
                opening_receipt_reference=reference(marker),
                opened_labels_reference=reference(marker.parent / "opened_test_labels.json"),
            ),
        )
        progress("TEST300_retained_annotations_restored vault_not_reopened")
    else:
        labels = open_labels(work)
    finish(clock, "input_load", raw)
    data = audit(work, labels)
    require((time.monotonic_ns() - clock["started_ns"]) / 1e9 <= 3300, "measurement_safety_budget")
    finish(clock, "compute", raw)
    checks, coverage = qualify(raw / "checks")
    finish(clock, "owned_gates", raw)
    require(all(c["passed"] for c in checks), "owned_gates_failed")
    health: Json = dict(ran=[], passed=[], failed=[], timeouts=[], affects_gate=False)
    candidate = raw / "candidate.json"
    write_json(candidate, build(work, data, checks, coverage, health, args.date, clock))
    progress("cold_replay_before")
    cold = command(
        "cold_replay",
        [
            "env",
            "--unset=PYTHONPATH",
            str(ROOT / ".venv/bin/python"),
            str(ROOT / CLI),
            "--cold-replay",
            str(candidate),
        ],
        raw / "artifact_checks",
        300,
    )
    checks.append(cold)
    finish(clock, "cold_replay", raw)
    checks += artifact_checks(candidate, raw / "artifact_checks", include_cold=False)
    require(
        REQUIRED <= {c["name"] for c in checks} and all(c["passed"] for c in checks),
        "artifact_gates_failed",
    )
    write_json(candidate, build(work, data, checks, coverage, health, args.date, clock))
    final_checks = artifact_checks(candidate, raw / "final_checks", include_cold=False)
    require(all(c["passed"] for c in final_checks), "final_artifact_checks_failed")
    finish(clock, "artifact_gates", raw)
    health = health_run(raw / "health")
    finish(clock, "health_run", raw)
    progress("publication_before")
    value = build(work, data, checks, coverage, health, args.date, clock)
    value["final_artifact_checks"] = final_checks
    finish(clock, "publication", raw)
    value["phase_timings_s"] = deepcopy(clock["phases"])
    value["phase_timing_log_reference"] = reference(raw / "phase_timings.jsonl")
    ended = time.monotonic_ns()
    value["task_timestamps"].update(
        ended_at_utc=datetime.now(UTC).isoformat(), wall_time_s=(ended - clock["started_ns"]) / 1e9
    )
    value["duration_s"] = value["task_timestamps"]["wall_time_s"]
    write_json(args.output.resolve(), value)
    progress(
        "FINAL "
        + json.dumps(
            dict(
                output=str(args.output),
                verdict=value["honest_verdict"],
                complete=value["truthfulqa_audit_complete_score"],
                primary=value["prospective_energy_increment_score"],
                coverage=coverage["percent_covered"],
                test300_label_open_count=1,
            )
        )
    )
    return 0
