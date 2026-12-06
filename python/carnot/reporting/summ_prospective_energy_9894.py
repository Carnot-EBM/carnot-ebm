"""REQ-REPORT-9894: seal primary-first summarization decisions without TEST labels.

CPU heads reuse authenticated static features. Numerical calibration results do
not prove sampling assumptions, sentence validity or held-out effectiveness.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, UTC
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any

from coverage import Coverage
import numpy as np
from scipy.special import expit

from carnot.reporting import dialogue_prospective_energy_9812 as base
from carnot.reporting import gsmplus_prospective_energy_9881 as reference
from carnot.reporting import prmbench_prospective_energy_9868 as prior_methods
from carnot.reporting import summ_admission_9893 as admission
from carnot.reporting.current_work_receipt import canonical_hash
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.qa_prospective_energy_9825 import cp_upper
from carnot.reporting.ragtruth_admission_v824 import require
from carnot.reporting.static_energy_v822 import temperature
from carnot.reporting.summ_cohort_authority_9888 import ROLE_FIELDS, TERTILES
from carnot.reporting.v828_contract import verifier_check
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = reference.ROOT
NAME = "experiment_9894_v835_summ_prospective_energy"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v835_summ_prospective_energy_9894.py"
SPEC = "openspec/capabilities/v835-summ-prospective-energy-9894/spec.md"
OWNED = ["python/carnot/reporting/summ_prospective_energy_9894.py", CLI]
PRIMARY, CONTROL = reference.PRIMARY, reference.CONTROL
POLICY, SEED = reference.POLICY, 9894
ALPHAS, ROLES = reference.ALPHAS, reference.ROLES
TRAINED = reference.TRAINED
TRANSFERS = {
    "frozen_gsmplus_localized_transfer": ("gsmplus", PRIMARY),
    "frozen_prmbench_localized_transfer": ("prmbench", PRIMARY),
    "frozen_fever_localized_transfer": ("fever", PRIMARY),
    "frozen_qa_localized_transfer": ("qa", PRIMARY),
    "frozen_qa_combined_transfer": ("qa", "combined_rich"),
    "frozen_dialogue_localized_transfer": ("dialogue", PRIMARY),
    "frozen_general_localized_transfer": ("general", PRIMARY),
}
ARMS = [*TRAINED, *TRANSFERS]
FAMILY_DELTA = 0.05 / ((len(ARMS) - 1) * len(ALPHAS))
QA, REQUIRED = reference.QA, reference.REQUIRED
read, write, publish = reference.read, reference.write, reference.publish
labels_for, support_plan, fst_cp = reference.labels_for, reference.support_plan, reference.fst_cp
health_run, raw_score = reference.health_run, reference.raw_score
PINS = {
    "contract": (
        "results/experiment_9887_v835_contract.json",
        "sha256:1609ec356d5078bf45257fd40c2762d953b20cb639e6cae72371716b33e9b530",
    ),
    "authority": (
        "results/experiment_9888_v835_summ_cohort_authority.json",
        "sha256:87da91eddd429425bfd949a275eb4184c6fa6f5694e75ca3b5d5d76ba1f35635",
    ),
    "admission": (
        "results/experiment_9893_v835_summ_admission.json",
        "sha256:c5a84ef662da8814fc133820fad78283ac224f6081f951dbde05d607b3bcb909",
    ),
}
VAULT_SHA = "sha256:40e88b70fe89abe0b187101c2f19a50f030530041340480cb40692e2e940623b"


def progress(phase: str) -> None:
    """Flush phase boundaries and loop status for the operator."""
    print("[exp9894] " + phase, flush=True)


def population(rows: list[Json]) -> None:
    """Reject duplicate documents, role drift and unexpected item identities."""
    require(
        len(rows)
        == len({r["item_id"] for r in rows})
        == len({r["document_sha256"] for r in rows})
        == 900
        and [r["selection_order"] for r in rows] == list(range(900))
        and [r["static_role"] for r in rows]
        == [ROLES[0]] * 450 + [ROLES[1]] * 150 + [ROLES[2]] * 300
        and all(r["item_id"].startswith("halueval/summarization:") for r in rows)
        and [r["summary_length_tertile"] for r in rows] == list(TERTILES) * 300,
        "population_drift",
    )


def source(root: Path) -> Json:
    """Authenticate admitted views and six retained authorities without a vault read."""
    progress("source_before")
    refs = {k: dict(path=str(root / p), sha256=h) for k, (p, h) in PINS.items()}
    inputs = {k: read(r) for k, r in refs.items()}
    require(
        all(
            type(inputs[k]["experiment_id"]) is int
            and inputs[k]["experiment_id"] == n
            and inputs[k]["milestone"] == "2026.12.835"
            for k, n in [("contract", 9887), ("authority", 9888), ("admission", 9893)]
        ),
        "artifact_identity_drift",
    )
    authority, admitted = inputs["authority"], inputs["admission"]
    refs.update(
        {
            k: authority[f]
            for k, f in [
                ("roster", "public_roster_reference"),
                ("protocol", "protocol_reference"),
                ("roles", "role_roster_reference"),
                ("role_seal", "role_seal_reference"),
                ("public_seal", "seal_reference"),
            ]
        }
    )
    refs["features"] = admitted["admitted_views_reference"]
    public, protocol, roles, role_seal, seal, views = [
        read(refs[k])
        for k in ["roster", "protocol", "roles", "role_seal", "public_seal", "features"]
    ]
    require(
        protocol == authority["preregistered_protocol"]
        and protocol["primary"] == PRIMARY
        and protocol["zero_leakage_pure_cal150"]["fst_cp"]["delta_primary"] == 0.05
        and protocol["zero_leakage_pure_cal150"]["fst_cp"]["primary_alpha"] == 0.1
        and protocol["zero_leakage_pure_cal150"]["fst_cp"]["support_plans"]
        == {str(a): support_plan(a, 0.05) for a in ALPHAS},
        "protocol_drift",
    )
    require(
        seal["public_roster_reference"] == refs["roster"]
        and seal["protocol_reference"] == role_seal["protocol_reference"] == refs["protocol"]
        and role_seal["role_roster_reference"] == refs["roles"]
        and role_seal["sealed_monotonic_ns"]
        == seal["roles_sealed_monotonic_ns"]
        < seal["label_assignment_monotonic_ns"]
        and roles["rows"] == [{k: r[k] for k in ROLE_FIELDS} for r in public["rows"]]
        and authority["evaluator_labels_reference"]["sha256"] == VAULT_SHA
        and admitted["label_access_count"] == authority["prose_shingle_overlap_count"] == 0,
        "custody_drift",
    )
    view = views["static"]
    rows = [r for role in ROLES for r in view["splits"][role]]
    population(rows)
    population(public["rows"])
    keys = [
        "item_id",
        "selection_order",
        "static_role",
        "answer_token_count",
        "summary_length_tertile",
        "document_sha256",
    ]
    names = {
        PRIMARY: protocol["features"][PRIMARY],
        CONTROL: protocol["features"][CONTROL],
        "raw_energy": base.LEGACY_NAMES,
    }
    require(
        view["feature_names"] == names
        and [{k: r[k] for k in keys} for r in rows]
        == [{k: r[k] for k in keys} for r in public["rows"]],
        "roster_or_features_drift",
    )
    for row in rows:
        for group, columns in names.items():
            values = np.asarray(row["features"][group], dtype=np.float64)
            require(
                values.shape == (len(columns),) and np.isfinite(values).all(),
                "feature_shape_or_finiteness",
            )
    frozen = {}
    for domain, number in [
        ("gsmplus", 9881),
        ("prmbench", 9868),
        ("fever", 9838),
        ("qa", 9825),
        ("dialogue", 9812),
        ("general", 9799),
    ]:
        retained = inputs["contract"][f"retained_exp{number}_reference"]
        prior = read(retained)
        require(
            type(prior["experiment_id"]) is int and prior["experiment_id"] == number,
            "retained_identity_drift",
        )
        refs[domain + "_authority"] = retained
        refs[domain] = prior["fitted_heads_reference"]
        frozen[domain] = read(refs[domain])["heads"]
    require(
        all(frozen[d][a]["kind"] == "linear" for d, a in TRANSFERS.values())
        and admitted["target_model"]["hf_id"] == admission.MODEL_ID
        and admitted["target_model"]["sha256"] == admission.MODEL_HASH
        and admitted["target_model"]["inference_invoked"] is False,
        "transfer_or_model_drift",
    )
    progress("source_after")
    return dict(
        root=str(root),
        rows=[
            dict({k: r[k] for k in keys}, features={g: r["features"][g] for g in names})
            for r in rows
        ],
        protocol=protocol,
        frozen_heads=frozen,
        source_references=refs,
        target_model=admitted["target_model"],
        evaluator_labels_reference=authority["evaluator_labels_reference"],
    )


def train(arm: str, rows: list[Json], y: Any, primary: Json) -> Json:
    """Reuse the sealed ridge fit, with an explicitly V835-owned donor seed."""
    if arm == "energy_donor":
        indices = np.random.default_rng(SEED).permutation(len(rows))
        head = reference.train(PRIMARY, rows, y[indices], primary)
        head.update(
            donor_indices=indices.tolist(),
            donor_changed_label_count=int(np.sum(y != y[indices])),
            donor_seed=SEED,
        )
        return head
    return reference.train(arm, rows, y, primary)


def cfc_plan(rows: list[Json], probabilities: Any) -> Json:
    """Fit exact pinball-loss categorical quantile regression on TRAIN OOF scores."""
    return dict(
        quantile=0.25,
        design="one-hot summary length tertile, no intercept",
        coefficients={
            g: float(
                np.quantile(
                    [
                        p
                        for r, p in zip(rows, probabilities, strict=True)
                        if r["summary_length_tertile"] == g
                    ],
                    0.25,
                )
            )
            for g in TERTILES
        },
        fit_role="TRAIN450_OOF5",
        cal150_access=False,
    )


def pure_fit(rows: list[Json], y: Any, frozen: Json) -> tuple[Json, Json]:
    """Freeze OOF temperatures, both FST sequences and B2 regression before CAL."""
    require(
        len(rows) == 450 and all(r["static_role"] == "TRAIN450" for r in rows), "pure_train_only"
    )
    assignments = np.empty(450, dtype=int)
    counts: dict[tuple[int, str], int] = {}
    for i, row in enumerate(rows):
        key = int(y[i]), row["summary_length_tertile"]
        counts[key] = counts.get(key, 0) + 1
        assignments[i] = (counts[key] - 1) % 5
    oof = {a: np.empty(450) for a in ARMS}
    folds = []
    for fold in range(5):
        progress(f"oof_fold_{fold}_before")
        ti, vi = np.flatnonzero(assignments != fold), np.flatnonzero(assignments == fold)
        tr, vr = [rows[i] for i in ti], [rows[i] for i in vi]
        fitted: Json = {}
        for arm in ARMS:
            progress(f"oof_fold_{fold}_arm_{arm}")
            if arm in TRANSFERS:
                domain, prior = TRANSFERS[arm]
                head = deepcopy(frozen[domain][prior])
            else:
                head = train(arm, tr, y[ti], fitted.get(PRIMARY, {}))
            fitted[arm] = head
            oof[arm][vi] = raw_score(head, vr)
        folds.append(dict(fold=fold, train_indices=ti.tolist(), validation_indices=vi.tolist()))
        progress(f"oof_fold_{fold}_after")
    heads: Json = {}
    choices = {}
    for arm in ARMS:
        progress("full_train_and_freeze_before_" + arm)
        chosen, losses = temperature(oof[arm], y)
        if arm in TRANSFERS:
            domain, prior = TRANSFERS[arm]
            head = deepcopy(frozen[domain][prior])
            head["source_calibration"] = deepcopy(head["calibration"])
        else:
            head = train(arm, rows, y, heads.get(PRIMARY, {}))
        p = expit(oof[arm] / chosen)
        sequences = {
            str(a): np.unique(np.quantile(p, support_plan(a, 0.05)["quantiles"])).tolist()
            for a in ALPHAS
        }
        family = {
            str(a): np.unique(np.quantile(p, support_plan(a, FAMILY_DELTA)["quantiles"])).tolist()
            for a in ALPHAS
        }
        head["calibration"] = dict(
            temperature=chosen, calibration_role="TRAIN450_OOF5", cal150_touched_before_cert=False
        )
        heads[arm] = head
        choices[arm] = dict(
            temperature=chosen,
            temperature_logloss=losses,
            folds=folds,
            oof_raw_logits=oof[arm].tolist(),
            threshold_sequences=sequences,
            family_threshold_sequences=family,
            threshold_sequence=sequences["0.1"],
            cfc_quantile_regression=cfc_plan(rows, p),
            selection_role="TRAIN450 only",
            cal150_access_for_sequence=False,
        )
        progress("full_train_and_freeze_after_" + arm)
    return heads, choices


def cfc_pac(rows: list[Json], probabilities: Any, labels: Any, plan: Json) -> Json:
    """Seal conservative tertile decisions with a fixed QR cut and PAC margin.

    A frozen scorer has zero calibration influence. The added bounded-loss
    margin is conservative; this finite categorical adaptation is not a proof
    of the paper's continuous feature-conditional fixed-point theorem.
    """
    reference.validate_cal(np.asarray(probabilities), np.asarray(labels))
    groups = {}
    for group in TERTILES:
        idx = np.array([r["summary_length_tertile"] == group for r in rows])
        p, y = probabilities[idx], labels[idx]
        threshold = plan["coefficients"][group]
        n = len(p)
        margin = float(np.sqrt(np.log(2 / (0.05 / 3)) / (2 * n)))
        selected = p <= threshold
        count, errors = int(selected.sum()), int(y[selected].sum())
        bound = cp_upper(errors, count, 0.05 / 3) if count else 1.0
        passed = bool(bound is not None and bound + margin <= 0.1)
        groups[group] = dict(
            calibration_count=n,
            qr_threshold=threshold,
            delta=0.05 / 3,
            pac_margin=margin,
            calibration_influence_bound=0.0,
            nominal_alpha=0.1,
            shrunken_alpha=max(0.0, 0.1 - margin),
            accepted_count=count if passed else 0,
            candidate_accepted_count=count,
            errors=errors,
            upper_risk=bound,
            certified=passed,
            threshold=threshold if passed else None,
        )
    return dict(
        groups=groups,
        quantile_regression=plan,
        citation="https://arxiv.org/abs/2603.27403",
        target_certificate_claimed=False,
        diagnostic_only=True,
        sampling_assumptions_established=False,
        adaptation="Categorical OOF quantile regression, fixed-cut binomial bound plus bounded-loss Hoeffding stability margin; not full continuous CFC-PAC",
        risk="P(error | accept, summary_length_tertile)",
    )


def bh(pvalues: list[float], q: float) -> Json:
    """Apply ordinary BH step-up once to a fixed, explicitly identified family."""
    p = np.asarray(pvalues, dtype=np.float64)
    require(
        p.ndim == 1
        and len(p) > 0
        and np.isfinite(p).all()
        and ((0 <= p) & (p <= 1)).all()
        and 0 < q < 1,
        "invalid_bh_input",
    )
    ordered = np.sort(p)
    legal = np.flatnonzero(ordered <= q * np.arange(1, len(p) + 1) / len(p))
    threshold = float(ordered[legal[-1]]) if len(legal) else None
    return dict(
        q=q,
        family_size=len(p),
        threshold=threshold,
        accepted=[bool(threshold is not None and v <= threshold) for v in p],
        dependence_assumptions="Independent or PRDS null p-values; shared CAL and selected corpus do not establish this",
        guarantee_established=False,
    )


def citeguard(null_scores: Any, target_scores: Any) -> Json:
    """Test wrong-summary nulls; no unavailable sentence alignment is invented."""
    null = np.sort(np.asarray(null_scores))
    p = (1 + np.searchsorted(null, target_scores, side="right")) / (len(null) + 1)
    return dict(
        pvalues=p.tolist(),
        null_count=len(null),
        null_calibration_role="CAL150 wrong summaries only",
        formula="(1 + count(wrong CAL score <= target score))/(1 + wrong CAL count); ties conservative",
        sentence_level_fdr_claimed=False,
        target_certificate_claimed=False,
        sentence_alignment_available=False,
        citation="https://arxiv.org/abs/2609.15830",
        adaptation="Preregistered summary-null split-conformal BH adaptation; CiteGuard supplies sentence-validation motivation, not a BH theorem",
    )


def fit(work: Json) -> Json:
    """Freeze TRAIN choices, consume CAL scalars, then predict all public items."""
    rows = work["rows"]
    population(rows)
    y = labels_for(rows[:450], work["evaluator_labels_reference"])
    audit: list[Json] = [
        dict(phase="train450_fit", label_item_ids=[r["item_id"] for r in rows[:450]])
    ]
    pure, choices = pure_fit(rows[:450], y, work["frozen_heads"])
    audit.append(
        dict(
            phase="pure_heads_temperatures_and_sequences_frozen",
            sha256=canonical_hash(dict(heads=pure, choices=choices)),
            cal150_touched_before_cert=False,
        )
    )
    progress("cal150_label_derivation_before")
    cy = labels_for(rows[450:600], work["evaluator_labels_reference"])
    audit.append(
        dict(phase="cal150_certification", label_item_ids=[r["item_id"] for r in rows[450:600]])
    )
    progress("cal150_label_derivation_after")
    heads, lane_a, lane_b, diagnostics, fdr = {}, {}, {}, {}, {}
    predictions = [
        dict(item_id=r["item_id"], static_role=r["static_role"], arms={}, pure_arms={})
        for r in rows
    ]
    for arm in ARMS:
        progress("lane_a_before_" + arm)
        if arm in TRANSFERS:
            domain, prior = TRANSFERS[arm]
            head = deepcopy(work["frozen_heads"][domain][prior])
        else:
            head = deepcopy(pure[arm])
            chosen, losses = temperature(raw_score(head, rows[450:600]), cy)
            head["calibration"] = dict(
                temperature=chosen, temperature_logloss=losses, calibration_role="CAL150"
            )
        heads[arm] = head
        cal = head["calibration"]
        p = expit(
            cal.get("platt_slope", 1.0) * raw_score(head, rows[:600]) / cal["temperature"]
            + cal.get("platt_intercept", 0.0)
        )
        lane_a[arm] = reference.certify(p[450:600], cy)
        bp = expit(raw_score(pure[arm], rows[450:600]) / pure[arm]["calibration"]["temperature"])
        progress("lane_b1_before_" + arm)
        lane_b[arm] = dict(
            fst_cp_cal150=fst_cp(bp, cy, choices[arm]["threshold_sequences"], 0.05),
            eclosure_cal150=prior_methods.eclosure(bp, cy, choices[arm]["threshold_sequence"]),
        )
        if arm != PRIMARY:
            lane_b[arm]["fst_cp_family_cal150"] = fst_cp(
                bp, cy, choices[arm]["family_threshold_sequences"], FAMILY_DELTA
            )
        progress("lane_b2_before_" + arm)
        lane_b[arm]["cfc_pac_cal150"] = cfc_pac(
            rows[450:600], bp, cy, choices[arm]["cfc_quantile_regression"]
        )
        null = bp[cy == 1].copy()
        lane_b[arm]["citeguard_null_calibration"] = dict(
            null_scores=null.tolist(),
            q=0.05,
            family="TEST300 summaries, once per diagnostic arm",
            frozen_before_test_scores=True,
        )
        progress("lane_b3_complete_policies_frozen_" + arm)
        diagnostics[arm] = {
            "TRAIN450": base.metrics(y, p[:450]),
            "CAL150": base.metrics(cy, p[450:600]),
        }
        for field, current, policy in [
            ("arms", head, lane_a[arm]),
            ("pure_arms", pure[arm], lane_b[arm]),
        ]:
            for row, value in zip(
                predictions, reference.prediction(current, rows, policy), strict=True
            ):
                row[field][arm] = value
        all_p = np.asarray([r["pure_arms"][arm]["probability"] for r in predictions])
        fdr[arm] = citeguard(null, all_p)
        fdr[arm]["test300_pvalues"] = fdr[arm]["pvalues"][600:]
        fdr[arm]["test300_bh"] = bh(fdr[arm]["test300_pvalues"], 0.05)
        for i, row in enumerate(predictions):
            group = row["pure_arms"][arm]
            threshold = lane_b[arm]["cfc_pac_cal150"]["groups"][rows[i]["summary_length_tertile"]][
                "threshold"
            ]
            group["cfc_pac_accept"] = bool(
                threshold is not None and group["probability"] <= threshold
            )
            group["citeguard_pvalue"] = fdr[arm]["pvalues"][i]
            group["citeguard_bh_accept"] = (
                fdr[arm]["test300_bh"]["accepted"][i - 600] if i >= 600 else None
            )
        progress("all_lanes_predictions_after_" + arm)
    return dict(
        heads=dict(
            heads=heads,
            pure_heads=pure,
            lane_a_policies=lane_a,
            lane_b_policies=lane_b,
            protocol=work["protocol"],
            donor_seed=SEED,
            dtype="float64",
        ),
        predictions=predictions,
        choices=choices,
        citeguard=fdr,
        diagnostics=diagnostics,
        access_audit=audit,
    )


def metadata(date: str, phases: Json) -> Json:
    """Declare static CPU work and retain pinned generator provenance only."""
    return dict(
        experiment_id=9894,
        task_id="exp9894-summ-prospective-energy",
        milestone="2026.12.835",
        run_date=date,
        gate_policy=POLICY,
        inference_substrate="no_model_load_v835_summ_prospective_static",
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        target_model=dict(
            hf_id=admission.MODEL_ID,
            sha256=admission.MODEL_HASH,
            inference_invoked=False,
            inference_weights_loaded=False,
            role="pinned_upstream_gguf_provenance",
            authority_reference=dict(
                path=str(ROOT / PINS["authority"][0]), sha256=PINS["authority"][1]
            ),
        ),
        generated_tokens=0,
        verifier_is_oracle=False,
        random_seed=SEED,
        runner_identity=dict(cli=CLI, executable=sys.executable, numpy_version=np.__version__),
        phase_timings_s=deepcopy(phases),
        phase_timing_basis="disjoint measured monotonic spans from task-local start; no filesystem mtime; timing does not gate",
    )


def seal(data: Json, raw: Path, meta: Json, work: Json) -> Json:
    """Bind all portable heads and 900 label-free prediction rows by SHA256."""
    progress("sealing_before")
    heads = write(
        raw / "fitted_heads.json",
        dict(meta, **data["heads"], choices=data["choices"], citeguard=data["citeguard"]),
    )
    full = write(
        raw / "full_predictions.json",
        dict(meta, rows=data["predictions"], fitted_heads_reference=heads),
    )
    refs = dict(fitted_heads_reference=heads, full_prediction_reference=full)
    sealed = write(
        raw / "prediction_seal.json",
        dict(
            meta,
            **refs,
            payload_sha256=canonical_hash(refs),
            full_item_count=900,
            predictions_per_item=15,
            test300_label_access_count=0,
            access_audit=data["access_audit"],
            source_references=work["source_references"],
        ),
    )
    progress("sealing_after")
    return dict(refs, prediction_seal_reference=sealed)


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    """Missing, duplicate or failed current checks fail; historical health never gates."""
    return int(
        len(data.get("predictions", [])) == 900
        and set(REQUIRED) == {r["name"] for r in checks}
        and len(checks) == len(REQUIRED)
        and all(r["passed"] for r in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("missing") == 0
        and coverage.get("excluded") == 0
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
    """Report prediction readiness without promoting diagnostics to scientific efficacy."""
    score = ready(data, checks, coverage)
    verdict = "positive" if score else "disqualified"
    lane_a, lane_b = data["heads"]["lane_a_policies"], data["heads"]["lane_b_policies"]
    primary = lane_b[PRIMARY]["fst_cp_cal150"]
    return dict(
        metadata(date, clock["phases"]),
        **refs,
        root=work["root"],
        duration_s=clock["boundary"],
        task_started_at=clock["started_at"],
        task_ended_at=clock["ended_at"],
        task_started_monotonic_ns=clock["started_ns"],
        task_ended_monotonic_ns=clock["ended_ns"],
        honest_verdict="complete_" + verdict + "_v835_summ_prospective_static",
        verdict_class=verdict,
        summ_static_predictions_ready_score=score,
        arm_count=15,
        primary_arm=PRIMARY,
        test300_label_access_count=0,
        test300_labels_accessed=False,
        label_access_count=600,
        label_access_roles=ROLES[:2],
        cal150_touched_before_pure_cert=False,
        fitted_heads_parameters_unchanged=True,
        evaluator_labels_reference=work["evaluator_labels_reference"],
        source_references=work["source_references"],
        code_references=[base.ref(ROOT / p) for p in [*OWNED, TEST, SPEC]],
        primary_first_fst_cp_cal150_summary=dict(
            primary_arm=PRIMARY,
            primary_alpha=0.1,
            delta_primary=0.05,
            primary=primary,
            confirmatory_hypothesis_count=1,
            primary_numerical_pass=primary["targets"]["0.1"]["certified"],
            other_primary_alphas_diagnostic_only=True,
            secondary_unadjusted_diagnostic_delta=0.05,
            secondary_family_delta=FAMILY_DELTA,
            secondary_multiplicity_factor=42,
            secondary_unadjusted_arms={
                a: p["fst_cp_cal150"] for a, p in lane_b.items() if a != PRIMARY
            },
            secondary_family_adjusted_arms={
                a: p["fst_cp_family_cal150"] for a, p in lane_b.items() if a != PRIMARY
            },
            support_plans={str(a): support_plan(a, 0.05) for a in ALPHAS},
            family_support_plans={str(a): support_plan(a, FAMILY_DELTA) for a in ALPHAS},
            risk="P(wrong | accept)",
            target_certificate_claimed=False,
            sampling_assumptions_established=False,
            primary_delta_recycled=False,
        ),
        cfc_pac_cal150_summary=dict(
            arms={a: p["cfc_pac_cal150"] for a, p in lane_b.items()},
            diagnostic_only=True,
            target_certificate_claimed=False,
        ),
        citeguard_fdr_cal150_summary=dict(
            arms=data["citeguard"],
            diagnostic_only=True,
            sentence_level_fdr_claimed=False,
            target_certificate_claimed=False,
            limitation="No token-to-sentence alignment or sentence labels were admitted; summary family only; shared calibration dependence unverified",
        ),
        eclosure_cal150_summary=dict(
            arms={a: p["eclosure_cal150"] for a, p in lane_b.items()},
            risk="E[1(accept and wrong)] <= alpha",
            conditional_accepted_risk_certificate=False,
            target_certificate_claimed=False,
            citation="https://arxiv.org/abs/2610.35821",
        ),
        lane_a_cal150_summary=dict(
            arms=lane_a, descriptive_only=True, target_certificate_claimed=False
        ),
        rows=[
            dict(arm=a, **v, heldout_efficacy_evaluated=False)
            for a, v in data["diagnostics"].items()
        ],
        per_unit_rows=[
            dict(item_id=r["item_id"], static_role=r["static_role"], prediction_row=i)
            for i, r in enumerate(data["predictions"])
        ],
        access_audit=data["access_audit"],
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        health_run=health,
        methodology="Authenticated Exp9887/9888/9893 and six retained frozen head authorities. Eight TRAIN450 ridge-logloss heads including fixed spline KAN and sparse GP feature adaptations, not full TSL/KAEM/SVGP paper reproductions. Seven frozen source transfers preserve source parameters in Lane A. All Lane B temperatures and QR/quantile choices fit within five TRAIN-only folds stratified by label and summary-length tertile, then freeze before CAL scalar decoding. Primary-first FST-CP uses delta=.05 for the sole preregistered primary alpha=.10; .20/.40 diagnostic. Fourteen secondary heads report .05 diagnostics and .05/42 family diagnostics without reducing primary delta. B2 categorical quantile regression plus a conservative PAC margin is a finite-group diagnostic adaptation; summary-null rank p-values and one BH TEST300 family per arm do not establish sentence FDR or dependency assumptions. CiteGuard motivates validation, not the added BH method. B3 e-closure is marginal wrong-submission risk, never conditional accepted risk. Lane A CAL temperature reuse is descriptive. Corpus stratification does not prove binomial sampling or exchangeability; no unconditional target certificate, TEST efficacy or superiority is claimed. Authenticate vault opaque bytes, decode authorized TRAIN/CAL one-byte scalars only; no TEST label derivation, generator inference or weight update.",
    )


def replay(path: Path) -> Json:
    """Refit authenticated operands and compare full objects to defeat rehashed tampering."""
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
        heads = read(value["fitted_heads_reference"])
        require(
            all(heads[k] == v for k, v in data["heads"].items())
            and heads["choices"] == data["choices"]
            and heads["citeguard"] == data["citeguard"],
            "head_drift",
        )
        predictions = read(value["full_prediction_reference"])
        require(
            predictions["rows"] == data["predictions"]
            and predictions["fitted_heads_reference"] == value["fitted_heads_reference"],
            "prediction_drift",
        )
        refs = {k: value[k] for k in ["fitted_heads_reference", "full_prediction_reference"]}
        sealed = read(value["prediction_seal_reference"])
        expected_seal = dict(
            **refs,
            payload_sha256=canonical_hash(refs),
            full_item_count=900,
            predictions_per_item=15,
            test300_label_access_count=0,
            access_audit=data["access_audit"],
            source_references=work["source_references"],
        )
        require(all(sealed[k] == v for k, v in expected_seal.items()), "seal_drift")
        refs["prediction_seal_reference"] = value["prediction_seal_reference"]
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
    """Run every owned/importing test and measure statements with zero exclusions."""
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
    checks.append(
        dict(
            name="ast_importer_check",
            passed=True,
            importers=consumers,
            tested=tests,
            method="Python AST imports and literal dynamic imports",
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
    return checks, coverage


def run_checks(candidate: Path, raw: Path) -> list[Json]:
    """Replay a concrete candidate outside the checkout and run independent guards."""
    py = str(ROOT / ".venv/bin/python")
    jobs = [
        ("cold_replay", ["env", "--chdir=/tmp", py, str(ROOT / CLI), "--verify", str(candidate)]),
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


def clock_state() -> Json:
    """Start task-local clocks; durable records never use disk modification times."""
    return dict(
        began=time.monotonic(),
        started_ns=time.monotonic_ns(),
        started_at=datetime.now(UTC).isoformat(),
        boundary=0.0,
        phases={},
    )


def mark(clock: Json, name: str) -> None:
    """Close a disjoint measured span and retain actual end timestamps."""
    end = time.monotonic() - clock["began"]
    clock["phases"][name] = dict(
        start_s=clock["boundary"], end_s=end, duration_s=end - clock["boundary"]
    )
    clock.update(boundary=end, ended_at=datetime.now(UTC).isoformat(), ended_ns=time.monotonic_ns())
    progress(name + "_after")


def heartbeat(stop: Any) -> None:
    """Emit progress while native operations or subprocesses occupy the main thread."""
    while not stop.wait(45):
        progress("heartbeat active CPU calibration/verification")


def main(argv: list[str] | None = None) -> int:
    """Fit, seal, gate, run bounded health once, then publish the canonical artifact."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261206")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    if args.verify:
        result = replay(args.verify)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    if args.date != "20261206":
        parser.error("date must be 20261206")
    clock = clock_state()
    raw = args.raw or ROOT / "results/raw" / NAME / str(time.time_ns())
    write(raw / "task_clock.json", clock)
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop,), daemon=True)
    thread.start()
    progress("authentication_before")
    work = source(ROOT)
    mark(clock, "01_authentication")
    progress("fitting_before")
    data = fit(work)
    mark(clock, "02_fitting")
    require(clock["boundary"] <= 3300, "measurement_process_safety_deadline")
    refs = seal(data, raw, metadata(args.date, clock["phases"]), work)
    mark(clock, "03_sealing")
    progress("owned_gates_before")
    checks, coverage = qualify(raw / "checks")
    mark(clock, "04_owned_gates")
    health: Json = dict(
        ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
    )
    candidate = raw / "candidate.json"
    for stage in ["preflight", "qualified"]:
        progress(stage + "_candidate_before")
        publish(candidate, build(work, data, refs, checks, coverage, health, args.date, clock))
        checks[:] = [r for r in checks if r["name"] not in QA] + run_checks(
            candidate, raw / "checks" / stage
        )
        progress(stage + "_candidate_after")
    mark(clock, "05_external_gates")
    progress("bounded_health_before")
    health = health_run(raw / "health")
    mark(clock, "06_health")
    progress("publication_before")
    mark(clock, "07_publication_preparation")
    write(raw / "task_clock.json", clock)
    publish(args.output, build(work, data, refs, checks, coverage, health, args.date, clock))
    stop.set()
    thread.join()
    progress("publication_after ready=" + str(ready(data, checks, coverage)))
    return int(not ready(data, checks, coverage))
