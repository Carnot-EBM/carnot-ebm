"""REQ-REPORT-9870: audit sealed PRMBench predictions without fitting on TEST outcomes.

Independent PRMBench claims are the sampling units. Shifted learning, paper-inspired
shadows and repository health cannot turn a failed prospective test positive.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

from coverage import Coverage
import numpy as np
from scipy.stats import rankdata

from carnot.reporting.current_work_receipt import (
    atomic_json,
    build_current_work_receipt,
    canonical_hash,
)
from carnot.reporting.prospective_decision_audit_9801 import (
    require,
    reference,
    read,
    crc_phase,
    metrics as base_metrics,
)
from carnot.reporting.v828_contract import run, verifier_check
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9870_v833_prmbench_decision_audit"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_prmbench_decision_audit_9870.py"
OWNED = ["python/carnot/reporting/prmbench_decision_audit_9870.py", CLI]
POLICY, SEED, DRAWS = "current_milestone_only_v1", 9862, 10000
PRIMARY, CONTROL = "localized_contrastive_energy", "probability_length_rich"
ALPHAS = [0.1, 0.2, 0.4]
STATIC = [
    PRIMARY,
    CONTROL,
    "energy_donor",
    "legacy_raw_energy",
    "combined_rich",
    "length_only",
    "kan_tsl_energy",
    "svgp_kan_energy",
    "frozen_fever_localized_transfer",
    "frozen_fever_combined_transfer",
    "frozen_general_localized_transfer",
    "frozen_dialogue_localized_transfer",
    "frozen_qa_localized_transfer",
]
ONLINE = [
    "frozen_fever_prior",
    "adaptive_localized_energy",
    "adaptive_scale_bias",
    "legacy_1d_adaptive_kan_tsl",
    "adaptive_kan_tsl_refit",
    "adaptive_probability_length_rich",
]
METHODS = ["safer_clopper_pearson_cal100", "score_evalue_cal100", "scrc_hoeffding_cal100"]
PURE_METHODS = ["fst_cp_cal100", "fst_cp_family_cal100", "eclosure_cal100"]
PURE = STATIC
CATEGORIES = [
    "circular",
    "confidence",
    "counterfactual",
    "deception",
    "domain_inconsistency",
    "missing_condition",
    "redundency",
    "step_contradiction",
]
PINS = {
    "results/experiment_9862_v833_prmbench_cohort_authority.json": "sha256:3a4eb21184d25a8cc42551a3c652b2f65ad6cc6e8892adba1e62b59754bc6e57",
    "results/experiment_9868_v833_prmbench_prospective_energy.json": "sha256:b2e4586b63b935718be789a441ed7093ce8c7200daf905af3a9eb1ff96063d75",
    "results/experiment_9869_v833_prmbench_shifted_self_learning.json": "sha256:be10793d216842ec92e573486b7795f9346e9e96aee79d8d6c258195db26a3a4",
    "results/experiment_9867_v833_prmbench_admission.json": "sha256:3bdb055c1b03a0c3bab664791a91e19f1a857288a2bd32b6f9d12def81f44479",
}
LABEL_PIN = "sha256:8948ed465f8d033061de1120cda983f9911493d27888a4ea639d59b5701c2454"
REQUIRED = {
    "owned_pytest",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "nonmutation",
    "ast_importer_check",
    "owned_statement_coverage",
    "cold_replay",
    "verifier_check",
    "row_lint",
}


def progress(message: str) -> None:
    """Flush boundaries so long-running checks remain visible to the operator."""
    print(f"[exp9870] {message}", flush=True)


def compact_json(path: Path, value: Json) -> None:
    """Keep every per-unit field while avoiding duplicate indentation overhead."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, separators=(",", ":"), sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def authenticate(root: Path) -> Json:
    """Authenticate frozen predictions and protocol without reading evaluator bytes."""
    started = time.monotonic_ns()
    progress("authentication_before labels_closed")
    refs = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    cohort, static, online, admission = [read(ref) for ref in refs]
    require(
        admission["prmbench_admission_ready_score"] == 1 and admission["label_access_count"] == 0,
        "admission_unready",
    )
    require(
        cohort["prmbench_cohort_authority_ready_score"] == 1
        and cohort["evaluator_labels_unopened"] is True,
        "cohort_not_ready",
    )
    require(cohort["evaluator_labels_reference"]["sha256"] == LABEL_PIN, "label_pin")
    for producer, key in [
        (static, "prmbench_static_predictions_ready_score"),
        (online, "prmbench_online_predictions_ready_score"),
    ]:
        require(
            producer[key] == 1
            and producer["test200_labels_accessed"] is False
            and producer["test200_label_access_count"] == 0,
            "producer_exposed_or_unready",
        )
        sources = producer["source_references"]
        sources = list(sources.values()) if isinstance(sources, dict) else sources
        require(refs[0] in sources, "cohort_link")
    cs = read(cohort["seal_reference"])
    require(cs["public_roster_reference"] == cohort["public_roster_reference"], "roster_link")
    sealed_protocol = read(cs["protocol_reference"])
    protocol = {
        k: v
        for k, v in sealed_protocol.items()
        if k not in {"gate_policy", "phase_timings_s", "runner_identity"}
    }
    require(protocol == cohort["preregistered_protocol"], "protocol_drift")
    expected = dict(
        draws=10000,
        seed=9862,
        sample_size=200,
        replacement=True,
        quantile_method="linear",
        shared_draws_across_arms=True,
        tail=0.025,
    )
    require(all(protocol["bootstrap"][k] == v for k, v in expected.items()), "bootstrap_protocol")
    roster = read(cohort["public_roster_reference"])["rows"]
    test = [
        dict(
            item_id=r["item_id"],
            answer_tokens=r["answer_token_count"],
            static_role=r["static_role"],
            category=r["category"],
            question_sha256=r["question_sha256"],
        )
        for r in roster
        if r["static_role"] == "TEST200"
    ]
    require(
        len(test)
        == len({r["item_id"] for r in test})
        == len({r["question_sha256"] for r in test})
        == 200,
        "TEST200_identity_support",
    )
    require(set(r["category"] for r in test) == set(CATEGORIES), "category_support")
    ss = read(static["prediction_seal_reference"])
    osr = read(online["online_prediction_seal_reference"])
    require(
        ss["test200_label_access_count"] == osr["test200_label_access_count"] == 0
        and ss["evaluator_vault_opened"] is False
        and osr["test200_labels_accessed"] is False,
        "prediction_seal_exposure",
    )
    require(
        ss["source_references"] == static["source_references"]
        and ss["source_references"]["public_seal"] == cohort["seal_reference"]
        and ss["evaluator_labels_reference"] == cohort["evaluator_labels_reference"],
        "public_seal_link",
    )
    require(ss["test_item_count"] == 200 and ss["full_item_count"] == 600, "seal_counts")
    links = {
        k: ss[k]
        for k in [
            "test_prediction_reference",
            "full_prediction_reference",
            "fitted_heads_reference",
        ]
    }
    require(
        all(static[k] == v for k, v in links.items())
        and ss["payload_sha256"] == canonical_hash(links),
        "static_seal_link",
    )
    require(osr["heads_reference"] == online["fitted_online_heads_reference"], "online_heads_link")
    sealed = read(links["test_prediction_reference"])
    full = read(links["full_prediction_reference"])["rows"]
    require(len(full) == len({r["item_id"] for r in full}) == 600, "full600_support")
    wanted = {r["item_id"] for r in test}
    require([r for r in full if r["item_id"] in wanted] == sealed["rows"], "full_test_drift")
    require(sealed["fitted_heads_reference"] == links["fitted_heads_reference"], "head_link")
    require(read(osr["prediction_reference"])["rows"] == osr["rows"], "online_prediction_drift")
    refs += [
        osr["prediction_reference"],
        cohort["seal_reference"],
        cohort["public_roster_reference"],
        cs["protocol_reference"],
        static["prediction_seal_reference"],
        *links.values(),
        online["online_prediction_seal_reference"],
        online["fitted_online_heads_reference"],
        *osr["checkpoint_references"],
        *static["source_references"].values(),
        *online["source_references"],
    ]
    for ref in refs[3:]:
        require(
            Path(ref["path"]).resolve()
            != Path(cohort["evaluator_labels_reference"]["path"]).resolve(),
            "evaluator_in_authentication_graph",
        )
        read(ref)
    work = dict(
        started_monotonic_ns=started,
        test_rows=test,
        static_rows=sealed["rows"],
        online_rows=osr["rows"],
        static=static,
        heads=read(links["fitted_heads_reference"]),
        online=online,
        protocol=protocol,
        source_references=refs,
        label_reference=cohort["evaluator_labels_reference"],
        seals_authenticated=True,
        labels_opened=False,
        opening_marker=str(root / "results/raw" / NAME / "one_shot_opening.json"),
    )
    require(
        static["evaluator_vault_opened"] is False
        and static["cal100_touched_before_pure_cert"] is False,
        "pure_cal_provenance",
    )
    panels(work)
    work["authentication_monotonic_ns"] = time.monotonic_ns()
    progress("authentication_after labels_still_closed")
    return work


def open_labels(work: Json) -> Json:
    """The exclusive durable receipt prevents a second evaluator opening after a crash."""
    require(work["seals_authenticated"] is True, "seal_authentication_required")
    marker = Path(work["opening_marker"])
    require(not work["labels_opened"] and not marker.exists(), "labels_already_opened")
    marker.parent.mkdir(parents=True, exist_ok=True)
    work["label_open_monotonic_ns"] = time.monotonic_ns()
    require(work["authentication_monotonic_ns"] < work["label_open_monotonic_ns"], "opening_order")
    require(
        Path(work["label_reference"]["path"]).stat().st_mode & 0o777 == 0o444, "vault_not_readonly"
    )
    with marker.open("x") as stream:
        json.dump(
            dict(
                authentication_monotonic_ns=work["authentication_monotonic_ns"],
                label_open_monotonic_ns=work["label_open_monotonic_ns"],
                sources=work["source_references"],
                test200_label_open_count=1,
                owner_pid=os.getpid(),
                gate_policy=POLICY,
                runner_identity=dict(cli=CLI, pid=os.getpid()),
                phase_timings_s=dict(
                    authentication_complete=(
                        work["authentication_monotonic_ns"] - work["started_monotonic_ns"]
                    )
                    / 1e9,
                    label_open_boundary=(
                        work["label_open_monotonic_ns"] - work["started_monotonic_ns"]
                    )
                    / 1e9,
                ),
            ),
            stream,
        )
        stream.flush()
        os.fsync(stream.fileno())
    work["labels_opened"] = True
    progress("one_shot_evaluator_open_before")
    vault = read(work["label_reference"])
    wanted = {r["item_id"] for r in work["test_rows"]}
    selected = [r for r in vault["rows"] if r["item_id"] in wanted]
    labels = {r["item_id"]: r["label"] for r in selected}
    require(
        len(selected) == len(labels) == 200
        and set(labels) == wanted
        and all(type(y) is int and y in (0, 1) for y in labels.values()),
        "label_support",
    )
    path = marker.parent / "opened_test_labels.json"
    atomic_json(
        path,
        dict(
            labels=labels,
            evaluator_reference=work["label_reference"],
            gate_policy=POLICY,
            runner_identity=dict(cli=CLI, pid=os.getpid()),
            phase_timings_s=dict(
                label_read_complete=(time.monotonic_ns() - work["started_monotonic_ns"]) / 1e9
            ),
        ),
    )
    work["opened_labels_reference"] = reference(path)
    work["opening_receipt_reference"] = reference(marker)
    progress("one_shot_evaluator_open_after")
    return labels


def panels(work: Json) -> tuple[Json, Json]:
    """Exact identity joins prevent silent dropouts or mismatched paired samples."""
    roster = work["test_rows"]
    wanted = {r["item_id"] for r in roster}
    result = []
    for rows, arms, kind in [
        (work["static_rows"], STATIC, "static"),
        (work["online_rows"], ONLINE, "online"),
    ]:
        by_id = {r["item_id"]: r for r in rows}
        if kind == "static":
            require(
                len(rows) == len(by_id) == len(wanted)
                and set(by_id) == wanted
                and all(
                    r["static_role"] == "TEST200" and set(r["arms"]) == set(arms) for r in rows
                ),
                "static_support",
            )
            require(all(set(r["pure_arms"]) == set(PURE) for r in rows), "pure_arm_support")
            normalized = {arm: [by_id[r["item_id"]]["arms"][arm] for r in roster] for arm in arms}
        else:
            require(
                len(rows) == len(wanted) * len(arms) and set(r["arm"] for r in rows) == set(arms),
                "online_support",
            )
            normalized = {}
            for arm in arms:
                rr = [r for r in rows if r["arm"] == arm]
                by_id = {r["item_id"]: r for r in rr}
                require(
                    len(rr) == len(by_id) == len(wanted)
                    and set(by_id) == wanted
                    and all(r["role"] == "TEST200" and r["block"] == 15 for r in rr),
                    "online_arm_support",
                )
                normalized[arm] = [
                    dict(
                        probability=by_id[r["item_id"]]["p_error"],
                        decision=by_id[r["item_id"]]["decision"],
                    )
                    for r in roster
                ]
        for values in list(normalized.values()) + (
            [[r["pure_arms"][arm] for r in rows] for arm in PURE] if kind == "static" else []
        ):
            require(
                all(
                    type(r["probability"]) in (int, float)
                    and math.isfinite(r["probability"])
                    and 0 <= r["probability"] <= 1
                    and r["decision"] in ("accept", "reject", "abstain")
                    for r in values
                ),
                "prediction_support",
            )
        result.append(normalized)
    return result[0], result[1]


def metrics(probabilities: Any, targets: Any, decisions: list[str]) -> Json:
    """Count rejections explicitly so all three sealed actions can be reconciled."""
    return dict(
        base_metrics(probabilities, targets, decisions), reject_count=decisions.count("reject")
    )


def selective_summary(
    work: Json, static: Json, y: Any, method: str, ids: Any, lane: str = "a"
) -> Json:
    """Apply sealed policies, retaining paired uncertainty and each method's risk scope."""
    progress(f"certification_lane_{lane}_{method}_before")
    arms = {}
    for arm, values in static.items():
        policy = work["heads"][f"lane_{lane}_policies"][arm]
        if lane == "b":
            require(policy["cal100_touched_before_cert"] is False, "pure_cal_provenance")
        cells = {}
        for alpha in ALPHAS:
            sealed = policy[method]["targets"][str(alpha)]
            cut = sealed.get("threshold")
            if method == "score_evalue_cal100":
                mask = np.array(
                    [sealed["deploy"][int(np.ceil(r["probability"] * 100))] for r in values],
                    dtype=bool,
                )
            else:
                mask = np.array([cut is not None and r["probability"] <= cut for r in values])
            require(
                all(
                    r["selective_accept"][method][str(alpha)] == bool(mask[i])
                    for i, r in enumerate(values)
                ),
                "selective_sealed_mask_drift",
            )
            n = int(mask.sum())
            counts = mask[ids].sum(axis=1)
            errors = (mask * y)[ids].sum(axis=1)
            valid = counts > 0
            cells[str(alpha)] = dict(
                sealed_cal100=sealed,
                sealed_threshold=cut,
                calibration_certified=bool(sealed.get("certified", False)),
                accepted_count=n,
                accepted_coverage=n / len(y),
                accepted_error_count=int(y[mask].sum()),
                accepted_error=float(y[mask].mean()) if n else "undefined_no_accepted_items",
                risk_violation=bool(y[mask].mean() > alpha) if n else "undefined_no_accepted_items",
                expected_wrong_submission_loss=float(np.mean(y * mask)),
                accepted_coverage_ci95=np.quantile(counts / len(y), [0.025, 0.975]).tolist(),
                wrong_submission_loss_ci95=np.quantile(errors / len(y), [0.025, 0.975]).tolist(),
                accepted_error_ci95_nonempty_draws=np.quantile(
                    errors[valid] / counts[valid], [0.025, 0.975]
                ).tolist()
                if valid.any()
                else "undefined_no_accepted_draws",
                empty_bootstrap_draws=int((~valid).sum()),
                conditional_binomial_certificate=bool(
                    lane == "b" and method.startswith("fst_cp") and sealed["certified"]
                ),
                target_certificate_claimed=False,
            )
            if method == "eclosure_cal100":
                baseline = sealed["baseline_threshold"]
                baseline_mask = np.array(
                    [baseline is not None and r["probability"] <= baseline for r in values]
                )
                cells[str(alpha)]["baseline_crc"] = dict(
                    accepted_count=int(baseline_mask.sum()),
                    expected_wrong_submission_loss=float(np.mean(y * baseline_mask)),
                )
        arms[arm] = cells
    progress(f"certification_lane_{lane}_{method}_after")
    return dict(
        lane=lane,
        method=method,
        arms=arms,
        affects_gate=False,
        descriptive_only=lane == "a",
        cal100_touched_before_cert=lane == "a",
        target_certificate_claimed=False,
        shared_draws_checksum=canonical_hash(ids.tolist()),
        sampling_assumptions_established=False,
        risk_scope="expected marginal wrong-submission loss"
        if method in ["score_evalue_cal100", "eclosure_cal100"]
        else "conditional accepted risk under iid binomial accepted errors",
        validity="Balanced stratum selection establishes neither iid binomial errors nor exchangeability; no unconditional target certificate; Lane A reuses CAL temperatures.",
    )


def pure_certification(work: Json, y: Any, ids: Any) -> Json:
    """Keep family-adjusted FST and expected-loss recertification separate."""
    by_id = {r["item_id"]: r for r in work["static_rows"]}
    pure = {arm: [by_id[r["item_id"]]["pure_arms"][arm] for r in work["test_rows"]] for arm in PURE}
    summaries = {m: selective_summary(work, pure, y, m, ids, "b") for m in PURE_METHODS}
    fst = summaries["fst_cp_family_cal100"]
    cell = fst["arms"][PRIMARY]["0.1"]
    score = int(
        cell["conditional_binomial_certificate"]
        and cell["accepted_count"] > 0
        and cell["accepted_error"] <= 0.1
    )
    fst["per_arm_unadjusted"] = summaries["fst_cp_cal100"]
    fst["score_scope"] = (
        "Fixed localized arm; sealed family delta=.05/(13*3); nonempty TEST accepted risk<=.1; conditional assumptions only"
    )
    return dict(
        pure_cal100_oof_quantile_fst_cp_test200=fst,
        pure_cal100_eclosure_test200=summaries["eclosure_cal100"],
        pure_cal_fst_certified_alpha01_score=score,
    )


def bootstrap_indices(y: Any, draws: int) -> Any:
    """Use the frozen RNG stream and redraw single-class panels as preregistered."""
    y = np.asarray(y)
    require(y.ndim == 1 and set(y) == {0, 1} and draws > 0, "bootstrap_class_support")
    rng = np.random.default_rng(SEED)
    result = rng.integers(len(y), size=(draws, len(y)))
    bad = np.where(np.ptp(y[result], axis=1) == 0)[0]
    while len(bad):
        result[bad] = rng.integers(len(y), size=(len(bad), len(y)))
        bad = bad[np.ptp(y[result[bad]], axis=1) == 0]
    return result


def bootstrap(treatment: Any, control: Any, targets: Any, ids: Any) -> Json:
    """Shared independent-claim draws preserve pairing for both effect directions."""
    t, c, y = [np.asarray(v, dtype=float) for v in (treatment, control, targets)]
    require(t.shape == c.shape == y.shape and y.ndim == 1, "bootstrap_support")
    values: Json = dict(auroc=[], brier=[])
    for start in range(0, len(ids), 500):
        ix = ids[start : start + 500]
        yy = y[ix]
        n1 = yy.sum(1)
        n0 = yy.shape[1] - n1
        aucs = [
            (np.sum(rankdata(p[ix], axis=1) * yy, axis=1) - n1 * (n1 + 1) / 2) / (n1 * n0)
            for p in (t, c)
        ]
        values["auroc"].extend((aucs[0] - aucs[1]).tolist())
        values["brier"].extend(np.mean((c[ix] - yy) ** 2 - (t[ix] - yy) ** 2, axis=1).tolist())
        progress(f"paired_bootstrap {min(start + 500, len(ids))}/{len(ids)}")
    point_t = metrics(t, y, ["abstain"] * len(y))
    point_c = metrics(c, y, ["abstain"] * len(y))
    out: Json = dict(
        draws=len(ids),
        seed=SEED,
        replacement=True,
        quantile_method="linear",
        quantiles=[0.025, 0.975],
        sampling_unit="independent TEST200 claim",
        direction="positive favors treatment",
        shared_draws_checksum=canonical_hash(ids.tolist()),
    )
    for key, vv in values.items():
        lo, hi = np.quantile(vv, [0.025, 0.975], method="linear")
        point = point_t[key] - point_c[key] if key == "auroc" else point_c[key] - point_t[key]
        out[key] = dict(point=point, lower=float(lo), upper=float(hi), ci95=[float(lo), float(hi)])
    return out


def primary_signal(absolute: Json, contrast: Json) -> bool:
    """Empty acceptance and undefined risk cannot satisfy the registered contrast."""
    t, c = absolute[PRIMARY], absolute[CONTROL]
    return bool(
        contrast["auroc"]["lower"] > 0
        and contrast["brier"]["lower"] > 0
        and t["accepted_count"] > 0
        and c["accepted_count"] > 0
        and t["accepted_error"] <= c["accepted_error"]
    )


def audit(work: Json, labels: Json) -> Json:
    """Reduce sealed endpoints once; every auxiliary outcome remains descriptive."""
    roster = work["test_rows"]
    require(
        set(labels) == {r["item_id"] for r in roster}
        and all(type(v) is int and v in (0, 1) for v in labels.values()),
        "label_support",
    )
    y = np.array([labels[r["item_id"]] for r in roster])
    static, online = panels(work)
    parts = [static, online]
    arrays = [
        {arm: np.array([r["probability"] for r in rr]) for arm, rr in part.items()}
        for part in parts
    ]
    absolute = [
        {
            arm: dict(
                metrics(pp[arm], y, [r["decision"] for r in part[arm]]),
                accepted_coverage=sum(r["decision"] == "accept" for r in part[arm]) / len(y),
            )
            for arm in part
        }
        for part, pp in zip(parts, arrays, strict=True)
    ]
    progress("shared_paired_bootstrap_before draws=10000 seed=9862")
    ids = bootstrap_indices(y, DRAWS)
    pairs = [(PRIMARY, c) for c in [CONTROL, "legacy_raw_energy", "energy_donor", "length_only"]]
    pairs += [(t, CONTROL) for t in ["combined_rich", "kan_tsl_energy", "svgp_kan_energy"]]
    transfer_pairs = [(t, c) for t in STATIC if "transfer" in t for c in [PRIMARY, CONTROL]]
    bounds = [
        dict(
            treatment=t,
            control=c,
            fair_primary=(t, c) == (PRIMARY, CONTROL),
            **bootstrap(arrays[0][t], arrays[0][c], y, ids),
        )
        for t, c in pairs + transfer_pairs
    ]
    online_pairs = [
        ("adaptive_localized_energy", "adaptive_probability_length_rich"),
        ("adaptive_kan_tsl_refit", "legacy_1d_adaptive_kan_tsl"),
        ("adaptive_localized_energy", "frozen_fever_prior"),
    ]
    learning = [
        dict(treatment=t, control=c, **bootstrap(arrays[1][t], arrays[1][c], y, ids))
        for t, c in online_pairs
    ]
    signal = int(primary_signal(absolute[0], bounds[0]))
    donor = bounds[2]
    sanity = dict(
        balanced_independent_support=len(y) == 200 and int(y.sum()) == 100,
        donor_auroc_lower_positive=donor["auroc"]["lower"] > 0,
        donor_brier_lower_positive=donor["brier"]["lower"] > 0,
    )
    lanes = {m: selective_summary(work, static, y, m, ids) for m in METHODS}
    pure = pure_certification(work, y, ids)
    progress("category_length_crc_uncertainty_slicing_before")

    def slice_metrics(ix: list[int]) -> Json:
        return dict(
            sample_size=len(ix),
            descriptive_only=True,
            affects_gate=False,
            item_ids=[roster[i]["item_id"] for i in ix],
            static_arm_metrics={
                arm: metrics(p[ix], y[ix], [static[arm][i]["decision"] for i in ix])
                for arm, p in arrays[0].items()
            },
            online_arm_metrics={
                arm: metrics(p[ix], y[ix], [online[arm][i]["decision"] for i in ix])
                for arm, p in arrays[1].items()
            },
        )

    categories = {
        category: slice_metrics([i for i, r in enumerate(roster) if r["category"] == category])
        for category in CATEGORIES
    }
    ordering = sorted(
        range(len(roster)), key=lambda i: (roster[i]["answer_tokens"], roster[i]["item_id"])
    )
    lengths = {
        name: slice_metrics(ix.tolist())
        for name, ix in zip(["short", "medium", "long"], np.array_split(ordering, 3), strict=True)
    }
    # Freeze the diagnostic rule in code before label access: high six-arm disagreement half.
    ensemble = np.array([arrays[1][arm] for arm in ONLINE])
    mean_p = ensemble.mean(axis=0)
    conservative_p = np.sum(ensemble * np.exp(ensemble), axis=0) / np.exp(ensemble).sum(axis=0)
    disagreement = ensemble.std(axis=0)
    uncertainty_order = sorted(
        range(len(y)), key=lambda i: (float(disagreement[i]), roster[i]["item_id"])
    )
    uncertainty = dict(
        citation="https://arxiv.org/abs/2610.23223",
        descriptive_only=True,
        affects_gate=False,
        target_certificate_claimed=False,
        methodology="HONEST_HEURISTIC: six sealed online arms, equal reliability weights and exp(p_error) conservative tilt; high/low disagreement halves by stable rank; no amortized ELBO network or BayesianPRM reproduction",
        low=slice_metrics(uncertainty_order[:100]),
        high=slice_metrics(uncertainty_order[100:]),
        mean_probability=float(mean_p.mean()),
        conservative_mean_probability=float(conservative_p.mean()),
        conservative_brier=float(np.mean((conservative_p - y) ** 2)),
        per_unit=[
            dict(
                item_id=r["item_id"],
                disagreement=float(disagreement[i]),
                mean_p_error=float(mean_p[i]),
                conservative_p_error=float(conservative_p[i]),
            )
            for i, r in enumerate(roster)
        ],
    )
    pure_by_id = {r["item_id"]: r["pure_arms"] for r in work["static_rows"]}
    rows = [
        dict(
            item_id=r["item_id"],
            label=int(y[i]),
            category=r["category"],
            response_tokens=r["answer_tokens"],
            static={
                arm: dict(**static[arm][i], brier=float((p[i] - y[i]) ** 2))
                for arm, p in arrays[0].items()
            },
            pure=pure_by_id[r["item_id"]],
            online={
                arm: dict(**online[arm][i], brier=float((p[i] - y[i]) ** 2))
                for arm, p in arrays[1].items()
            },
        )
        for i, r in enumerate(roster)
    ]
    phase = crc_phase(y, arrays[0][PRIMARY])
    anchors = [
        dict(
            name=n,
            arxiv=p,
            citation="https://arxiv.org/abs/" + p,
            status="operator_supplied_architectural_comparison_anchor",
            implementation="not_reproduced_or_benchmarked",
            affects_gate=False,
        )
        for n, p in [
            ("BayesianPRM", "2610.23223"),
            ("LeanPRM", "2610.17697"),
            ("ThinkPRM", "2504.16828"),
            ("EBT-Policy", "2510.27545"),
            ("CRC feasibility", "2606.29054"),
            ("e-Closure", "2610.35821"),
        ]
    ]
    progress("category_length_crc_uncertainty_slicing_after all_200_rows_retained")
    return dict(
        test_sample_size=200,
        bootstrap_draws=DRAWS,
        static_arm_metrics=absolute[0],
        online_arm_metrics=absolute[1],
        paired_bootstrap_contrasts=bounds,
        online_bootstrap_contrasts=learning,
        prospective_energy_increment_score=signal,
        sanity_controls=sanity,
        independent_generalization_score=int(signal and all(sanity.values())),
        shifted_learning_signal_score=int(
            learning[0]["auroc"]["lower"] > 0 and learning[0]["brier"]["lower"] > 0
        ),
        transfer_4source_metrics=dict(
            sources={
                domain: {
                    arm: absolute[0][arm] for arm in STATIC if f"frozen_{domain.lower()}_" in arm
                }
                for domain in ["FEVER", "QA", "dialogue", "general"]
            },
            contrasts=bounds[len(pairs) :],
            descriptive_only=True,
            affects_gate=False,
            target_certificate_claimed=False,
            protocol=work["protocol"]["cross_dataset_transfer"],
        ),
        lane_a_certification_test200=lanes,
        per_category_slices=categories,
        length_tertile_slices=lengths,
        length_tertile_rule="stable rank by answer tokens then item_id; descriptive only",
        crc_feasibility_2606_29054=phase,
        bayesianprm_uncertainty_slice=uncertainty,
        literature_comparison_anchors=anchors,
        shared_draws_checksum=canonical_hash(ids.tolist()),
        rows=rows,
        per_unit_rows=rows,
        **pure,
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Scope checks by AST imports and trace every owned production statement."""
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
                "python/carnot/reporting/fever_decision_audit_9840.py",
                "python/carnot/reporting/historical_contract_inputs.py",
                "scripts/experiments/experiment_9840_v831_fever_decision_audit.py",
                "scripts/research_conductor.py",
            ],
        ),
    ]
    checks = [run(name, argv, raw / "logs", deadline=200) for name, argv in jobs]
    checks.append(
        dict(
            name="ast_importer_check",
            passed=all(p in tests for p in existing if p.startswith("tests/")),
            observed=existing,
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
    total = sum(f["statements"] for f in files)
    missing_total = sum(len(f["missing"]) for f in files)
    coverage = dict(
        percent_covered=100 * (total - missing_total) / max(1, total),
        excluded=sum(len(f["excluded"]) for f in files),
        per_file=files,
        data_reference=reference(raw / ".coverage"),
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and missing_total == 0 and coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    return checks, coverage


def health_run(raw: Path) -> Json:
    """Bound historical checks to 180s; their outcomes have no scientific authority."""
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
            deadline=90,
        )
    ]
    receipts.append(
        run(
            "repository_health",
            [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
            raw,
            deadline=max(0.1, 180 - (time.monotonic() - began)),
        )
    )
    return dict(
        ran=receipts,
        passed=[r["name"] for r in receipts if r["passed"]],
        failed=[r["name"] for r in receipts if not r["passed"]],
        timeouts=[r["name"] for r in receipts if r["timed_out"]],
        wall_time_s=time.monotonic() - began,
        affects_gate=False,
    )


def build(
    work: Json,
    data: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    date: str,
    duration: float,
    phases: Json,
    started: int,
) -> Json:
    """Readiness requires every owned check; online wins never promote a static null."""
    complete = bool(
        REQUIRED <= {c["name"] for c in checks}
        and all(c["passed"] for c in checks)
        and coverage["percent_covered"] == 100.0
        and coverage["excluded"] == 0
    )
    verdict = (
        ("positive" if data["independent_generalization_score"] else "null")
        if complete
        else "disqualified"
    )
    result = dict(
        data,
        experiment_id=9870,
        milestone="2026.12.833",
        task_id="exp9870-prmbench-decision-audit",
        run_date=date,
        duration_s=duration,
        phase_timings_s=dict(phases),
        phase_timing_basis="cumulative monotonic elapsed seconds",
        runner_identity=dict(cli=CLI, python=sys.executable, pid=os.getpid()),
        task_classification="synthesis_only",
        random_seed=SEED,
        MODEL_SPECS=[],
        target_model="not_applicable_no_model_load",
        inference_substrate="no_model_load_v833_prmbench_audit",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=POLICY,
        health_run=health,
        honest_verdict=f"complete_{verdict}_v833_prmbench_decision_audit",
        verdict_class=verdict,
        prmbench_audit_complete_score=int(complete),
        seals_authenticated_before_label_open=bool(
            work["seals_authenticated"]
            and work["authentication_monotonic_ns"] < work["label_open_monotonic_ns"]
        ),
        authentication_monotonic_timestamp_ns=work["authentication_monotonic_ns"],
        label_open_monotonic_timestamp_ns=work["label_open_monotonic_ns"],
        test200_label_open_count=1,
        source_references=work["source_references"],
        opening_receipt_reference=work["opening_receipt_reference"],
        opened_labels_reference=work["opened_labels_reference"],
        code_references=[reference(ROOT / p) for p in [*OWNED, TEST]],
        inspection_root=str(ROOT),
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        preconditions_checked=dict(
            static_seal_authenticated=True,
            online_seal_authenticated=True,
            preregistered_protocol_authenticated=True,
            independent_claim_unit=True,
            no_producer_imports=True,
            no_model_load=True,
        ),
        sample_size_budget=dict(
            independent_test_queries=200,
            bootstrap_draws=DRAWS,
            calibration_queries=100,
            training_queries=300,
            domain="PRMBench_Preview reasoning steps",
        ),
        methodology="Authenticate frozen predictions before one evaluator read; independent-claim shared paired bootstrap; no fitting, selection, model loads or forward calls. Descriptive CAL risk comparisons, length slices and retained non-interfering shadows cannot change the primary gate. Undefined accepted risk cannot pass.",
        scientific_limitations=[
            "One balanced PRMBench_Preview cohort; no universal efficacy claim.",
            "All frozen contrasts reported; auxiliary intervals are not multiplicity-adjusted discovery claims.",
            "CAL temperature and risk-threshold reuse precludes an independent target certificate.",
            "Shadows and SCoRE grid deployment are descriptive adaptations, not paper reproductions.",
            "Pure-CAL certificates are conditional on valid iid/binomial accepted errors; balanced fixed-stratum sampling does not establish exchangeability.",
            "FST stops at its first failed or empty cut; no restart or TEST-based threshold selection; no joint-arm/alpha guarantee.",
            "SAFER is a Bonferroni-101 fixed-grid CP adaptation; SCoRE Eq4.1 controls expected marginal deployment risk, not conditional accepted risk.",
            "KAN and sparse-GP heads are sealed feature-map adaptations, not full paper reproductions; auxiliary wins cannot rescue a failed primary.",
        ],
        current_work_receipts=build_current_work_receipt(
            run_id=str(started),
            owner_pid=os.getpid(),
            events=[],
            inference_substrate="no_model_load_v833_prmbench_audit",
            inference_substrate_class="no_model_load",
            inference_substrate_details=dict(
                operation="authenticated_independent_claim_paired_bootstrap"
            ),
            execution_venue="host",
            started_monotonic_ns=started,
            ended_monotonic_ns=time.monotonic_ns(),
        ),
        reproducibility_checksum=canonical_hash(data),
    )
    return result


def restore_labels(work: Json, value: Json) -> Json:
    """Recover only authenticated retained scalars, preserving the original opening."""
    receipt = read(value["opening_receipt_reference"])
    require(
        receipt["sources"] == work["source_references"]
        and receipt["authentication_monotonic_ns"] < receipt["label_open_monotonic_ns"],
        "opening_drift",
    )
    retained = read(value["opened_labels_reference"])
    require(retained["evaluator_reference"] == work["label_reference"], "evaluator_link_drift")
    work.update(
        authentication_monotonic_ns=receipt["authentication_monotonic_ns"],
        label_open_monotonic_ns=receipt["label_open_monotonic_ns"],
        opened_labels_reference=value["opened_labels_reference"],
        opening_receipt_reference=value["opening_receipt_reference"],
        labels_opened=True,
    )
    labels: Json = retained["labels"]
    return labels


def replay(path: Path) -> Json:
    """Recompute immutable science from retained outcomes, never evaluator bytes."""
    try:
        value: Json = json.loads(path.read_bytes())
        for ref in [*value["source_references"], *value["code_references"]]:
            require(reference(Path(ref["path"])) == ref, "reference_drift")
        work = authenticate(Path(value["inspection_root"]))
        require(work["source_references"] == value["source_references"], "source_drift")
        labels = restore_labels(work, value)
        require(
            work["authentication_monotonic_ns"] == value["authentication_monotonic_timestamp_ns"]
            and work["label_open_monotonic_ns"] == value["label_open_monotonic_timestamp_ns"]
            and value["test200_label_open_count"] == 1,
            "opening_drift",
        )
        data = audit(work, labels)
        require(
            value["reproducibility_checksum"] == canonical_hash(data)
            and all(value[k] == v for k, v in data.items()),
            "scientific_field_drift",
        )
        for check in value["gate_check_summary"]:
            for k in ("stdout_reference", "stderr_reference"):
                if k in check:
                    require(reference(Path(check[k]["path"])) == check[k], "gate_log_drift")
        rebuilt = build(
            work,
            data,
            value["gate_check_summary"],
            value["owned_statement_coverage"],
            value["health_run"],
            value["run_date"],
            value["duration_s"],
            value["phase_timings_s"],
            1,
        )
        identity = [
            "experiment_id",
            "milestone",
            "task_id",
            "gate_policy",
            "honest_verdict",
            "verdict_class",
            "prmbench_audit_complete_score",
            "target_model",
            "inference_substrate",
            "inference_substrate_class",
            "task_classification",
            "MODEL_SPECS",
            "generated_tokens",
            "verifier_is_oracle",
            "random_seed",
            "preconditions_checked",
            "seals_authenticated_before_label_open",
        ]
        require(all(value[k] == rebuilt[k] for k in identity), "gate_or_identity_drift")
        require(value["health_run"]["affects_gate"] is False, "health_gate_authority")
        return dict(passed=True, evaluator_reopened=False)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def artifact_checks(path: Path, raw: Path) -> list[Json]:
    """Run independent CLI replay and the two repository artifact guards."""
    checks = []
    for name, command in [
        (
            "cold_replay",
            [
                "-c",
                "import os,runpy,sys; os.chdir('/tmp'); sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')",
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


def main(argv: list[str] | None = None) -> int:
    """Complete owned gates before bounded health and verify the final bytes before publication."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261206")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--cold-replay", type=Path)
    args = parser.parse_args(argv)
    if args.cold_replay:
        result = replay(args.cold_replay)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    began, started = time.monotonic(), time.monotonic_ns()
    raw = args.output.parent / "raw" / NAME / str(started)
    raw.mkdir(parents=True, exist_ok=True)
    work = authenticate(ROOT)
    phases = {"01_authentication_complete": time.monotonic() - began}
    marker = Path(work["opening_marker"])
    if marker.exists():
        progress("retained_labels_restore_before evaluator_stays_closed")
        labels = restore_labels(
            work,
            dict(
                opening_receipt_reference=reference(marker),
                opened_labels_reference=reference(marker.parent / "opened_test_labels.json"),
            ),
        )
        progress("retained_labels_restore_after evaluator_stays_closed")
    else:
        labels = open_labels(work)
    phases["02_label_open_complete"] = time.monotonic() - began
    progress("scientific_reduction_before")
    data = audit(work, labels)
    phases["03_scientific_reduction_complete"] = time.monotonic() - began
    progress("scientific_reduction_after owned_gates_before")
    checks, coverage = qualify(raw / "checks")
    phases["04_owned_gates_complete"] = time.monotonic() - began
    health = dict(ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False)
    candidate = raw / "candidate.json"
    compact_json(
        candidate,
        build(
            work,
            data,
            checks,
            coverage,
            health,
            args.date,
            time.monotonic() - began,
            phases,
            started,
        ),
    )
    checks += artifact_checks(candidate, raw / "artifact_checks")
    phases["05_artifact_gates_complete"] = time.monotonic() - began
    progress("gating_after historical_health_before")
    health = health_run(raw / "health")
    phases["06_health_complete"] = time.monotonic() - began
    progress("historical_health_after publication_before")
    value = build(
        work, data, checks, coverage, health, args.date, time.monotonic() - began, phases, started
    )
    compact_json(candidate, value)
    final_checks = artifact_checks(candidate, raw / "final_checks")
    require(all(c["passed"] for c in final_checks), "final_artifact_checks_failed")
    require(candidate.stat().st_size < 10_000_000, "primary_json_size")
    compact_json(args.output, value)
    progress(
        f"published {args.output} verdict={value['verdict_class']} audit_complete={value['prmbench_audit_complete_score']}"
    )
    return int(not value["prmbench_audit_complete_score"])
