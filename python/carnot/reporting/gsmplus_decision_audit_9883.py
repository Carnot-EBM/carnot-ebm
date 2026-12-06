"""REQ-REPORT-9883: audit sealed GSM-Plus predictions without fitting on TEST outcomes.

Independent GSM-Plus claims are the sampling units. Shifted learning, paper-inspired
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
from scipy.special import expit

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
NAME = "experiment_9883_v834_gsmplus_decision_audit"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_gsmplus_decision_audit_9883.py"
OWNED = ["python/carnot/reporting/gsmplus_decision_audit_9883.py", CLI]
POLICY, SEED, DRAWS = "current_milestone_only_v1", 9875, 10000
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
    "frozen_prmbench_combined_transfer",
    "frozen_prmbench_localized_transfer",
    "frozen_general_localized_transfer",
    "frozen_dialogue_localized_transfer",
    "frozen_qa_localized_transfer",
]
ONLINE = [
    "frozen_prmbench_prior",
    "adaptive_localized_energy",
    "adaptive_scale_bias",
    "legacy_1d_adaptive_kan_tsl",
    "adaptive_kan_tsl_refit",
    "adaptive_probability_length_rich",
]
METHODS = ["safer_clopper_pearson_cal150", "score_evalue_cal150", "scrc_hoeffding_cal150"]
PURE_METHODS = ["fst_cp_cal150", "fst_cp_family_cal150", "eclosure_cal150"]
PURE = STATIC
CATEGORIES = [
    "adding operation",
    "digit expansion",
    "integer-decimal-fraction conversion",
    "numerical substitution",
    "reversing operation",
]
PINS = {
    "results/experiment_9875_v834_gsmplus_cohort_authority.json": "sha256:ef379aa44f675767ee4b59d9499b6686b0da16ffcb960d843546f7a93ef7b7c6",
    "results/experiment_9881_v834_gsmplus_prospective_energy.json": "sha256:6d33b9de43366db801d585558a7cdd25b214f1ec7be43cc3e0ca84452d3e0e1c",
    "results/experiment_9882_v834_gsmplus_shifted_self_learning.json": "sha256:e30e96f51136789ddc8a173f482b78ceff6c372465c61c9a79186213df5b23f9",
    "results/experiment_9880_v834_gsmplus_admission.json": "sha256:cd56da6050b4c0cbb1acfad3eca90ac93544844cdb87c51348622555911e0bdf",
}
LABEL_PIN = "sha256:a663b1d49b7892a93e709d7fd31bfbdb54579c7d6dab7356903e86bd04fa467c"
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
    print(f"[exp9883] {message}", flush=True)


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
    """Authenticate all public seals while excluding evaluator IO from the graph."""
    started = time.monotonic_ns()
    progress("authentication_before labels_closed")
    refs = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    cohort, static, online, admission = [read(ref) for ref in refs]
    require(
        admission["gsmplus_admission_ready_score"] == 1
        and admission["label_access_count"] == 0
        and admission["evaluator_vault_opened"] is False,
        "admission_unready",
    )
    require(
        cohort["gsmplus_cohort_authority_ready_score"] == 1
        and cohort["evaluator_labels_unopened"] is True,
        "cohort_not_ready",
    )
    require(cohort["evaluator_labels_reference"]["sha256"] == LABEL_PIN, "label_pin")
    for producer, key in [
        (static, "gsmplus_static_predictions_ready_score"),
        (online, "gsmplus_online_predictions_ready_score"),
    ]:
        require(
            producer[key] == 1
            and producer["test300_labels_accessed"] is False
            and producer["test300_label_access_count"] == 0,
            "producer_exposed_or_unready",
        )
        sources = producer["source_references"]
        require(
            refs[0] in (list(sources.values()) if isinstance(sources, dict) else sources),
            "cohort_link",
        )
    cs = read(cohort["seal_reference"])
    require(cs["public_roster_reference"] == cohort["public_roster_reference"], "roster_link")
    sealed = read(cs["protocol_reference"])
    protocol = {
        k: v
        for k, v in sealed.items()
        if k not in {"gate_policy", "phase_timings_s", "runner_identity"}
    }
    require(protocol == cohort["preregistered_protocol"], "protocol_drift")
    expected = dict(draws=10000, seed=9875, sample_size=300, paired=True)
    require(
        all(protocol["bootstrap"][k] == v for k, v in expected.items())
        and protocol["primary"] == PRIMARY
        and protocol["comparator"] == CONTROL,
        "bootstrap_protocol",
    )
    roster = read(cohort["public_roster_reference"])["rows"]
    test = [
        dict(
            item_id=r["item_id"],
            answer_tokens=r["answer_token_count"],
            static_role=r["static_role"],
            perturbation_type=r["perturbation_type"],
            seed_question_sha256=r["seed_question_sha256"],
        )
        for r in roster
        if r["static_role"] == "TEST300"
    ]
    require(
        len(test)
        == len({r["item_id"] for r in test})
        == len({r["seed_question_sha256"] for r in test})
        == 300,
        "TEST300_identity_support",
    )
    require(set(r["perturbation_type"] for r in test) == set(CATEGORIES), "category_support")
    wanted = {r["item_id"] for r in test}
    ss = read(static["prediction_seal_reference"])
    osr = read(online["online_prediction_seal_reference"])
    require(
        ss["test300_label_access_count"] == osr["test300_label_access_count"] == 0
        and ss["test300_labels_accessed"] is False
        and osr["test300_labels_accessed"] is False,
        "prediction_seal_exposure",
    )
    require(
        ss["source_references"] == static["source_references"]
        and ss["source_references"]["public_seal"] == cohort["seal_reference"]
        and ss["evaluator_labels_reference"] == cohort["evaluator_labels_reference"],
        "public_seal_link",
    )
    require(ss["test_item_count"] == 300 and ss["full_item_count"] == 900, "seal_counts")
    for producer in [static, ss]:
        require(producer["cal150_touched_before_pure_cert"] is False, "pure_cal_provenance")
        for event in producer["access_audit"]:
            require(
                not wanted.intersection(event.get("label_item_ids", [])),
                "upstream_TEST300_exposure",
            )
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
    predictions = read(links["test_prediction_reference"])
    full = read(links["full_prediction_reference"])["rows"]
    require(len(full) == len({r["item_id"] for r in full}) == 900, "full900_support")
    require([r for r in full if r["item_id"] in wanted] == predictions["rows"], "full_test_drift")
    require(predictions["fitted_heads_reference"] == links["fitted_heads_reference"], "head_link")
    require(read(osr["prediction_reference"])["rows"] == osr["rows"], "online_prediction_drift")
    features = read(admission["static_view_reference"])["splits"]
    feature_rows = features["TEST300"]
    require(
        len(feature_rows) == 300 and {r["item_id"] for r in feature_rows} == wanted,
        "feature_identity_support",
    )
    train = features["TRAIN450"]
    require(
        len(train) == len({r["item_id"] for r in train}) == 450
        and not wanted.intersection(r["item_id"] for r in train),
        "residual_train_support",
    )
    full_by_id = {r["item_id"]: r for r in full}
    design = np.column_stack([np.ones(450), np.log1p([r["answer_token_count"] for r in train])])
    residualizers = {
        arm: np.linalg.lstsq(
            design, [full_by_id[r["item_id"]]["arms"][arm]["raw_logit"] for r in train], rcond=None
        )[0].tolist()
        for arm in [PRIMARY, CONTROL]
    }
    refs += [
        cohort["seal_reference"],
        cohort["public_roster_reference"],
        cs["protocol_reference"],
        static["prediction_seal_reference"],
        *links.values(),
        online["online_prediction_seal_reference"],
        osr["prediction_reference"],
        online["fitted_online_heads_reference"],
        *osr["checkpoint_references"],
        admission["static_view_reference"],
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
        static_rows=predictions["rows"],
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
        feature_rows=feature_rows,
        residualizers=residualizers,
        target_model=dict(
            cohort["target_model"],
            inference_invoked=False,
            inference_weights_loaded=False,
            role="pinned_upstream_gguf_provenance",
        ),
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
                test300_label_open_count=1,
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
        len(selected) == len(labels) == 300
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
                    r["static_role"] == "TEST300" and set(r["arms"]) == set(arms) for r in rows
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
                    and all(r["role"] == "TEST300" and r["block"] == 15 for r in rr),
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
            require(policy["cal150_touched_before_cert"] is False, "pure_cal_provenance")
        cells = {}
        for alpha in ALPHAS:
            sealed = policy[method]["targets"][str(alpha)]
            cut = sealed.get("threshold")
            if method == "score_evalue_cal150":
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
                sealed_cal150=sealed,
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
            if method == "eclosure_cal150":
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
        cal150_touched_before_cert=lane == "a",
        target_certificate_claimed=False,
        shared_draws_checksum=canonical_hash(ids.tolist()),
        sampling_assumptions_established=False,
        risk_scope="expected marginal wrong-submission loss"
        if method in ["score_evalue_cal150", "eclosure_cal150"]
        else "conditional accepted risk under iid binomial accepted errors",
        validity="Balanced stratum selection establishes neither iid binomial errors nor exchangeability; no unconditional target certificate; Lane A reuses CAL temperatures.",
    )


def pure_certification(work: Json, y: Any, ids: Any) -> Json:
    """Keep family-adjusted FST and expected-loss recertification separate."""
    by_id = {r["item_id"]: r for r in work["static_rows"]}
    pure = {arm: [by_id[r["item_id"]]["pure_arms"][arm] for r in work["test_rows"]] for arm in PURE}
    summaries = {m: selective_summary(work, pure, y, m, ids, "b") for m in PURE_METHODS}
    fst = summaries["fst_cp_family_cal150"]
    cell = fst["arms"][PRIMARY]["0.1"]
    score = int(
        cell["conditional_binomial_certificate"]
        and cell["accepted_count"] > 0
        and cell["accepted_error"] <= 0.1
    )
    fst["per_arm_unadjusted"] = summaries["fst_cp_cal150"]
    fst["score_scope"] = (
        "Fixed localized arm; sealed family delta=.05/(14*3); nonempty TEST accepted risk<=.1; conditional assumptions only"
    )
    return dict(
        pure_cal150_min_support_oof_fst_cp_test300=fst,
        pure_cal150_eclosure_test300=summaries["eclosure_cal150"],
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
    for start in range(0, len(ids), 2500):
        ix = ids[start : start + 2500]
        yy = y[ix]
        n1 = yy.sum(1)
        n0 = yy.shape[1] - n1
        aucs = [
            (np.sum(rankdata(p[ix], axis=1) * yy, axis=1) - n1 * (n1 + 1) / 2) / (n1 * n0)
            for p in (t, c)
        ]
        values["auroc"].extend((aucs[0] - aucs[1]).tolist())
        values["brier"].extend(np.mean((c[ix] - yy) ** 2 - (t[ix] - yy) ** 2, axis=1).tolist())
        progress(f"paired_bootstrap {min(start + 2500, len(ids))}/{len(ids)}")
    point_t = metrics(t, y, ["abstain"] * len(y))
    point_c = metrics(c, y, ["abstain"] * len(y))
    out: Json = dict(
        draws=len(ids),
        seed=SEED,
        replacement=True,
        quantile_method="linear",
        quantiles=[0.025, 0.975],
        sampling_unit="independent TEST300 claim",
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
    progress("shared_paired_bootstrap_before draws=10000 seed=9875")
    ids = bootstrap_indices(y, DRAWS)
    pairs = [(PRIMARY, c) for c in [CONTROL, "legacy_raw_energy", "energy_donor", "length_only"]]
    pairs += [(t, CONTROL) for t in ["combined_rich", "kan_tsl_energy", "svgp_kan_energy"]]
    transfer_pairs = [(t, c) for t in STATIC if "transfer" in t for c in [PRIMARY, CONTROL]]
    transfer_pairs += [
        ("frozen_prmbench_localized_transfer", f"frozen_{src}_localized_transfer")
        for src in ["fever", "qa", "dialogue", "general"]
    ]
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
        ("adaptive_localized_energy", c) for c in ONLINE if c != "adaptive_localized_energy"
    ]
    online_pairs.insert(
        0,
        online_pairs.pop(
            next(
                i for i, p in enumerate(online_pairs) if p[1] == "adaptive_probability_length_rich"
            )
        ),
    )
    online_pairs.append(("adaptive_kan_tsl_refit", "legacy_1d_adaptive_kan_tsl"))
    learning = [
        dict(treatment=t, control=c, **bootstrap(arrays[1][t], arrays[1][c], y, ids))
        for t, c in online_pairs
    ]
    signal = int(all(c["auroc"]["lower"] > 0 and c["brier"]["lower"] >= 0 for c in bounds[:4]))
    donor = bounds[2]
    sanity = dict(
        balanced_independent_support=len(y) == 300 and int(y.sum()) == 150,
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
        category: slice_metrics(
            [i for i, r in enumerate(roster) if r["perturbation_type"] == category]
        )
        for category in CATEGORIES
    }
    ordering = sorted(
        range(len(roster)), key=lambda i: (roster[i]["answer_tokens"], roster[i]["item_id"])
    )
    lengths = {
        name: slice_metrics(ix.tolist())
        for name, ix in zip(["short", "medium", "long"], np.array_split(ordering, 3), strict=True)
    }
    diagnostics = diagnostic_slices(work, arrays, y, lengths)
    pure_by_id = {r["item_id"]: r["pure_arms"] for r in work["static_rows"]}
    rows = [
        dict(
            item_id=r["item_id"],
            label=int(y[i]),
            perturbation_type=r["perturbation_type"],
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
    primary_bounds = dict(
        fair_primary_strict=primary_signal(absolute[0], bounds[0]),
        prospective_controls=bool(signal),
        **sanity,
    )
    progress("slice_analysis_complete")
    return dict(
        test_sample_size=len(y),
        bootstrap_draws=DRAWS,
        static_arm_metrics=absolute[0],
        online_arm_metrics=absolute[1],
        prospective_energy_increment_score=signal,
        independent_generalization_score=int(all(primary_bounds.values())),
        preregistered_primary_bounds=primary_bounds,
        shifted_learning_signal_score=int(
            learning[0]["auroc"]["lower"] > 0 and learning[0]["brier"]["lower"] > 0
        ),
        paired_bootstrap_contrasts=bounds,
        online_bootstrap_contrasts=learning,
        transfer_5source_metrics=dict(
            sources=["prmbench", "fever", "qa", "dialogue", "general"],
            arms={k: v for k, v in absolute[0].items() if "transfer" in k},
            contrasts=[c for c in bounds if "transfer" in c["treatment"]],
            descriptive_only=True,
            affects_gate=False,
        ),
        lane_a_certification_test300=lanes,
        per_perturbation_slices=categories,
        crc_feasibility_2606_29054=phase,
        shared_draws_checksum=canonical_hash(ids.tolist()),
        rows=rows,
        per_unit_rows=rows,
        **diagnostics,
        **pure,
    )


def diagnostic_slices(work: Json, arrays: Any, y: Any, lengths: Json) -> Json:
    """Apply label-independent diagnostic rules frozen before the evaluator opens."""
    roster = work["test_rows"]
    by_id = {r["item_id"]: r for r in work["feature_rows"]}
    x = np.column_stack([np.ones(len(y)), np.log1p([r["answer_tokens"] for r in roster])])
    static, online = panels(work)
    residual_metrics = {}
    residual_rows = []
    for arm in [PRIMARY, CONTROL]:
        residual = np.array([r["raw_logit"] for r in static[arm]]) - x @ np.array(
            work["residualizers"][arm]
        )
        residual_metrics[arm] = metrics(expit(residual), y, ["abstain"] * len(y))
        residual_rows.append(residual)
    positions = {r["item_id"]: i for i, r in enumerate(roster)}
    for cell in lengths.values():
        ix = [positions[uid] for uid in cell["item_ids"]]
        cell["residual_arm_metrics"] = {
            arm: metrics(expit(residual_rows[j][ix]), y[ix], ["abstain"] * len(ix))
            for j, arm in enumerate([PRIMARY, CONTROL])
        }
    slope = np.array([by_id[r["item_id"]]["features"]["pacr"]["conditional_slope"] for r in roster])
    ordering = sorted(range(len(y)), key=lambda i: (float(slope[i]), roster[i]["item_id"]))
    pacr = dict(
        affects_gate=False,
        descriptive_only=True,
        measured=True,
        formula="OLS slope of exp(-nll_t) against normalized token position; admitted frozen features",
        diagnostic_score_orientation="negative confidence slope as error score; no fitted sign",
        auroc=metrics(expit(-slope), y, ["abstain"] * len(y))["auroc"],
        mean_conditional_slope=float(slope.mean()),
        halves={
            name: dict(
                sample_size=len(ix),
                error_rate=float(y[ix].mean()),
                mean_slope=float(slope[ix].mean()),
            )
            for name, ix in [("low", ordering[:150]), ("high", ordering[150:])]
        },
        per_unit=[
            dict(item_id=r["item_id"], **by_id[r["item_id"]]["features"]["pacr"]) for r in roster
        ],
    )
    delta = arrays[1]["adaptive_localized_energy"] - arrays[1]["frozen_prmbench_prior"]
    return dict(
        cold_length_tertile_slices=dict(
            affects_gate=False,
            descriptive_only=True,
            tertiles=lengths,
            rule="stable rank by answer_token_count then item_id; 100 per tertile",
            residualizer_fit_role="TRAIN450 scores/length only; frozen before TEST300 label access",
            residualizer_coefficients=work["residualizers"],
            raw_arm_metrics={
                arm: metrics(arrays[0][arm], y, [r["decision"] for r in static[arm]])
                for arm in [PRIMARY, CONTROL]
            },
            residual_arm_metrics=residual_metrics,
            brier_scope="sigmoid residual is an uncalibrated diagnostic, not a deployed probability",
            per_unit=[
                dict(
                    item_id=r["item_id"],
                    primary_residual_logit=float(residual_rows[0][i]),
                    control_residual_logit=float(residual_rows[1][i]),
                )
                for i, r in enumerate(roster)
            ],
        ),
        pacr_diagnostic_slice=pacr,
        cct_transfer_calibration_diagnostic_2609_10737=dict(
            citation="https://arxiv.org/abs/2609.10737",
            affects_gate=False,
            descriptive_only=True,
            methodology="HONEST_HEURISTIC: unlabeled adaptive-minus-frozen probability offset; no CCT theorem or new calibration fit",
            labels_used=0,
            unlabeled_pair_count=len(y),
            mean_transfer_offset=float(delta.mean()),
            mean_absolute_transfer_offset=float(np.abs(delta).mean()),
            online_shadow_summary=work["online"].get("v834_shadow_summaries", {}),
        ),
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
                "python/carnot/reporting/prmbench_decision_audit_9870.py",
                "python/carnot/reporting/fever_decision_audit_9840.py",
                "python/carnot/reporting/historical_contract_inputs.py",
                "scripts/experiments/experiment_9840_v831_fever_decision_audit.py",
                "scripts/experiments/experiment_9870_v833_prmbench_decision_audit.py",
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
        observed_test_failures=[r for r in receipts if not r["passed"]],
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
        experiment_id=9883,
        milestone="2026.12.834",
        task_id="exp9883-gsmplus-decision-audit",
        run_date=date,
        duration_s=duration,
        phase_timings_s=dict(phases),
        phase_timing_basis="cumulative monotonic elapsed seconds",
        runner_identity=dict(cli=CLI, python=sys.executable, pid=os.getpid()),
        task_classification="synthesis_only",
        random_seed=SEED,
        MODEL_SPECS=[],
        target_model=work["target_model"],
        inference_substrate="no_model_load_v834_gsmplus_decision_audit",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=POLICY,
        health_run=health,
        honest_verdict=f"complete_{verdict}_v834_gsmplus_decision_audit",
        verdict_class=verdict,
        gsmplus_audit_complete_score=int(complete),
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
        preconditions_checked=dict(
            admission_seal_authenticated=True,
            static_seal_authenticated=True,
            online_seal_authenticated=True,
            preregistered_protocol_authenticated=True,
            independent_claim_unit=True,
            no_producer_imports=True,
            no_model_load=True,
        ),
        sample_size_budget=dict(
            independent_test_queries=300,
            bootstrap_draws=DRAWS,
            calibration_queries=150,
            training_queries=450,
            domain="GSM-Plus adversarial mathematical perturbations",
        ),
        methodology="Authenticate Exp9875/9880/9881/9882 before one TEST300 evaluator read; 10,000 shared paired replacement draws, seed 9875, linear .025/.975 quantiles. Freeze diagnostic TRAIN450-only OLS length residualization before label IO. No predictive-head fitting, TEST selection, model loads or forward calls. GAP-ORACLE-DISTINCT compares dual-pass energy with fair probability/length features on fluent seed derivations. Descriptive risk comparisons, slices and online shadows cannot rescue the primary. Undefined accepted risk cannot pass.",
        scientific_limitations=[
            "One balanced GSM-Plus cohort; wrong answers are fluent seed derivations, not arbitrary hallucinations. No universal efficacy claim.",
            "All frozen contrasts reported; auxiliary intervals are not multiplicity-adjusted discovery claims.",
            "CAL temperature and risk-threshold reuse precludes an independent target certificate.",
            "CoLD, PACR and CCT are descriptive proxies, not paper reproductions; length residual Brier is uncalibrated.",
            "Pure-CAL certificates are conditional on valid iid/binomial accepted errors; balanced fixed-stratum sampling does not establish exchangeability.",
            "FST stops at its first failed or empty cut; no restart or TEST choice. Family delta=.05/(14*3); OOF minimum support does not guarantee realized CAL support.",
            "SAFER is a Bonferroni-101 fixed-grid CP adaptation; SCoRE Eq4.1 controls expected marginal deployment risk, not conditional accepted risk.",
            "KAN and sparse-GP heads are sealed feature-map adaptations, not full paper reproductions; auxiliary wins cannot rescue a failed primary.",
        ],
        current_work_receipts=build_current_work_receipt(
            run_id=str(started),
            owner_pid=os.getpid(),
            events=[],
            inference_substrate="no_model_load_v834_gsmplus_decision_audit",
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
            and value["test300_label_open_count"] == 1,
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
            "gsmplus_audit_complete_score",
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
    require(time.monotonic() - began < 3300, "measurement_budget_exhausted")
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
    require(time.monotonic() - began < 4800, "publication_budget_exhausted")
    compact_json(args.output, value)
    progress(
        f"published {args.output} verdict={value['verdict_class']} audit_complete={value['gsmplus_audit_complete_score']}"
    )
    return int(not value["gsmplus_audit_complete_score"])
