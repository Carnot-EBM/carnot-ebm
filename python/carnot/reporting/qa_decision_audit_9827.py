"""REQ-REPORT-9827: audit sealed QA predictions without fitting on TEST outcomes.

Independent QA queries are the sampling units. Shifted learning, paper-inspired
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
NAME = "experiment_9827_v830_qa_decision_audit"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_qa_decision_audit_9827.py"
OWNED = ["python/carnot/reporting/qa_decision_audit_9827.py", CLI]
POLICY, SEED, DRAWS = "current_milestone_only_v1", 9817, 10000
PRIMARY, CONTROL = "localized_contrastive_energy", "probability_length_rich"
ALPHAS = [0.1, 0.2, 0.4]
STATIC = [
    PRIMARY,
    CONTROL,
    "energy_donor",
    "legacy_raw_energy",
    "combined_rich",
    "prevalence",
    "kan_tsl_energy",
    "svgp_kan_energy",
    "frozen_general_localized_transfer",
    "frozen_dialogue_localized_transfer",
    "frozen_dialogue_combined_transfer",
]
ONLINE = [
    "frozen_dialogue_prior",
    "frozen_dialogue_probability_prior",
    "frozen_qa_prevalence",
    "adaptive_localized_energy",
    "adaptive_scale_bias",
    "adaptive_kan_tsl_1d_legacy",
    "adaptive_kan_tsl_refit",
    "adaptive_probability_length_rich",
    "adaptive_highdim_spline",
]
METHODS = ["scrc_hoeffding_cal150", "safer_clopper_pearson_cal150", "score_evalue_cal150"]
CAL_KEYS = [
    "scrc_cal150_certification_2512_12844",
    "safer_clopper_pearson_cal150_summary",
    "score_evalue_cal150_summary",
]
SUMMARY_KEYS = [
    "scrc_test300_summary_2512_12844",
    "safer_clopper_pearson_test300_summary",
    "score_evalue_test300_summary",
]
PINS = {
    "results/experiment_9817_v829_halueval_qa_cohort_authority.json": "sha256:69fc6383fdb01d9e6485abc67287009e0cfa7f657cd4ee737695690566967c95",
    "results/experiment_9825_v830_qa_prospective_energy.json": "sha256:a0dbc712823fc547937a4f5e7b7722ae13c1520000a0bd2e27232dc0aecdcd2a",
    "results/experiment_9826_v830_qa_shifted_self_learning.json": "sha256:c01c88f3719c5bbfc59bcc1dabfcc6d92f9b1f9e15fbe00a0ed3bd9c3c89b693",
}
LABEL_PIN = "sha256:8218a9eb6f4eb430f941cb7bbff412845507d1dc538a8cab74779cdd73b89c1e"
REQUIRED = {
    "owned_pytest",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "nonmutation",
    "zero_preexisting_importers",
    "owned_statement_coverage",
    "cold_replay",
    "verifier_check",
    "row_lint",
}


def progress(message: str) -> None:
    """Flush boundaries so long-running checks remain visible to the operator."""
    print(f"[exp9827] {message}", flush=True)


def authenticate(root: Path) -> Json:
    """Authenticate frozen predictions and protocol without reading evaluator bytes."""
    started = time.monotonic_ns()
    progress("authentication_before labels_closed")
    refs = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    cohort, static, online = [read(ref) for ref in refs]
    require(
        cohort["qa_cohort_authority_ready_score"] == 1
        and cohort["evaluator_labels_unopened"] is True,
        "cohort_not_ready",
    )
    require(cohort["evaluator_labels_reference"]["sha256"] == LABEL_PIN, "label_pin")
    for producer, key in [
        (static, "qa_static_predictions_ready_score"),
        (online, "qa_online_predictions_ready_score"),
    ]:
        require(
            producer[key] == 1
            and producer["test300_labels_accessed"] is False
            and producer["test300_label_access_count"] == 0,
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
        seed=9817,
        sample_size=300,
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
        )
        for r in roster
        if r["static_role"] == "TEST300"
    ]
    require(len(test) == len({r["item_id"] for r in test}) == 300, "TEST300_identity_support")
    ss = read(static["prediction_seal_reference"])
    osr = read(online["online_prediction_seal_reference"])
    require(
        ss["test300_label_access_count"] == osr["test300_label_access_count"] == 0
        and ss["evaluator_vault_opened"] is False
        and osr["test300_labels_accessed"] is False,
        "prediction_seal_exposure",
    )
    require(
        ss["public_seal_reference"] == cohort["seal_reference"]
        and ss["evaluator_labels_reference"] == cohort["evaluator_labels_reference"],
        "public_seal_link",
    )
    require(ss["test_item_count"] == 300 and ss["full_item_count"] == 900, "seal_counts")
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
    require(len(full) == len({r["item_id"] for r in full}) == 900, "full900_support")
    wanted = {r["item_id"] for r in test}
    require([r for r in full if r["item_id"] in wanted] == sealed["rows"], "full_test_drift")
    require(sealed["fitted_heads_reference"] == links["fitted_heads_reference"], "head_link")
    refs += [
        cohort["seal_reference"],
        cohort["public_roster_reference"],
        cs["protocol_reference"],
        static["prediction_seal_reference"],
        *links.values(),
        online["online_prediction_seal_reference"],
        online["fitted_online_heads_reference"],
        *osr["checkpoint_references"],
    ]
    for ref in refs[3:]:
        read(ref)
    work = dict(
        started_monotonic_ns=started,
        test_rows=test,
        static_rows=sealed["rows"],
        online_rows=osr["rows"],
        static=static,
        online=online,
        protocol=protocol,
        source_references=refs,
        label_reference=cohort["evaluator_labels_reference"],
        seals_authenticated=True,
        labels_opened=False,
        opening_marker=str(root / "results/raw" / NAME / "one_shot_opening.json"),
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
        for values in normalized.values():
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


def selective_summary(work: Json, static: Json, y: Any, method: str, key: str) -> Json:
    """Apply sealed CAL cuts and masks without selecting a threshold on TEST."""
    source = work["static"][key]
    arms = {}
    for arm in STATIC:
        cells = {}
        for alpha in ALPHAS:
            sealed = source["arms"][arm]["targets"][str(alpha)]
            cut = sealed["threshold"]
            mask = np.array([cut is not None and r["probability"] <= cut for r in static[arm]])
            require(
                all(
                    r["selective_accept"][method][str(alpha)] == bool(mask[i])
                    for i, r in enumerate(static[arm])
                ),
                "selective_sealed_mask_drift",
            )
            n = int(mask.sum())
            cells[str(alpha)] = dict(
                sealed_cal150=sealed,
                sealed_threshold=cut,
                calibration_certified=sealed["certified"],
                accepted_count=n,
                accepted_coverage=n / len(y),
                accepted_error=float(y[mask].mean()) if n else "undefined_no_accepted_items",
                accepted_error_count=int(y[mask].sum()),
                risk_violation=bool(y[mask].mean() > alpha) if n else "undefined_no_accepted_items",
            )
        arms[arm] = cells
    result = dict(
        citation=source["citation"],
        scope=source["scope"],
        arms=arms,
        descriptive_only=True,
        affects_gate=False,
        target_certificate_claimed=False,
    )
    if method == METHODS[2]:
        result["adaptation"] = source.get(
            "adaptation", "sealed PAC betting comparison, not SCoRE's theorem"
        )
        deploy = {}
        for arm in STATIC:
            records = source["arms"][arm]["score_mdr_risk_adjusted_evalues"]
            by_alpha = {}
            for alpha, record in records.items():
                # The upstream e-values are defined on a 101-point hypothetical score grid.
                # Linear interpolation is not a certified deployment rule: use the next grid score.
                ix = np.ceil(np.array([r["probability"] for r in static[arm]]) * 100).astype(int)
                accepted = np.array(record["deploy"], dtype=bool)[ix]
                n = int(accepted.sum())
                by_alpha[alpha] = dict(
                    accepted_count=n,
                    accepted_coverage=n / len(y),
                    accepted_error=float(y[accepted].mean())
                    if n
                    else "undefined_no_accepted_items",
                )
            deploy[arm] = by_alpha
        result["score_eq4_1_grid_deployment"] = dict(
            arms=deploy,
            rule="ceil(100*p) indexes the sealed hypothetical-score grid; descriptive discretization only",
            risk_scope="expected marginal deployment risk differs from conditional accepted risk",
            target_certificate_claimed=False,
        )
    return result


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
    """Shared independent-query draws preserve pairing for both effect directions."""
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
        sampling_unit="independent TEST300 query",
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
    """Reduce all frozen endpoints once; auxiliary outcomes cannot rescue the primary."""
    roster = work["test_rows"]
    require(
        set(labels) == {r["item_id"] for r in roster}
        and all(type(v) is int and v in (0, 1) for v in labels.values()),
        "label_support",
    )
    y = np.array([labels[r["item_id"]] for r in roster])
    static, online = panels(work)
    arrays = [
        {arm: np.array([r["probability"] for r in rr]) for arm, rr in part.items()}
        for part in (static, online)
    ]
    absolute = [
        {arm: metrics(pp[arm], y, [r["decision"] for r in part[arm]]) for arm in part}
        for part, pp in zip((static, online), arrays, strict=True)
    ]
    for part in absolute:
        for mm in part.values():
            mm["accepted_coverage"] = mm["accepted_count"] / len(y)
    ids = bootstrap_indices(y, DRAWS)
    pairs = [
        (PRIMARY, c)
        for c in [CONTROL, "legacy_raw_energy", "energy_donor", "combined_rich", "prevalence"]
    ]
    pairs += [(t, CONTROL) for t in ["combined_rich", "kan_tsl_energy", "svgp_kan_energy"]]
    transfer_pairs = [
        ("frozen_dialogue_localized_transfer", c)
        for c in ["frozen_general_localized_transfer", PRIMARY]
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
    learning = [
        dict(
            treatment="adaptive_localized_energy",
            control=c,
            **bootstrap(arrays[1]["adaptive_localized_energy"], arrays[1][c], y, ids),
        )
        for c in ["frozen_dialogue_prior", "adaptive_probability_length_rich"]
    ]
    learning.append(
        dict(
            treatment="adaptive_kan_tsl_refit",
            control="adaptive_kan_tsl_1d_legacy",
            **bootstrap(
                arrays[1]["adaptive_kan_tsl_refit"], arrays[1]["adaptive_kan_tsl_1d_legacy"], y, ids
            ),
        )
    )
    signal = int(primary_signal(absolute[0], bounds[0]))
    donor = next(b for b in bounds if (b["treatment"], b["control"]) == (PRIMARY, "energy_donor"))
    prevalence = next(b for b in bounds if b["control"] == "prevalence")
    sanity = dict(
        balanced_independent_support=len(y) == 300 and int(y.sum()) == 150,
        donor_auroc_lower_positive=donor["auroc"]["lower"] > 0,
        donor_brier_lower_positive=donor["brier"]["lower"] > 0,
        prevalence_brier_lower_positive=prevalence["brier"]["lower"] > 0,
    )
    summaries = {
        out: selective_summary(work, static, y, m, k)
        for m, k, out in zip(METHODS, CAL_KEYS, SUMMARY_KEYS, strict=True)
    }
    ordering = sorted(
        range(len(roster)), key=lambda i: (roster[i]["answer_tokens"], roster[i]["item_id"])
    )
    slices = {
        name: dict(
            sample_size=len(ix),
            descriptive_only=True,
            affects_gate=False,
            item_ids=[roster[i]["item_id"] for i in ix],
            min_response_tokens=min(roster[i]["answer_tokens"] for i in ix),
            max_response_tokens=max(roster[i]["answer_tokens"] for i in ix),
            static_arm_metrics={
                arm: metrics(p[ix], y[ix], [static[arm][i]["decision"] for i in ix])
                for arm, p in arrays[0].items()
            },
            online_arm_metrics={
                arm: metrics(p[ix], y[ix], [online[arm][i]["decision"] for i in ix])
                for arm, p in arrays[1].items()
            },
        )
        for name, ix in zip(("short", "medium", "long"), np.array_split(ordering, 3), strict=True)
    }
    rows = [
        dict(
            item_id=r["item_id"],
            label=int(y[i]),
            response_tokens=r["answer_tokens"],
            static={
                arm: dict(**static[arm][i], brier=float((p[i] - y[i]) ** 2))
                for arm, p in arrays[0].items()
            },
            online={
                arm: dict(**online[arm][i], brier=float((p[i] - y[i]) ** 2))
                for arm, p in arrays[1].items()
            },
        )
        for i, r in enumerate(roster)
    ]
    shadows = {}
    for v in range(825, 831):
        s = work["online"][f"v{v}_shadows" + ("_summary" if v == 830 else "")]
        require(
            s["non_interfering"] is True
            and s["affects_predictions"] is False
            and s["affects_updates"] is False
            and s["learner_state_hash_before"] == s["learner_state_hash_after"],
            "shadow_interference",
        )
        shadows[f"v{v}"] = dict(
            {k: val for k, val in s.items() if k != "tracks"},
            descriptive_only=True,
            affects_gate=False,
            tracks=[
                dict(
                    {k: val for k, val in t.items() if k != "trace"},
                    trace_rows=len(t["trace"]),
                    first=t["trace"][0],
                    last=t["trace"][-1],
                )
                for t in s["tracks"]
            ],
        )
    phase = crc_phase(y, arrays[0][PRIMARY])
    cal = work["static"][CAL_KEYS[0]]["arms"][PRIMARY]["grid"][-1]
    require(cal["accepted_count"] == 150, "calibration_population")
    mu = cal["errors"] / 150
    radius = math.sqrt(math.log(40) / 300)
    phase["calibration"] = dict(
        sample_size=150,
        error_count=cal["errors"],
        mean_loss=mu,
        hoeffding_interval=[max(0.0, mu - radius), min(1.0, mu + radius)],
        minimum_abstention_floor={str(a): max(0.0, (mu - a) / (1 - a)) for a in ALPHAS},
        target_certificate_claimed=False,
    )
    return dict(
        test_sample_size=300,
        bootstrap_draws=DRAWS,
        static_arm_metrics=absolute[0],
        paired_bootstrap_contrasts=bounds,
        online_arm_metrics=absolute[1],
        online_bootstrap_contrasts=learning,
        prospective_energy_increment_score=signal,
        sanity_controls=sanity,
        independent_generalization_score=int(signal and all(sanity.values())),
        shifted_learning_signal_score=int(
            all(b["auroc"]["lower"] > 0 and b["brier"]["lower"] > 0 for b in learning[:2])
        ),
        cross_dataset_transfer_summary=dict(
            contrasts=bounds[-2:],
            descriptive_only=True,
            affects_gate=False,
            target_certificate_claimed=False,
            protocol=work["protocol"]["cross_dataset_transfer"],
            arm_metrics={a: absolute[0][a] for a in STATIC if "transfer" in a},
        ),
        crc_feasibility_phase_2606_29054=phase,
        length_tertile_slices=slices,
        length_tertile_rule="stable rank by response_tokens then item_id; descriptive only",
        v830_shadows_summary=shadows,
        shadow_full_traces_reference=work["source_references"][2],
        deferred_reference_leads=[
            dict(
                name=n,
                arxiv=p,
                status="deferred_unimplemented",
                bibliographic_status="operator_supplied_not_verified",
                affects_gate=False,
            )
            for n, p in [
                ("EBR", "2611.08977"),
                ("OpenESM", "2610.33005"),
                ("TRACT", ""),
                ("ARS", ""),
                ("Structural-DAG", ""),
            ]
        ],
        shared_draws_checksum=canonical_hash(ids.tolist()),
        rows=rows,
        per_unit_rows=rows,
        **summaries,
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
            ["git", "diff", "--exit-code", "--", "python/carnot", "scripts/research_conductor.py"],
        ),
    ]
    checks = [run(name, argv, raw / "logs", deadline=300) for name, argv in jobs]
    checks.append(dict(name="zero_preexisting_importers", passed=not existing, observed=existing))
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
    """Bound historical checks to 600s; their outcomes have no scientific authority."""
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
            deadline=max(0.1, 600 - (time.monotonic() - began)),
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
        experiment_id=9827,
        milestone="2026.12.830",
        task_id="exp9827-qa-decision-audit",
        run_date=date,
        duration_s=duration,
        phase_timings_s=dict(phases),
        phase_timing_basis="cumulative monotonic elapsed seconds",
        runner_identity=dict(cli=CLI, python=sys.executable, pid=os.getpid()),
        task_classification="synthesis_only",
        random_seed=SEED,
        MODEL_SPECS=[],
        target_model="not_applicable_no_model_load",
        inference_substrate="cpu_qa_decision_audit_v830",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=POLICY,
        health_run=health,
        honest_verdict=f"complete_{verdict}_v830_qa_decision_audit",
        verdict_class=verdict,
        qa_audit_complete_score=int(complete),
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
            static_seal_authenticated=True,
            online_seal_authenticated=True,
            preregistered_protocol_authenticated=True,
            independent_query_unit=True,
            no_producer_imports=True,
            no_model_load=True,
        ),
        sample_size_budget=dict(
            independent_test_queries=300,
            bootstrap_draws=DRAWS,
            calibration_queries=150,
            domain="HaluEval/qa",
        ),
        methodology="Authenticate frozen predictions before one evaluator read; independent-query shared paired bootstrap; no fitting, selection, model loads or forward calls. Descriptive CAL risk comparisons, length slices and retained non-interfering shadows cannot change the primary gate. Undefined accepted risk cannot pass.",
        scientific_limitations=[
            "One balanced HaluEval/qa cohort; no universal efficacy claim.",
            "All frozen contrasts reported; auxiliary intervals are not multiplicity-adjusted discovery claims.",
            "CAL temperature and risk-threshold reuse precludes an independent target certificate.",
            "Shadows and SCoRE grid deployment are descriptive adaptations, not paper reproductions.",
        ],
        current_work_receipts=build_current_work_receipt(
            run_id=str(started),
            owner_pid=os.getpid(),
            events=[],
            inference_substrate="cpu_qa_decision_audit_v830",
            inference_substrate_class="no_model_load",
            inference_substrate_details=dict(
                operation="authenticated_independent_query_paired_bootstrap"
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
            "qa_audit_complete_score",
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
        ("cold_replay", [CLI, "--cold-replay", str(path)]),
        ("verifier_check", ["scripts/adversarial_verify.py", "--json", str(path)]),
        ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(path)]),
    ]:
        receipt = run(name, [str(ROOT / ".venv/bin/python"), *command], raw, deadline=300)
        checks.append(verifier_check(receipt) if name == "verifier_check" else receipt)
    return checks


def main(argv: list[str] | None = None) -> int:
    """Complete owned gates before bounded health and verify the final bytes before publication."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261205")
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
    atomic_json(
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
    atomic_json(candidate, value)
    final_checks = artifact_checks(candidate, raw / "final_checks")
    require(all(c["passed"] for c in final_checks), "final_artifact_checks_failed")
    require(candidate.stat().st_size < 10_000_000, "primary_json_size")
    atomic_json(args.output, value)
    progress(
        f"published {args.output} verdict={value['verdict_class']} audit_complete={value['qa_audit_complete_score']}"
    )
    return int(not value["qa_audit_complete_score"])
