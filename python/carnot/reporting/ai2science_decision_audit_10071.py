"""REQ-V848-AI2SCIENCE-AUDIT-1: audit frozen science decisions without TEST tuning.

This reduction loads no model. Frozen paper-inspired policies do not prove target risk guarantees.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

from coverage import Coverage
import numpy as np

from carnot.reporting.ai2science_admission_10068 import verifier_check
from carnot.reporting.ai2science_prospective_energy_10069 import (
    ARMS as STATIC,
    CONTROL,
    PRIMARY,
    SOURCES,
    TRANSFERS,
    bcea_actions,
    tail_statistic,
)
from carnot.reporting.ai2science_shifted_self_learning_10070 import ARMS as ONLINE
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file
from carnot.reporting.nlifever_decision_audit_9935 import bootstrap_distribution, mask_summary
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.prospective_decision_audit_9801 import metrics, read, reference, require
from carnot.reporting.truthfulqa_decision_audit_10028 import acceptance_contrast, ci
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_10071_v848_ai2science_decision_audit"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v848_ai2science_decision_audit_10071.py"
SPEC = "openspec/capabilities/v848-ai2science-decision-audit-10071/spec.md"
OWNED = ["python/carnot/reporting/ai2science_decision_audit_10071.py", CLI]
SEED, BOOTSTRAP_SEED, DRAWS = 10071, 10062, 10000
ALPHAS = ("0.1", "0.2", "0.4")
REQUIRED = {
    "owned_pytest",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "ast_importers",
    "owned_statement_coverage",
    "cold_replay",
    "verifier_check",
    "row_lint",
    "nonmutation",
}
PINS = {
    "results/experiment_10062_v848_ai2science_cohort_authority.json": "sha256:f04d7fe78f6c3868627f4a03781d383be7036a14b9aa014e5301c33f1ab42510",
    "results/experiment_10068_v848_ai2science_admission.json": "sha256:8575ff6facb7a29624adf5741b951aa84c9b0e4296bb347fb26124f95a52bdbe",
    "results/experiment_10069_v848_ai2science_prospective_energy.json": "sha256:2a1fefb839291ac0407fc0f1aa5b19919fe569c1e5c9483cdd784f96788c7c24",
    "results/experiment_10070_v848_ai2science_shifted_self_learning.json": "sha256:cafe30ca3c9080fcf5f721a16dfdf8f864338079300f5163ef07a016772258d8",
}
LABEL_PIN = "sha256:1e005a6fc233adf5054f3bd8946a0d2ae634689b2c8a4ba1402b35658a1ba130"


def progress(phase: str) -> None:
    """Flush timestamps so the operator can detect stalled work."""
    print(f"[exp10071] phase={phase} timestamp={datetime.now(UTC).isoformat()}", flush=True)


def metadata(date: str = "20261210") -> Json:
    """Keep cached generator provenance separate from this CPU reduction."""
    return dict(
        experiment_id=10071,
        task_id="exp10071-ai2science-decision-audit",
        milestone="2026.12.848",
        gate_policy="current_milestone_only_v1",
        random_seed=SEED,
        run_date=date,
        MODEL_SPECS=[],
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
    )


def authenticate(root: Path) -> Json:
    """Bind public seals before reading or hashing any evaluator bytes."""
    progress("authentication_before_TEST300_closed")
    refs: Json = {}

    def register(ref: Json) -> None:
        path = Path(ref["path"])
        require("evaluator_vault" not in str(path.resolve()), "private_authentication_access")
        require(refs.get(str(path), ref) == ref, "conflicting_reference")
        require(sha256_file(path) == ref["sha256"], "source_hash")
        refs[str(path)] = ref

    def load(ref: Json) -> Json:
        register(ref)
        return read(ref)

    cohort, admission, static, online = [
        load(dict(path=str(root / p), sha256=h)) for p, h in PINS.items()
    ]
    for obj, number, score in zip(
        (cohort, admission, static, online),
        (10062, 10068, 10069, 10070),
        (
            "ai2science_cohort_authority_ready_score",
            "ai2science_admission_ready_score",
            "ai2science_static_predictions_ready_score",
            "ai2science_online_predictions_ready_score",
        ),
        strict=True,
    ):
        require(
            type(obj["experiment_id"]) is int
            and obj["experiment_id"] == number
            and obj["milestone"] == "2026.12.848"
            and obj[score] == 1
            and obj["verifier_is_oracle"] is False,
            "upstream_identity",
        )
    require(
        cohort["evaluator_vault_unopened"]
        and admission["label_access_count"] == 0
        and static["test_label_access_count"] == online["test_label_access_count"] == 0
        and online["calibration_label_access_count"] == 0
        and not any(o["evaluator_vault_opened"] for o in (admission, static, online)),
        "producer_exposure",
    )
    require(cohort["evaluator_vault_reference"]["sha256"] == LABEL_PIN, "vault_reference")
    roster = load(cohort["public_roster_reference"])["rows"]
    role = load(cohort["role_seal_reference"])
    require(
        role["public_roster_reference"] == cohort["public_roster_reference"]
        and role["random_seed"] == BOOTSTRAP_SEED
        and role["roles_sealed_timestamp_ns"]
        == cohort["roles_sealed_timestamp_ns"]
        < cohort["label_materialization_timestamp_ns"],
        "role_seal",
    )
    require(
        len(roster)
        == len({r["item_id"] for r in roster})
        == len({r["question_sha256"] for r in roster})
        == 900
        and [r["static_role"] for r in roster]
        == ["TRAIN360"] * 360 + ["CAL240"] * 240 + ["TEST300"] * 300
        and [r["source_split"] for r in roster]
        == ["train"] * 360 + ["validation"] * 240 + ["test"] * 300,
        "roster_support",
    )
    seal = load(static["prediction_seal_reference"])
    full, test, heads = [
        load(static[k])
        for k in (
            "full_prediction_reference",
            "static_predictions_reference",
            "fitted_heads_reference",
        )
    ]
    require(
        all(
            seal[k] == static[k]
            for k in (
                "full_prediction_reference",
                "static_predictions_reference",
                "fitted_heads_reference",
            )
        )
        and seal["payload_sha256"] == canonical_hash(full["rows"])
        and test["rows"] == full["rows"][600:]
        and len(full["rows"]) == 900
        and seal["fitted_parameters_sha256"]
        == heads["frozen_parameters_sha256"]
        == canonical_hash(heads["heads"])
        and set(heads["heads"]) == set(heads["policies"]) == set(STATIC)
        and all(
            v["test_label_access_count"] == 0 and not v["evaluator_vault_opened"]
            for v in (seal, full, test, heads)
        ),
        "static_seal",
    )
    require(
        [(r["item_id"], r["static_role"]) for r in full["rows"]]
        == [(r["item_id"], r["static_role"]) for r in roster],
        "static_alignment",
    )
    wanted = {r["item_id"] for r in roster[600:]}
    require(
        all(not wanted.intersection(e.get("label_item_ids", [])) for e in heads["audit"]),
        "label_exposure",
    )
    osr = load(online["online_seal_reference"])
    op, ow, oh = [
        load(osr[k]) for k in ("predictions_reference", "work_reference", "heads_reference")
    ]
    require(
        osr["predictions_reference"] == online["online_predictions_reference"]
        and osr["test_label_access_count"] == 0
        and not osr["evaluator_vault_opened"]
        and online["reproducibility_checksum"]
        == canonical_hash(dict(work=ow, heads=oh, predictions=op)),
        "online_seal",
    )
    for obj in (admission, static, online):
        sources = obj["source_references"]
        for ref in sources.values() if isinstance(sources, dict) else sources:
            register(ref)
        for ref in obj.get("code_references", []):
            register(ref)
    for ref in osr["code_references"]:
        register(ref)
    cuts = np.quantile([r["answer_token_count"] for r in roster[:360]], [1 / 3, 2 / 3]).tolist()
    rows = [
        dict(
            r,
            answer_length_tertile=("short", "medium", "long")[
                int(np.searchsorted(cuts, r["answer_token_count"], side="right"))
            ],
        )
        for r in roster[600:]
    ]
    work = dict(
        test_rows=rows,
        static_rows=test["rows"],
        online_rows=op["test_predictions"],
        heads=heads,
        length_tertile_cuts=cuts,
        source_references=list(refs.values()),
        protocol=role["protocol"],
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
    progress("authentication_after_all_seals_valid_TEST300_closed")
    return work


def panels(work: Json) -> tuple[Json, Json]:
    """Reject missing questions or arms before any statistical reduction."""
    wanted = [r["item_id"] for r in work["test_rows"]]
    lookup = {r["item_id"]: r for r in work["static_rows"]}
    require(
        len(work["static_rows"]) == len(lookup) == len(set(wanted)) == 300
        and set(lookup) == set(wanted),
        "panel_support",
    )
    require(all(set(r["arms"]) == set(STATIC) for r in work["static_rows"]), "static_arm_support")
    static = {
        arm: [
            dict(
                lookup[i]["arms"][arm],
                decision="accept" if lookup[i]["arms"][arm]["accepts"]["fst_cp"] else "abstain",
            )
            for i in wanted
        ]
        for arm in STATIC
    }
    require(len(work["online_rows"]) == 300 * len(ONLINE), "online_panel_support")
    online = {}
    for arm in ONLINE:
        rows = [r for r in work["online_rows"] if r["arm"] == arm]
        by_id = {r["item_id"]: r for r in rows}
        require(
            len(rows) == len(by_id) == 300
            and set(by_id) == set(wanted)
            and all(
                r["block"] == 12
                and r["role"] == "TEST300"
                and r["decision"] in ("accept", "abstain", "reject")
                for r in rows
            ),
            "online_arm_support",
        )
        online[arm] = [
            dict(probability=by_id[i]["p_error"], decision=by_id[i]["decision"]) for i in wanted
        ]
    require(
        all(
            np.isfinite(v["probability"]) and 0 <= v["probability"] <= 1
            for panel in (static, online)
            for values in panel.values()
            for v in values
        ),
        "prediction_support",
    )
    return static, online


def open_labels(work: Json) -> Json:
    """Write an exclusive receipt before the only evaluator read."""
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
        and all(type(v["label"]) is int and v["label"] in (0, 1) for v in labels.values()),
        "label_support",
    )
    retained = marker.parent / "opened_test_labels.json"
    atomic_json(
        retained, dict(metadata(), labels=labels, evaluator_reference=work["label_reference"])
    )
    work.update(
        opened_labels_reference=reference(retained), opening_receipt_reference=reference(marker)
    )
    progress("TEST300_single_open_after_count=1_N=300")
    return labels


def restore_labels(work: Json, value: Json) -> Json:
    """Use retained labels so replay never reads the evaluator again."""
    receipt, retained = [
        read(value[k]) for k in ("opening_receipt_reference", "opened_labels_reference")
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
    """Share question draws and redraw undefined single-class samples."""
    y = np.asarray(y)
    require(y.ndim == 1 and set(y) == {0, 1} and draws > 0, "bootstrap_class_support")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    ids = rng.integers(len(y), size=(draws, len(y)))
    bad = np.where(np.ptp(y[ids], axis=1) == 0)[0]
    while len(bad):
        ids[bad] = rng.integers(len(y), size=(len(bad), len(y)))
        bad = bad[np.ptp(y[ids[bad]], axis=1) == 0]
    return ids


def primary_pass(value: Json) -> bool:
    """Require strict improvement on both primary endpoint intervals."""
    return bool(all(value[k]["lower"] > 0 for k in ("auroc", "brier")))


def paired(t: str, c: str, dist: Json, measured: Json, checksum: str) -> Json:
    """Orient gains toward higher AUROC and lower Brier."""
    result: Json = dict(
        treatment=t,
        control=c,
        draws=len(dist[t]["auroc"]),
        seed=BOOTSTRAP_SEED,
        shared_draws_checksum=checksum,
        sampling_unit="independent TEST300 question",
        direction="positive favors treatment",
        quantile_method="linear",
        replacement=True,
    )
    for metric, sign in (("auroc", 1), ("brier", -1)):
        delta = sign * (dist[t][metric] - dist[c][metric])
        point = sign * (measured[t][metric] - measured[c][metric])
        result[metric] = ci(delta, point)
        result[metric]["p_value"] = float((1 + np.sum(delta - point >= point)) / (len(delta) + 1))
    result["result"] = "win" if primary_pass(result) else "null"
    return result


def holm(contrasts: list[Json]) -> None:
    """Adjust all endpoint tests together so secondary searches cannot hide multiplicity."""
    cells = [c[k] for c in contrasts for k in ("auroc", "brier")]
    running = 0.0
    for rank, cell in enumerate(sorted(cells, key=lambda c: c["p_value"])):
        running = max(running, min(1.0, (len(cells) - rank) * cell["p_value"]))
        cell.update(
            holm_adjusted_p=running, holm_reject=running <= 0.05, holm_family_size=len(cells)
        )


def stratum(y: Any, probabilities: Json) -> Json:
    """Leave unsupported strata unmeasured instead of inventing AUROC."""
    if set(y) != {0, 1}:
        return dict(sample_size=len(y), measured=False, reason="single_class_or_empty")
    ids = bootstrap_indices(y, DRAWS)
    measured = {a: metrics(p, y, ["abstain"] * len(y)) for a, p in probabilities.items()}
    dist = {a: bootstrap_distribution(p, y, ids) for a, p in probabilities.items()}
    return dict(
        sample_size=len(y),
        measured=True,
        arms=measured,
        contrast=paired(PRIMARY, CONTROL, dist, measured, canonical_hash(ids.tolist())),
    )


def certification(work: Json, y: Any, ids: Any) -> tuple[Json, Json, Json]:
    """Audit frozen actions without turning TEST diagnostics into certificates."""
    progress("certification_before")
    static, _ = panels(work)
    arms, bcea, units = {}, {}, {}
    for arm, values in static.items():
        p = np.asarray([v["probability"] for v in values])
        policy = work["heads"]["policies"][arm]
        lanes = {k: policy[k] for k in ("fst_cp", "scrc_i", "ctrc")}
        lanes.update({k: policy["bbcrc"][k] for k in ("bb_crc", "rbwa_crc")})
        lanes["ecrc"] = policy["ecrc_and_slice"]["ecrc"]
        unit = [
            dict(policies={}, bcea=deepcopy(v["bcea"]), slice_evalue=v["slice_evalue"])
            for v in values
        ]
        summaries: Json = {}
        for lane, control in lanes.items():
            summaries[lane] = {}
            for row in unit:
                row["policies"][lane] = {}
            for alpha in ALPHAS:
                target = control["targets"][alpha]
                cut = target["threshold"]
                mask = np.zeros(len(y), dtype=bool) if cut is None else p <= cut
                if alpha == "0.1":
                    require(
                        mask.tolist() == [v["accepts"][lane] for v in values],
                        "certification_mask_drift",
                    )
                loss = mask * y
                selected = next((r for r in target["grid"] if r["threshold"] == cut), None)
                cell = dict(
                    mask_summary(mask, y, ids),
                    threshold=cut,
                    calibration_selected_row=selected,
                    calibration_role="CAL240",
                    target_certificate_claimed=False,
                    sampling_assumptions_established=False,
                    frozen_policy_unchanged=True,
                    risk_scope="conditional accepted error"
                    if lane in ("fst_cp", "ecrc")
                    else "stage-one selected error"
                    if lane == "scrc_i"
                    else "unconditional wrong-submission loss",
                )
                if lane == "ctrc":
                    cell.update(
                        tail_level=policy["ctrc"]["tail_level"],
                        test_upper_tail_cvar=tail_statistic(loss, policy["ctrc"]["tail_level"]),
                    )
                if lane == "scrc_i":
                    stage = p <= policy["scrc_i"]["selection_threshold"]
                    cell.update(
                        stage_one_count=int(stage.sum()),
                        stage_one_error=float(loss[stage].mean()) if stage.any() else None,
                        calibration_coverage_lcb=policy["scrc_i"]["coverage_lcb"],
                    )
                summaries[lane][alpha] = cell
                for i, row in enumerate(unit):
                    row["policies"][lane][alpha] = dict(
                        accept=bool(mask[i]), wrong_loss=int(loss[i])
                    )
        actions = bcea_actions(
            p, lanes["fst_cp"]["targets"]["0.1"]["threshold"], policy["bcea"]["residual_quantile"]
        )
        require(actions == [v["bcea"] for v in values], "bcea_action_drift")
        action_summary = {}
        for action in ("accept", "abstain", "escalate_evidence"):
            mask = np.asarray([v["action"] == action for v in actions])
            action_summary[action] = dict(
                count=int(mask.sum()),
                error_count=int(y[mask].sum()),
                error_rate=float(y[mask].mean()) if mask.any() else None,
            )
        bcea[arm] = dict(
            actions=action_summary,
            evidence_acquired=False,
            evidence_benefit_measured=False,
            interval_label_coverage=float(
                np.mean(
                    [v["lower"] <= label <= v["upper"] for v, label in zip(actions, y, strict=True)]
                )
            ),
            request_budget_fraction=policy["bcea"]["request_budget_fraction"],
            target_certificate_claimed=False,
        )
        slice_policy = policy["ecrc_and_slice"]["slice"]
        evalues = np.asarray([v["slice_evalue"] for v in values])
        require(
            evalues.tolist() == slice_policy["marginal_evalues"][600:]
            and bool(np.isfinite(evalues).all())
            and bool((evalues >= 0).all()),
            "slice_drift",
        )
        arms[arm] = dict(
            lanes=summaries,
            kotte=dict(
                policy["ecrc_and_slice"]["kotte"],
                empirical_test_base_risk=float(y.mean()),
                empirical_test_abstention_floor={
                    alpha: max(0.0, (float(y.mean()) - float(alpha)) / (1 - float(alpha)))
                    for alpha in ALPHAS
                },
                target_certificate_claimed=False,
            ),
            slice=dict(
                mean_test_evalue=float(evalues.mean()),
                threshold_exceedance_count={
                    alpha: int(np.sum(evalues >= 1 / float(alpha))) for alpha in ALPHAS
                },
                paired_cal_final_logwealth=slice_policy["paired_final_logwealth"],
                fresh_null_simulations=False,
                anytime_valid_claimed=False,
                score_uses_true_test_label=False,
                target_certificate_claimed=False,
            ),
            bbcrc_batch_count=policy["bbcrc"]["batch_count"],
            bbcrc_bootstrap_replicates=policy["bbcrc"]["bootstrap_replicates"],
        )
        units[arm] = unit
        progress("certification_arm_after_" + arm)
    citations = {
        "scrc_i": "https://arxiv.org/abs/2512.12844",
        "ctrc": "https://arxiv.org/abs/2502.20285",
        "bbcrc": "https://arxiv.org/abs/2509.23007",
        "bcea": "https://arxiv.org/abs/2606.16667",
        "ecrc_kotte": "https://arxiv.org/abs/2606.29054v3",
        "slice": "https://arxiv.org/abs/2610.13855v2",
    }
    progress("certification_after")
    return (
        dict(
            arms=arms,
            alpha_grid=[float(a) for a in ALPHAS],
            citations=citations,
            target_certificate_claimed=False,
            scope="Frozen paper-inspired diagnostics. Target exchangeability is unproved. SLICE reuses CAL scores. No anytime guarantee applies. BB and SCRC bounds do not certify conditional accepted error.",
        ),
        dict(
            arms=bcea,
            citation=citations["bcea"],
            target_certificate_claimed=False,
            scope="Frozen three-way requests. No new evidence was acquired. No post-acquisition benefit was measured.",
        ),
        units,
    )


def audit(work: Json, labels: Json) -> Json:
    """Reduce every frozen arm on the same roster and paired question draws."""
    progress(f"paired_bootstrap_before_draws={DRAWS}_seed={BOOTSTRAP_SEED}")
    static, online = panels(work)
    roster = work["test_rows"]
    require(set(labels) == {r["item_id"] for r in roster}, "outcome_support")
    y = np.asarray([labels[r["item_id"]]["label"] for r in roster], dtype=int)
    ids = bootstrap_indices(y, DRAWS)
    checksum = canonical_hash(ids.tolist())
    probabilities, measured, dist, contributions = {}, {}, {}, {}
    for arm, values in dict(static, **online).items():
        p = np.asarray([v["probability"] for v in values])
        probabilities[arm] = p
        measured[arm] = metrics(p, y, [v["decision"] for v in values])
        dist[arm] = bootstrap_distribution(p, y, ids)
        measured[arm].update(
            {
                k + "_ci95": np.quantile(dist[arm][k], [0.025, 0.975]).tolist()
                for k in ("auroc", "brier")
            }
        )
        positive, negative = p[y == 1], p[y == 0]
        contributions[arm] = [
            float(np.mean((score > negative) + 0.5 * (score == negative)))
            if label
            else float(np.mean((positive > score) + 0.5 * (positive == score)))
            for score, label in zip(p, y, strict=True)
        ]
        progress("paired_bootstrap_arm_after_" + arm)
    pairs = [(a, CONTROL) for a in STATIC if a != CONTROL] + [
        ("cgm_semantic_energy", "cgm_prob_control")
    ]
    online_pairs = [
        (f"{kind}_from_{source}", f"frozen_from_{source}")
        for source in ("mmlupro", "truthfulqa")
        for kind in ("spline_refit", "kan_cl")
    ]
    contrasts = [paired(t, c, dist, measured, checksum) for t, c in pairs + online_pairs]
    for contrast in contrasts:
        t, c = contrast["treatment"], contrast["control"]
        panel = static if t in static else online
        contrast["acceptance_contrast"] = acceptance_contrast(
            [v["decision"] == "accept" for v in panel[t]],
            [v["decision"] == "accept" for v in panel[c]],
            y,
            ids,
        )
    progress(f"paired_bootstrap_after_draws={DRAWS}_seed={BOOTSTRAP_SEED}")
    cert, bcea, policy_units = certification(work, y, ids)
    tertiles = {}
    for name in ("short", "medium", "long"):
        mask = np.asarray([r["answer_length_tertile"] == name for r in roster])
        tertiles[name] = stratum(y[mask], {a: probabilities[a][mask] for a in (PRIMARY, CONTROL)})
        progress("TRACT_tertile_after_" + name)
    holm(contrasts + [v["contrast"] for v in tertiles.values() if v["measured"]])
    rows = []
    for i, row in enumerate(roster):
        units = {}
        for arm, values in dict(static, **online).items():
            score = float(probabilities[arm][i])
            units[arm] = dict(
                probability=score,
                squared_error=(score - int(y[i])) ** 2,
                auc_contribution=contributions[arm][i],
                decision=values[i]["decision"],
                wrong_submission_loss=int(y[i]) * int(values[i]["decision"] == "accept"),
                **(policy_units[arm][i] if arm in static else {}),
            )
        comparisons = [
            dict(
                treatment=t,
                control=c,
                brier_reduction=units[c]["squared_error"] - units[t]["squared_error"],
                auroc_contribution_gain=units[t]["auc_contribution"] - units[c]["auc_contribution"],
            )
            for t, c in pairs + online_pairs
        ]
        rows.append(
            dict(
                item_id=row["item_id"],
                question_sha256=row["question_sha256"],
                label=int(y[i]),
                source_split="test",
                source_row_id=row["source_row_id"],
                answer_token_count=row["answer_token_count"],
                answer_length_tertile=row["answer_length_tertile"],
                item_metrics={a: units[a] for a in STATIC},
                online_metrics={a: units[a] for a in ONLINE},
                comparisons=comparisons,
            )
        )
    return dict(
        test_item_count=300,
        bootstrap_draws=DRAWS,
        bootstrap_seed=BOOTSTRAP_SEED,
        shared_bootstrap_draws_checksum=checksum,
        static_arm_metrics={a: measured[a] for a in STATIC},
        online_arm_metrics={a: measured[a] for a in ONLINE},
        paired_bootstrap_contrasts=contrasts,
        primary_gap_oracle_distinct_summary=contrasts[0],
        combined_rich_fusion_summary=next(
            c for c in contrasts if c["treatment"] == "combined_rich"
        ),
        secondary_cgm_summary=contrasts[len(pairs) - 1],
        conformal_and_tail_risk_audit_summary=cert,
        bcea_three_way_summary=bcea,
        tract_tertile_summary=dict(
            tertiles=tertiles,
            frozen_train_cuts=work["length_tertile_cuts"],
            scope="TRACT-style length diagnostic. No causal invariance claim applies.",
        ),
        fifteen_source_transfer_summary=dict(
            source_count=15,
            sources=SOURCES,
            zero_shot_heads={a: measured[a] for a in TRANSFERS},
            refitting_performed=False,
        ),
        shifted_self_learning_audit_summary=dict(
            contrasts=contrasts[len(pairs) :],
            pad_lengths=dict(ai2science=512, mmlupro=512, truthfulqa=512),
            scope="Frozen TRAIN360 adaptation from two priors. CAL240 and TEST300 never update the learner. No matched online probability head was sealed.",
        ),
        multiplicity=dict(
            method="Holm-Bonferroni",
            alpha=0.05,
            family_size=sum(2 for _ in contrasts)
            + sum(2 for v in tertiles.values() if v["measured"]),
            p_value_method="One-sided centered paired bootstrap with plus-one correction",
            primary_gate="Prespecified joint unadjusted 95% intervals. Secondary tests cannot rescue primary.",
        ),
        rows=rows,
        per_unit_rows=rows,
    )


def run(name: str, argv: list[str], raw: Path, timeout: float = 300) -> Json:
    """Flush both boundaries around bounded child calls."""
    progress(name + "_before")
    result = command(name, argv, raw, timeout)
    progress(name + "_after")
    return result


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Gate owned code and importing tests with zero coverage exclusions."""
    raw.mkdir(parents=True, exist_ok=True)
    importers = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in importers if p.startswith("tests/"))})
    config = raw / "coverage.ini"
    config.write_text(
        "[run]\ninclude=\n"
        + "".join("    " + str(ROOT / p) + "\n" for p in OWNED)
        + "[report]\nexclude_lines=\n"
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
                *tests,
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
                "scripts/research_conductor.py",
                "python/carnot/reporting/historical_contract_inputs.py",
                "python/carnot/reporting/truthfulqa_decision_audit_10028.py",
                "python/carnot/reporting/codeagent_decision_audit_10042.py",
                "scripts/experiments/experiment_10028_v845_truthfulqa_decision_audit.py",
            ],
        ),
    ]
    checks = [run(name, argv, raw / "logs") for name, argv in jobs]
    checks.append(
        dict(
            name="ast_importers",
            passed=all(p in tests for p in importers if p.startswith("tests/")),
            observed=importers,
            tests=tests,
        )
    )
    cov = Coverage(data_file=str(raw / ".coverage"), config_file=str(config))
    cov.load()
    files: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), excluded=excluded, missing=missing)
        )
    total = sum(f["statements"] for f in files)
    missing_count = sum(len(f["missing"]) for f in files)
    coverage = dict(
        percent_covered=100.0 * (total - missing_count) / total if total else 0.0,
        missing=missing_count,
        excluded=sum(len(f["excluded"]) for f in files),
        per_file=files,
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and coverage["missing"] == coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    return checks, coverage


def artifact_checks(path: Path, raw: Path, include_cold: bool = True) -> list[Json]:
    """Check replay and independent artifact guards from real child processes."""
    py = str(ROOT / ".venv/bin/python")
    jobs = (
        [
            (
                "cold_replay",
                ["env", "--unset=PYTHONPATH", py, str(ROOT / CLI), "--cold-replay", str(path)],
            )
        ]
        if include_cold
        else []
    )
    jobs += [
        ("verifier_check", [py, "scripts/adversarial_verify.py", "--json", str(path)]),
        ("row_lint", [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(path)]),
    ]
    checks = []
    for name, argv in jobs:
        receipt = run(name, argv, raw)
        if name == "verifier_check":
            payload = json.loads(Path(receipt["stdout_reference"]["path"]).read_bytes())
            reports = payload["reports"]
            for report in reports:
                for severity in ("warning", "critical"):
                    report.setdefault(
                        severity + "_count",
                        sum(f.get("severity") == severity for f in report["flags"]),
                    )
            receipt.update(
                passed=bool(reports)
                and all(
                    verifier_check(report, receipt["timed_out"], receipt["exit_code"])
                    for report in reports
                ),
                report=payload,
            )
        checks.append(receipt)
    return checks


def health_run(raw: Path) -> Json:
    """Bound repository pytest after gating and retain every reported failure."""
    receipt = run(
        "repository_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], raw, 180
    )
    failures = [
        line
        for key in ("stdout_reference", "stderr_reference")
        for line in Path(receipt[key]["path"]).read_text(errors="replace").splitlines()
        if line.startswith(("FAILED", "ERROR", "E "))
    ]
    return dict(
        ran=[receipt],
        failed=[] if receipt["passed"] else ["repository_health"],
        timeouts=["repository_health"] if receipt["timed_out"] else [],
        failure_details=failures,
        affects_gate=False,
    )


def new_clock(
    started: float | None = None, utc_origin: str | None = None, phases: Json | None = None
) -> Json:
    """Keep runner-entry timing independent from imported numerical code."""
    return dict(
        began=time.monotonic() if started is None else started,
        started_at=utc_origin or datetime.now(UTC).isoformat(),
        boundary=0.0,
        phases={} if phases is None else phases,
    )


def heartbeat(stop: Any, clock: Json) -> None:
    """Keep long native calls visible within the operator silence limit."""
    while not stop.wait(45):
        progress(f"heartbeat_elapsed_s={time.monotonic() - clock['began']:.1f}")


def finish(clock: Json, name: str, raw: Path) -> None:
    """Append disjoint spans so later work cannot rewrite earlier timing."""
    require(name not in clock["phases"], "duplicate_phase")
    end = time.monotonic() - clock["began"]
    clock["phases"][name] = dict(
        start_s=clock["boundary"], end_s=end, duration_s=end - clock["boundary"]
    )
    clock["boundary"] = end
    atomic_json(raw / "phase_timings.json", clock["phases"])
    progress(name + "_after")


def build(
    work: Json, data: Json, checks: list[Json], coverage: Json, health: Json, date: str, clock: Json
) -> Json:
    """Let owned gates control completion while only the primary controls efficacy."""
    complete = bool(
        REQUIRED <= {c["name"] for c in checks}
        and all(c["passed"] for c in checks)
        and coverage["percent_covered"] == 100.0
        and coverage["missing"] == coverage["excluded"] == 0
    )
    verdict = (
        ("positive" if primary_pass(data["primary_gap_oracle_distinct_summary"]) else "null")
        if complete
        else "disqualified"
    )
    duration = time.monotonic() - clock["began"]
    return dict(
        data,
        **dict(metadata(date), target_model=work["target_model"]),
        honest_verdict=verdict,
        verdict_class=verdict,
        ai2science_audit_complete_score=int(complete),
        inference_substrate="deterministic_cpu_sealed_prediction_reduction",
        generated_tokens=0,
        health_run=health,
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        phase_timings_s=deepcopy(clock["phases"]),
        duration_s=duration,
        task_timestamps=dict(
            started_at_utc=clock["started_at"],
            ended_at_utc=datetime.now(UTC).isoformat(),
            wall_time_s=duration,
        ),
        task_clock_reference=dict(
            clock="time.monotonic",
            origin_s=clock["began"],
            utc_origin=clock["started_at"],
            scope="runner_entry",
        ),
        runner_identity=dict(
            pid=os.getpid(), executable=sys.executable, entrypoint=CLI, numpy_version=np.__version__
        ),
        seals_authenticated_before_label_open=bool(
            work["seals_authenticated"]
            and work["authentication_monotonic_ns"] < work["label_open_monotonic_ns"]
        ),
        test300_label_open_count=1,
        evaluator_vault_opened=True,
        authentication_monotonic_timestamp_ns=work["authentication_monotonic_ns"],
        label_open_monotonic_timestamp_ns=work["label_open_monotonic_ns"],
        source_references=work["source_references"],
        opening_receipt_reference=work["opening_receipt_reference"],
        opened_labels_reference=work["opened_labels_reference"],
        code_references=[reference(ROOT / p) for p in (*OWNED, TEST, SPEC)],
        science_keys=sorted(data),
        reproducibility_checksum=canonical_hash(data),
        methodology="One sealed TEST300 audit. No fits or threshold changes follow opening. Draw 10000 paired question samples with seed 10062. Artifact seed is 10071. Only the primary joint interval gate supports positive. Holm-adjusted secondary tests cannot rescue primary. All certificates remain calibration diagnostics.",
    )


def replay(path: Path) -> int:
    """Recompute science and verdict from retained evidence without evaluator access."""
    progress("cold_replay_before")
    value = json.loads(path.read_bytes())
    require(
        type(value["experiment_id"]) is int
        and type(value["random_seed"]) is int
        and all(value[k] == v for k, v in metadata(value["run_date"]).items()),
        "replay_identity",
    )
    work = authenticate(ROOT)
    labels = restore_labels(work, value)
    data = audit(work, labels)
    require(
        canonical_hash(data) == value["reproducibility_checksum"]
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
        new_clock(),
    )
    require(
        all(
            value[k] == expected[k]
            for k in (
                "verdict_class",
                "honest_verdict",
                "ai2science_audit_complete_score",
                "seals_authenticated_before_label_open",
                "test300_label_open_count",
                "source_references",
                "code_references",
            )
        )
        and value["health_run"]["affects_gate"] is False,
        "verdict_drift",
    )
    for ref in value["code_references"]:
        require(reference(Path(ref["path"])) == ref, "code_drift")
    progress("cold_replay_after_passed=true_vault_reads=0")
    return 0


def main(
    argv: list[str] | None = None,
    *,
    started: float | None = None,
    utc_origin: str | None = None,
    phase_timings_s: Json | None = None,
) -> int:
    """Measure once, run owned gates, record bounded health, and publish."""
    clock = new_clock(started, utc_origin, phase_timings_s)
    progress("runner_entry")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261210", choices=["20261210"])
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--cold-replay", type=Path)
    args = parser.parse_args(argv)
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop, clock), daemon=True)
    thread.start()
    try:
        if args.cold_replay:
            return replay(args.cold_replay)
        raw = (
            args.raw or ROOT / "results/raw" / NAME / "invocations" / str(time.time_ns())
        ).resolve()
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
            progress("retained_TEST300_restored_vault_not_reopened")
        else:
            labels = open_labels(work)
        finish(clock, "input_load", raw)
        data = audit(work, labels)
        require(time.monotonic() - clock["began"] <= 3300, "measurement_safety_budget")
        finish(clock, "measurement", raw)
        checks, coverage = qualify(raw / "checks")
        require(all(c["passed"] for c in checks), "owned_gates_failed")
        finish(clock, "owned_gates", raw)
        health: Json = dict(ran=[], failed=[], timeouts=[], affects_gate=False)
        candidate = raw / "candidate.json"
        atomic_json(candidate, build(work, data, checks, coverage, health, args.date, clock))
        checks += artifact_checks(candidate, raw / "artifact_checks")
        require(
            REQUIRED <= {c["name"] for c in checks} and all(c["passed"] for c in checks),
            "artifact_gates_failed",
        )
        finish(clock, "artifact_gates", raw)
        atomic_json(candidate, build(work, data, checks, coverage, health, args.date, clock))
        final_checks = artifact_checks(candidate, raw / "final_checks", include_cold=False)
        require(all(c["passed"] for c in final_checks), "qualified_artifact_failed")
        health = health_run(raw / "health")
        finish(clock, "health_run", raw)
        progress("publication_before")
        finish(clock, "publication", raw)
        value = build(work, data, checks, coverage, health, args.date, clock)
        value["final_artifact_checks"] = final_checks
        require(time.monotonic() - clock["began"] <= 4800, "publication_safety_budget")
        atomic_json(args.output.resolve(), value)
        progress(
            f"FINAL_verdict={value['honest_verdict']}_complete={value['ai2science_audit_complete_score']}_coverage={coverage['percent_covered']}_output={args.output}"
        )
        return 0
    finally:
        stop.set()
        thread.join()
