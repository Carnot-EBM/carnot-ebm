"""REQ-V851-AUDIT-1: audit frozen science decisions without TEST tuning.

This reduction loads no model. Frozen paper-inspired policies do not prove target risk guarantees.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import UTC, datetime
import json
import os
import re
from pathlib import Path
import sys
import threading
import time
from typing import Any

from coverage import Coverage
import numpy as np

from carnot.reporting.ragtruth_qa_admission_10111 import verifier_check
from carnot.reporting.codeagent_prospective_energy_10040 import ebh, fdr_decisions
from carnot.reporting.ragtruth_qa_prospective_energy_10112 import (
    ARMS as STATIC,
    TOKEN_FEATURES,
    entropy_scores,
    CONTROL,
    PRIMARY,
    SOURCES,
    TRANSFERS,
    smoothed_p,
    severity_weights,
    bcea_actions,
    tail_statistic,
)
from carnot.reporting.ragtruth_qa_shifted_self_learning_10113 import ARMS as ONLINE
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file
from carnot.reporting.nlifever_decision_audit_9935 import bootstrap_distribution, mask_summary
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.prospective_decision_audit_9801 import metrics, read, reference, require
from carnot.reporting.truthfulqa_decision_audit_10028 import acceptance_contrast, ci
from carnot.testing.code_importers import code_importers
from carnot.reporting.acl_decision_audit_9989 import token_statistics
from carnot.reporting.readme_prospective_energy_9907 import tail_p, token_labels

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_10114_v851_ragtruth_qa_decision_audit"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v851_ragtruth_qa_decision_audit_10114.py"
SPEC = "openspec/capabilities/v851-ragtruth-qa-decision-audit-10114/spec.md"
OWNED = ["python/carnot/reporting/ragtruth_qa_decision_audit_10114.py", CLI]
SEED, BOOTSTRAP_SEED, DRAWS = 10114, 10104, 10000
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
TOKEN = [
    "token_rank_gap_attribution",
    "token_critical_attribution",
    *[
        a
        for a in TOKEN_FEATURES
        if a not in ("token_rank_gap_attribution", "token_critical_attribution")
    ],
]
PINS = {
    "results/experiment_10104_v851_ragtruth_qa_cohort_authority.json": "sha256:5d5e612c8f91308e5eab0645ef6491ec6fea48e612daca87d6ca3f8fdfcc2fc2",
    "results/experiment_10111_v851_ragtruth_qa_admission.json": "sha256:435c611c5b5126210522157b00a10a72e3f7c80668757b4e7cea63ac5dd04d33",
    "results/experiment_10112_v851_ragtruth_qa_prospective_energy.json": "sha256:d2392374c3c682080a848c8f468929a05eac2aea85cff600a3e72eacff6f5ee4",
    "results/experiment_10113_v851_ragtruth_qa_shifted_self_learning.json": "sha256:03d93cfb3306e498b078333d78b645390069139f93aa41e001c68d5a5fe4174c",
}
LABEL_PIN = "sha256:fb955f36fd478b1a91448d9681c8782267361241b1e5f12bd8c8839e630de005"


def progress(phase: str) -> None:
    """Flush timestamps so the operator can detect stalled work."""
    print(f"[exp10114] phase={phase} timestamp={datetime.now(UTC).isoformat()}", flush=True)


def metadata(date: str = "20261212") -> Json:
    """Keep cached generator provenance separate from this CPU reduction."""
    return dict(
        experiment_id=10114,
        task_id="exp10114-ragtruth-qa-decision-audit",
        milestone="2026.12.851",
        gate_policy="current_milestone_only_v1",
        random_seed=SEED,
        run_date=date,
        MODEL_SPECS=[],
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
    )


def public_rows(receipt: Json) -> list[Json]:
    """Decode public fields without loading TEST annotations."""
    fields = {
        "item_id",
        "source_id",
        "static_role",
        "answer_token_count",
        "context_sha256",
        "source_row_id",
        "source_split",
        "source_model",
        "answer",
        "answer_word_recall",
    }
    rows = []
    row: Json = {}
    with Path(receipt["path"]).open() as stream:
        for line in stream:
            if line == '  "rows": [\n':
                break
        for line in stream:
            if line in ("  ],\n", "  ]\n"):
                break
            match = re.match(r'^      +"([a-z_0-9]+)": (.*?)(?:,)?\s*$', line)
            if match and match[1] in fields:
                row[match[1]] = json.loads(match[2].removesuffix(","))
            if line in ("    },\n", "    }\n"):
                rows.append(row)
                row = {}
    require(len(rows) == 600, "public_roster_schema")
    return rows


def authenticate(root: Path) -> Json:
    """Bind public seals before reading or hashing any evaluator bytes."""
    progress("authentication_before_TEST180_closed")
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
        (10104, 10111, 10112, 10113),
        (
            "ragtruth_qa_cohort_authority_ready_score",
            "ragtruth_qa_admission_ready_score",
            "ragtruth_qa_static_predictions_ready_score",
            "ragtruth_qa_online_predictions_ready_score",
        ),
        strict=True,
    ):
        require(
            type(obj["experiment_id"]) is int
            and obj["experiment_id"] == number
            and obj["milestone"] == "2026.12.851"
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
    register(cohort["public_roster_reference"])
    roster = public_rows(cohort["public_roster_reference"])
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
        == len({r["context_sha256"] for r in roster})
        == len({r["source_id"] for r in roster})
        == 600
        and [r["static_role"] for r in roster]
        == ["TRAIN240"] * 240 + ["CAL180"] * 180 + ["TEST180"] * 180
        and all(r["source_split"] in ("train", "test") for r in roster[:420]),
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
        and seal["payload_sha256"]
        == canonical_hash(dict(rows=full["rows"], token_rows=full["token_rows"]))
        and test["rows"] == full["rows"][420:]
        and test["token_rows"] == full["token_rows"][420:]
        and len(full["rows"]) == 600
        and seal["fitted_parameters_sha256"]
        == heads["frozen_parameters_sha256"]
        == canonical_hash(
            dict(heads=heads["heads"], token_heads=heads["token_heads"], choices=heads["choices"])
        )
        and set(heads["heads"]) == set(heads["policies"]) == set(STATIC)
        and all(
            v["test_label_access_count"] == 0 and not v["evaluator_vault_opened"]
            for v in (seal, full, test, heads)
        ),
        "static_seal",
    )
    tokens = load(static["sealed_token_predictions_reference"])
    policies = load(static["conformal_policy_manifest_reference"])
    require(
        tokens["rows"] == test["token_rows"]
        and policies["policies"] == heads["policies"]
        and policies["token_policies"] == heads["token_policies"]
        and all(
            seal[k] == static[k]
            for k in ("sealed_token_predictions_reference", "conformal_policy_manifest_reference")
        )
        and seal["evaluator_vault_reference"] == cohort["evaluator_vault_reference"],
        "token_conformal_seal",
    )
    require(
        [(r["item_id"], r["static_role"]) for r in full["rows"]]
        == [(r["item_id"], r["static_role"]) for r in roster],
        "static_alignment",
    )
    wanted = {r["item_id"] for r in roster[420:]}
    require(
        all(
            not wanted.intersection(e.get("label_item_ids", []) + e.get("span_item_ids", []))
            for e in heads["audit"]
        ),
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
    cuts = np.quantile([r["answer_token_count"] for r in roster[:240]], [1 / 3, 2 / 3]).tolist()
    coverage_cuts = np.quantile(
        [r["answer_word_recall"] for r in roster[:240]], [1 / 3, 2 / 3]
    ).tolist()
    rows = [
        dict(
            r,
            answer_length_tertile=("short", "medium", "long")[
                int(np.searchsorted(cuts, r["answer_token_count"], side="right"))
            ],
            retrieval_coverage=r["answer_word_recall"],
            retrieval_coverage_tertile=("low", "medium", "high")[
                int(np.searchsorted(coverage_cuts, r["answer_word_recall"], side="right"))
            ],
        )
        for r in roster[420:]
    ]
    work = dict(
        test_rows=rows,
        static_rows=test["rows"],
        token_rows=test["token_rows"],
        online_rows=op["test_predictions"],
        heads=heads,
        length_tertile_cuts=cuts,
        retrieval_coverage_tertile_cuts=coverage_cuts,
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
    progress("authentication_after_all_seals_valid_TEST180_closed")
    return work


def panels(work: Json) -> tuple[Json, Json]:
    """Reject missing arms or duplicated contexts before any statistical reduction."""
    wanted = [r["item_id"] for r in work["test_rows"]]
    lookups = {}
    for key in ["static_rows", "token_rows"]:
        lookup = {r["item_id"]: r for r in work[key]}
        require(
            len(work[key]) == len(lookup) == len(set(wanted)) == 180 and set(lookup) == set(wanted),
            "panel_support",
        )
        lookups[key] = lookup
    require(all(set(r["arms"]) == set(STATIC) for r in work["static_rows"]), "static_arm_support")
    static = {
        a: [
            dict(
                lookups["static_rows"][i]["arms"][a],
                decision="accept"
                if lookups["static_rows"][i]["arms"][a]["accepts"]["fst_cp"]
                else "abstain",
            )
            for i in wanted
        ]
        for a in STATIC
    }
    require(
        len(work["online_rows"]) == 180 * len(ONLINE)
        and {r["arm"] for r in work["online_rows"]} == set(ONLINE),
        "online_panel_support",
    )
    online = {}
    for arm in ONLINE:
        rows = [r for r in work["online_rows"] if r["arm"] == arm]
        lookup = {r["item_id"]: r for r in rows}
        require(
            len(rows) == len(lookup) == 180
            and set(lookup) == set(wanted)
            and all(r["block"] == 8 for r in rows),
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
    for row in work["token_rows"]:
        n = len(row["answer_byte_offsets"])
        require(
            n > 0
            and set(row["arms"]) == set(TOKEN)
            and all(
                len(v["probability"]) == len(v["pvalues"]) == len(v["smoothed_pvalues"]) == n
                and np.isfinite(v["probability"] + v["pvalues"] + v["smoothed_pvalues"]).all()
                and all(
                    0 <= p <= 1 for p in v["probability"] + v["pvalues"] + v["smoothed_pvalues"]
                )
                for v in row["arms"].values()
            ),
            "token_support",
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
        test180_label_open_count=1,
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
    progress("TEST180_single_open_before")
    vault = read(work["label_reference"])
    wanted = {r["item_id"] for r in work["test_rows"]}
    selected = [r for r in vault["rows"] if r["item_id"] in wanted]
    labels = {
        r["item_id"]: dict(
            label=r["label"],
            character_spans=r.get("character_spans", r.get("hallucination_spans", [])),
            severity_tags=r["severity_tags"],
        )
        for r in selected
    }
    require(
        len(selected) == len(labels) == 180
        and set(labels) == wanted
        and all(
            type(v["label"]) is int
            and v["label"] in (0, 1)
            and bool(v["character_spans"]) == bool(v["label"])
            for v in labels.values()
        ),
        "label_support",
    )
    retained = marker.parent / "opened_test_labels.json"
    atomic_json(
        retained, dict(metadata(), labels=labels, evaluator_reference=work["label_reference"])
    )
    work.update(
        opened_labels_reference=reference(retained), opening_receipt_reference=reference(marker)
    )
    progress("TEST180_single_open_after count=1 N=180")
    return labels


def restore_labels(work: Json, value: Json) -> Json:
    """Replay retained annotations without another evaluator read."""
    receipt, retained = [
        read(value[k]) for k in ["opening_receipt_reference", "opened_labels_reference"]
    ]
    require(
        receipt["sources"] == work["source_references"]
        and receipt["test180_label_open_count"] == 1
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
    progress("bootstrap_indices_before")
    y = np.asarray(y)
    require(y.ndim == 1 and set(y) == {0, 1} and draws > 0, "bootstrap_class_support")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    ids = rng.integers(len(y), size=(draws, len(y)))
    bad = np.where(np.ptp(y[ids], axis=1) == 0)[0]
    while len(bad):
        ids[bad] = rng.integers(len(y), size=(len(bad), len(y)))
        bad = bad[np.ptp(y[ids[bad]], axis=1) == 0]
    progress("bootstrap_indices_after")
    return ids


def primary_pass(value: Json) -> bool:
    """Require strict improvement on both primary endpoint intervals."""
    return bool(
        all(value[k]["lower"] > 0 and value[k].get("holm_reject", True) for k in ("auroc", "brier"))
    )


def paired(t: str, c: str, dist: Json, measured: Json, checksum: str) -> Json:
    """Orient gains toward higher AUROC and lower Brier."""
    result: Json = dict(
        treatment=t,
        control=c,
        draws=len(dist[t]["auroc"]),
        seed=BOOTSTRAP_SEED,
        shared_draws_checksum=checksum,
        sampling_unit="independent TEST180 question",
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
    progress("stratum_bootstrap_before")
    if set(y) != {0, 1}:
        progress("stratum_bootstrap_after_unmeasured")
        return dict(sample_size=len(y), measured=False, reason="single_class_or_empty")
    ids = bootstrap_indices(y, DRAWS)
    measured = {a: metrics(p, y, ["abstain"] * len(y)) for a, p in probabilities.items()}
    dist = {a: bootstrap_distribution(p, y, ids) for a, p in probabilities.items()}
    progress("stratum_bootstrap_after")
    return dict(
        sample_size=len(y),
        measured=True,
        arms=measured,
        contrast=paired(PRIMARY, CONTROL, dist, measured, canonical_hash(ids.tolist())),
    )


def certification(work: Json, y: Any, ids: Any, severity: Any) -> tuple[Json, Json, Json]:
    """Audit frozen actions without turning TEST diagnostics into certificates."""
    progress("certification_bootstrap_before")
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
                loss = mask * (severity if lane == "ctrc" else y)
                selected = next((r for r in target["grid"] if r["threshold"] == cut), None)
                cell = dict(
                    mask_summary(mask, y, ids),
                    threshold=cut,
                    calibration_selected_row=selected,
                    calibration_role="CAL180",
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
                    weights = np.diff(np.maximum(np.arange(len(y) + 1) / len(y) - 0.8, 0) / 0.2)
                    tails = np.sort(loss[ids], axis=1) @ weights
                    cell.update(
                        tail_level=policy["ctrc"]["tail_level"],
                        test_upper_tail_cvar=tail_statistic(loss, policy["ctrc"]["tail_level"]),
                        severity_weights=dict(Evident=2.0, Subtle=1.0),
                        test_mean_severity_loss=float(loss.mean()),
                        test_severity_tail_ci95=ci(tails)["ci95"],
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
                        accept=bool(mask[i]),
                        wrong_loss=int(mask[i] * y[i]),
                        severity_loss=float(mask[i] * severity[i]),
                    )
        for lane in ("cfc_pac", "caelum"):
            targets = {"0.1": policy[lane]} if lane == "cfc_pac" else policy[lane]["targets"]
            summaries[lane] = {}
            for alpha, target in targets.items():
                cuts = (
                    [
                        target["groups"][r["answer_length_tertile"]]["threshold"]
                        for r in work["test_rows"]
                    ]
                    if lane == "cfc_pac"
                    else [target["threshold"]] * len(y)
                )
                scores = (
                    p
                    if lane == "cfc_pac"
                    else np.asarray([v["caelum_abstention_score"] for v in values])
                )
                mask = np.asarray(
                    [
                        cut is not None and score <= cut
                        for score, cut in zip(scores, cuts, strict=True)
                    ]
                )
                if alpha == "0.1":
                    require(
                        mask.tolist() == [v["accepts"][lane] for v in values],
                        "conditional_mask_drift",
                    )
                summaries[lane][alpha] = dict(
                    mask_summary(mask, y, ids),
                    calibration_role="CAL180",
                    target_certificate_claimed=False,
                    adaptation=policy[lane]["adaptation"],
                )
                for i, row in enumerate(unit):
                    row["policies"].setdefault(lane, {})[alpha] = dict(
                        accept=bool(mask[i]), wrong_loss=int(mask[i] * y[i])
                    )
        summaries["compcrc"] = {}
        for alpha in ALPHAS:
            target = policy["compcrc"]["targets"][alpha]
            chosen = target["selected_candidate"]
            require(
                canonical_hash(chosen) == target["selected_candidate_sha256"],
                "compcrc_candidate_drift",
            )
            span_scores = np.asarray(
                [max(r["arms"][TOKEN[0]]["probability"]) for r in work["token_rows"]]
            )
            first = (p <= chosen["item_cut"]) & target["certified"]
            second = (
                (p > chosen["item_cut"]) & (span_scores <= chosen["span_cut"]) & target["certified"]
            )
            mask = first | second
            require(
                first.tolist() == target["item_accepts"][420:]
                and second.tolist() == target["span_accepts"][420:]
                and mask.tolist() == target["accepts"][420:],
                "compcrc_route_drift",
            )
            if alpha == "0.1":
                require(
                    mask.tolist() == [v["accepts"]["compcrc"] for v in values], "compcrc_mask_drift"
                )
            summaries["compcrc"][alpha] = dict(
                mask_summary(mask, y, ids),
                calibration_role="Pure-CAL180",
                selected_candidate_sha256=target["selected_candidate_sha256"],
                calibration_stages=target["stages"],
                calibration_certified=target["certified"],
                stage_error_counts=[int((route * y).sum()) for route in (first, second)],
                stage_population_losses=[float((route * y).mean()) for route in (first, second)],
                target_certificate_claimed=False,
            )
            for i, row in enumerate(unit):
                row["policies"].setdefault("compcrc", {})[alpha] = dict(
                    accept=bool(mask[i]),
                    wrong_loss=int(mask[i] * y[i]),
                    stage_losses=[int(route[i] * y[i]) for route in (first, second)],
                )
        judge_errors = (p >= 0.5).astype(int) != y
        for lane in ("score", "scope"):
            summaries[lane] = {}
            for alpha in ALPHAS:
                target = policy[lane]["targets"][alpha]
                if lane == "score":
                    generalized = [v["score_generalized_evalue"] for v in values]
                    require(generalized == policy[lane]["generalized_evalues"][420:], "score_drift")
                    decision = ebh(generalized, float(alpha))
                    require(decision == target["test_ebh"], "score_selection_drift")
                    selected_ids = decision["rejected_indices"]
                    mask = np.isin(np.arange(len(y)), selected_ids)
                    if alpha == "0.1":
                        require(
                            mask.tolist() == [v["score_test_selected"] for v in values],
                            "score_mask_drift",
                        )
                    loss = severity / 2
                else:
                    cut = target["threshold"]
                    mask = np.zeros(len(y), dtype=bool) if cut is None else entropy_scores(p) <= cut
                    require(
                        [v["scope_judge_label"] for v in values] == (p >= 0.5).astype(int).tolist(),
                        "scope_judge_drift",
                    )
                    if alpha == "0.1":
                        require(
                            mask.tolist() == [v["accepts"][lane] for v in values],
                            "scope_mask_drift",
                        )
                    loss = judge_errors.astype(float)
                selected_count = mask[ids].sum(1)
                nonempty = selected_count > 0
                selected_loss = (mask * loss)[ids].sum(1)
                summaries[lane][alpha] = dict(
                    mask_summary(mask, y if lane == "score" else judge_errors, ids),
                    risk_scope="accepted normalized severity loss"
                    if lane == "score"
                    else "accepted binary judge error",
                    accepted_normalized_severity_loss=float(loss[mask].mean())
                    if lane == "score" and mask.any()
                    else None,
                    accepted_loss_ci95=ci(selected_loss[nonempty] / selected_count[nonempty])[
                        "ci95"
                    ]
                    if nonempty.any()
                    else None,
                    calibration_role="CAL180",
                    target_certificate_claimed=False,
                    sampling_assumptions_established=False,
                    frozen_policy_unchanged=True,
                )
                for i, row in enumerate(unit):
                    row["policies"].setdefault(lane, {})[alpha] = dict(
                        accept=bool(mask[i]),
                        wrong_loss=int(mask[i] * y[i]),
                        policy_loss=float(mask[i] * loss[i]),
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
            evalues.tolist() == slice_policy["marginal_evalues"][420:]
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
        "compcrc": "https://arxiv.org/abs/2611.11114",
        "score": "https://arxiv.org/abs/2603.24704",
        "scope": "https://arxiv.org/abs/2602.13110",
        "scrc_i": "https://arxiv.org/abs/2512.12844",
        "ctrc": "https://arxiv.org/abs/2502.20285",
        "severity": "https://arxiv.org/abs/2612.11636",
        "cfc_pac": "https://arxiv.org/abs/2603.27403",
        "caelum": "https://arxiv.org/abs/2611.10738",
        "bbcrc": "https://arxiv.org/abs/2509.21807",
        "bcea": "https://arxiv.org/abs/2606.16667",
        "ecrc_kotte": "https://arxiv.org/abs/2606.29054v3",
        "slice": "https://arxiv.org/abs/2610.13855v2",
    }
    progress("certification_after")
    return (
        dict(
            arms=arms,
            frozen_calibration_policies=work["heads"]["policies"],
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


def localization(work: Json, labels: Json, ids: Any) -> tuple[Json, Json, list[Json]]:
    """Keep dependent tokens together and compare the three sealed span controllers."""
    progress("token_span_and_three_way_Span_FDR_before")
    rows: list[Json] = []
    pooled: Json = {
        a: dict(p=[], y=[], wp=[], wy=[], pv=[], spv=[], ev=[], context=[]) for a in TOKEN
    }
    for i, (row, trace) in enumerate(zip(work["test_rows"], work["token_rows"], strict=True)):
        require(row["item_id"] == trace["item_id"], "token_order_drift")
        truth = token_labels(row, trace, labels[row["item_id"]]["character_spans"]).astype(int)
        cells = {}
        for arm in TOKEN:
            values = trace["arms"][arm]
            null = work["heads"]["token_policies"][arm]["null_context_maxima"]
            windows = values["windows"]
            scores = [w["score"] for w in windows]
            require(
                values["pvalues"] == tail_p(null, values["probability"])
                and [w["pvalue"] for w in windows] == tail_p(null, scores)
                and values["smoothed_pvalues"]
                == smoothed_p(
                    null,
                    values["probability"],
                    [f"{arm}:{row['item_id']}:token:{j}" for j in range(len(truth))],
                )
                and [w["smoothed_pvalue"] for w in windows]
                == smoothed_p(
                    null, scores, [f"{arm}:{row['item_id']}:window:{w['start']}" for w in windows]
                ),
                "token_pvalue_drift",
            )
            require(
                len(windows) == (len(truth) + 7) // 8
                and all(
                    w["start"] == j * 8
                    and w["end"] == min((j + 1) * 8, len(truth))
                    and w["score"] == float(np.mean(values["probability"][w["start"] : w["end"]]))
                    and w["start_byte"] == trace["answer_byte_offsets"][w["start"]][0]
                    and w["end_byte"] == trace["answer_byte_offsets"][w["end"] - 1][1]
                    for j, w in enumerate(windows)
                ),
                "window_drift",
            )
            null_sum = float(np.exp(8 * np.asarray(null)).sum())
            for scores_now, observed in [
                (values["probability"], values["evalues"]),
                (scores, [w["evalue"] for w in windows]),
            ]:
                g = np.exp(8 * np.asarray(scores_now))
                require(
                    np.array_equal((len(null) + 1) * g / (g + null_sum), observed), "evalue_drift"
                )
            wy = [int(truth[w["start"] : w["end"]].any()) for w in windows]
            cells[arm] = token_statistics(values["probability"], truth, windows)
            for key, val in [
                ("p", values["probability"]),
                ("y", truth.tolist()),
                ("wp", scores),
                ("wy", wy),
                ("pv", [w["pvalue"] for w in windows]),
                ("spv", [w["smoothed_pvalue"] for w in windows]),
                ("ev", [w["evalue"] for w in windows]),
                ("context", [i] * len(windows)),
            ]:
                pooled[arm][key].extend(val)
        rows.append(
            dict(item_id=row["item_id"], token_span_metrics=cells, token_truth=truth.tolist())
        )
        if i % 30 == 0:
            progress(f"token_span_contexts_{i}/180")
    checksum = canonical_hash(ids.tolist())
    summary: Json = dict(
        arms={},
        paired_context_contrasts=[],
        bootstrap_draws=len(ids),
        seed=BOOTSTRAP_SEED,
        shared_draws_checksum=checksum,
        sampling_unit="independent context; all tokens together",
        interval_estimand="mean eligible within-context AUROC difference; pooled point AUROC descriptive",
        target_certificate_claimed=False,
    )
    for treatment, control in [(t, c) for t in TOKEN[:2] for c in TOKEN if c != t]:
        for metric in [
            "token_auroc",
            "span_auroc",
            "token_auprc",
            "span_auprc",
            "span_f1",
            "exact_span_f1",
        ]:
            valid = np.asarray(
                [
                    all(
                        isinstance(r["token_span_metrics"][a][metric], (int, float))
                        for a in [treatment, control]
                    )
                    for r in rows
                ],
                dtype=bool,
            )
            diff = np.asarray(
                [
                    r["token_span_metrics"][treatment][metric]
                    - r["token_span_metrics"][control][metric]
                    if v
                    else 0.0
                    for r, v in zip(rows, valid, strict=True)
                ]
            )
            count = valid[ids].sum(1)
            nonempty = count > 0
            summary["paired_context_contrasts"].append(
                dict(
                    treatment=treatment,
                    control=control,
                    metric=metric,
                    eligible_context_count=int(valid.sum()),
                    omitted_context_count=int((~valid).sum()),
                    interval=ci(
                        diff[ids].sum(1)[nonempty] / count[nonempty],
                        float(diff.sum() / valid.sum()),
                    )
                    if valid.any()
                    else None,
                    shared_draws_checksum=checksum,
                )
            )
    fdr: Json = dict(
        arms={},
        controller_names={
            "CiteGuard": ["discrete_bh", "discrete_by"],
            "Smoothed-CT": ["smoothed_bh", "smoothed_by"],
            "Betting e-BH": ["betting_ebh"],
        },
        paired_context_contrasts=[],
        randomization_seed=10112,
        bootstrap_seed=BOOTSTRAP_SEED,
        shared_draws_checksum=checksum,
        bootstrap_draws=len(ids),
        q_grid=[0.1, 0.2],
        target_certificate_claimed=False,
        frozen_predictions_preserved=True,
        citations=[
            "https://arxiv.org/abs/2611.27315",
            "https://arxiv.org/abs/2509.13130",
            "https://arxiv.org/abs/2610.13855",
        ],
        assumptions="Frozen diagnostic adaptations. Context exchangeability is unproved. BH needs independence or PRDS. BY needs valid marginal p-values. e-BH needs valid marginal e-values. Reused references give no anytime guarantee.",
    )
    for arm, values in pooled.items():
        summary["arms"][arm] = dict(
            token_auroc=metrics(values["p"], values["y"], ["abstain"] * len(values["y"]))["auroc"],
            span_auroc=metrics(values["wp"], values["wy"], ["abstain"] * len(values["wy"]))[
                "auroc"
            ],
            mean_span_f1=float(np.mean([r["token_span_metrics"][arm]["span_f1"] for r in rows])),
            token_count=len(values["y"]),
            span_count=len(values["wy"]),
        )
        fdr["arms"][arm] = {}
        policy = work["heads"]["token_policies"][arm]
        require(
            policy["randomization_seed"] == 10112 and policy["score_ordered_uniforms"] is False,
            "smoothing_policy_drift",
        )
        contexts, truth = np.asarray(values["context"]), np.asarray(values["wy"])
        positive = np.bincount(contexts, weights=truth, minlength=180)
        harmonic = float(np.sum(1 / np.arange(1, len(truth) + 1)))
        for q in [0.1, 0.2]:
            cells, arrays = {}, {}
            for name in ["discrete_bh", "discrete_by", "smoothed_bh", "smoothed_by", "betting_ebh"]:
                if name == "betting_ebh":
                    decisions = ebh(values["ev"], q)
                    sealed = policy["betting_ebh"][str(q)]["window_ebh"]
                else:
                    scheme, method = name.split("_")
                    decisions = fdr_decisions(
                        values["pv" if scheme == "discrete" else "spv"],
                        q / (harmonic if method == "by" else 1),
                    )
                    sealed = policy[scheme][str(q)]["window_" + method]
                rejected = decisions["rejected_indices"]
                require(rejected == sealed["rejected_indices"], "fdr_decision_drift")
                count = np.bincount(contexts[rejected], minlength=180)
                false = np.bincount(contexts[rejected], weights=1 - truth[rejected], minlength=180)
                bc, bf = count[ids].sum(1), false[ids].sum(1)
                arrays[name] = dict(
                    fdp=bf / np.maximum(1, bc),
                    recall=(bc - bf) / np.maximum(1, positive[ids].sum(1)),
                    discoveries=bc / 180,
                )
                cells[name] = dict(
                    decisions,
                    q=q,
                    false_discovery_count=int(false.sum()),
                    empirical_fdp=float(false.sum() / max(1, int(count.sum()))),
                    recall=float((count.sum() - false.sum()) / max(1, int(truth.sum()))),
                    empirical_fdp_ci95=ci(arrays[name]["fdp"])["ci95"],
                    recall_ci95=ci(arrays[name]["recall"])["ci95"],
                    target_certificate_claimed=False,
                )
            fdr["arms"][arm][str(q)] = cells
            for treatment, control in [
                ("smoothed_bh", "discrete_bh"),
                ("smoothed_by", "discrete_by"),
                ("betting_ebh", "discrete_bh"),
                ("betting_ebh", "discrete_by"),
                ("betting_ebh", "smoothed_bh"),
                ("betting_ebh", "smoothed_by"),
            ]:
                t, c = arrays[treatment], arrays[control]
                fdr["paired_context_contrasts"].append(
                    dict(
                        arm=arm,
                        q=q,
                        treatment=treatment,
                        control=control,
                        fdp_reduction=ci(
                            c["fdp"] - t["fdp"],
                            cells[control]["empirical_fdp"] - cells[treatment]["empirical_fdp"],
                        ),
                        recall_increment=ci(
                            t["recall"] - c["recall"],
                            cells[treatment]["recall"] - cells[control]["recall"],
                        ),
                        discoveries_per_context_increment=ci(
                            t["discoveries"] - c["discoveries"],
                            (
                                cells[treatment]["rejection_count"]
                                - cells[control]["rejection_count"]
                            )
                            / 180,
                        ),
                        shared_draws_checksum=checksum,
                    )
                )
        progress("three_way_Span_FDR_arm_after " + arm)
    progress("token_span_and_three_way_Span_FDR_after q=0.10/0.20")
    return summary, fdr, rows


def audit(work: Json, labels: Json) -> Json:
    """Reduce every frozen arm on the same roster and paired question draws."""
    progress(f"paired_bootstrap_before_draws={DRAWS}_seed={BOOTSTRAP_SEED}")
    static, online = panels(work)
    roster = work["test_rows"]
    require(set(labels) == {r["item_id"] for r in roster}, "outcome_support")
    y = np.asarray([labels[r["item_id"]]["label"] for r in roster], dtype=int)
    gold = [labels[r["item_id"]] for r in roster]
    severity = severity_weights(gold)
    ids = bootstrap_indices(y, DRAWS)
    checksum = canonical_hash(ids.tolist())
    probabilities, measured, dist, contributions = {}, {}, {}, {}
    for arm, values in dict(static, **online).items():
        p = np.asarray([v["probability"] for v in values])
        probabilities[arm] = p
        measured[arm] = metrics(p, y, [v["decision"] for v in values])
        measured[arm]["accepted_coverage"] = measured[arm]["accepted_count"] / len(y)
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
    pairs = (
        [(PRIMARY, CONTROL)]
        + [(a, CONTROL) for a in STATIC if a not in (PRIMARY, CONTROL)]
        + [("cgm_semantic_energy", "cgm_prob_control")]
    )
    online_pairs = [
        (f"{kind}_from_{source}", f"frozen_from_{source}")
        for source in ("summary", "halueval")
        for kind in ("spline_refit", "kan_cl", "probability")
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
    cert, bcea, policy_units = certification(work, y, ids, severity)
    runtime_groups = {
        "C0": [
            s
            for s in SOURCES
            if s not in ("ragtruth_summary", "ragtruth_data2txt", "codeagent", "wiki", "acl")
        ],
        "C2": ["ragtruth_summary", "ragtruth_data2txt"],
        "C3": ["codeagent", "wiki", "acl"],
    }
    group_metrics, group_dist = {}, {}
    for regime, sources in runtime_groups.items():
        arms = [s + "_localized_transfer" for s in sources]
        group_metrics[regime] = {
            k: float(np.mean([measured[a][k] for a in arms])) for k in ("auroc", "brier")
        }
        group_dist[regime] = {
            k: np.mean([dist[a][k] for a in arms], axis=0) for k in ("auroc", "brier")
        }
    runtime_contrasts = [
        paired(t, c, group_dist, group_metrics, checksum)
        for t, c in (("C0", "C3"), ("C2", "C0"), ("C2", "C3"))
    ]
    runtime_contrast = runtime_contrasts[0]
    tertiles = {}
    for name in ("short", "medium", "long"):
        mask = np.asarray([r["answer_length_tertile"] == name for r in roster])
        tertiles[name] = stratum(y[mask], {a: probabilities[a][mask] for a in (PRIMARY, CONTROL)})
        progress("TRACT_tertile_after_" + name)
    coverage_tertiles = {}
    for name in ("low", "medium", "high"):
        mask = np.asarray([r["retrieval_coverage_tertile"] == name for r in roster])
        coverage_tertiles[name] = stratum(
            y[mask], {a: probabilities[a][mask] for a in (PRIMARY, CONTROL)}
        )
        progress("retrieval_coverage_tertile_after_" + name)
    span_summary, span_fdr, token_units = localization(work, labels, ids)
    strata: Json = {}
    for key in ("source_split", "source_model"):
        strata[key] = {}
        for name in sorted({r[key] for r in roster}):
            mask = np.asarray([r[key] == name for r in roster])
            strata[key][name] = stratum(
                y[mask], {a: probabilities[a][mask] for a in (PRIMARY, CONTROL)}
            )
            progress("stratum_after_" + key + "_" + name)
    severities = {}
    for name in ("Evident", "Subtle"):
        mask = (y == 0) | (severity == (2 if name == "Evident" else 1))
        severities[name] = stratum(y[mask], {a: probabilities[a][mask] for a in (PRIMARY, CONTROL)})
    groups = [
        *tertiles.values(),
        *coverage_tertiles.values(),
        *severities.values(),
        *strata["source_split"].values(),
        *strata["source_model"].values(),
    ]
    secondary = contrasts[1:] + runtime_contrasts + [v["contrast"] for v in groups if v["measured"]]
    holm([contrasts[0], *secondary])
    for contrast in contrasts:
        contrast["result"] = "win" if primary_pass(contrast) else "null"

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
                context_sha256=row["context_sha256"],
                label=int(y[i]),
                source_split=row["source_split"],
                source_model=row["source_model"],
                severity_weight=float(severity[i]),
                severity_tags=labels[row["item_id"]]["severity_tags"],
                token_span_metrics=token_units[i]["token_span_metrics"],
                source_row_id=row["source_row_id"],
                answer_token_count=row["answer_token_count"],
                answer_length_tertile=row["answer_length_tertile"],
                retrieval_coverage=row["retrieval_coverage"],
                retrieval_coverage_tertile=row["retrieval_coverage_tertile"],
                item_metrics={a: units[a] for a in STATIC},
                online_metrics={a: units[a] for a in ONLINE},
                comparisons=comparisons,
            )
        )
    return dict(
        test_item_count=180,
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
        conformal_certification_summary=cert,
        token_span_and_fdr_summary=dict(localization=span_summary, span_fdr=span_fdr),
        token_span_rows=token_units,
        critical_token_attribution_summary=dict(
            treatment="token_critical_attribution",
            citation="https://arxiv.org/abs/2612.12952",
            arm_metrics=span_summary["arms"]["token_critical_attribution"],
            paired_context_contrasts=[
                c
                for c in span_summary["paired_context_contrasts"]
                if c["treatment"] == "token_critical_attribution"
            ],
            counterfactual_effect_measured=False,
            attribution_kind="Frozen local logit and energy proxy",
            target_certificate_claimed=False,
        ),
        rank_gap_attribution_summary=dict(
            treatment=TOKEN[0],
            citation="https://arxiv.org/abs/2612.12950",
            arm_metrics=span_summary["arms"][TOKEN[0]],
            paired_context_contrasts=[
                c for c in span_summary["paired_context_contrasts"] if c["treatment"] == TOKEN[0]
            ],
            counterfactual_effect_measured=False,
            attribution_kind="Frozen rank-gap proxy. No recurrent detector or SHAP fit.",
            target_certificate_claimed=False,
        ),
        bootstrap_tables=dict(
            indices=ids.tolist(),
            arm_distributions={a: {k: v.tolist() for k, v in d.items()} for a, d in dist.items()},
        ),
        severity_evident_vs_subtle_summary=dict(
            strata=severities,
            weights=dict(Evident=2, Subtle=1, faithful=0),
            mixed_tag_rule="Evident takes precedence",
            scope="Source severity proxy; no impact or implausibility annotation from the severity paper",
        ),
        source_split_summary=strata["source_split"],
        source_model_summary=strata["source_model"],
        bcea_three_way_summary=bcea,
        retrieval_coverage_tertile_summary=dict(
            tertiles=coverage_tertiles,
            frozen_train_cuts=work["retrieval_coverage_tertile_cuts"],
            citation="https://arxiv.org/abs/2610.22615",
            score="Lexical answer-word recall in retrieved passages",
            scope="Coverage proxy. No evidence sufficiency labels or retrieval intervention.",
        ),
        tract_tertile_summary=dict(
            tertiles=tertiles,
            frozen_train_cuts=work["length_tertile_cuts"],
            scope="TRACT-style length diagnostic. No causal invariance claim applies.",
        ),
        eighteen_source_transfer_summary=dict(
            source_count=18,
            runtime_prior_groups=runtime_groups,
            runtime_group_metrics=group_metrics,
            c0_vs_c3_contrast=runtime_contrast,
            runtime_group_contrasts=runtime_contrasts,
            group_estimand="Equal-source mean arm AUROC and Brier; no pooled source labels or ensemble",
            target_runtime="Zero-Shift C2: pad1024, n_batch=n_ubatch=512",
            domain_runtime_confounded=True,
            sources=SOURCES,
            zero_shot_heads={a: measured[a] for a in TRANSFERS},
            refitting_performed=False,
        ),
        shifted_self_learning_audit_summary=dict(
            contrasts=contrasts[len(pairs) :],
            pad_lengths=dict(ragtruth_qa=1024, summary=1024, halueval=512),
            scope="Frozen STREAM240 adaptation uses Summary C2 and HaluEval C0 priors. CAL180 and TEST180 never update the learner. Probability controls are sealed. Domain and runtime differ together.",
        ),
        multiplicity=dict(
            method="Holm-Bonferroni",
            alpha=0.05,
            family_size=2 * (1 + len(secondary)),
            p_value_method="One-sided centered paired bootstrap with plus-one correction",
            span_inference="Paired descriptive intervals; no confirmatory span claim",
            primary_gate="Require positive joint intervals and Holm rejection. Secondary tests cannot rescue primary.",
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
                "python/carnot/reporting/ragtruth_summary_decision_audit_10100.py",
                "scripts/experiments/experiment_10100_v850_ragtruth_summary_decision_audit.py",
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
                [
                    "env",
                    "--unset=PYTHONPATH",
                    py,
                    "-I",
                    "-c",
                    'import os,runpy;os.chdir("/tmp");runpy.run_path('
                    + repr(str(ROOT / CLI))
                    + ',run_name="__main__")',
                    "--cold-replay",
                    str(path),
                ],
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


def compact(data: Json, raw: Path) -> Json:
    """Keep small summaries in the primary and bind detailed evidence to hashes."""
    groups = {
        "conformal": ["conformal_certification_summary", "bcea_three_way_summary"],
        "span": [
            "token_span_and_fdr_summary",
            "token_span_rows",
            "critical_token_attribution_summary",
            "rank_gap_attribution_summary",
        ],
        "bootstrap": ["bootstrap_tables"],
        "units": ["rows", "per_unit_rows"],
    }
    out = dict(data)
    refs = {}
    for name, keys in groups.items():
        payload = {k: out.pop(k) for k in keys if k in out}
        path = raw / (name + "_" + canonical_hash(payload).removeprefix("sha256:") + ".json")
        progress("sidecar_write_before_" + name)
        if path.exists():
            require(read(reference(path)) == payload, "sidecar_payload_drift")
        else:
            atomic_json(path, payload)
        refs[name] = reference(path)
        progress("sidecar_write_after_" + name)
    for key in (
        "conformal_certification_summary",
        "token_span_and_fdr_summary",
        "critical_token_attribution_summary",
        "rank_gap_attribution_summary",
    ):
        if key in data:
            out[key] = dict(
                detail_reference=refs["conformal" if key.startswith("conformal") else "span"],
                target_certificate_claimed=False,
                scope="Frozen diagnostic policies. See hashed tables for all arms and intervals.",
            )
    if "rows" in data:
        rows = [
            {
                k: v
                for k, v in r.items()
                if k not in ("item_metrics", "online_metrics", "comparisons", "token_span_metrics")
            }
            | dict(
                item_metrics={a: r["item_metrics"][a] for a in (PRIMARY, CONTROL)},
                comparisons=r["comparisons"][:1],
            )
            for r in data["rows"]
        ]
        for row in rows:
            row["item_metrics"] = {
                a: {k: v for k, v in cell.items() if k not in ("policies", "bcea")}
                for a, cell in row["item_metrics"].items()
            }
        out.update(rows=rows, per_unit_rows=rows)
    out["compact_sidecar_references"] = refs
    return out


def expand(data: Json) -> Json:
    """Authenticate every detailed sidecar before restoring the full reduction."""
    out = dict(data)
    refs = out.pop("compact_sidecar_references")
    for ref in refs.values():
        out.update(read(ref))
    return out


def write_primary(path: Path, value: Json) -> None:
    """Reject bytes at or above the primary cap before publishing the file."""
    size = len((json.dumps(value, indent=2, sort_keys=True) + "\n").encode())
    require(size < 10000000, "primary_json_size")
    atomic_json(path, value)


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
    science = compact(data, Path(work["opening_marker"]).parent / "sidecars")
    return dict(
        science,
        **dict(metadata(date), target_model=work["target_model"]),
        honest_verdict=verdict,
        preregistered_replication_targets=dict(
            combined_rich_auroc_gain=0.0138,
            combined_rich_brier_reduction=0.0075,
            cgm_semantic_energy_auroc_gain=0.0549,
            scope="V849 reference effects. Only QA evidence tests replication.",
        ),
        verdict_class=verdict,
        ragtruth_qa_audit_complete_score=int(complete),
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
        test180_label_open_count=1,
        evaluator_vault_opened=True,
        authentication_monotonic_timestamp_ns=work["authentication_monotonic_ns"],
        label_open_monotonic_timestamp_ns=work["label_open_monotonic_ns"],
        source_references=work["source_references"],
        opening_receipt_reference=work["opening_receipt_reference"],
        opened_labels_reference=work["opened_labels_reference"],
        code_references=[reference(ROOT / p) for p in (*OWNED, TEST, SPEC)],
        science_keys=sorted(science),
        reproducibility_checksum=canonical_hash(data),
        methodology="One sealed TEST180 audit. No fits or threshold changes follow opening. Draw 10000 paired question samples with seed 10104. Artifact seed is 10114. Only positive primary intervals with Holm rejection support positive. Holm-adjusted secondary tests cannot rescue primary. All certificates remain calibration diagnostics.",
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
    restored = expand({k: value[k] for k in value["science_keys"]})
    require(
        canonical_hash(data) == value["reproducibility_checksum"] and data == restored,
        "reduction_drift",
    )
    require(
        compact(data, Path(work["opening_marker"]).parent / "sidecars")
        == {k: value[k] for k in value["science_keys"]},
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
                "ragtruth_qa_audit_complete_score",
                "seals_authenticated_before_label_open",
                "test180_label_open_count",
                "evaluator_vault_opened",
                "authentication_monotonic_timestamp_ns",
                "label_open_monotonic_timestamp_ns",
                "target_model",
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
    parser.add_argument("--date", default="20261212", choices=["20261212"])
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
            progress("retained_TEST180_restored_vault_not_reopened")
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
        write_primary(candidate, build(work, data, checks, coverage, health, args.date, clock))
        checks += artifact_checks(candidate, raw / "artifact_checks")
        require(
            REQUIRED <= {c["name"] for c in checks} and all(c["passed"] for c in checks),
            "artifact_gates_failed",
        )
        finish(clock, "artifact_gates", raw)
        write_primary(candidate, build(work, data, checks, coverage, health, args.date, clock))
        final_checks = artifact_checks(candidate, raw / "final_checks", include_cold=False)
        require(all(c["passed"] for c in final_checks), "qualified_artifact_failed")
        health = health_run(raw / "health")
        finish(clock, "health_run", raw)
        progress("publication_before")
        finish(clock, "publication", raw)
        value = build(work, data, checks, coverage, health, args.date, clock)
        value["final_artifact_checks"] = final_checks
        write_primary(args.output.resolve(), value)
        progress(
            f"FINAL_verdict={value['honest_verdict']}_complete={value['ragtruth_qa_audit_complete_score']}_coverage={coverage['percent_covered']}_output={args.output}"
        )
        return 0
    finally:
        stop.set()
        thread.join()
