"""REQ-ACL-9989: audit frozen ACL decisions after one authenticated annotation read.

The held-out labels cannot choose models or thresholds. Historical aggregate
intervals support descriptive meta-analysis without another model fit.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from coverage import Coverage
import numpy as np
from carnot.reporting.current_work_receipt import canonical_hash, sha256_file
from carnot.reporting.eleven_benchmark_regime_synthesis_9963 import Z95, pooled, random_effects
from carnot.reporting.nlifever_decision_audit_9935 import bootstrap_distribution, mask_summary
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.prospective_decision_audit_9801 import metrics, read, reference, require
from carnot.reporting.readme_decision_audit_9909 import discovery_summary
from carnot.reporting.readme_prospective_energy_9907 import tail_p, token_labels
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9989_v842_acl_decision_audit"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v842_acl_decision_audit_9989.py"
SPEC = "openspec/capabilities/v842-acl-decision-audit-9989/spec.md"
OWNED = ["python/carnot/reporting/acl_decision_audit_9989.py", CLI]
POLICY, SEED, DRAWS = "current_milestone_only_v1", 9980, 10000
PRIMARY, CONTROL = "localized_contrastive_energy", "probability_length_rich"
SOURCES = [
    "mmlupro",
    "nlifever",
    "tool",
    "readme",
    "summ",
    "gsmplus",
    "prmbench",
    "fever",
    "qa",
    "dialogue",
    "general",
]
TRANSFERS = [s + "_localized_transfer" for s in SOURCES] + ["readme_combined_transfer"]
STATIC = [
    PRIMARY,
    CONTROL,
    "cgm_semantic_energy",
    "cgm_prob_control",
    "touckan_energy",
    "kan_tsl_energy",
    "svgp_kan_energy",
    "combined_rich",
    "legacy_raw_energy",
    "length_only",
    *TRANSFERS,
]
ONLINE = [
    "frozen_summ_prior",
    "frozen_readme_prior",
    "adaptive_localized_energy",
    "adaptive_readme_warm_localized_energy",
    "adaptive_probability_length_rich",
    "adaptive_readme_probability_length_rich",
    "adaptive_kan_cl_refit",
    "adaptive_readme_kan_cl_refit",
]
TOKEN = ["token_contrastive_energy", "token_prob_entropy", "token_combined"]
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
    "results/experiment_9980_v842_acl_cohort_authority.json": "sha256:c6db9adff9d610e544fb20891fd3cc6cb377acd26e90e9408169bd93a8cc757f",
    "results/experiment_9986_v842_acl_admission.json": "sha256:2cbbe0dd247f69c4e54b2d25bb5288756e3da3856971e3731c177b3b9d1f4f8c",
    "results/experiment_9987_v842_acl_prospective_energy.json": "sha256:4f34c1c2d5b5c4301df05375116a396083ac6e3307ad2287fd9795128ef230f4",
    "results/experiment_9988_v842_acl_shifted_self_learning.json": "sha256:c7af55d71bc419c2171a1f0d9e4919423b74ccb1670167cf9e940b875fb4f8c2",
    "results/experiment_9963_v840_eleven_benchmark_regime_synthesis.json": "sha256:a4aa3797d6fa32e905db918ac2f3cb1bc8f5be6ffb610348944ab240030e88fc",
}
LABEL_PIN = "sha256:c40eaa96a5653ac17739cbbc24a5aae6474c166559b673dea560d8fec039accd"
TARGET_MODEL = dict(
    hf_id="unsloth/Qwen3.8-27B-GGUF",
    quantization="Q4_K_M",
    sha256="sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169",
    role="authenticated_cached_upstream_provenance",
    inference_invoked=False,
    inference_weights_loaded=False,
)


def progress(message: str) -> None:
    """Flush each boundary so long numerical and subprocess work stays visible."""
    print("[exp9989] " + message, flush=True)


def metadata(date: str = "20261208") -> Json:
    """Pin audit identity and declare cached inference provenance explicitly."""
    return dict(
        experiment_id=9989,
        task_id="exp9989-acl-decision-audit",
        milestone="2026.12.842",
        gate_policy=POLICY,
        run_date=date,
        target_model=deepcopy(TARGET_MODEL),
        MODEL_SPECS=[],
        inference_substrate_class="no_model_load",
        inference_substrate="no_model_load_v842_acl_audit",
        verifier_is_oracle=False,
        generated_tokens=0,
        random_seed=SEED,
    )


def write_json(path: Path, value: Json) -> None:
    """Replace only task-owned JSON after encoding complete finite bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    os.fsync(descriptor)
    os.close(descriptor)


def authenticate(root: Path) -> Json:
    """Validate both producers and every consumed public payload with labels closed."""
    progress("authentication_before labels_and_spans_closed")
    refs: Json = {}
    cache: Json = {}

    def load(ref: Json) -> Json:
        require("evaluator_vault" not in ref["path"], "evaluator_in_authentication")
        if ref["path"] not in cache:
            cache[ref["path"]] = read(ref)
            refs[ref["path"]] = ref
        require(refs[ref["path"]] == ref, "conflicting_reference")
        return dict(cache[ref["path"]])

    top = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    cohort, admission, static, online, synthesis = [load(r) for r in top]
    for obj, number, score in zip(
        [cohort, admission, static, online],
        [9980, 9986, 9987, 9988],
        [
            "acl_cohort_authority_ready_score",
            "acl_admission_ready_score",
            "acl_static_predictions_ready_score",
            "acl_online_predictions_ready_score",
        ],
        strict=True,
    ):
        require(
            type(obj["experiment_id"]) is int
            and obj["experiment_id"] == number
            and obj["milestone"] == "2026.12.842"
            and obj[score] == 1,
            "upstream_identity",
        )
    require(
        cohort["evaluator_vault_unopened"]
        and admission["label_access_count"] == 0
        and static["test300_label_access_count"] == static["test300_span_access_count"] == 0
        and static["test300_labels_accessed"] is False
        and static["cal240_touched_before_pure_cert"] is False
        and online["label_access_audit"]["TEST300"] == online["label_access_audit"]["CAL240"] == 0,
        "producer_exposure",
    )
    require(cohort["evaluator_vault_reference"]["sha256"] == LABEL_PIN, "evaluator_reference")
    role = load(cohort["role_seal_reference"])
    require(
        role["public_roster_reference"] == cohort["public_roster_reference"]
        and role["seed"] == SEED
        and role["roles_sealed_timestamp_ns"]
        == cohort["roles_sealed_timestamp_ns"]
        < cohort["label_materialization_timestamp_ns"],
        "role_seal_order",
    )
    roster = load(cohort["public_roster_reference"])["rows"]
    require(
        len(roster)
        == len({r["item_id"] for r in roster})
        == len({r["context_sha256"] for r in roster})
        == 840
        and [r["static_role"] for r in roster]
        == ["TRAIN300"] * 300 + ["CAL240"] * 240 + ["TEST300"] * 300,
        "roster_support",
    )
    ss = load(static["prediction_seal_reference"])
    full, tokens, heads, token_heads, loc = [
        load(static[k])
        for k in [
            "full_prediction_reference",
            "token_prediction_reference",
            "fitted_heads_reference",
            "token_heads_reference",
            "localization_audit_reference",
        ]
    ]
    require(
        all(
            ss[k] == static[k]
            for k in [
                "full_prediction_reference",
                "token_prediction_reference",
                "fitted_heads_reference",
                "token_heads_reference",
                "localization_audit_reference",
            ]
        )
        and ss["item_payload_sha256"] == canonical_hash(full["rows"])
        and ss["token_payload_sha256"] == canonical_hash(tokens["rows"])
        and ss["full_item_count"] == len(full["rows"]) == len(tokens["rows"]) == 840
        and ss["predictions_per_item"] == 22
        and ss["test300_label_access_count"] == ss["test300_span_access_count"] == 0,
        "static_seal",
    )
    require(
        heads["frozen_parameters_sha256"]
        == canonical_hash(
            dict(heads=heads["heads"], token_heads=token_heads["heads"], choices=heads["choices"])
        )
        and full["fitted_heads_reference"] == static["fitted_heads_reference"]
        and tokens["token_heads_reference"] == static["token_heads_reference"],
        "frozen_heads",
    )
    require(
        ss["source_references"] == static["source_references"]
        and ss["source_references"]["authority"] == top[0]
        and ss["source_references"]["admission"] == top[1],
        "producer_links",
    )
    for panel in [full["rows"], tokens["rows"], loc["rows"]]:
        require(
            [(r["item_id"], r["static_role"]) for r in panel]
            == [(r["item_id"], r["static_role"]) for r in roster],
            "roster_alignment",
        )
    wanted = {r["item_id"] for r in roster[540:]}
    require(
        all(
            not wanted.intersection(e.get("label_item_ids", []))
            for obj in [ss, static]
            for e in obj["access_audit"]
        ),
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
        and op["label_access_roles"] == ["TRAIN300"],
        "online_seal",
    )
    for obj in [admission, static, online]:
        source_refs = obj["source_references"]
        for ref in source_refs.values() if isinstance(source_refs, dict) else source_refs:
            # Authenticate consumed JSON authority, not raw annotation parquet or large traces.
            if ref["path"].endswith(".json"):
                require(sha256_file(Path(ref["path"])) == ref["sha256"], "source_hash")
                refs[ref["path"]] = ref
    for ref in [osr["heads_reference"], osr["work_reference"], *osr["checkpoint_references"]]:
        require(sha256_file(Path(ref["path"])) == ref["sha256"], "checkpoint_hash")
        refs[ref["path"]] = ref
    cuts = static["length_tertile_cuts"]
    test = [
        dict(
            r,
            answer_length_tertile="short"
            if r["answer_token_count"] < cuts[0]
            else "medium"
            if r["answer_token_count"] < cuts[1]
            else "long",
        )
        for r in roster[540:]
    ]
    work = dict(
        test_rows=test,
        static_rows=full["rows"][540:],
        token_rows=tokens["rows"][540:],
        localization_rows=loc["rows"][540:],
        online_rows=[r for r in op["rows"] if r["role"] == "TEST300"],
        heads=heads,
        token_heads=token_heads,
        synthesis=synthesis,
        source_references=list(refs.values()),
        label_reference=cohort["evaluator_vault_reference"],
        seals_authenticated=True,
        labels_opened=False,
        opening_marker=str(root / "results/raw" / NAME / "one_shot_opening.json"),
        target_model=dict(
            static["target_model"], inference_invoked=False, inference_weights_loaded=False
        ),
    )
    panels(work)
    work["authentication_monotonic_ns"] = time.monotonic_ns()
    progress("authentication_after static_token_online_seals_valid")
    return work


def panels(work: Json) -> tuple[Json, Json]:
    """Align every frozen arm to exactly the same independent-context roster."""
    wanted = [r["item_id"] for r in work["test_rows"]]
    lookups = {}
    for key in ["static_rows", "token_rows", "localization_rows"]:
        lookup = {r["item_id"]: r for r in work[key]}
        require(
            len(work[key]) == len(lookup) == len(set(wanted)) == 300 and set(lookup) == set(wanted),
            "panel_support",
        )
        lookups[key] = lookup
    static = {
        a: [dict(lookups["static_rows"][i]["arms"][a], decision="abstain") for i in wanted]
        for a in STATIC
    }
    require(all(set(r["arms"]) == set(STATIC) for r in work["static_rows"]), "static_arm_support")
    require(
        len(work["online_rows"]) == 2400 and {r["arm"] for r in work["online_rows"]} == set(ONLINE),
        "online_panel_support",
    )
    online = {}
    for arm in ONLINE:
        rows = [r for r in work["online_rows"] if r["arm"] == arm]
        lookup = {r["item_id"]: r for r in rows}
        require(
            len(rows) == len(lookup) == 300
            and set(lookup) == set(wanted)
            and all(r["block"] == 10 for r in rows),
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
                len(v["probability"]) == len(v["pvalues"]) == n
                and np.isfinite(v["probability"] + v["pvalues"]).all()
                and all(0 <= p <= 1 for p in v["probability"] + v["pvalues"])
                for v in row["arms"].values()
            ),
            "token_support",
        )
    return static, online


def open_labels(work: Json) -> Json:
    """Persist an exclusive receipt before the only evaluator byte read."""
    require(work["seals_authenticated"] is True, "seal_authentication_required")
    marker = Path(work["opening_marker"])
    require(not work["labels_opened"] and not marker.exists(), "labels_already_opened")
    marker.parent.mkdir(parents=True, exist_ok=True)
    opened = time.monotonic_ns()
    require(work["authentication_monotonic_ns"] < opened, "opening_order")
    receipt = dict(
        metadata(),
        target_model=work["target_model"],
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
    progress("one_shot_TEST300_item_and_span_open_before")
    vault = read(work["label_reference"])
    labels = {r["item_id"]: {k: v for k, v in r.items() if k != "item_id"} for r in vault["rows"]}
    require(
        len(vault["rows"]) == len(labels) == 300
        and set(labels) == {r["item_id"] for r in work["test_rows"]}
        and all(
            type(v["label"]) is int
            and v["label"] in (0, 1)
            and bool(v["character_spans"]) == bool(v["label"])
            for v in labels.values()
        ),
        "label_support",
    )
    retained = marker.parent / "opened_test_labels.json"
    write_json(
        retained,
        dict(
            metadata(),
            target_model=work["target_model"],
            labels=labels,
            evaluator_reference=work["label_reference"],
        ),
    )
    work.update(
        opened_labels_reference=reference(retained), opening_receipt_reference=reference(marker)
    )
    progress("one_shot_TEST300_item_and_span_open_after count=1")
    return labels


def restore_labels(work: Json, value: Json) -> Json:
    """Recover authenticated retained annotations without evaluator IO."""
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
    """Use the preregistered shared RNG stream and redraw undefined AUROC panels."""
    y = np.asarray(y)
    require(y.ndim == 1 and set(y) == {0, 1} and draws > 0, "bootstrap_class_support")
    rng = np.random.default_rng(SEED)
    ids = rng.integers(len(y), size=(draws, len(y)))
    bad = np.where(np.ptp(y[ids], axis=1) == 0)[0]
    while len(bad):
        ids[bad] = rng.integers(len(y), size=(len(bad), len(y)))
        bad = bad[np.ptp(y[ids[bad]], axis=1) == 0]
    return ids


def interval_result(value: Json) -> str:
    """A zero-crossing interval remains null; it cannot establish equivalence."""
    return "win" if value["lower"] > 0 else "loss" if value["upper"] < 0 else "null"


def primary_pass(value: Json) -> bool:
    """Only strict improvement on both primary endpoint intervals passes."""
    return bool(all(value[k]["lower"] > 0 for k in ["auroc", "brier"]))


def paired(t: str, c: str, dist: Json, measured: Json, checksum: str) -> Json:
    """Orient paired differences toward higher AUROC and lower Brier."""
    out: Json = dict(
        treatment=t,
        control=c,
        draws=len(dist[t]["auroc"]),
        seed=SEED,
        replacement=True,
        sampling_unit="independent TEST300 context",
        quantile_method="linear",
        direction="positive favors treatment",
        shared_draws_checksum=checksum,
    )
    for key in ["auroc", "brier"]:
        sign = 1 if key == "auroc" else -1
        lo, hi = np.quantile(sign * (dist[t][key] - dist[c][key]), [0.025, 0.975])
        out[key] = dict(
            point=sign * (measured[t][key] - measured[c][key]),
            lower=float(lo),
            upper=float(hi),
            ci95=[float(lo), float(hi)],
        )
        out[key]["result"] = interval_result(out[key])
    out["result"] = (
        "win"
        if primary_pass(out)
        else "loss"
        if any(out[k]["result"] == "loss" for k in ["auroc", "brier"])
        else "null"
    )
    return out


def spans(mask: Any) -> list[tuple[int, int]]:
    """Map a binary token mask to maximal half-open contiguous spans."""
    edges = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(int))
    return list(
        zip(np.where(edges == 1)[0].tolist(), np.where(edges == -1)[0].tolist(), strict=True)
    )


def average_precision(p: Any, y: Any) -> float | None:
    """Group equal scores so average precision does not depend on token order."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=int)
    n = int(y.sum())
    order = np.argsort(-p, kind="stable")
    ends = np.r_[np.where(np.diff(p[order]) != 0)[0], len(p) - 1]
    hits = np.cumsum(y[order])[ends]
    return float(np.sum(np.diff(np.r_[0, hits]) * hits / (ends + 1)) / n) if n else None


def token_statistics(p: Any, y: Any, windows: list[Json]) -> Json:
    """Score frozen token decisions and span windows without held-out tuning."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=int)
    n = int(y.sum())
    wy = np.asarray([int(y[w["start"] : w["end"]].any()) for w in windows])
    wp = [w["score"] for w in windows]
    selected = np.zeros(len(y), dtype=bool)
    for w in windows:
        selected[w["start"] : w["end"]] = w["score"] >= 0.5
    predicted, gold = set(spans(p >= 0.5)), set(spans(y))
    return dict(
        token_auroc=metrics(p, y, ["abstain"] * len(y))["auroc"],
        token_auprc=average_precision(p, y),
        span_auroc=metrics(wp, wy, ["abstain"] * len(wy))["auroc"],
        span_auprc=average_precision(wp, wy),
        span_f1=2 * int(y[selected].sum()) / max(1, int(selected.sum()) + n),
        exact_span_f1=2 * len(predicted & gold) / max(1, len(predicted) + len(gold)),
        positive_token_count=n,
        token_count=len(y),
    )


def localization(work: Json, labels: Json) -> tuple[Json, list[Json], Json]:
    """Retain all contexts together and distinguish lexical matches from evidence."""
    traces = {r["item_id"]: r for r in work["token_rows"]}
    diagnostic = {r["item_id"]: r for r in work["localization_rows"]}
    rows: list[Json] = []
    all_y: list[int] = []
    pooled: Json = {a: dict(p=[], wy=[], wp=[], pv=[]) for a in TOKEN}
    for i, row in enumerate(work["test_rows"]):
        item = row["item_id"]
        trace, diag = traces[item], diagnostic[item]
        truth = token_labels(row, trace, labels[item]["character_spans"]).astype(int)
        all_y.extend(truth.tolist())
        cells = {}
        for arm in TOKEN:
            values = trace["arms"][arm]
            null = work["token_heads"]["policies"][arm]["null_context_maxima"]
            require(values["pvalues"] == tail_p(null, values["probability"]), "token_pvalue_drift")
            windows = values["windows"]
            require(
                all(
                    w["start"] == j * 8
                    and w["end"] == min((j + 1) * 8, len(truth))
                    and w["score"] == float(np.mean(values["probability"][w["start"] : w["end"]]))
                    for j, w in enumerate(windows)
                )
                and [w["pvalue"] for w in windows] == tail_p(null, [w["score"] for w in windows]),
                "window_drift",
            )
            cells[arm] = token_statistics(values["probability"], truth, windows)
            wy = [int(truth[w["start"] : w["end"]].any()) for w in windows]
            cells[arm]["citeguard_span_fdr"] = {
                str(q): discovery_summary([w["pvalue"] for w in windows], wy, q) for q in [0.1, 0.2]
            }
            for key, values_list in [
                ("p", values["probability"]),
                ("wy", wy),
                ("wp", [w["score"] for w in windows]),
                ("pv", [w["pvalue"] for w in windows]),
            ]:
                pooled[arm][key].extend(values_list)
        alignment_p = 1 - np.asarray(diag["input_conditional_predictability_t"])
        length = len(truth)
        require(
            all(
                len(diag[k]) == length
                for k in [
                    "evidence_context_byte_matches",
                    "evidence_token_positions",
                    "prefix_energy_drift_t",
                    "prefix_probability_drift_t",
                ]
            ),
            "diagnostic_support",
        )
        diagnostics = dict(
            input_alignment=token_statistics(
                alignment_p,
                truth,
                [
                    dict(
                        start=j, end=min(j + 8, length), score=float(alignment_p[j : j + 8].mean())
                    )
                    for j in range(0, length, 8)
                ],
            ),
            lexical_context_match_fraction=float(
                np.mean([v is not None for v in diag["evidence_context_byte_matches"]])
            ),
            prefix_energy_final_drift=diag["prefix_energy_drift_t"][-1],
            prefix_energy_max_abs_drift=float(np.max(np.abs(diag["prefix_energy_drift_t"]))),
            prefix_probability_final_drift=diag["prefix_probability_drift_t"][-1],
        )
        rows.append(
            dict(
                item_id=item,
                token_span_metrics=cells,
                literature_diagnostics=diagnostics,
                token_truth=truth.tolist(),
            )
        )
        if i % 50 == 0:
            progress(f"token_span_contexts {i}/300")
    summary: Json = dict(
        arms={},
        paired_context_contrasts={},
        sampling_unit="independent context; all answer tokens retained together",
        bootstrap_draws=DRAWS,
        seed=SEED,
        target_certificate_claimed=False,
        span_definition="fixed nonoverlapping 8-token windows; positive iff any gold overlap",
        span_f1_definition="coverage F1 at frozen mean probability >=0.5; exact_span_f1 matches maximal contiguous token spans at token probability >=0.5",
        auprc_definition="average precision, tied scores grouped",
        assumptions="Selected-cohort exchangeability unestablished; BH needs independence/PRDS; BY sensitivity does not establish exchangeability",
    )
    ix = np.random.default_rng(SEED).integers(300, size=(DRAWS, 300))
    for metric in [
        "token_auroc",
        "token_auprc",
        "span_auroc",
        "span_auprc",
        "span_f1",
        "exact_span_f1",
    ]:
        valid = np.asarray(
            [
                all(isinstance(r["token_span_metrics"][a][metric], (int, float)) for a in TOKEN[:2])
                for r in rows
            ],
            dtype=bool,
        )
        diff = np.asarray(
            [
                r["token_span_metrics"][TOKEN[0]][metric]
                - r["token_span_metrics"][TOKEN[1]][metric]
                if v
                else 0.0
                for r, v in zip(rows, valid, strict=True)
            ]
        )
        counts = valid[ix].sum(1)
        estimates = diff[ix].sum(1)[counts > 0] / counts[counts > 0]
        bounds = np.quantile(estimates, [0.025, 0.975]).tolist() if len(estimates) else [None, None]
        summary["paired_context_contrasts"][metric] = dict(
            point=float(diff.sum() / valid.sum()) if valid.any() else None,
            ci95=bounds,
            eligible_context_count=int(valid.sum()),
            single_class_or_no_positive_omissions=int((~valid).sum()),
            empty_draws=int((counts == 0).sum()),
            shared_draws_checksum=canonical_hash(ix.tolist()),
        )
    for arm, values in pooled.items():
        p = values["p"]
        stats = token_statistics(p, all_y, [dict(start=0, end=len(p), score=float(np.mean(p)))])
        summary["arms"][arm] = dict(
            pooled_token_auroc=stats["token_auroc"],
            pooled_token_auprc=stats["token_auprc"],
            pooled_span_auprc=average_precision(values["wp"], values["wy"]),
            pooled_span_auroc=metrics(values["wp"], values["wy"], ["abstain"] * len(values["wy"]))[
                "auroc"
            ],
            citeguard_span_fdr={
                str(q): dict(
                    bh=discovery_summary(values["pv"], values["wy"], q),
                    by=discovery_summary(
                        values["pv"],
                        values["wy"],
                        q / float(np.sum(1 / np.arange(1, len(values["pv"]) + 1))),
                    ),
                )
                for q in [0.1, 0.2]
            },
            mean_span_f1=float(np.mean([r["token_span_metrics"][arm]["span_f1"] for r in rows])),
        )
    literature = dict(
        Yamada_Arase=dict(
            citation="https://arxiv.org/abs/2608.15804",
            full_method_reproduced=False,
            scope="sealed conditional predictability and lexical byte/token matches; no masked encoder or gold evidence alignments",
        ),
        GURI=dict(
            citation="https://arxiv.org/abs/2610.19996",
            full_method_reproduced=False,
            scope="fixed +/-0.01 score perturbation stability; no candidate-token vector identifiers",
        ),
        SHARS=dict(
            citation="https://arxiv.org/abs/2606.03628",
            full_method_reproduced=False,
            scope="sealed cumulative prefix drift; no rejection sampling or regeneration",
        ),
    )
    progress("token_span_audit_after")
    return summary, rows, literature


def certification(work: Json, y: Any, ids: Any) -> Json:
    """Apply CAL-selected policies unchanged and report held-out outcomes separately."""
    static, _ = panels(work)
    out: Json = {
        f"pure_cal240_{k}_test300": dict(arms={}, target_certificate_claimed=False)
        for k in ["primary_first_fst_cp", "hgcrc", "dscp", "csa", "clift", "eclosure"]
    }
    out["multialpha_monotonicity_test300"] = dict(arms={}, diagnostic_only=True)
    for arm, values in static.items():
        p = np.asarray([v["probability"] for v in values])
        policy = work["heads"]["policies"][arm]

        def summary(cut: Any) -> Json:
            return mask_summary(np.zeros(len(y), dtype=bool) if cut is None else p <= cut, y, ids)

        fst: Json = {}
        for method, destination in [("fst_cp", fst), ("eclosure", {})]:
            for alpha, cell in policy[method]["targets"].items():
                destination[alpha] = dict(
                    summary(cell["threshold"]),
                    threshold=cell["threshold"],
                    calibration_certified=cell["certified"],
                    sealed_calibration={k: v for k, v in cell.items() if k != "states"},
                )
                if method == "fst_cp":
                    require(
                        [v["fst_cp_accept"][alpha] for v in values]
                        == (
                            np.zeros(len(y), dtype=bool)
                            if cell["threshold"] is None
                            else p <= cell["threshold"]
                        ).tolist(),
                        "fst_mask_drift",
                    )
            out[f"pure_cal240_{'primary_first_fst_cp' if method == 'fst_cp' else method}_test300"][
                "arms"
            ][arm] = destination
        masks = [
            np.asarray([v["fst_cp_accept"][alpha] for v in values])
            for alpha in ["0.1", "0.2", "0.4"]
        ]
        violations = [int(np.sum(a & ~b)) for a, b in zip(masks, masks[1:])]
        out["multialpha_monotonicity_test300"]["arms"][arm] = dict(
            alphas=[0.1, 0.2, 0.4],
            accepted_counts=[int(m.sum()) for m in masks],
            pair_violation_counts=violations,
            passed=sum(violations) == 0,
            sealed_all840=policy["multialpha"],
        )
        hg = policy["hgcrc"]
        hgmask = np.asarray(
            [
                hg["groups"][r["answer_length_tertile"]]["threshold"] is not None
                and v["probability"] <= hg["groups"][r["answer_length_tertile"]]["threshold"]
                for r, v in zip(work["test_rows"], values, strict=True)
            ]
        )
        out["pure_cal240_hgcrc_test300"]["arms"][arm] = dict(
            mask_summary(hgmask, y, ids),
            groups={
                g: dict(
                    mask_summary(
                        hgmask,
                        y,
                        ids,
                        np.asarray([r["answer_length_tertile"] == g for r in work["test_rows"]]),
                    ),
                    sealed_calibration=cell,
                )
                for g, cell in hg["groups"].items()
            },
            assumptions=hg["assumptions"],
            diagnostic_only=True,
        )
        ds = policy["dscp"]
        sets = ds["prediction_sets"][540:]
        require(len(sets) == 300 and all(set(s) <= {0, 1} for s in sets), "dscp_support")
        covered = np.asarray([int(label) in s for label, s in zip(y, sets, strict=True)])
        out["pure_cal240_dscp_test300"]["arms"][arm] = dict(
            set_coverage=float(covered.mean()),
            set_coverage_ci95=np.quantile(covered[ids].mean(1), [0.025, 0.975]).tolist(),
            prediction_sets=sets,
            mean_set_size=float(np.mean([len(s) for s in sets])),
            effective_calibration_sizes=ds["effective_calibration_sizes"][540:],
            assumptions=ds["assumptions"],
            target_certificate_claimed=False,
        )
        csa = policy["csa"]
        cuts = [v["threshold"] for v in csa["grid"] if v["crossed"]]
        cut = max(cuts) if cuts else None
        out["pure_cal240_csa_test300"]["arms"][arm] = dict(
            summary(cut),
            threshold=cut,
            calibration_crossed=bool(cuts),
            assumptions=csa["assumptions"],
            diagnostic_only=True,
            sealed_grid=[
                dict(
                    threshold=c["threshold"],
                    calibration_crossed=c["crossed"],
                    final_evalue=c["eprocess"][-1],
                    test300=summary(c["threshold"]),
                )
                for c in csa["grid"]
            ],
        )
        bank = []
        for signal in policy["clift"]["bank"]:
            chosen, polarity = signal["chosen"], signal["polarity"]
            mask = (
                np.zeros(len(y), dtype=bool)
                if chosen is None
                else p <= chosen["threshold"]
                if polarity == 1
                else p >= chosen["threshold"]
            )
            bank.append(
                dict(
                    polarity=polarity,
                    signed_trust_weight=signal["signed_trust_weight"],
                    sealed_calibration=chosen,
                    test300=mask_summary(mask, y if polarity == 1 else 1 - y, ids),
                )
            )
        out["pure_cal240_clift_test300"]["arms"][arm] = dict(
            bank=bank, assumptions=policy["clift"]["assumptions"], diagnostic_only=True
        )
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
        delta_primary=0.05,
        n_min=29,
        certification_score_basis="CAL240 only; TEST errors cannot change calibration certification",
        sampling_assumptions_established=False,
    )
    out["pure_cal240_eclosure_test300"].update(
        scope="marginal expected wrong-submission loss", conditional_accepted_risk_certificate=False
    )
    return out


def meta_update(work: Json, data: Json) -> Json:
    """Append ACL to the immutable eleven-benchmark summary with zero refitting."""
    source = work["synthesis"]
    require(
        source["experiment_id"] == 9963
        and source["benchmark_count"] == 11
        and source["total_sealed_test_items"] == 3200,
        "meta_source_identity",
    )
    prior = deepcopy(source["rows"])
    fair = next(
        c
        for c in data["paired_bootstrap_contrasts"]
        if c["treatment"] == PRIMARY and c["control"] == CONTROL
    )
    acl = dict(
        benchmark="acl",
        dataset="lettucedetect-acl",
        regime="grounded long-form synthesis",
        sample_size=300,
        source_experiment_id=9989,
        paired_bootstrap_contrast=deepcopy(fair),
    )
    rows = [*prior, acl]
    grounded = [r for r in rows if r["regime"] == "grounded long-form synthesis"]
    require(
        len(rows) == 12
        and sum(r["sample_size"] for r in rows) == 3500
        and [r["benchmark"] for r in grounded] == ["dialogue", "summ", "acl"],
        "meta_roster",
    )

    def loo(pool: list[Json]) -> Json:
        return {
            r["benchmark"]: pooled([v for v in pool if v["benchmark"] != r["benchmark"]])
            for r in pool
        }

    result = dict(
        source_reference=next(
            r
            for r in work["source_references"]
            if Path(r["path"]).name == "experiment_9963_v840_eleven_benchmark_regime_synthesis.json"
        ),
        benchmark_count=12,
        total_sealed_test_items=3500,
        pooled_random_effects=pooled(rows),
        leave_one_benchmark_out=loo(rows),
        grounded_long_form_synthesis=dict(
            benchmark_count=3,
            total_sealed_test_items=900,
            benchmarks=[r["benchmark"] for r in grounded],
            previous_k2=pooled(grounded[:2]),
            pooled_random_effects=pooled(grounded),
            leave_one_benchmark_out=loo(grounded),
        ),
        rows=rows,
        refitting_performed=False,
        methodology="DerSimonian-Laird; within variance=(paired percentile CI width/(2*1.959963984540054))^2; intervals approximate, related domains may be dependent; no new upstream label access",
    )
    progress("twelve_benchmark_Mycelium_meta_update_after k=12 N=3500 long_form_k=3")
    return result


def audit(work: Json, labels: Json, clock: Json | None = None, raw: Path | None = None) -> Json:
    """Reduce every preregistered endpoint from the sole retained annotation set."""
    progress("item_bootstrap_before")
    static, online = panels(work)
    roster = work["test_rows"]
    require(set(labels) == {r["item_id"] for r in roster}, "outcome_support")
    y = np.asarray([labels[r["item_id"]]["label"] for r in roster], dtype=int)
    ids = bootstrap_indices(y, DRAWS)
    checksum = canonical_hash(ids.tolist())
    probabilities: Json = {}
    measured: Json = {}
    dist: Json = {}
    for arm, values in dict(static, **online).items():
        p = np.asarray([v["probability"] for v in values])
        probabilities[arm] = p
        measured[arm] = metrics(p, y, [v["decision"] for v in values])
        dist[arm] = bootstrap_distribution(p, y, ids)
        measured[arm].update(
            {
                key + "_ci95": np.quantile(dist[arm][key], [0.025, 0.975]).tolist()
                for key in ["auroc", "brier"]
            }
        )
        progress("item_bootstrap_arm_after " + arm)
    contrasts = [paired(a, CONTROL, dist, measured, checksum) for a in STATIC if a != CONTROL]
    cgm = paired("cgm_semantic_energy", "cgm_prob_control", dist, measured, checksum)
    touckan = paired("touckan_energy", "kan_tsl_energy", dist, measured, checksum)
    transfer = paired(
        "summ_localized_transfer", "readme_localized_transfer", dist, measured, checksum
    )
    pairs = [
        (
            a,
            "adaptive_readme_probability_length_rich"
            if "readme" in a
            else "adaptive_probability_length_rich",
        )
        for a in ONLINE
        if "probability_length" not in a
    ]
    pairs += [(a, f) for a in ONLINE if a.startswith("adaptive_") for f in ONLINE[:2]]
    pairs += [
        ("adaptive_localized_energy", "adaptive_readme_warm_localized_energy"),
        ("adaptive_probability_length_rich", "adaptive_readme_probability_length_rich"),
        ("adaptive_kan_cl_refit", "adaptive_readme_kan_cl_refit"),
    ]
    online_contrasts = [paired(t, c, dist, measured, checksum) for t, c in pairs]

    def subgroup(mask: Any) -> Json:
        yy = y[mask]
        dd = bootstrap_indices(yy, DRAWS)
        mm = {
            a: metrics(probabilities[a][mask], yy, ["abstain"] * len(yy))
            for a in [PRIMARY, CONTROL]
        }
        bb = {a: bootstrap_distribution(probabilities[a][mask], yy, dd) for a in mm}
        return dict(
            sample_size=len(yy),
            arms=mm,
            primary_contrast=paired(PRIMARY, CONTROL, bb, mm, canonical_hash(dd.tolist())),
            diagnostic_only=True,
        )

    splits: Json = {
        "official_test": subgroup(np.asarray([r["source_split"] == "test" for r in roster])),
        "disjoint": subgroup(np.asarray([r["source_split"] != "test" for r in roster])),
    }
    splits["requested_counts"] = [78, 222]
    splits["observed_counts"] = [
        splits["official_test"]["sample_size"],
        splits["disjoint"]["sample_size"],
    ]
    splits["requested_count_discrepancy"] = splits["observed_counts"] != splits["requested_counts"]
    lengths = {
        g: subgroup(np.asarray([r["answer_length_tertile"] == g for r in roster]))
        for g in ["short", "medium", "long"]
    }
    progress(f"item_bootstrap_after draws={DRAWS} seed={SEED}")
    if clock is not None and raw is not None:
        finish(clock, "03_item_bootstrap", raw)
    token_summary, token_rows, literature = localization(work, labels)
    if clock is not None and raw is not None:
        finish(clock, "04_token_span_audit", raw)
    rows = []
    for i, (r, tok) in enumerate(zip(roster, token_rows, strict=True)):
        item_metrics = {
            a: dict(
                probability=float(p[i]),
                squared_error=float((p[i] - y[i]) ** 2),
                predicted_label=int(p[i] >= 0.5),
                correct=bool((p[i] >= 0.5) == y[i]),
            )
            for a, p in probabilities.items()
        }
        margin = {
            a: dict(
                absolute_probability_margin=float(abs(p[i] - 0.5)),
                stable_under_epsilon_001=bool(abs(p[i] - 0.5) > 0.01),
            )
            for a, p in probabilities.items()
        }
        rows.append(
            dict(
                item_id=r["item_id"],
                context_sha256=r["context_sha256"],
                label=int(y[i]),
                character_spans=labels[r["item_id"]]["character_spans"],
                source_split=r["source_split"],
                answer_length_tertile=r["answer_length_tertile"],
                item_metrics=item_metrics,
                token_span_metrics=tok["token_span_metrics"],
                literature_diagnostics=dict(
                    tok["literature_diagnostics"], GURI_margin_stability=margin
                ),
            )
        )
    fair = next(c for c in contrasts if c["treatment"] == PRIMARY)
    data = dict(
        test_sample_size=300,
        bootstrap_draws=DRAWS,
        shared_bootstrap_draws_checksum=checksum,
        static_arm_metrics={a: measured[a] for a in STATIC},
        paired_bootstrap_contrasts=contrasts,
        cgm_secondary_contrast=cgm,
        touckan_vs_kantsl_contrast=touckan,
        regime_vs_family_transfer_contrast=transfer,
        transfer_11source_metrics=dict(
            source_count=11, arms={a: measured[a] for a in TRANSFERS}, target_refitting=False
        ),
        online_arm_metrics={a: measured[a] for a in ONLINE},
        online_bootstrap_contrasts=online_contrasts,
        official_split_diagnostic=splits,
        length_tertile_breakdown=lengths,
        token_localization_summary=token_summary,
        literature_diagnostics=literature,
        prospective_energy_increment_score=int(primary_pass(fair)),
        independent_generalization_score=int(primary_pass(fair)),
        shifted_learning_signal_score=int(
            any(
                c["treatment"] in ONLINE[2:4]
                and c["control"] in ONLINE[4:6]
                and any(c[k]["lower"] > 0 for k in ["auroc", "brier"])
                for c in online_contrasts
            )
        ),
        rows=rows,
        per_unit_rows=rows,
    )
    data.update(certification(work, y, ids))
    if clock is not None and raw is not None:
        finish(clock, "05_frozen_calibration", raw)
    data["twelve_benchmark_mycelium_meta_update"] = meta_update(work, data)
    if clock is not None and raw is not None:
        finish(clock, "06_mycelium_meta_update", raw)
    return data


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
                "python/carnot/reporting/mmlupro_decision_audit_9960.py",
                "python/carnot/reporting/readme_decision_audit_9909.py",
                "python/carnot/reporting/eleven_benchmark_regime_synthesis_9963.py",
                "python/carnot/reporting/historical_contract_inputs.py",
                "results/experiment_9963_v840_eleven_benchmark_regime_synthesis.json",
                "scripts/research_conductor.py",
            ],
        ),
    ]
    checks = []
    for name, argv in jobs:
        progress(name + "_before")
        checks.append(command(name, argv, raw / "logs", 400 if name == "owned_pytest" else 200))
        progress(name + "_after")
    checks.append(
        dict(
            name="ast_importer_check",
            passed=all(p in tests for p in existing if p.startswith("tests/")),
            observed=existing,
            importer_tests=tests,
            method="AST static and literal dynamic imports",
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


def verifier_check(receipt: Json) -> Json:
    """Accept loaded clean/info-only reports and fail closed on every warning."""
    result = dict(receipt)
    try:
        payload = read(receipt["stdout_reference"])
        reports = payload["reports"]
        passed = (
            not receipt["timed_out"]
            and receipt["exit_code"] in (0, 1)
            and len(reports) > 0
            and all(
                bool(r.get("loaded"))
                and int(r.get("max_severity", 99)) <= 0
                and r.get("warning_count", 0) == 0
                and r.get("critical_count", 0) == 0
                and all(f.get("severity") == "info" for f in r.get("flags", []))
                for r in reports
            )
        )
        result.update(
            passed=bool(passed),
            verifier_report=payload,
            max_severity=max((int(r.get("max_severity", 99)) for r in reports), default=99),
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        result.update(passed=False, error=str(error))
    return result


def artifact_checks(path: Path, raw: Path) -> list[Json]:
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
    ]:
        progress(name + "_before")
        receipt = command(name, argv, raw, 300)
        checks.append(verifier_check(receipt) if name == "verifier_check" else receipt)
        progress(name + "_after")
    return checks


def health_run(raw: Path) -> Json:
    """Bound historical checks after gates; preserve failures without gate authority."""
    began = time.monotonic()
    receipts = []
    for name, argv, budget in [
        (
            "historical_e2e",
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
        ("repository_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], 480),
    ]:
        progress(name + "_before affects_gate=false")
        receipts.append(
            command(name, argv, raw, min(budget, max(0.001, 590 - (time.monotonic() - began))))
        )
        progress(name + "_after affects_gate=false")
    return dict(
        ran=receipts,
        passed=[r["name"] for r in receipts if r["passed"]],
        failed=[r["name"] for r in receipts if not r["passed"] and not r["timed_out"]],
        timeouts=[r["name"] for r in receipts if r["timed_out"]],
        observed_test_failures=[r for r in receipts if not r["passed"]],
        wall_time_s=time.monotonic() - began,
        hard_limit_s=600,
        affects_gate=False,
    )


def new_clock(started: int, started_at: str) -> Json:
    """Start measurement at runner entry; prior files cannot backdate this run."""
    return dict(started_ns=started, started_at=started_at, boundary_ns=started, phases={})


def finish(clock: Json, name: str, raw: Path) -> None:
    """Append a disjoint measured span without revising a closed phase."""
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
        stream.write(json.dumps(dict(metadata(), phase=name, **cell)) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    progress(name + "_after")


def build(
    work: Json, data: Json, checks: list[Json], coverage: Json, health: Json, date: str, clock: Json
) -> Json:
    """Publish a completed null honestly; only clean primary success is positive."""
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
        honest_verdict=f"complete_{verdict}_v842_acl_decision_audit",
        acl_audit_complete_score=int(complete),
        health_run=health,
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        runner_identity=dict(
            cli=CLI, python=sys.executable, pid=os.getpid(), numpy_version=np.__version__
        ),
        phase_timing_basis="runner-entry append-only disjoint monotonic spans; wall-clock durations are reported measurements only",
        phase_timings_s=deepcopy(clock["phases"]),
        duration_s=(ended - clock["started_ns"]) / 1e9,
        task_timestamps=dict(
            started_at=clock["started_at"],
            ended_at=datetime.now(UTC).isoformat(),
            started_monotonic_ns=clock["started_ns"],
            ended_monotonic_ns=ended,
        ),
        task_clock_reference=dict(
            clock="time.monotonic_ns",
            origin_ns=clock["started_ns"],
            utc_origin=clock["started_at"],
            utc_clock="datetime.now(UTC)",
        ),
        seals_authenticated_before_label_open=bool(
            work["seals_authenticated"]
            and work["authentication_monotonic_ns"] < work["label_open_monotonic_ns"]
        ),
        authentication_monotonic_timestamp_ns=work["authentication_monotonic_ns"],
        label_open_monotonic_timestamp_ns=work["label_open_monotonic_ns"],
        test300_label_open_count=1,
        test300_span_open_count=1,
        source_references=work["source_references"],
        opening_receipt_reference=work["opening_receipt_reference"],
        opened_labels_reference=work["opened_labels_reference"],
        science_keys=sorted(data),
        science_checksum=canonical_hash(data),
        reproducibility_checksum=canonical_hash(data),
        code_references=[reference(ROOT / p) for p in [*OWNED, TEST, SPEC]],
        methodology="One-shot selected-cohort TEST300; confirmatory joint AUROC/Brier primary; auxiliary and subgroup results diagnostic only; no TEST fitting or threshold selection. Grounded long-form synthesis is dialogue/summ/ACL; 3500 items is the overall 12-benchmark N, long-form N=900. Exchangeability and natural prevalence are unestablished.",
    )


def replay(path: Path) -> int:
    """Recompute from public seals and retained annotations, never the evaluator."""
    value = json.loads(path.read_bytes())
    require(
        all(
            value[k] == metadata(value["run_date"])[k]
            for k in ["experiment_id", "task_id", "milestone", "gate_policy", "verifier_is_oracle"]
        ),
        "replay_identity",
    )
    work = authenticate(ROOT)
    labels = restore_labels(work, value)
    data = audit(work, labels)
    require(
        canonical_hash(data) == value["science_checksum"]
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
                "acl_audit_complete_score",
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
    progress("replay_passed")
    return 0


def main(
    argv: list[str] | None = None, *, started_ns: int | None = None, started_at: str | None = None
) -> int:
    """Measure once, qualify owned code, run bounded health and publish final bytes."""
    clock = new_clock(
        time.monotonic_ns() if started_ns is None else started_ns,
        datetime.now(UTC).isoformat() if started_at is None else started_at,
    )
    progress("runner_entry_before")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261208")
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
    work = authenticate(ROOT)
    finish(clock, "01_authentication", raw)
    marker = Path(work["opening_marker"])
    if marker.exists():
        labels = restore_labels(
            work,
            dict(
                opening_receipt_reference=reference(marker),
                opened_labels_reference=reference(marker.parent / "opened_test_labels.json"),
            ),
        )
    else:
        labels = open_labels(work)
    finish(clock, "02_single_annotation_open", raw)
    data = audit(work, labels, clock, raw)
    require((time.monotonic_ns() - clock["started_ns"]) / 1e9 <= 3300, "measurement_safety_budget")
    checks, coverage = qualify(raw / "checks")
    finish(clock, "07_owned_gates", raw)
    health: Json = dict(ran=[], passed=[], failed=[], timeouts=[], affects_gate=False)
    candidate = raw / "candidate.json"
    write_json(candidate, build(work, data, checks, coverage, health, args.date, clock))
    checks += artifact_checks(candidate, raw / "artifact_checks")
    finish(clock, "08_artifact_gates", raw)
    require(
        REQUIRED <= {c["name"] for c in checks} and all(c["passed"] for c in checks),
        "owned_gates_failed",
    )
    health = health_run(raw / "health")
    finish(clock, "09_health", raw)
    progress("publication_before")
    write_json(candidate, build(work, data, checks, coverage, health, args.date, clock))
    final_checks = artifact_checks(candidate, raw / "final_checks")
    require(all(c["passed"] for c in final_checks), "final_artifact_checks_failed")
    finish(clock, "10_publication_verification", raw)
    value = build(work, data, checks, coverage, health, args.date, clock)
    value["final_artifact_checks"] = final_checks
    value["phase_timing_log_reference"] = reference(raw / "phase_timings.jsonl")
    write_json(args.output.resolve(), value)
    progress(
        "FINAL "
        + json.dumps(
            dict(
                output=str(args.output),
                verdict=value["honest_verdict"],
                complete=value["acl_audit_complete_score"],
                primary=value["prospective_energy_increment_score"],
                coverage=coverage["percent_covered"],
                test300_label_open_count=1,
            )
        )
    )
    return 0
