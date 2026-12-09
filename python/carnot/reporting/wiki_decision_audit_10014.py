"""REQ-REPORT-10014: audit frozen Wikipedia decisions without held-out tuning."""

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
    token_statistics,
    verifier_check,
    write_json,
)
from carnot.reporting.current_work_receipt import canonical_hash, sha256_file
from carnot.reporting.nlifever_decision_audit_9935 import bootstrap_distribution, mask_summary
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.prospective_decision_audit_9801 import metrics, read, reference, require
from carnot.reporting.readme_decision_audit_9909 import discovery_summary
from carnot.reporting.readme_prospective_energy_9907 import tail_p, token_labels
from carnot.reporting.wiki_prospective_energy_10012 import (
    ARMS as STATIC,
    CONTROL,
    PRIMARY,
    SOURCES,
    TOKEN_FEATURES,
    fdr_decisions,
    smoothed_p,
)
from carnot.reporting.wiki_shifted_self_learning_10013 import ARMS as ONLINE
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_10014_v844_wiki_decision_audit"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v844_wiki_decision_audit_10014.py"
SPEC = "openspec/capabilities/v844-wiki-decision-audit-10014/spec.md"
OWNED = ["python/carnot/reporting/wiki_decision_audit_10014.py", CLI]
POLICY, SEED, DRAWS = "current_milestone_only_v1", 9994, 10000
TOKEN = list(TOKEN_FEATURES)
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
    "results/experiment_9994_v843_wiki_cohort_authority.json": "sha256:ce30b39e35feedae98119f65e0de282fd0cc67a4f2a48068819f8d234f3b6800",
    "results/experiment_10011_v844_wiki_admission.json": "sha256:5cd7f2293a4c50af80dde3e3a426fbbac9da1fbe1b6809a67fab9e4eb31178b1",
    "results/experiment_10012_v844_wiki_prospective_energy.json": "sha256:95c724e0154111fb98469d5b8e50a9529feb3ccc1a2d8e498dbb9aa4ebd93695",
    "results/experiment_10013_v844_wiki_shifted_self_learning.json": "sha256:a827cc9be8d341c4fed90c1aa4c0cc202154c38a2ff7310853d42ac0ae8f12b5",
}
LABEL_PIN = "sha256:dcd6d079e0d6f836147bd8f76b62078bef54e685de1a42d7c26d919557647803"


def progress(message: str) -> None:
    """Flush boundaries so the operator can distinguish work from a stalled run."""
    print("[exp10014] " + message, flush=True)


def metadata(date: str = "20261209") -> Json:
    """Keep cached generator provenance separate from this CPU-only reduction."""
    return dict(
        experiment_id=10014,
        task_id="exp10014-wiki-decision-audit",
        milestone="2026.12.844",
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
    progress("Exp10011_Exp10012_Exp10013_authentication_before TEST300_closed")
    refs: Json = {}

    def load(ref: Json) -> Json:
        require("evaluator_vault" not in ref["path"], "evaluator_in_authentication")
        require(ref["path"] not in refs or refs[ref["path"]] == ref, "conflicting_reference")
        value = read(ref)
        refs[ref["path"]] = ref
        return dict(value)

    top = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    cohort, admission, static, online = [load(r) for r in top]
    for obj, number, score in zip(
        [cohort, admission, static, online],
        [9994, 10011, 10012, 10013],
        [
            "wiki_cohort_authority_ready_score",
            "wiki_admission_ready_score",
            "wiki_static_predictions_ready_score",
            "wiki_online_predictions_ready_score",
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
        and static["test300_label_access_count"] == static["test300_span_access_count"] == 0
        and static["test300_labels_accessed"] is False
        and static["cal240_touched_before_pure_cert"] is False
        and online["label_access_audit"]["TEST300"] == online["label_access_audit"]["CAL240"] == 0,
        "producer_exposure",
    )
    require(cohort["evaluator_vault_reference"]["sha256"] == LABEL_PIN, "evaluator_reference")
    role = load(cohort["role_seal_reference"])
    protocol = load(cohort["protocol_reference"])["protocol"]
    require(
        role["public_roster_reference"] == cohort["public_roster_reference"]
        and role["protocol_reference"] == cohort["protocol_reference"]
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
        == len({r["context_sha256"] for r in roster})
        == 900
        and [r["static_role"] for r in roster]
        == ["TRAIN360"] * 360 + ["CAL240"] * 240 + ["TEST300"] * 300
        and all(r["source_split"] == "test" for r in roster[600:]),
        "roster_support",
    )
    seal = load(static["prediction_seal_reference"])
    keys = [
        "full_prediction_reference",
        "token_prediction_reference",
        "fitted_heads_reference",
        "token_heads_reference",
        "localization_audit_reference",
    ]
    full, tokens, heads, token_heads, loc = [load(static[k]) for k in keys]
    require(
        all(seal[k] == static[k] for k in keys)
        and static["sealed_predictions_reference"] == static["full_prediction_reference"]
        and seal["item_payload_sha256"] == canonical_hash(full["rows"])
        and seal["token_payload_sha256"] == canonical_hash(tokens["rows"])
        and seal["full_item_count"] == len(full["rows"]) == len(tokens["rows"]) == 900
        and seal["predictions_per_item"] == 23
        and seal["token_head_count"] == 3
        and seal["test300_label_access_count"] == seal["test300_span_access_count"] == 0,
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
    for panel in [full["rows"], tokens["rows"], loc["rows"]]:
        require(
            [(r["item_id"], r["static_role"]) for r in panel]
            == [(r["item_id"], r["static_role"]) for r in roster],
            "roster_alignment",
        )
    wanted = {r["item_id"] for r in roster[600:]}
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
        and op["label_access_roles"] == ["TRAIN360"],
        "online_seal",
    )
    for obj in [admission, static, online]:
        source_refs = obj["source_references"]
        for ref in source_refs.values() if isinstance(source_refs, dict) else source_refs:
            require("evaluator_vault" not in ref["path"], "source_exposure")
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
        for r in roster[600:]
    ]
    work = dict(
        test_rows=test,
        static_rows=full["rows"][600:],
        token_rows=tokens["rows"][600:],
        online_rows=[r for r in op["rows"] if r["role"] == "TEST300"],
        heads=heads,
        token_heads=token_heads,
        protocol=protocol,
        length_tertile_cuts=cuts,
        answer_len_auroc=cohort["answer_len_auroc"],
        gt512_fraction=cohort["gt512_fraction"],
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
    progress("Exp10011_Exp10012_Exp10013_authentication_after seals_valid TEST300_closed")
    return work


def panels(work: Json) -> tuple[Json, Json]:
    """Reject missing arms or duplicated contexts before any statistical reduction."""
    wanted = [r["item_id"] for r in work["test_rows"]]
    lookups = {}
    for key in ["static_rows", "token_rows"]:
        lookup = {r["item_id"]: r for r in work[key]}
        require(
            len(work[key]) == len(lookup) == len(set(wanted)) == 300 and set(lookup) == set(wanted),
            "panel_support",
        )
        lookups[key] = lookup
    require(all(set(r["arms"]) == set(STATIC) for r in work["static_rows"]), "static_arm_support")
    static = {
        a: [dict(lookups["static_rows"][i]["arms"][a], decision="abstain") for i in wanted]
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
            and all(r["block"] == 12 for r in rows),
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
            and bool(v["character_spans"]) == bool(v["label"])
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
        authority_answer_len_auroc=work["answer_len_auroc"],
        mandatory_stratification=True,
        scope="TRACT/Zollicoffer-style length diagnostic; no full method reproduction or causal invariance claim",
    )


def discoveries(pvalues: Any, truth: Any, q: float) -> Json:
    """Report realized false discoveries separately from a population FDR guarantee."""
    result = discovery_summary(pvalues, truth, q)
    ids = fdr_decisions(list(pvalues), q)["rejected_indices"]
    result.update(
        rejected_indices=ids,
        recall=(len(ids) - result["false_discovery_count"]) / max(1, int(np.sum(truth))),
    )
    return result


def localization(work: Json, labels: Json) -> tuple[Json, Json, list[Json]]:
    """Keep tokens clustered by context for paired intervals and frozen FDR families."""
    progress("token_span_and_Smoothed_CT_vs_CiteGuard_before")
    traces = {r["item_id"]: r for r in work["token_rows"]}
    rows: list[Json] = []
    pooled: Json = {a: dict(p=[], y=[], wp=[], wy=[], pv=[], spv=[], context=[]) for a in TOKEN}
    for i, row in enumerate(work["test_rows"]):
        trace = traces[row["item_id"]]
        truth = token_labels(row, trace, labels[row["item_id"]]["character_spans"]).astype(int)
        cells = {}
        for arm in TOKEN:
            values = trace["arms"][arm]
            null = work["token_heads"]["policies"][arm]["null_context_maxima"]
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
                all(
                    w["start"] == j * 8
                    and w["end"] == min((j + 1) * 8, len(truth))
                    and w["score"] == float(np.mean(values["probability"][w["start"] : w["end"]]))
                    for j, w in enumerate(windows)
                ),
                "window_drift",
            )
            wy = [int(truth[w["start"] : w["end"]].any()) for w in windows]
            cell = token_statistics(values["probability"], truth, windows)
            cell["span_fdr"] = {}
            for scheme, key in [("discrete", "pvalue"), ("smoothed", "smoothed_pvalue")]:
                pv = [w[key] for w in windows]
                harmonic = float(np.sum(1 / np.arange(1, len(windows) + 1)))
                cell["span_fdr"][scheme] = {
                    str(q): {
                        method: discoveries(pv, wy, q / factor)
                        for method, factor in [("bh", 1), ("by", harmonic)]
                    }
                    for q in [0.1, 0.2]
                }
            cells[arm] = cell
            for key, val in [
                ("p", values["probability"]),
                ("y", truth.tolist()),
                ("wp", scores),
                ("wy", wy),
                ("pv", [w["pvalue"] for w in windows]),
                ("spv", [w["smoothed_pvalue"] for w in windows]),
                ("context", [i] * len(windows)),
            ]:
                pooled[arm][key].extend(val)
        rows.append(
            dict(item_id=row["item_id"], token_span_metrics=cells, token_truth=truth.tolist())
        )
        if i % 50 == 0:
            progress(f"token_span_contexts {i}/300")
    ix = np.random.default_rng(SEED).integers(len(rows), size=(DRAWS, len(rows)))
    contrasts = []
    for control in TOKEN[1:]:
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
                    all(
                        isinstance(r["token_span_metrics"][a][metric], (int, float))
                        for a in [TOKEN[0], control]
                    )
                    for r in rows
                ],
                dtype=bool,
            )
            diff = np.array(
                [
                    r["token_span_metrics"][TOKEN[0]][metric]
                    - r["token_span_metrics"][control][metric]
                    if v
                    else 0.0
                    for r, v in zip(rows, valid, strict=True)
                ]
            )
            counts = valid[ix].sum(1)
            selected = counts > 0
            cell = dict(
                treatment=TOKEN[0],
                control=control,
                metric=metric,
                eligible_context_count=int(valid.sum()),
                omitted_context_count=int((~valid).sum()),
                draws=DRAWS,
                seed=SEED,
            )
            cell["interval"] = (
                ci(diff[ix].sum(1)[selected] / counts[selected], float(diff.sum() / valid.sum()))
                if valid.any()
                else None
            )
            contrasts.append(cell)
    summary: Json = dict(
        arms={},
        paired_context_contrasts=contrasts,
        bootstrap_draws=DRAWS,
        seed=SEED,
        sampling_unit="independent context; all tokens together",
        target_certificate_claimed=False,
    )
    fdr: Json = dict(
        arms={},
        paired_context_contrasts=[],
        randomization_seed=work["token_heads"]["policies"][TOKEN[0]]["randomization_seed"],
        preregistered_randomization_seed=SEED,
        bootstrap_draws=DRAWS,
        bootstrap_seed=SEED,
        seed_deviation=True,
        frozen_predictions_preserved=True,
        target_certificate_claimed=False,
        citation="https://arxiv.org/abs/2611.27315",
        assumptions="Fixed-seed adaptation; selected contexts and dependent windows do not establish exchangeability or randomized FDR guarantees; BH requires independence/PRDS, BY requires valid marginal p-values",
    )
    for arm, values in pooled.items():
        summary["arms"][arm] = dict(
            token_auroc=metrics(values["p"], values["y"], ["abstain"] * len(values["y"]))["auroc"],
            token_auprc=token_statistics(
                values["p"], values["y"], [dict(start=0, end=len(values["p"]), score=0.0)]
            )["token_auprc"],
            span_auroc=metrics(values["wp"], values["wy"], ["abstain"] * len(values["wy"]))[
                "auroc"
            ],
            mean_span_f1=float(np.mean([r["token_span_metrics"][arm]["span_f1"] for r in rows])),
        )
        fdr["arms"][arm] = {}
        context_ids, truth = np.asarray(values["context"]), np.asarray(values["wy"])
        positives = np.bincount(context_ids, weights=truth, minlength=300)
        harmonic = float(np.sum(1 / np.arange(1, len(truth) + 1)))
        for q in [0.1, 0.2]:
            fdr["arms"][arm][str(q)] = {}
            for method, factor in [("bh", 1), ("by", harmonic)]:
                results, arrays = {}, {}
                for scheme, key in [("discrete", "pv"), ("smoothed", "spv")]:
                    result = discoveries(values[key], truth, q / factor)
                    sealed = work["token_heads"]["policies"][arm][scheme][str(q)][
                        "window_" + method
                    ]
                    require(
                        result["rejected_indices"] == sealed["rejected_indices"],
                        "fdr_decision_drift",
                    )
                    ids = result["rejected_indices"]
                    discovery_counts = np.bincount(context_ids[ids], minlength=300)
                    false = np.bincount(context_ids[ids], weights=1 - truth[ids], minlength=300)
                    bcounts, bfalse = discovery_counts[ix].sum(1), false[ix].sum(1)
                    arrays[scheme] = dict(
                        fdp=bfalse / np.maximum(1, bcounts),
                        recall=(bcounts - bfalse) / np.maximum(1, positives[ix].sum(1)),
                        discoveries=bcounts / 300,
                    )
                    result.update(
                        empirical_fdp_ci95=ci(arrays[scheme]["fdp"])["ci95"],
                        recall_ci95=ci(arrays[scheme]["recall"])["ci95"],
                        q=q,
                    )
                    results[scheme] = result
                fdr["arms"][arm][str(q)][method] = results
                fdr["paired_context_contrasts"].append(
                    dict(
                        arm=arm,
                        q=q,
                        method=method,
                        treatment="smoothed",
                        control="discrete",
                        frozen_family=True,
                        fdp_reduction=ci(arrays["discrete"]["fdp"] - arrays["smoothed"]["fdp"]),
                        recall_increment=ci(
                            arrays["smoothed"]["recall"] - arrays["discrete"]["recall"]
                        ),
                        discoveries_per_context_increment=ci(
                            arrays["smoothed"]["discoveries"] - arrays["discrete"]["discoveries"]
                        ),
                    )
                )
    fdr["measured_joint_improvement"] = any(
        c["fdp_reduction"]["lower"] > 0 and c["recall_increment"]["lower"] > 0
        for c in fdr["paired_context_contrasts"]
    )
    fdr["breakthrough_score"] = int(
        fdr["measured_joint_improvement"] and fdr["target_certificate_claimed"]
    )
    progress(f"paired_token_context_bootstrap_after draws={DRAWS} seed={SEED}")
    progress("Smoothed_CT_vs_CiteGuard_BH_BY_Span_FDR_after q=0.10/0.20")
    return summary, fdr, rows


def certification(work: Json, y: Any, ids: Any) -> Json:
    """Apply Pure-CAL thresholds unchanged and keep held-out risk descriptive."""
    static, _ = panels(work)
    arms: Json = {}
    masks: Json = {}
    for arm, values in static.items():
        p = np.asarray([v["probability"] for v in values])
        arms[arm], masks[arm] = {}, {}
        policy = work["heads"]["policies"][arm]["fst_cp"]
        for alpha in ["0.1", "0.2", "0.4"]:
            cell = policy["targets"][alpha]
            mask = (
                np.zeros(len(y), dtype=bool)
                if cell["threshold"] is None
                else p <= cell["threshold"]
            )
            require([v["fst_cp_accept"][alpha] for v in values] == mask.tolist(), "fst_mask_drift")
            masks[arm][alpha] = mask
            arms[arm][alpha] = dict(
                mask_summary(mask, y, ids),
                threshold=cell["threshold"],
                calibration_certified=cell["certified"],
                sealed_calibration=cell,
                target_certificate_claimed=False,
            )
        progress("pure_CAL240_FST_CP_arm_after " + arm)
    pp = work["heads"]["policies"][PRIMARY]["fst_cp"]
    require(
        pp["delta"] == 0.05
        and pp["q_start"] == 0.15
        and pp["targets"]["0.1"]["n_min"] == 29
        and pp["cal240_access_for_sequence"] is False,
        "primary_policy_drift",
    )
    contrasts = []
    for t, c in [
        ("touckan_energy", "kan_tsl_energy"),
        ("touckan_energy", PRIMARY),
        ("kan_tsl_energy", PRIMARY),
    ]:
        for alpha in ["0.1", "0.2", "0.4"]:
            difference = masks[t][alpha].astype(float) - masks[c][alpha]
            contrasts.append(
                dict(
                    treatment=t,
                    control=c,
                    alpha=float(alpha),
                    accepted_coverage_increment=ci(
                        difference[ids].mean(1), float(difference.mean())
                    ),
                    wrong_submission_loss_reduction=ci(
                        (-difference * y)[ids].mean(1), float((-difference * y).mean())
                    ),
                    diagnostic_only=True,
                )
            )
    return dict(
        pure_cal240_primary_first_fst_cp_test300=dict(
            arms=arms,
            primary_arm=PRIMARY,
            primary_alpha=0.1,
            target_certificate_claimed=False,
            sampling_assumptions_established=False,
        ),
        nonlinear_energy_certification_summary=dict(
            contrasts=contrasts,
            citation="https://arxiv.org/abs/2610.29909",
            no_test_threshold_selection=True,
        ),
        pure_cal_primary_fst_certified_alpha01_score=int(pp["targets"]["0.1"]["certified"]),
    )


def audit(work: Json, labels: Json) -> Json:
    """Reduce every frozen arm on the same TEST300 roster and paired draws."""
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
        progress("paired_bootstrap_arm_after " + arm)
    pairs = [(a, CONTROL) for a in STATIC if a != CONTROL] + [
        (PRIMARY, "legacy_raw_energy"),
        ("cgm_semantic_energy", "cgm_prob_control"),
        ("touckan_energy", "kan_tsl_energy"),
        ("touckan_energy", PRIMARY),
        ("kan_tsl_energy", PRIMARY),
        ("acl_localized_transfer", "fever_localized_transfer"),
        ("summ_localized_transfer", "readme_localized_transfer"),
    ]
    contrasts = [paired(t, c, dist, measured, checksum) for t, c in pairs]
    matched_pairs = [
        (f"adaptive_localized_energy_from_{s}", f"adaptive_probability_length_rich_from_{s}")
        for s in ["fever", "acl"]
    ]
    opairs = (
        matched_pairs
        + [(a, c) for a in ONLINE[2:] for c in ONLINE[:2]]
        + [
            ("adaptive_localized_energy_from_acl", "adaptive_localized_energy_from_fever"),
            (
                "adaptive_probability_length_rich_from_acl",
                "adaptive_probability_length_rich_from_fever",
            ),
            ("frozen_acl_prior", "frozen_fever_prior"),
        ]
    )
    online_contrasts = [paired(t, c, dist, measured, checksum) for t, c in opairs]
    length_summary = lengths(work, y, probabilities)
    progress(f"paired_item_online_bootstrap_after draws={DRAWS} seed={SEED}")
    token_summary, fdr, token_rows = localization(work, labels)
    rows = []
    for i, (r, tok) in enumerate(zip(roster, token_rows, strict=True)):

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
                context_sha256=r["context_sha256"],
                label=int(y[i]),
                character_spans=labels[r["item_id"]]["character_spans"],
                source_split=r["source_split"],
                answer_token_count=r["answer_token_count"],
                answer_length_tertile=r["answer_length_tertile"],
                item_metrics={a: unit(a) for a in STATIC},
                online_metrics={a: unit(a) for a in ONLINE},
                token_span_metrics=tok["token_span_metrics"],
                token_truth=tok["token_truth"],
            )
        )
    fair = next(c for c in contrasts if (c["treatment"], c["control"]) == (PRIMARY, CONTROL))
    legacy = next(
        c for c in contrasts if (c["treatment"], c["control"]) == (PRIMARY, "legacy_raw_energy")
    )
    learning = [c for c in online_contrasts if (c["treatment"], c["control"]) in matched_pairs]
    data = dict(
        test_sample_size=300,
        authority_gt512_fraction=work["gt512_fraction"],
        test_gt512_fraction=float(np.mean([r["total_tokens_cond"] > 512 for r in roster])),
        official_test_in_test300_count=300,
        train_in_test300_count=0,
        bootstrap_draws=DRAWS,
        shared_bootstrap_draws_checksum=checksum,
        static_arm_metrics={a: measured[a] for a in STATIC},
        paired_bootstrap_contrasts=contrasts,
        cgm_secondary_contrast=next(c for c in contrasts if c["control"] == "cgm_prob_control"),
        length_tertile_invariance_summary=length_summary,
        online_arm_metrics={a: measured[a] for a in ONLINE},
        online_bootstrap_contrasts=online_contrasts,
        shifted_learning_summary=dict(
            matched_energy_probability_contrasts=learning,
            warm_start_contrast=online_contrasts[-3],
            cross_length_source="FEVER L_pad=512",
            cross_domain_same_length_source="ACL L_pad=1024",
            target_L_pad=1024,
            scope="Paired associations; source length and domain are confounded; no causal attribution",
        ),
        token_localization_summary=token_summary,
        smoothed_ct_vs_citeguard_span_fdr_summary=fdr,
        transfer_twelve_source_summary=dict(
            sources={
                s: dict(
                    source_experiment_id=n,
                    metrics=measured[s + "_localized_transfer"],
                    source_L_pad=512 if s == "fever" else 1024 if s == "acl" else None,
                )
                for s, n in SOURCES.items()
            },
            extra_nonlinear_transfer=measured["acl_touckan_transfer"],
            source_count=12,
            refitting_performed=False,
            target_L_pad=1024,
            scope="Frozen transfers; pad size does not isolate domain effects; Exp10017 owns 13-benchmark synthesis",
        ),
        prospective_energy_increment_score=int(primary_pass(fair)),
        independent_generalization_score=int(primary_pass(fair) and primary_pass(legacy)),
        shifted_learning_signal_score=int(
            len(learning) == 2 and all(primary_pass(c) for c in learning)
        ),
        scientific_score_rules=dict(
            primary="joint AUROC/Brier CI95 lower>0 against matched control",
            independent="primary plus joint legacy contrast",
            shifted="joint matched wins in both prior sources",
            alpha01="sealed Pure-CAL240 primary certification only",
        ),
        rows=rows,
        per_unit_rows=rows,
    )
    data.update(certification(work, y, ids))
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
                "python/carnot/reporting/acl_decision_audit_9989.py",
                "scripts/experiments/experiment_9989_v842_acl_decision_audit.py",
                "tests/python/test_v842_acl_decision_audit_9989.py",
                "python/carnot/reporting/wiki_admission_10011.py",
                "python/carnot/reporting/wiki_prospective_energy_10012.py",
                "python/carnot/reporting/wiki_shifted_self_learning_10013.py",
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
        honest_verdict=f"complete_{verdict}_v844_wiki_decision_audit",
        wiki_audit_complete_score=int(complete),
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
        test300_span_open_count=1,
        source_references=work["source_references"],
        opening_receipt_reference=work["opening_receipt_reference"],
        opened_labels_reference=work["opened_labels_reference"],
        science_keys=sorted(data),
        science_checksum=canonical_hash(data),
        reproducibility_checksum=canonical_hash(data),
        code_references=[reference(ROOT / p) for p in [*OWNED, TEST, SPEC]],
        methodology="One official-only TEST300 audit, all frozen arms; paired context bootstrap; no fitting or reselection. Null includes control wins and zero-crossing CI95. CAL certificates do not prove target exchangeability. Exp10017 owns the dedicated 13-benchmark synthesis.",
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
                "wiki_audit_complete_score",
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
                complete=value["wiki_audit_complete_score"],
                primary=value["prospective_energy_increment_score"],
                coverage=coverage["percent_covered"],
                test300_label_open_count=1,
            )
        )
    )
    return 0
