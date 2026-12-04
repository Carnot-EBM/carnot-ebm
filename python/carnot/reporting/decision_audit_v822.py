"""REQ-REPORT-9732-V822: reduce authenticated answers without new model work.

Frozen question and stream resampling keep siblings together. Descriptive
identities and secondary evidence cannot change either primary decision rule.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from carnot.reporting.current_work_receipt import canonical_hash
from carnot.reporting.delayed_learning_v822 import check, read
from carnot.reporting.logit_methods_9126 import ref

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME, TASK = "experiment_9732_v822_decision_audit", "exp9732-decision-audit"
POLICY = "current_milestone_only_v1"
CLI, TEST = f"scripts/experiments/{NAME}.py", "tests/python/test_decision_audit_v822.py"
OWNED = [
    f"python/carnot/reporting/decision_audit{suffix}_v822.py"
    for suffix in ["", "_slices", "_runner"]
] + [CLI]
PINS = {
    "admission": (
        "results/experiment_9729_v822_logit_admission.json",
        "sha256:c874541b21cb496b33c629fbe1a8d8427fecbf1f78275720830bd9a0f91d56c5",
        ["admission_ready_score"],
    ),
    "static": (
        "results/experiment_9730_v822_static_energy.json",
        "sha256:291a1cd144935d9781e5c3d3619d41572c78c9df2ee2711ef45a0fcb19134e2b",
        ["static_predictions_ready_score"],
    ),
    "learning": (
        "results/experiment_9731_v822_delayed_learning.json",
        "sha256:12988d0279cd51715eaee3a0a86ae288a86b4a2e77f0184374c984182c60b5f8",
        ["online_predictions_ready_score"],
    ),
    "ambiguity": (
        "results/experiment_9211_v784_label_ambiguity.json",
        "sha256:00da04356c958a063793c21d85287653e38eda69c85c65ca1819426519852610",
        ["label_ambiguity_ready_score", "target_identifiability_ready_score"],
    ),
    "deferral": (
        "results/experiment_9225_v785_selective_deferral_protocol.json",
        "sha256:73125a9151fc8be16793ccd1daf3e2b369c5ac0929eac5a088cea7863ed8a4af",
        ["selective_deferral_ready_score", "spline_support_diagnostic_ready_score"],
    ),
    "conformal": (
        "results/experiment_9244_v787_conformal_risk_protocol.json",
        "sha256:36890bc36e8a84c4d91b8d8bff2d60698de061938f591dafbf7845c38fe2e693",
        ["conformal_risk_ready_score", "ca_ocrc_ready_score", "provenance_audit_ready_score"],
    ),
}


def progress(phase: str) -> None:
    """Flush progress so cached reductions cannot look like stalled inference."""
    print("[exp9732] phase=" + phase, flush=True)


def inspect(root: Path) -> Json:
    """Authenticate each producer independently and retain failed operands verbatim."""
    work: Json = dict(root=str(root), checks=[], sources=[], branches={})
    for branch, (name, digest, fields) in PINS.items():
        path = root / name
        checks = [check(path, "sha256", digest, ref(path)["sha256"] or "missing_file")]
        value = json.loads(path.read_bytes()) if checks[0]["passed"] else {}
        checks.extend(check(path, f, 1, value.get(f, "missing_field")) for f in fields)
        data: Json = {}
        if all(c["passed"] for c in checks):
            try:
                for field, reference in value.items():
                    if (
                        field.endswith("_reference")
                        and isinstance(reference, dict)
                        and "path" in reference
                    ):
                        work["sources"].append(
                            dict(
                                path=reference["path"],
                                sha256=reference["sha256"],
                                imported_fields=[field],
                            )
                        )
                        if field in {"work_reference", "retention_prediction_reference"}:
                            if ref(Path(reference["path"]))["sha256"] != reference["sha256"]:
                                raise ValueError("reference_hash:" + field)
                            continue
                        if Path(reference["path"]).suffix == ".json":
                            data[field] = read(reference)
                            if field == "data_reference":
                                data[field] = {
                                    k: data[field][k] for k in ["streams", "recovery_rows"]
                                }
                            if field == "raw_logit_reference":
                                for stream in data[field]["rows"]:
                                    for snap in stream["snapshots"]:
                                        for key in ["coefficients", "probabilities", "logits"]:
                                            snap[key] = {
                                                "adaptive_spline": snap[key]["adaptive_spline"]
                                            }
                                        snap.pop("accumulators", None)
                        else:
                            if ref(Path(reference["path"]))["sha256"] != reference["sha256"]:
                                raise ValueError("reducer_hash:" + field)
                checks.append(check(path, "transitive_references", True, True))
            except (OSError, ValueError, KeyError, TypeError) as error:
                checks.append(check(path, "transitive_references", True, str(error)))
        value = {
            k: v
            for k, v in value.items()
            if k.endswith("_reference")
            or k in fields
            or k in {"prediction_seal", "target_identifiability_rows"}
            or (branch == "static" and k == "rows")
        }
        work["sources"].append(dict(ref(path), imported_fields=fields))
        work["checks"].extend(checks)
        work["branches"][branch] = dict(
            available=all(c["passed"] for c in checks), checks=checks, value=value, data=data
        )
    return work


def auc(p: Any, y: Any) -> float | None:
    """Give tied scores half credit and keep absent classes unavailable."""
    y, p = np.asarray(y), np.asarray(p)
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    return float((rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else None


def metrics(p: Any, y: Any, logits: Any) -> Json:
    """Use population moments without hiding cancellation behind a clamp."""
    p, y, logits = [np.asarray(v, dtype=float).reshape(-1) for v in [p, y, logits]]
    if (
        not len(p)
        or p.shape != y.shape
        or p.shape != logits.shape
        or not np.isfinite([p, y, logits]).all()
        or np.any((p < 0) | (p > 1))
        or not set(y) <= {0, 1}
    ):
        raise ValueError("invalid_metric_support")
    bias = float((p.mean() - y.mean()) ** 2)
    mismatch = float((p.std() - y.std()) ** 2)
    deficit = float(2 * (p.std() * y.std() - np.mean((p - p.mean()) * (y - y.mean()))))
    direct = float(np.mean((p - y) ** 2))
    accepted = p <= 0.1
    half = np.argsort(p, kind="stable")[: len(p) // 2]
    return dict(
        mean_bias_squared=bias,
        variance_mismatch=mismatch,
        covariance_deficit=deficit,
        direct_brier=direct,
        identity_residual=bias + mismatch + deficit - direct,
        rms_logit=float(np.sqrt(np.mean(logits**2))),
        auroc=auc(p, y),
        class_counts={"correct": int((y == 0).sum()), "error": int(y.sum())},
        count=len(p),
        mean_bias=float(np.mean(p - y)),
        accepted_count=int(accepted.sum()),
        accepted_error=float(y[accepted].mean()) if accepted.any() else None,
        exact_half_coverage_error=float(y[half].mean()) if len(half) else None,
    )


def static_bootstrap(treatment: Any, control: Any, y: Any) -> Json:
    """Rerank every resampled half panel; repeated siblings never become qids."""
    t, c, y = [np.asarray(v) for v in [treatment, control, y]]
    draws = np.random.default_rng(777121).integers(len(y), size=(10000, len(y)))
    delta = np.mean((c - y) ** 2 - (t - y) ** 2, axis=1)
    half_deltas = []
    for start in range(0, 10000, 500):
        ids = draws[start : start + 500]
        yy = y[ids].reshape(len(ids), -1)
        tt, cc = [v[ids].reshape(len(ids), -1) for v in [t, c]]
        k = tt.shape[1] // 2
        risks = [
            np.take_along_axis(yy, np.argsort(v, axis=1, kind="stable")[:, :k], axis=1).mean(1)
            for v in [cc, tt]
        ]
        half_deltas.extend((risks[0] - risks[1]).tolist())
    return dict(
        mean=float(delta.mean()),
        lower=float(np.quantile(delta[draws].mean(1), 0.05 / 2)),
        half_coverage_difference=float(np.mean(half_deltas)),
        half_coverage_lower=float(np.quantile(half_deltas, 0.05 / 2)),
        draws=10000,
        seed=777121,
        tail=0.05 / 2,
    )


def static_reduce(work: Json, labels: Json) -> Json:
    """Join sealed probabilities to evaluator labels only after byte authentication."""
    b = work["branches"]["static"]
    data = b["data"]
    rows = data["static_prediction_reference"]["rows"]
    heads = data["fitted_heads_reference"]
    if (
        rows != b["value"]["rows"]
        or canonical_hash(dict(rows=rows, heads=heads)) != b["value"]["prediction_seal"]
    ):
        raise ValueError("static_seal_drift")
    by_arm = {
        a: sorted(
            (r for r in rows if r["arm"] == a and r["loss_eligible"]),
            key=lambda r: (r["qid"], r["sibling"]),
        )
        for a in heads["heads"]
    }
    components = []
    arrays = {}
    for arm, rr in by_arm.items():
        arrays[arm] = np.asarray([r["probability"] for r in rr]).reshape(-1, 3)
        yy = np.asarray([labels[r["unit_id"]] for r in rr]).reshape(-1, 3)
        components.append(
            dict(
                arm=arm,
                scope="static_TEST",
                **metrics(
                    arrays[arm],
                    yy,
                    [r["raw_logit"] / heads["heads"][arm]["temperature"] for r in rr],
                ),
            )
        )
    bounds = [
        dict(control=a, **static_bootstrap(arrays["combined"], arrays[a], yy))
        for a in ["probability_length", "combined_donor"]
    ]
    mm = {r["arm"]: r for r in components}
    risk = mm["combined"]["accepted_error"]
    base = mm["probability_length"]["accepted_error"]
    signal = (
        all(r["lower"] > 0 for r in bounds)
        and risk is not None
        and base is not None
        and risk <= base
    )
    return dict(
        rows=[
            dict(
                r,
                y=labels[r["unit_id"]],
                absolute_metrics={"brier": (r["probability"] - labels[r["unit_id"]]) ** 2},
                numerator=(r["probability"] - labels[r["unit_id"]]) ** 2,
                denominator=1,
            )
            for r in rows
        ],
        static_bounds=bounds,
        brier_components=components,
        static_audit_complete_score=1,
        energy_increment_score=int(signal),
    )


def learning_reduce(work: Json, labels: Json) -> Json:
    """Bootstrap whole streams and retain every distinct retention question."""
    data = work["branches"]["learning"]["data"]
    rows = data["online_prediction_reference"]["rows"]
    snapshots = data["raw_logit_reference"]["rows"]
    siblings = ["llama3-8b", "gemma-2-9b", "mistral-7b"]
    arms = [
        "frozen_spline",
        "bias_only_spline",
        "adaptive_linear",
        "donor_label_spline",
        "temperature_only_spline",
    ]
    stream_stats = []
    components = []
    retention_rows = []
    changes = []
    for stream in snapshots:
        sid = stream["stream_id"]
        rr = [r for r in rows if r["stream_id"] == sid and r["group"] >= 1]
        yy = np.asarray(
            [[labels[q + "__" + s] for s in siblings] for q in stream["retention_qids"]]
        )
        losses = {}
        for arm in [*arms, "adaptive_spline"]:
            ar = [r for r in rr if r["arm"] == arm]
            y = [labels[r["original_qid"] + "__" + siblings[r["sibling"]]] for r in ar]
            p = [r["value"] for r in ar]
            m = metrics(p, y, [r["raw_logit"] for r in ar])
            losses[arm] = m["direct_brier"]
            components.append(dict(arm=arm, scope="future", stream_id=sid, **m))
        initial = stream["snapshots"][0]["probabilities"]["adaptive_spline"]["retention"]
        initial = np.asarray(initial)
        for snap in stream["snapshots"][1:]:
            if snap["stage"] != "post_update":
                continue
            p = np.asarray(snap["probabilities"]["adaptive_spline"]["retention"])
            logits = snap["logits"]["adaptive_spline"]["retention"]
            m = metrics(p, yy, logits)
            components.append(
                dict(
                    arm="adaptive_spline",
                    scope="retention_update",
                    stream_id=sid,
                    group=snap["released_group"],
                    **m,
                )
            )
            changes.append(
                dict(
                    stream_id=sid,
                    group=snap["released_group"],
                    coefficient_l2=float(
                        np.linalg.norm(
                            np.asarray(snap["coefficients"]["adaptive_spline"])
                            - stream["snapshots"][0]["coefficients"]["adaptive_spline"]
                        )
                    ),
                    retained_brier_change=float(np.mean((p - yy) ** 2 - (initial - yy) ** 2)),
                )
            )
        final = np.asarray(stream["snapshots"][-1]["probabilities"]["adaptive_spline"]["retention"])
        stream_stats.append(
            [losses[a] - losses["adaptive_spline"] for a in arms]
            + [
                float(np.mean((final - yy) ** 2 - (initial - yy) ** 2)),
                float(np.mean((final >= 0.5) != yy) - np.mean((initial >= 0.5) != yy)),
            ]
        )
        for i, q in enumerate(stream["retention_qids"]):
            for j, s in enumerate(siblings):
                retention_rows.append(
                    dict(
                        unit_id=q + "__" + s,
                        qid=q,
                        sibling=s,
                        stream_id=sid,
                        arm="adaptive_spline",
                        condition="retention",
                        seed=778135,
                        probability=float(final[i, j]),
                        initial_probability=float(initial[i, j]),
                        y=int(yy[i, j]),
                        numerator=float((final[i, j] - yy[i, j]) ** 2),
                        denominator=1,
                        status="completed",
                        exclusion_reason=None,
                        censor_reason=None,
                    )
                )
    values = np.asarray(stream_stats)
    draws = np.random.default_rng(778135).integers(len(values), size=(10000, len(values)))
    intervals = values[draws].mean(1)
    bounds = [
        dict(
            contrast=a,
            mean=float(values[:, i].mean()),
            bound=float(np.quantile(intervals[:, i], 0.05 / 7 if i < 5 else 1 - 0.05 / 7)),
            direction="lower" if i < 5 else "upper",
            threshold=0.005 if i == 5 else 0,
            seed=778135,
            draws=10000,
            tail=0.05 / 7,
        )
        for i, a in enumerate([*arms, "retained_brier_increase", "retained_error_increase"])
    ]
    recovery = data["data_reference"]["recovery_rows"]
    recovery_ok = len(recovery) == 3 and all(
        r["hard_exit"]["actual_exit"] == 73
        and r["passed"]
        and r["prediction_equal"]
        and r["resumed_hash"] == r["uninterrupted_hash"]
        and canonical_hash(read(r["final_state"])["state"]) == r["uninterrupted_hash"]
        for r in recovery
    )
    signal = (
        all(
            r["bound"] > 0 if r["direction"] == "lower" else r["bound"] <= r["threshold"]
            for r in bounds
        )
        and recovery_ok
    )
    return dict(
        learning_bounds=bounds,
        learning_audit_complete_score=1,
        learning_signal_score=int(signal),
        recovery_exact=recovery_ok,
        recovery_rows=recovery,
        brier_components=components,
        retention_rows=retention_rows,
        stability_plasticity_rows=changes,
        rows=[
            dict(
                r,
                qid=r["original_qid"],
                y=labels[r["original_qid"] + "__" + siblings[r["sibling"]]],
                absolute_metrics={
                    "brier": (
                        r["value"] - labels[r["original_qid"] + "__" + siblings[r["sibling"]]]
                    )
                    ** 2
                },
                numerator=(r["value"] - labels[r["original_qid"] + "__" + siblings[r["sibling"]]])
                ** 2,
            )
            for r in rows
        ],
    )


def entropy_reduce(features: list[Json], predictions: list[Json], labels: Json) -> Json:
    """Seal TRAIN-correct token CDF before computing three paired TEST contrasts."""
    f0 = np.sort(
        [
            h
            for r in features
            if r["role"] == "TRAIN" and labels[r["unit_id"]] == 0
            for h in r["token_entropy_sequence"]
        ]
    )
    if not len(f0):
        raise ValueError("empty_entropy_reference")
    seal = canonical_hash(f0.tolist())
    pp = {r["unit_id"]: r["probability"] for r in predictions if r["arm"] == "probability_length"}
    rows = []
    for r in sorted(
        (r for r in features if r["role"] == "TEST" and r["token_count"]),
        key=lambda r: (r["qid"], r["sibling"]),
    ):
        h = np.asarray(r["token_entropy_sequence"])
        mean, maximum = float(h.mean()), float(h.max())
        ces = float(np.sqrt(np.prod(np.searchsorted(f0, [mean, maximum], side="right") / len(f0))))
        rows.append(
            dict(
                qid=r["qid"],
                unit_id=r["unit_id"],
                sibling=r["sibling"],
                token_count=len(h),
                mean_entropy=mean,
                max_entropy=maximum,
                CES=ces,
                probability_length=pp[r["unit_id"]],
                y=labels[r["unit_id"]],
                exclusion_reason=None,
                lag1_correlation=float(np.corrcoef(h[:-1], h[1:])[0, 1])
                if len(h) > 2 and h[:-1].std() > 0 and h[1:].std() > 0
                else None,
            )
        )
    y = np.asarray([r["y"] for r in rows])
    scores = np.asarray(
        [[r[k] for r in rows] for k in ["CES", "mean_entropy", "max_entropy", "probability_length"]]
    )
    draws = np.random.default_rng(782190).integers(len(rows) // 3, size=(10000, len(rows) // 3))
    deltas = []
    for start in range(0, 10000, 500):
        ids = (draws[start : start + 500, :, None] * 3 + np.arange(3)).reshape(-1, len(rows))
        yy = y[ids]
        n1 = yy.sum(1)
        n0 = yy.shape[1] - n1
        aa = []
        for score in scores:
            ranks = rankdata(score[ids], axis=1)
            aa.append(
                np.divide(
                    (ranks * yy).sum(1) - n1 * (n1 + 1) / 2,
                    n1 * n0,
                    out=np.full(len(ids), np.nan),
                    where=n1 * n0 != 0,
                )
            )
        deltas.extend(np.asarray([aa[0] - v for v in aa[1:]]).T.tolist())
    dd = np.asarray(deltas)
    bounds = [
        dict(
            comparator=k,
            lower=float(np.quantile(dd[:, i], 0.05 / 3)) if np.isfinite(dd[:, i]).all() else None,
            invalid_draws=int((~np.isfinite(dd[:, i])).sum()),
            auroc_ces=auc(scores[0], y),
            auroc_comparator=auc(scores[i + 1], y),
            seed=782190,
            tail=0.05 / 3,
            draws=10000,
        )
        for i, k in enumerate(["mean_entropy", "max_entropy", "probability_length"])
    ]
    return dict(
        entropy_reference_rows=rows,
        entropy_bounds=bounds,
        entropy_reference_complete_score=int(all(r["lower"] is not None for r in bounds)),
        entropy_reference_signal_score=int(
            all(r["lower"] is not None and r["lower"] > 0 for r in bounds)
        ),
        entropy_reference_seal=dict(
            sha256=seal,
            token_count=len(f0),
            role="TRAIN150 A1-correct only",
            sealed_before_TEST=True,
        ),
    )


def gauges(work: Json, features: list[Json], labels: Json) -> list[Json]:
    """Shift original token scalars and hold fitted heads and temperatures fixed."""
    admission = read(work["branches"]["admission"]["value"]["work_reference"])
    records = {r["unit_id"]: r for s in admission["shards"] for r in s["rows"]}
    fitted = work["branches"]["static"]["data"]["fitted_heads_reference"]
    out = []
    test = [r for r in features if r["role"] == "TEST" and r["token_count"]]
    tokens = [read(records[r["unit_id"]]["statistics_reference"])["token_statistics"] for r in test]
    for gauge in ["original", "constant", "alternating"]:
        xx = []
        for r, tt in zip(test, tokens, strict=True):
            c = (
                np.zeros(len(tt))
                if gauge == "original"
                else np.full(len(tt), 3.0)
                if gauge == "constant"
                else 3.0 * (-1.0) ** np.arange(len(tt))
            )
            x = list(r["features"])
            x[4] = float(np.mean([-t["logsumexp"] - v for t, v in zip(tt, c, strict=True)]))
            x[5] = (
                float(
                    np.mean(
                        [
                            abs(-a["selected_logit"] + b["logsumexp"] + v - u)
                            for a, b, u, v in zip(tt, tt[1:], c, c[1:])
                        ]
                    )
                )
                if len(tt) > 1
                else fitted["transform"]["median"][5]
            )
            xx.append(x)
        z = (np.asarray(xx) - fitted["transform"]["mean"]) / fitted["transform"]["scale"]
        for arm, head in fitted["heads"].items():
            logit = (
                np.column_stack([np.ones(len(z)), z[:, head["feature_indices"]]])
                @ head["coefficients"]
                / head["temperature"]
            )
            out.append(
                dict(
                    gauge=gauge,
                    arm=arm,
                    **metrics(expit(logit), [labels[r["unit_id"]] for r in test], logit),
                )
            )
    return out


def reduce(work: Json) -> Json:
    """A missing producer blocks its branch without erasing another complete audit."""
    from carnot.reporting.decision_audit_slices_v822 import secondary

    out: Json = dict(
        rows=[],
        brier_components=[],
        static_bounds=[],
        learning_bounds=[],
        entropy_bounds=[],
        gauge_rows=[],
        entropy_reference_rows=[],
        static_audit_complete_score=0,
        learning_audit_complete_score=0,
        energy_increment_score=0,
        learning_signal_score=0,
        entropy_reference_complete_score=0,
        entropy_reference_signal_score=0,
        effective_support=dict(static_qids=0, future_qids=0, retention_qids=0, streams=0),
    )
    b = work["branches"]
    if not b["admission"]["available"]:
        return dict(out, **secondary(work, out, {}))
    labels = {
        r["unit_id"]: r["annotator1"] for r in b["admission"]["data"]["evaluator_reference"]["rows"]
    }
    features = b["admission"]["data"]["static_features_reference"]["rows"]
    if b["static"]["available"]:
        out.update(static_reduce(work, labels))
        out.update(entropy_reduce(features, out["rows"], labels))
        out["gauge_rows"] = gauges(work, features, labels)
        out["effective_support"]["static_qids"] = len({r["qid"] for r in out["rows"]})
    if b["learning"]["available"]:
        learning = learning_reduce(work, labels)
        out["rows"].extend(learning.pop("rows"))
        out["brier_components"].extend(learning.pop("brier_components"))
        out.update(learning)
        out["effective_support"].update(
            future_qids=len({r["qid"] for r in out["rows"] if r.get("group", 0) >= 1}),
            retention_qids=len({r["qid"] for r in out["retention_rows"]}),
            streams=len({r["stream_id"] for r in out["retention_rows"]}),
        )
    out.update(secondary(work, out, labels))
    return out
