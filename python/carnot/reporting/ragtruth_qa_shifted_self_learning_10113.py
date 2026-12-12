"""Causal QA adaptation keeps evaluator labels outside the learning process.

Spline residuals use released training answers. Diagnostic shadows provide no deployment certificate.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import UTC, datetime
import json
import os
import re
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

from coverage import Coverage
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.special import expit

from carnot.reporting.acl_shifted_self_learning_9988 import (
    read,
    ref,
    require,
    typed,
    verifier_check,
)
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file
from carnot.reporting.truthfulqa_shifted_self_learning_10027 import archived_logits
from carnot.reporting.prmbench_prospective_energy_9868 import raw_score as legacy_score
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_10113_v851_ragtruth_qa_shifted_self_learning"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v851_ragtruth_qa_shifted_self_learning_10113.py"
SPEC = "openspec/capabilities/v851-ragtruth-qa-shifted-self-learning-10113/spec.md"
OWNED = ["python/carnot/reporting/ragtruth_qa_shifted_self_learning_10113.py", CLI]
POLICY = "current_milestone_only_v1"
ORIGINS = ("summary", "halueval")
ARMS = [
    f"{kind}_from_{o}"
    for kind in ("frozen", "spline_refit", "kan_cl", "probability")
    for o in ORIGINS
]
SHADOWS = ("compcrc", "retrieval_coverage", "rank_gap", "ca_ocrc", "score", "scope", "pace")
PINS = {
    "results/experiment_10111_v851_ragtruth_qa_admission.json": "sha256:435c611c5b5126210522157b00a10a72e3f7c80668757b4e7cea63ac5dd04d33",
    "results/experiment_10098_v850_ragtruth_summary_prospective_energy.json": "sha256:d7d3b525e91da13c021bab3bfe48fad5aa85ac19c4fafad445750746260a8cf2",
    "results/experiment_9825_v830_qa_prospective_energy.json": "sha256:a0dbc712823fc547937a4f5e7b7722ae13c1520000a0bd2e27232dc0aecdcd2a",
}

REQUIRED = {
    "owned_pytest",
    "coverage_combine",
    "owned_statement_coverage",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "ast_importers",
    "recovery",
    "cold_replay",
    "verifier_check",
    "row_lint",
}


def progress(phase: str) -> None:
    """Flush timestamps so an operator can detect a stalled phase."""
    print(f"[exp10113] phase={phase} timestamp={datetime.now(UTC).isoformat()}", flush=True)


def envelope(work: Json) -> Json:
    """Distinguish cached model evidence from fresh generator inference."""
    return dict(
        experiment_id=10113,
        task_id="exp10113-ragtruth-qa-shifted-self-learning",
        milestone="2026.12.851",
        gate_policy=POLICY,
        random_seed=10113,
        target_model=deepcopy(work["target_model"]),
        MODEL_SPECS=[],
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
    )


def public_rows(receipt: Json) -> list[Json]:
    """Decode public fields only, because roster annotation fields have no learning authority."""
    path = Path(receipt["path"])
    require(sha256_file(path) == receipt["sha256"], "public_hash_drift")
    fields = {
        "item_id",
        "source_id",
        "static_role",
        "selection_order",
        "answer_token_count",
        "context_sha256",
        "source_row_id",
        "source_split",
        "answer",
    }
    rows = []
    row: Json = {}
    with path.open() as stream:
        for line in stream:
            if line == '  "rows": [\n':
                break
        for line in stream:
            if line in ("  ],\n", "  ]\n"):
                break
            match = re.match(r'^      "([a-z_0-9]+)": (.*?)(?:,)?\s*$', line)
            if match and match[1] in fields:
                row[match[1]] = json.loads(match[2].removesuffix(","))
            if line in ("    },\n", "    }\n"):
                rows.append(row)
                row = {}
    require(bool(rows) and all("item_id" in r for r in rows), "public_row_schema")
    return rows


def source(root: Path) -> Json:
    """Authenticate both transfer paths without decoding target annotations."""
    progress("authentication_before")
    references = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    admission, summary, halueval = [read(r) for r in references]
    require(
        [a["experiment_id"] for a in (admission, summary, halueval)] == [10111, 10098, 9825],
        "authority_identity",
    )
    require(
        admission["ragtruth_qa_admission_ready_score"] == 1
        and admission["label_access_count"] == 0
        and admission["evaluator_vault_unopened"] is True,
        "admission_not_blind",
    )
    authority_ref = admission["source_references"][0]
    authority = read(authority_ref)
    require(
        authority["experiment_id"] == 10104 and authority["evaluator_vault_unopened"] is True,
        "cohort_authority",
    )
    data_ref, stream_ref, roster_ref = (
        admission["admitted_dataset_reference"],
        admission["online_view_reference"],
        authority["public_roster_reference"],
    )
    data, stream = [read(r) for r in (data_ref, stream_ref)]
    public = {r["item_id"]: r for r in public_rows(roster_ref)}
    require(len(data["rows"]) == len(public) == 600, "population")
    rows = []
    for row in data["rows"]:
        p = public[row["item_id"]]
        require(
            all(
                row[k] == p[k]
                for k in (
                    "static_role",
                    "selection_order",
                    "answer_token_count",
                    "context_sha256",
                    "source_id",
                )
            )
            and not any(k in row for k in ("label", "severity_tags", "hallucination_spans")),
            "public_identity",
        )
        rows.append(
            dict(
                row,
                source_row_id=p["source_row_id"],
                source_split=p["source_split"],
                response_sha256=canonical_hash(p["answer"]),
            )
        )
    require(len({r["item_id"] for r in rows}) == 600, "duplicate_item")
    require(
        [sum(r["static_role"] == role for r in rows) for role in ("TRAIN240", "CAL180", "TEST180")]
        == [240, 180, 180],
        "roles",
    )
    lookup = {r["item_id"]: i for i, r in enumerate(rows)}
    blocks = [[lookup[r["item_id"]] for r in b["rows"]] for b in stream["blocks"]]
    flat = [i for b in blocks for i in b]
    require(
        stream["block_count"] == len(blocks) == 8
        and stream["block_size"] == 30
        and stream["label_delay_blocks"] == 1
        and stream["stream_role"] == "STREAM240",
        "stream_schema",
    )
    require(
        len(flat) == len(set(flat)) == 240
        and set(flat) == {i for i, r in enumerate(rows) if r["static_role"] == "TRAIN240"},
        "stream_population",
    )
    require(
        not {rows[i]["source_id"] for i in flat}
        & {r["source_id"] for r in rows if r["static_role"] == "TEST180"},
        "source_overlap",
    )
    for block, view in enumerate(stream["blocks"]):
        require(
            view["block_id"] == block
            and view["fit_blocks"] == list(range(block))
            and len(blocks[block]) == 30
            and view["stratum_counts"] == dict(short=10, medium=10, long=10),
            "causal_view",
        )
        for j, row in enumerate(view["rows"]):
            require(
                all(
                    row[k] == data["rows"][blocks[block][j]][k]
                    for k in data["rows"][blocks[block][j]]
                )
                and row["stream_order"] == block * 30 + j,
                "stream_order",
            )
    config = admission["qualified_runtime_config_pad1024"]
    require(
        config["pad_length"] == 1024
        and config["llama_kwargs"]["n_batch"] == config["llama_kwargs"]["n_ubatch"] == 512,
        "target_regime",
    )
    priors: Json = {}
    designs: Json = {}
    pads = dict(ragtruth=1024)
    knots = np.r_[np.repeat(-3.0, 3), np.linspace(-3, 3, 9), np.repeat(3.0, 3)]
    transforms = {}
    for key, width in (("localized_contrastive_energy", 16), ("probability_length_rich", 14)):
        x = np.asarray([r["features"][key] for r in rows], dtype=float)
        require(x.shape == (600, width) and np.isfinite(x).all(), "feature_schema")
        center, scale = x[blocks[0]].mean(0), x[blocks[0]].std(0)
        scale[scale == 0] = 1
        transforms[key] = np.clip((x - center) / scale, -8, 8)
    for name, prior, support, pad in (
        ("summary", summary, 180, 1024),
        ("halueval", halueval, 450, 512),
    ):
        prior_admission_ref = prior["source_references"]["admission"]
        old_config = read(prior_admission_ref)[f"qualified_runtime_config_pad{pad}"]
        require(
            old_config["pad_length"] == pad
            and old_config["llama_kwargs"]["n_batch"]
            == old_config["llama_kwargs"]["n_ubatch"]
            == 512
            and old_config["llama_kwargs"]["model_path"] == config["llama_kwargs"]["model_path"],
            "prior_regime",
        )
        pads[name] = pad
        head_ref = prior["fitted_heads_reference"]
        require(
            name != "summary"
            or head_ref["sha256"]
            == "sha256:9137450ddc0e60b9b879c2278005ab8c3943c3580c4634b144054b8774fc9731",
            "summary_head_pin",
        )
        heads = read(head_ref)["heads"]
        for kind, key in (
            ("spline", "kan_tsl_energy"),
            ("probability", "probability_length_rich"),
        ):
            head = heads[key]
            require(
                head["fit_role"] == f"TRAIN{support}" and head["training_support"] == support,
                "prior_schema",
            )
            raw = (
                archived_logits(head, rows, False)
                if head["kind"] == "kan_tsl_energy"
                else legacy_score(head, rows)
            )
            cal = head["calibration"]
            z = cal.get("platt_slope", 1.0) * raw / cal["temperature"] + cal.get(
                "platt_intercept", 0.0
            )
            require(np.isfinite(z).all(), "prior_nonfinite")
            name_key = name if kind == "spline" else f"{kind}_from_{name}"
            priors[name_key] = z.tolist()
            if kind == "spline":
                basis = BSpline.design_matrix(np.clip(z / 3, -3, 3), knots, 3).toarray()
                design = np.column_stack(
                    (np.ones(600), transforms["localized_contrastive_energy"], basis)
                )
            else:
                x = transforms["probability_length_rich"]
                design = np.column_stack((np.ones(600), x))
            designs[name_key] = design.tolist()
        references.extend([prior_admission_ref, head_ref])
    train_ref = authority["source_references"]["response"]
    references.extend([authority_ref, data_ref, stream_ref, roster_ref, train_ref])
    progress("authentication_after TEST180_unopened")
    return dict(
        rows=rows,
        blocks=blocks,
        priors=priors,
        designs=designs,
        pad_lengths=pads,
        train_reference=train_ref,
        source_references=references,
        target_model=admission["target_model"],
        regime_comparison=dict(
            target="RAGTruth/QA C2=(1024,512)",
            hypotheses=dict(
                summary=dict(
                    source="RAGTruth/Summary",
                    task="cross_task",
                    family="same_family",
                    runtime="C2->C2",
                ),
                halueval=dict(
                    source="HaluEval/qa",
                    task="same_task",
                    family="cross_family",
                    runtime="C0->C2",
                ),
            ),
            zero_shift_context="Exp10064 reports exact C2 versus C0 logit shift 0.0. This run uses cached C2 features. No fresh equivalence test runs.",
        ),
    )


def read_labels(work: Json, indices: list[int], role: str, severities: Json | None = None) -> Json:
    """Decode only released response lines; inspect other lines only for their public ID."""
    rows = [work["rows"][i] for i in indices]
    require(
        role == "TRAIN240"
        and bool(rows)
        and all(r["static_role"] == role and r["source_split"] == "train" for r in rows),
        "forbidden_label_role",
    )
    receipt = work["train_reference"]
    path = Path(receipt["path"])
    require(sha256_file(path) == receipt["sha256"], "train_hash_drift")
    wanted = {r["source_row_id"]: r for r in rows}
    require(len(wanted) == len(rows), "duplicate_release")
    result = {}
    with path.open("rb") as stream:
        for line in stream:
            match = re.match(rb'\s*\{\s*"id"\s*:\s*"([^"\\]+)"', line)
            require(match is not None, "source_id_schema")
            item_id = match[1].decode() if match else ""
            if item_id not in wanted:
                continue
            value = json.loads(line)
            row = wanted[item_id]
            require(
                value["split"] == "train"
                and value["source_id"] == row["source_id"]
                and canonical_hash(value["response"]) == row["response_sha256"],
                "source_answer_drift",
            )
            tags = [s["label_type"] for s in value["labels"]]
            require(
                all(
                    t
                    in (
                        "Evident Conflict",
                        "Evident Baseless Info",
                        "Subtle Conflict",
                        "Subtle Baseless Info",
                    )
                    for t in tags
                ),
                "severity_schema",
            )
            result[row["item_id"]] = int(bool(tags))
            if severities is not None:
                severities[row["item_id"]] = max(
                    [2 if t.startswith("Evident") else 1 for t in tags], default=0
                )
    require(len(result) == len(rows), "missing_training_answer")
    return result


def prior_key(arm: str) -> str:
    """Keep matched control inputs separate from the spline inputs."""
    return arm if arm.startswith("probability") else origin(arm)


def origin(arm: str) -> str:
    """Keep prior states separate throughout fitting and replay."""
    return arm.rsplit("_from_", 1)[1]


def initial(work: Json) -> Json:
    """Zero residuals preserve each archived spline prediction exactly."""
    width = len(work["designs"]["summary"][0])
    return dict(
        request_hash=canonical_hash(work),
        block=0,
        phase="predict",
        heads={a: [0.0] * len(work["designs"][prior_key(a)][0]) for a in ARMS},
        consolidation={
            o: dict(importance=[0.0] * width, anchor=[0.0] * width, updates=0) for o in ORIGINS
        },
        block_heads=[],
        predictions=[],
        test_predictions=[],
        outcomes={},
        severities={},
        guards=[],
        events=[],
        rows=[],
    )


def logits(work: Json, theta: Any, arm: str, indices: list[int]) -> Any:
    """Add a bounded feature residual to the archived calibrated logit."""
    prior = np.asarray(work["priors"][prior_key(arm)])[indices]
    return (
        prior
        if arm.startswith("frozen")
        else prior + np.asarray(work["designs"][prior_key(arm)])[indices] @ np.asarray(theta)
    )


def predict(work: Json, state: Json, indices: list[int], role: str, block: int) -> list[Json]:
    """Keep outcomes absent from the prospective prediction interface."""
    return [
        dict(
            item_id=work["rows"][i]["item_id"],
            arm=arm,
            role=role,
            block=block,
            p_error=float(p),
            decision=typed(float(p), work["rows"][i]["answer_token_count"] == 0),
        )
        for arm in ARMS
        for i, p in zip(
            indices, expit(logits(work, state["heads"][arm], arm, indices)), strict=True
        )
    ]


def objective(
    theta: Any, x: Any, z: Any, y: Any, importance: Any, anchor: Any
) -> tuple[float, Any]:
    """Knot anchoring limits changes where released blocks supplied evidence."""
    score = z + x @ theta
    delta = theta - anchor
    loss = (
        np.mean(np.logaddexp(0, score) - y * score)
        + 0.005 * (theta @ theta)
        + 0.5 * np.sum(importance * delta**2)
    )
    gradient = x.T @ (expit(score) - y) / len(y) + 0.01 * theta + importance * delta
    return float(loss), gradient


def update(work: Json, state: Json, observed: Json) -> None:
    """Accept fits only when released-training log loss does not increase."""
    block = state["block"]
    require(
        set(observed) == {work["rows"][i]["item_id"] for i in work["blocks"][block]},
        "release_scope",
    )
    indices = [i for b in work["blocks"][: block + 1] for i in b]
    previous = {work["rows"][i]["item_id"] for b in work["blocks"][:block] for i in b}
    require(
        set(state["outcomes"]) == previous
        and all(type(v) is int and v in (0, 1) for v in observed.values()),
        "unreleased_label",
    )
    targets = dict(state["outcomes"], **observed)
    y = np.asarray([targets[work["rows"][i]["item_id"]] for i in indices])
    for arm in [a for a in ARMS if not a.startswith("frozen")]:
        o = origin(arm)
        x, z = (
            np.asarray(work["designs"][prior_key(arm)])[indices],
            np.asarray(work["priors"][prior_key(arm)])[indices],
        )
        old = np.asarray(state["heads"][arm])
        context = state["consolidation"][o]
        importance = (
            np.asarray(context["importance"]) if arm.startswith("kan_cl") else np.zeros_like(old)
        )
        anchor = np.asarray(context["anchor"]) if arm.startswith("kan_cl") else np.zeros_like(old)
        mask = np.exp(-0.1 * importance)
        result = minimize(
            lambda delta: (
                objective(old + mask * delta, x, z, y, importance, anchor)[0],
                objective(old + mask * delta, x, z, y, importance, anchor)[1] * mask,
            ),
            np.zeros_like(old),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=160, ftol=1e-12),
        )
        candidate = old + mask * result.x
        require(np.isfinite(candidate).all(), "nonfinite_fit")
        losses = [
            float(np.mean(np.logaddexp(0, z + x @ w) - y * (z + x @ w))) for w in (old, candidate)
        ]
        accepted = losses[1] <= losses[0]
        state["heads"][arm] = (candidate if accepted else old).tolist()
        state["guards"].append(
            dict(
                arm=arm,
                block=block,
                before_loss=losses[0],
                candidate_loss=losses[1],
                after_loss=losses[int(accepted)],
                accepted=accepted,
                optimizer_success=bool(result.success),
            )
        )
        if arm.startswith("kan_cl"):
            current = work["blocks"][block]
            basis = np.asarray(work["designs"][o])[current]
            error = expit(logits(work, state["heads"][arm], arm, current)) - np.asarray(
                [observed[work["rows"][i]["item_id"]] for i in current]
            )
            fisher = np.mean((error[:, None] * basis[:, 17:]) ** 2, axis=0)
            mass = np.mean(np.abs(basis[:, 17:]), axis=0)
            importance[17:] += 0.5 * (
                fisher / max(float(fisher.mean()), 1e-12) + mass / max(float(mass.mean()), 1e-12)
            )
            context.update(
                importance=importance.tolist(),
                anchor=state["heads"][arm].copy(),
                updates=context["updates"] + 1,
            )
    for arm in ARMS:
        predictions = [r for r in state["predictions"] if r["block"] == block and r["arm"] == arm]
        p = np.asarray([r["p_error"] for r in predictions])
        y_block = np.asarray([observed[r["item_id"]] for r in predictions])
        state["rows"].append(
            dict(
                arm=arm,
                block=block,
                n=30,
                brier=float(np.mean((p - y_block) ** 2)),
                logloss=float(
                    -np.mean(
                        y_block * np.log(np.maximum(p, 1e-15))
                        + (1 - y_block) * np.log(np.maximum(1 - p, 1e-15))
                    )
                ),
            )
        )


def shadow_trajectory(work: Json, state: Json, prior: str) -> Json:
    """Use earlier feedback for diagnostic controls. No paper guarantee applies."""
    before = canonical_hash(state)
    summaries: Json = {
        name: dict(
            non_interfering=True,
            affects_predictions=False,
            affects_updates=False,
            formal_guarantee_claimed=False,
            trace=[],
        )
        for name in SHADOWS
    }
    old_p: list[float] = []
    old_y: list[int] = []
    old_distance: list[float] = []
    radius = 0.5
    for block in range(state["block"]):
        progress(f"shadow_{prior}_block_{block}_before")
        p_history, y_history = np.asarray(old_p), np.asarray(old_y)
        common = dict(
            block=block, prior_support=len(old_y), prior=prior, fit_blocks=list(range(block))
        )
        current = [
            r
            for r in state["predictions"]
            if r["block"] == block and r["arm"] == f"kan_cl_from_{prior}"
        ]
        p = np.asarray([r["p_error"] for r in current])
        y = np.asarray([state["outcomes"][r["item_id"]] for r in current])
        public = [work["rows"][i] for i in work["blocks"][block]]
        risk = float(y_history.mean()) if old_y else None
        compensation = float(np.mean(y_history - p_history)) if old_y else 0.0
        summaries["compcrc"]["trace"].append(
            dict(
                common,
                prior_error_rate=risk,
                compensation_before=compensation,
                scope="Released-risk compensation proxy. No CompCRC reproduction or certificate.",
            )
        )
        summaries["retrieval_coverage"]["trace"].append(
            dict(
                common,
                answer_word_recall=float(
                    np.mean([r["features"]["retrieval_answer_word_recall"][0] for r in public])
                ),
                question_word_recall=float(
                    np.mean([r["features"]["retrieval_question_word_recall"][0] for r in public])
                ),
                scope="Public lexical coverage proxy for 2610.22615. No semantic drift or factual support measurement.",
            )
        )
        summaries["rank_gap"]["trace"].append(
            dict(
                common,
                mean_adjacent_rank_gaps={
                    mode: [
                        float(
                            np.mean([r["features"][f"{mode}_rank_gap_{rank}"][0] for r in public])
                        )
                        for rank in range(1, 5)
                    ]
                    for mode in ("conditional", "unconditional")
                },
                scope="Public adjacent-rank proxy for 2612.12950. No trained rank-gap detector.",
            )
        )
        selected = np.random.default_rng(10113 + block).choice(30, 15, replace=False)
        radius_before = radius
        feedback = float(np.mean(y[selected] - 0.1))
        radius = float(np.clip(radius + 0.05 * feedback, 0, 1))
        summaries["ca_ocrc"]["trace"].append(
            dict(
                common,
                radius_before=radius_before,
                radius_after_release=radius,
                capacity=15,
                inclusion_probability=0.5,
                selected_positions=selected.tolist(),
                feedback_after_release=feedback,
                scope="Fixed-capacity delayed feedback proxy. No CA-OCRC theorem or deployment certificate.",
            )
        )
        summaries["score"]["trace"].append(
            dict(
                common,
                mean_public_attribution=float(
                    np.mean([r["features"]["critical_token_attribution"][0] for r in public])
                ),
                prior_error_rate=risk,
                scope="SCoRE attribution proxy. No trained critical-token selector or Ising inference.",
            )
        )
        summaries["scope"]["trace"].append(
            dict(
                common,
                mean_public_local_drop=float(
                    np.mean([r["features"]["local_log_prob_drop"][0] for r in public])
                ),
                scope="SCOPE local-change proxy. No trained sentence scope classifier.",
            )
        )
        distance = [r["pace_relative_mahalanobis"] for r in public]
        summaries["pace"]["trace"].append(
            dict(
                common,
                distance_threshold_before=float(np.quantile(old_distance, 0.95))
                if old_distance
                else None,
                mean_relative_mahalanobis=float(np.mean(distance)),
                scope="Public covariance distance diagnostic. No deployment guarantee.",
            )
        )
        old_p.extend(p.tolist())
        old_y.extend(y.tolist())
        old_distance.extend(distance)
        progress(f"shadow_{prior}_block_{block}_after")
    require(canonical_hash(state) == before, "shadow_interference")
    return summaries


def shadows(work: Json, state: Json) -> Json:
    """Keep separate diagnostic histories for both source priors."""
    trajectories = [shadow_trajectory(work, state, prior) for prior in ORIGINS]
    return {
        name: dict(
            trajectories[0][name],
            trace=[row for trajectory in trajectories for row in trajectory[name]["trace"]],
        )
        for name in SHADOWS
    }


def save(path: Path, state: Json) -> None:
    """Bind durable pending predictions to their exact state bytes."""
    atomic_json(path, dict(state=state, sha256=canonical_hash(state)))


def drive(work: Json, directory: Path, crash: bool = False, with_shadows: bool = False) -> Json:
    """Save each prediction block before its label release, including across hard exit."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "state.json"
    state = initial(work)
    if path.exists():
        checkpoint = json.loads(path.read_bytes())
        state = checkpoint["state"]
        require(
            checkpoint["sha256"] == canonical_hash(state)
            and state["request_hash"] == canonical_hash(work),
            "checkpoint_drift",
        )
    require(
        state["phase"] in ("predict", "release", "done")
        and len(state["outcomes"]) == state["block"] * 30,
        "checkpoint_phase",
    )
    while state["block"] < 8:
        block = state["block"]
        progress(f"block_{block + 1}_before")
        indices = work["blocks"][block]
        if state["phase"] == "predict":
            state["block_heads"].append(deepcopy(state["heads"]))
            state["predictions"].extend(predict(work, state, indices, "STREAM240", block))
            state["events"].append(
                dict(
                    kind="seal",
                    block=block,
                    released_support=len(state["outcomes"]),
                    prediction_sha256=canonical_hash(state["predictions"]),
                )
            )
            state["phase"] = "release"
            save(path, state)
        if crash and block == 3:
            progress("E2E_020_pending_block_4_exit73")
            os._exit(73)
        observed = read_labels(work, indices, "TRAIN240", state["severities"])
        update(work, state, observed)
        state["outcomes"].update(observed)
        state["events"].append(dict(kind="release", block=block, item_ids=list(observed)))
        state["block"] += 1
        state["phase"] = "predict" if state["block"] < 8 else "done"
        save(path, state)
        if with_shadows:
            atomic_json(directory / "shadows.json", shadows(work, state))
        progress(f"block_{block + 1}_after")
        if state["block"] % 3 == 0:
            progress(f"three_block_checkpoint={state['block']}")
    test = [i for i, r in enumerate(work["rows"]) if r["static_role"] == "TEST180"]
    state["test_predictions"] = predict(work, state, test, "TEST180", 8)
    save(path, state)
    return state


def run(name: str, argv: list[str], raw: Path, timeout: float) -> Json:
    """Report both boundaries around bounded child execution."""
    progress(name + "_before")
    raw.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    out, err = raw / (name + ".stdout"), raw / (name + ".stderr")
    timed_out = False
    with out.open("w") as stdout, err.open("w") as stderr:
        child = subprocess.Popen(
            argv,
            cwd="/tmp" if name == "cold_replay" else ROOT,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
            env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            if name == "cold_replay"
            else None,
        )
        while True:
            remaining = timeout - (time.monotonic() - began)
            if remaining <= 0:
                timed_out = True
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                break
            try:
                child.wait(timeout=min(45.0, remaining))
                break
            except subprocess.TimeoutExpired:
                progress(name + "_heartbeat")
    progress(name + "_after")
    return dict(
        name=name,
        argv=argv,
        passed=child.returncode == 0 and not timed_out,
        exit_code=child.returncode,
        timed_out=timed_out,
        wall_time_s=time.monotonic() - began,
        stdout_reference=ref(out),
        stderr_reference=ref(err),
    )


def recover(work: Json, raw: Path) -> Json:
    """Compare separate processes, including a real exit73 before feedback."""
    progress("E2E_020_before")
    atomic_json(raw / "request.json", work)
    receipts = []
    for name, folder, flags in (
        ("full", "full", ["--shadows"]),
        ("crash", "resume", ["--crash"]),
        ("resume", "resume", []),
    ):
        argv = [
            sys.executable,
            "-u",
            str(ROOT / CLI),
            "--worker",
            str(raw / "request.json"),
            "--raw",
            str(raw / folder),
            *flags,
        ]
        receipts.append(run(name, argv, raw / "logs", 240))
        if name == "crash":
            pending = json.loads((raw / folder / "state.json").read_bytes())["state"]
    full_bytes, resumed_bytes = [
        (raw / folder / "state.json").read_bytes() for folder in ("full", "resume")
    ]
    full, resumed = [json.loads(b)["state"] for b in (full_bytes, resumed_bytes)]
    diff = max(
        abs(a["p_error"] - b["p_error"])
        for a, b in zip(
            full["predictions"] + full["test_predictions"],
            resumed["predictions"] + resumed["test_predictions"],
            strict=True,
        )
    )
    passed = (
        [r["exit_code"] for r in receipts] == [0, 73, 0]
        and not any(r["timed_out"] for r in receipts)
        and full_bytes == resumed_bytes
        and diff == 0.0
        and pending["phase"] == "release"
        and pending["block"] == 3
        and len(pending["outcomes"]) == 90
    )
    progress(f"E2E_020_after diff={diff} passed={passed}")
    require(passed, "crash_recovery_failed")
    return dict(
        state=full,
        passed=passed,
        max_abs_diff=diff,
        shadow_non_interference_max_abs_diff=diff,
        checkpoint_bytes_identical=full_bytes == resumed_bytes,
        receipts=receipts,
        pending_block=pending["block"],
    )


def export(work: Json, recovery: Json, raw: Path) -> Json:
    """Seal prospective probabilities with their public inputs and learned states."""
    progress("prediction_sealing_before")
    state = recovery["state"]
    public_work = {k: work[k] for k in ("rows", "blocks", "priors", "designs")}
    heads = dict(
        heads=state["heads"], block_heads=state["block_heads"], consolidation=state["consolidation"]
    )
    predictions = dict(predictions=state["predictions"], test_predictions=state["test_predictions"])
    for name, value in (("work", public_work), ("heads", heads), ("predictions", predictions)):
        atomic_json(raw / (name + ".json"), value)
    seal = dict(
        envelope(work),
        work_reference=ref(raw / "work.json"),
        heads_reference=ref(raw / "heads.json"),
        predictions_reference=ref(raw / "predictions.json"),
        code_references=[ref(ROOT / p) for p in OWNED],
        test_label_access_count=0,
        evaluator_vault_opened=False,
        evaluator_vault_unopened=True,
    )
    atomic_json(raw / "seal.json", seal)
    progress("prediction_sealing_after TEST180_unopened")
    return dict(
        online_heads_reference=ref(raw / "heads.json"),
        online_seal_reference=ref(raw / "seal.json"),
        online_predictions_reference=ref(raw / "predictions.json"),
        sealed_online_predictions_reference=ref(raw / "seal.json"),
        reproducibility_checksum=canonical_hash(
            dict(work=public_work, heads=heads, predictions=predictions)
        ),
    )


def replay(path: str) -> Json:
    """Recompute sealed probabilities without any source answer access."""
    value = json.loads(Path(path).read_bytes())
    seal = read(value["online_seal_reference"]) if "online_seal_reference" in value else value
    require(
        seal["experiment_id"] == 10113
        and seal["task_id"] == "exp10113-ragtruth-qa-shifted-self-learning"
        and seal["milestone"] == "2026.12.851",
        "seal_identity",
    )
    for receipt in seal["code_references"]:
        require(sha256_file(Path(receipt["path"])) == receipt["sha256"], "code_drift")
    work, heads, predictions = [
        read(seal[k]) for k in ("work_reference", "heads_reference", "predictions_reference")
    ]
    expected = []
    for block, indices in enumerate(work["blocks"]):
        expected.extend(
            predict(work, dict(heads=heads["block_heads"][block]), indices, "STREAM240", block)
        )
    test = [i for i, r in enumerate(work["rows"]) if r["static_role"] == "TEST180"]
    test_predictions = predict(work, heads, test, "TEST180", 8)
    require(
        predictions == dict(predictions=expected, test_predictions=test_predictions),
        "prediction_drift",
    )
    checksum = canonical_hash(dict(work=work, heads=heads, predictions=predictions))
    require(value.get("reproducibility_checksum", checksum) == checksum, "checksum_drift")
    return dict(
        passed=True,
        replay_passed=True,
        max_abs_diff=0.0,
        test_label_access_count=0,
        reproducibility_checksum=checksum,
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Gate owned code and AST consumers with complete statement coverage."""
    raw.mkdir(parents=True, exist_ok=True)
    config = raw / "coverage.ini"
    config.write_text(
        "[run]\nparallel=true\npatch=subprocess, _exit\ninclude="
        + ",".join(str(ROOT / p) for p in OWNED)
        + "\n[report]\nexclude_lines=\n"
    )
    existing = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in existing if p.startswith("tests/"))})
    py = str(ROOT / ".venv/bin/python")
    jobs = [
        (
            "owned_pytest",
            [
                "env",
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
        (
            "coverage_combine",
            [
                py,
                "-m",
                "coverage",
                "combine",
                "--rcfile=" + str(config),
                "--data-file=" + str(raw / ".coverage"),
                str(raw),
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
    ]
    checks = [run(name, argv, raw / "logs", 300) for name, argv in jobs]
    checks.append(
        dict(
            name="ast_importers",
            passed=all(p in tests for p in existing),
            observed=existing,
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
        per_file=files,
        excluded=sum(len(f["excluded"]) for f in files),
        data_reference=ref(raw / ".coverage"),
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and missing_count == 0 and coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    return checks, coverage


def ready(checks: list[Json], coverage: Json, recovery: Json) -> int:
    """Keep missing checks and health outcomes outside successful readiness."""
    return int(
        REQUIRED <= {r["name"] for r in checks}
        and all(r["passed"] for r in checks)
        and coverage["percent_covered"] == 100.0
        and recovery["passed"]
    )


def health_run(raw: Path) -> Json:
    """Record bounded repository health after all owned gates."""
    receipt = run(
        "repository_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], raw, 120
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


def build(
    work: Json,
    recovery: Json,
    references: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    phases: Json,
    began: float,
    utc_origin: str,
) -> Json:
    """Report prequential evidence while heldout efficacy stays unmeasured."""
    state = recovery["state"]
    summaries = shadows(work, state)
    comparison = []
    for arm in ARMS:
        rows = [r for r in state["rows"] if r["arm"] == arm]
        comparison.append(
            dict(
                arm=arm,
                prior=origin(arm),
                n=240,
                brier=float(np.mean([r["brier"] for r in rows])),
                logloss=float(np.mean([r["logloss"] for r in rows])),
            )
        )
    ended = datetime.now(UTC).isoformat()
    duration = time.monotonic() - began
    return dict(
        envelope(work),
        **references,
        honest_verdict="null_prospective_online_predictions_sealed_test180_unopened",
        verdict_class="null",
        inference_substrate="deterministic_cpu_cached_logit_spline_adaptation",
        phase_timings_s=deepcopy(phases),
        task_timestamps=dict(started_at_utc=utc_origin, ended_at_utc=ended, wall_time_s=duration),
        task_clock_reference=dict(clock="time.monotonic", origin_s=began, utc_origin=utc_origin),
        runner_identity=dict(
            pid=os.getpid(),
            executable=sys.executable,
            entrypoint=CLI,
            code_references=[ref(ROOT / p) for p in OWNED],
        ),
        duration_s=duration,
        generated_tokens=0,
        health_run=health,
        ragtruth_qa_online_predictions_ready_score=ready(checks, coverage, recovery),
        stream_item_count=240,
        delayed_block_count=8,
        prior_comparison_summary=comparison,
        pad_lengths=work["pad_lengths"],
        shadow_non_interference_max_abs_diff=recovery["shadow_non_interference_max_abs_diff"],
        compcrc_shadow_summary=summaries["compcrc"],
        ca_ocrc_shadow_summary=summaries["ca_ocrc"],
        shadow_summaries=summaries,
        e2e_020_recovery_exit_code=73,
        e2e_020_recovery_max_abs_diff=recovery["max_abs_diff"],
        crash_recovery_receipts=recovery["receipts"],
        recovery_evidence={k: v for k, v in recovery.items() if k != "state"},
        test_label_access_count=0,
        evaluator_vault_opened=False,
        evaluator_vault_unopened=True,
        rows=state["rows"],
        per_unit_rows=[
            dict(
                r,
                released_label=state["outcomes"][r["item_id"]],
                brier=(r["p_error"] - state["outcomes"][r["item_id"]]) ** 2,
            )
            for r in state["predictions"]
        ],
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        source_references=work["source_references"],
        regime_comparison=work["regime_comparison"],
        training_label_access_count=len(state["outcomes"]),
        calibration_label_access_count=0,
        test_item_count=180,
        shadow_limitations="Paper-inspired proxies only. No formal risk, FDR, or deployment guarantee applies.",
        shadow_citations=dict(
            compcrc="diagnostic_compensated_risk_proxy",
            retrieval_coverage="2610.22615",
            rank_gap="2612.12950",
            ca_ocrc="2611.17059",
            score="2603.24704",
            scope="2602.13110",
            pace="public_covariance_distance_proxy",
        ),
        kan_cl_citation="https://arxiv.org/abs/2605.12306",
        methodology="Fit residual heads from released TRAIN240 only. Compare both frozen priors and matched online controls. KAN-CL anchors spline knots using Fisher and activation importance. Prediction seals precede feedback. TEST180 efficacy stays unmeasured.",
    )


def main(
    argv: list[str] | None = None,
    started: float | None = None,
    utc_origin: str | None = None,
    phase_timings_s: Json | None = None,
) -> int:
    """Publish only after causal measurement and every owned gate complete."""
    began = time.monotonic() if started is None else started
    started_utc = utc_origin or datetime.now(UTC).isoformat()
    phases = {} if phase_timings_s is None else phase_timings_s
    progress("runner_entry")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261211")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--crash", action="store_true")
    parser.add_argument("--shadows", action="store_true")
    parser.add_argument("--cold-replay")
    args = parser.parse_args(argv)
    if args.worker:
        require(args.raw is not None, "worker_needs_raw")
        drive(dict(json.loads(args.worker.read_bytes())), args.raw, args.crash, args.shadows)
        return 0
    if args.cold_replay:
        print(json.dumps(replay(args.cold_replay)), flush=True)
        return 0
    if args.date != "20261211":
        parser.error("date must be 20261211")
    raw = args.raw or ROOT / "results/raw" / NAME / str(time.time_ns())
    atomic_json(
        raw / "runner_entry.json",
        dict(started_at_utc=started_utc, origin_s=began, phase_timings_s=phases),
    )

    def boundary(name: str) -> None:
        end = time.monotonic() - began
        start = next(reversed(phases.values()))["end_s"] if phases else 0.0
        phases[name] = dict(start_s=start, end_s=end, duration_s=end - start)
        atomic_json(raw / "phase_timings.json", phases)
        progress(name + "_after")

    boundary("launch")
    work = source(ROOT)
    boundary("authentication")
    recovery = recover(work, raw / "recovery")
    references = export(work, recovery, raw / "sealed")
    require(time.monotonic() - began < 3300, "measurement_safety_budget")
    boundary("measurement")
    checks, coverage = qualify(raw / "checks")
    checks.append(dict(name="recovery", passed=recovery["passed"]))
    boundary("owned_checks")
    checks.append(
        run(
            "cold_replay",
            [
                sys.executable,
                str(ROOT / CLI),
                "--cold-replay",
                references["online_seal_reference"]["path"],
            ],
            raw / "artifact_gates",
            120,
        )
    )
    boundary("cold_replay")
    health: Json = dict(ran=[], failed=[], timeouts=[], affects_gate=False)
    candidate = raw / "candidate.json"
    atomic_json(
        candidate,
        build(work, recovery, references, checks, coverage, health, phases, began, started_utc),
    )
    for name, command_argv in (
        (
            "verifier_check",
            [sys.executable, "scripts/adversarial_verify.py", "--json", str(candidate)],
        ),
        (
            "row_lint",
            [sys.executable, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
        ),
    ):
        receipt = run(name, command_argv, raw / "artifact_gates", 120)
        checks.append(verifier_check(receipt) if name == "verifier_check" else receipt)
    require(ready(checks, coverage, recovery) == 1, "owned_gate_failed")
    boundary("artifact_gates")
    health = health_run(raw / "health")
    boundary("health")
    value = build(work, recovery, references, checks, coverage, health, phases, began, started_utc)
    atomic_json(candidate, value)
    for name, command_argv in (
        (
            "final_verifier",
            [sys.executable, "scripts/adversarial_verify.py", "--json", str(candidate)],
        ),
        (
            "final_rows",
            [sys.executable, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
        ),
    ):
        receipt = run(name, command_argv, raw / "publication", 120)
        require(
            (verifier_check(receipt) if name == "final_verifier" else receipt)["passed"],
            "publication_check_failed",
        )
    boundary("publication")
    value["phase_timings_s"] = deepcopy(phases)
    value["duration_s"] = time.monotonic() - began
    value["task_timestamps"]["wall_time_s"] = value["duration_s"]
    value["task_timestamps"]["ended_at_utc"] = datetime.now(UTC).isoformat()
    require(len(json.dumps(value).encode()) < 10_000_000, "primary_too_large")
    atomic_json(args.output, value)
    progress(
        f"FINAL ready=1 coverage={coverage['percent_covered']} recovery_diff=0.0 TEST180_labels=0 artifact={args.output}"
    )
    return 0
