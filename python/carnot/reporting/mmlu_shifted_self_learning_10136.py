"""Causal MMLU adaptation keeps evaluator labels outside the learning process.

Spline residuals use released training answers. Diagnostic shadows provide no deployment certificate.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import UTC, datetime
import json
import os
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
from carnot.reporting.mmlu_prospective_energy_10135 import authorized_annotations
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_10136_v853_mmlu_shifted_self_learning"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v853_mmlu_shifted_self_learning_10136.py"
SPEC = "openspec/capabilities/v853-mmlu-shifted-self-learning-10136/spec.md"
OWNED = ["python/carnot/reporting/mmlu_shifted_self_learning_10136.py", CLI]
POLICY = "current_milestone_only_v1"
ORIGINS = ("mmlupro", "ragtruth_qa")
ARMS = [
    f"{kind}_from_{o}"
    for kind in ("frozen", "spline_refit", "kan_cl", "probability")
    for o in ORIGINS
]
SHADOWS = ("compcrc", "exaul", "geoca", "ca_ocrc", "hallufield", "cpr", "pace")
PINS = {
    "results/experiment_10134_v853_mmlu_admission.json": "sha256:a377a70c915d1a252f8b3e3c58c969b2d319660e9c0c23b0eb0263bfdff685f8",
    "results/experiment_10118_v852_mmlu_cohort_authority.json": "sha256:25134d4b92c026dc6009086be664c5dad98c0c5b50ae0274ebd9af685d06d418",
    "results/experiment_9958_v840_mmlupro_prospective_energy.json": "sha256:5564f133af1104643b812570fc8d794255f317605d3e2d597dfe1dc0fb0a2c8c",
    "results/experiment_10112_v851_ragtruth_qa_prospective_energy.json": "sha256:d2392374c3c682080a848c8f468929a05eac2aea85cff600a3e72eacff6f5ee4",
    "results/experiment_10078_v849_zero_shift_chunked1024_runtime.json": "sha256:e65650af6f3311284f2046f54c47fc395d50eb50ee1bfcb1b3c682ac6026dba2",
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
    print(f"[exp10136] phase={phase} timestamp={datetime.now(UTC).isoformat()}", flush=True)


def envelope(work: Json) -> Json:
    """Distinguish cached model evidence from fresh generator inference."""
    return dict(
        experiment_id=10136,
        task_id="exp10136-mmlu-shifted-self-learning",
        milestone="2026.12.853",
        gate_policy=POLICY,
        random_seed=10136,
        target_model=deepcopy(work["target_model"]),
        MODEL_SPECS=[],
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
    )


def source(root: Path) -> Json:
    """Authenticate public features and prior heads before any feedback access."""
    progress("authentication_before")
    references = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    admission, authority, mmlupro, ragtruth_qa, runtime = [read(r) for r in references]
    require(
        [v["experiment_id"] for v in (admission, authority, mmlupro, ragtruth_qa, runtime)]
        == [10134, 10118, 9958, 10112, 10078],
        "authority_identity",
    )
    require(
        admission["mmlu_admission_ready_score"] == 1
        and admission["label_access_count"] == 0
        and admission["evaluator_vault_unopened"] is authority["evaluator_vault_unopened"] is True
        and runtime["parity_summary"]["passed"]
        and runtime["parity_summary"]["max_abs_c2_vs_c0_diff"] == 0.0,
        "authority_not_ready",
    )
    data_ref, stream_ref = [admission["admitted_views_reference"][k] for k in ("full", "online")]
    roster_ref = authority["public_roster_reference"]
    data, stream, public = [read(r) for r in (data_ref, stream_ref, roster_ref)]
    rows = deepcopy(data["rows"])
    require(len(rows) == len(public["rows"]) == 900, "population")
    fields = (
        "item_id",
        "static_role",
        "selection_order",
        "answer_token_count",
        "question_sha256",
        "subject",
        "macro_discipline",
    )
    for row, pub in zip(rows, public["rows"], strict=True):
        require(all(row[k] == pub[k] for k in fields) and "label" not in row, "public_identity")
        row.update({k: pub[k] for k in ("source_row_id", "source_split", "question", "answer")})
    require(
        len({r["item_id"] for r in rows}) == len({r["question_sha256"] for r in rows}) == 900
        and [r["selection_order"] for r in rows] == list(range(900))
        and [r["static_role"] for r in rows]
        == ["TRAIN360"] * 360 + ["CAL240"] * 240 + ["TEST300"] * 300,
        "roles",
    )
    lookup = {r["item_id"]: i for i, r in enumerate(rows)}
    blocks = [[lookup[r["item_id"]] for r in b["rows"]] for b in stream["blocks"]]
    flat = [i for b in blocks for i in b]
    require(
        stream["block_count"] == len(blocks) == 12
        and stream["block_size"] == 30
        and stream["label_delay_blocks"] == 1
        and stream["stream_role"] == "STREAM360"
        and len(flat) == len(set(flat)) == 360
        and set(flat) == set(range(360)),
        "stream_schema",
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
    priors: Json = {}
    designs: Json = {}
    knots = np.r_[np.repeat(-3.0, 3), np.linspace(-3, 3, 9), np.repeat(3.0, 3)]
    transforms = {}
    for key, width in (("localized_contrastive_energy", 16), ("probability_length_rich", 14)):
        x = np.asarray([r["features"][key] for r in rows], dtype=float)
        require(x.shape == (900, width) and np.isfinite(x).all(), "feature_schema")
        center, scale = x[blocks[0]].mean(0), x[blocks[0]].std(0)
        scale[scale == 0] = 1
        transforms[key] = np.clip((x - center) / scale, -8, 8)
    for name, prior, support, pad in (
        ("mmlupro", mmlupro, 360, 512),
        ("ragtruth_qa", ragtruth_qa, 240, 1024),
    ):
        prior_admission_ref = prior["source_references"]["admission"]
        config = read(prior_admission_ref)[f"qualified_runtime_config_pad{pad}"]
        require(
            config["pad_length"] == pad
            and config["llama_kwargs"]["n_batch"] == config["llama_kwargs"]["n_ubatch"] == 512
            and config["llama_kwargs"]["model_path"]
            == runtime["qualified_runtime_config"]["llama_kwargs"]["model_path"],
            "prior_regime",
        )
        head_ref = prior["fitted_heads_reference"]
        heads = read(head_ref)["heads"]
        for kind, key in (("spline", "kan_tsl_energy"), ("probability", "probability_length_rich")):
            head = heads[key]
            require(
                head["fit_role"] == f"TRAIN{support}" and head["training_support"] == support,
                "prior_schema",
            )
            raw = archived_logits(head, rows, False)
            cal = head["calibration"]
            z = cal.get("platt_slope", 1.0) * raw / cal["temperature"] + cal.get(
                "platt_intercept", 0.0
            )
            require(np.isfinite(z).all(), "prior_nonfinite")
            name_key = name if kind == "spline" else f"{kind}_from_{name}"
            priors[name_key] = z.tolist()
            x = transforms[
                "localized_contrastive_energy" if kind == "spline" else "probability_length_rich"
            ]
            design = np.column_stack((np.ones(900), x))
            if kind == "spline":
                basis = BSpline.design_matrix(np.clip(z / 3, -3, 3), knots, 3).toarray()
                design = np.column_stack((design, basis))
            designs[name_key] = design.tolist()
        references.extend([prior_admission_ref, head_ref])
    x = transforms["localized_contrastive_energy"]
    inverse = np.linalg.pinv(np.cov(x[blocks[0]], rowvar=False) + np.eye(16) * 0.01)
    distances = np.einsum("ij,jk,ik->i", x, inverse, x)
    for row, distance in zip(rows, distances, strict=True):
        row["pace_relative_mahalanobis"] = float(distance)
    train_ref = authority["source_references"]["validation"]
    references.extend([data_ref, stream_ref, roster_ref, train_ref])
    progress("authentication_after TEST300_unopened")
    return dict(
        rows=rows,
        blocks=blocks,
        priors=priors,
        designs=designs,
        train_reference=train_ref,
        source_references=references,
        pad_lengths=dict(mmlu=1024, mmlupro=512, ragtruth_qa=1024),
        target_model=admission["target_model"],
        regime_comparison=dict(
            target="cais/mmlu C2=(1024,512)",
            hypotheses=dict(
                mmlupro=dict(source="MMLU-Pro", domain="same_benchmark_family", runtime="C0->C2"),
                ragtruth_qa=dict(source="RAGTruth/QA", domain="cross_domain", runtime="C2->C2"),
            ),
            zero_shift_context="Exp10078 records exact C2 versus C0 logit difference 0.0. No model loads here.",
            limitations="MMLU-Pro differs in question difficulty and source support. Stream order is sealed order, without collection timestamps.",
        ),
    )


def read_labels(work: Json, indices: list[int], role: str, severities: Json | None = None) -> Json:
    """Authorize TRAIN selectors before decoding selected validation answers."""
    rows = [work["rows"][i] for i in indices]
    require(
        role == "TRAIN360" and bool(rows) and all(r["static_role"] == role for r in rows),
        "forbidden_label_role",
    )
    labels = authorized_annotations(
        rows, dict(source=work["train_reference"], authorized_rows=work["rows"][:360])
    )
    observed = {r["item_id"]: int(y) for r, y in zip(rows, labels, strict=True)}
    if severities is not None:
        severities.update(observed)
    return observed


def prior_key(arm: str) -> str:
    """Keep matched control inputs separate from the spline inputs."""
    return arm if arm.startswith("probability") else origin(arm)


def origin(arm: str) -> str:
    """Keep prior states separate throughout fitting and replay."""
    return arm.rsplit("_from_", 1)[1]


def initial(work: Json) -> Json:
    """Zero residuals preserve each archived spline prediction exactly."""
    width = len(work["designs"]["mmlupro"][0])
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
    """Log paper-inspired controls from prior feedback without changing learner state."""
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
    old_groups: list[str] = []
    thresholds = np.linspace(0.1, 0.9, 9)
    weights = np.ones(9) / 9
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
        compensation = float(np.mean(y_history - p_history)) if old_y else 0.0
        summaries["compcrc"]["trace"].append(
            dict(
                common,
                compensation_before=compensation,
                scope="Released-risk compensation proxy. No CompCRC certificate.",
            )
        )
        summaries["exaul"]["trace"].append(
            dict(
                common,
                thresholds=thresholds.tolist(),
                expert_weights_before=weights.tolist(),
                answering_probability=(weights @ (p[None, :] <= thresholds[:, None])).tolist(),
                scope="Threshold-expert proxy with full released feedback. No bandit sampling or feedback unlocking.",
            )
        )
        distance = [r["pace_relative_mahalanobis"] for r in public]
        summaries["geoca"]["trace"].append(
            dict(
                common,
                geometry_adjusted_p_error=expit(
                    np.log(np.clip(p, 1e-15, 1 - 1e-15) / (1 - np.clip(p, 1e-15, 1 - 1e-15)))
                    + 0.25 * np.sqrt(distance)
                ).tolist(),
                scope="First-block public logit-feature covariance proxy. Hidden representations are unavailable.",
            )
        )
        summaries["hallufield"]["trace"].append(
            dict(
                common,
                mean_energy_range=float(
                    np.mean(
                        [r["features"]["conditional_hallufield_energy_range_t"][0] for r in public]
                    )
                ),
                mean_entropy_range=float(
                    np.mean(
                        [r["features"]["conditional_hallufield_entropy_range_t"][0] for r in public]
                    )
                ),
                scope="Temperature stability on one fixed token path. No path sampling or trained detector.",
            )
        )
        summaries["cpr"]["trace"].append(
            dict(
                common,
                paths=[
                    dict(
                        path=["mmlu", r["macro_discipline"], r["subject"]],
                        prior_group_support=sum(g == r["macro_discipline"] for g in old_groups),
                        prior_group_error_rate=float(
                            np.mean(
                                [
                                    v
                                    for g, v in zip(old_groups, old_y, strict=True)
                                    if g == r["macro_discipline"]
                                ]
                            )
                        )
                        if r["macro_discipline"] in old_groups
                        else None,
                    )
                    for r in public
                ],
                scope="Public discipline-path proxy. No knowledge graph, PUCT search, or RCVNet.",
            )
        )
        selected = np.random.default_rng(10136 + block).choice(30, 15, replace=False)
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
                scope="Fixed-capacity delayed feedback proxy. No CA-OCRC certificate.",
            )
        )
        summaries["pace"]["trace"].append(
            dict(
                common,
                distance_threshold_before=float(np.quantile(old_distance, 0.95))
                if old_distance
                else None,
                mean_relative_mahalanobis=float(np.mean(distance)),
                scope="Public covariance distance proxy. No deployment guarantee.",
            )
        )
        accept = p[None, :] <= thresholds[:, None]
        loss = np.mean(accept * y + (~accept) * 0.1, axis=1)
        weights *= np.exp(-0.1 * loss)
        weights /= weights.sum()
        old_p.extend(p.tolist())
        old_y.extend(y.tolist())
        old_distance.extend(distance)
        old_groups.extend(r["macro_discipline"] for r in public)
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
    while state["block"] < 12:
        block = state["block"]
        progress(f"block_{block + 1}_before")
        indices = work["blocks"][block]
        if state["phase"] == "predict":
            state["block_heads"].append(deepcopy(state["heads"]))
            state["predictions"].extend(predict(work, state, indices, "STREAM360", block))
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
        observed = read_labels(work, indices, "TRAIN360", state["severities"])
        update(work, state, observed)
        state["outcomes"].update(observed)
        state["events"].append(dict(kind="release", block=block, item_ids=list(observed)))
        state["block"] += 1
        state["phase"] = "predict" if state["block"] < 12 else "done"
        save(path, state)
        if with_shadows:
            atomic_json(directory / "shadows.json", shadows(work, state))
        progress(f"block_{block + 1}_after")
        if state["block"] % 3 == 0:
            progress(f"three_block_checkpoint={state['block']}")
    test = [i for i, r in enumerate(work["rows"]) if r["static_role"] == "TEST300"]
    state["test_predictions"] = predict(work, state, test, "TEST300", 12)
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
    progress("prediction_sealing_after TEST300_unopened")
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
        seal["experiment_id"] == 10136
        and seal["task_id"] == "exp10136-mmlu-shifted-self-learning"
        and seal["milestone"] == "2026.12.853",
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
            predict(work, dict(heads=heads["block_heads"][block]), indices, "STREAM360", block)
        )
    test = [i for i, r in enumerate(work["rows"]) if r["static_role"] == "TEST300"]
    test_predictions = predict(work, heads, test, "TEST300", 12)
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
                n=360,
                brier=float(np.mean([r["brier"] for r in rows])),
                logloss=float(np.mean([r["logloss"] for r in rows])),
            )
        )
    ended = datetime.now(UTC).isoformat()
    duration = time.monotonic() - began
    return dict(
        envelope(work),
        **references,
        honest_verdict="null_prospective_online_predictions_sealed_test300_unopened",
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
        mmlu_online_predictions_ready_score=ready(checks, coverage, recovery),
        stream_item_count=360,
        block_count=12,
        delayed_block_count=12,
        prior_comparison_summary=comparison,
        pad_lengths=work["pad_lengths"],
        shadow_non_interference_max_abs_diff=recovery["shadow_non_interference_max_abs_diff"],
        shadow_interference_max_abs_diff=recovery["shadow_non_interference_max_abs_diff"],
        exaul_shadow_summary=summaries["exaul"],
        geoca_shadow_summary=summaries["geoca"],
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
        test_item_count=300,
        shadow_limitations="Paper-inspired proxies only. No formal risk, FDR, or deployment guarantee applies.",
        shadow_citations=dict(
            exaul="https://arxiv.org/abs/2506.14067",
            geoca="https://arxiv.org/abs/2604.27914",
            hallufield="https://arxiv.org/abs/2509.10753",
            cpr="https://arxiv.org/abs/2605.08077",
            compcrc="diagnostic_compensated_risk_proxy",
            pace="public_covariance_distance_proxy",
            ca_ocrc="2611.17059",
        ),
        kan_cl_citation="https://arxiv.org/abs/2605.12306",
        methodology="Fit residual heads from released TRAIN360 only. Compare both frozen priors and matched online controls. KAN-CL anchors spline knots using Fisher and activation importance. Prediction seals precede feedback. TEST300 efficacy stays unmeasured.",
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
    parser.add_argument("--date", default="20261212")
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
    if args.date != "20261212":
        parser.error("date must be 20261212")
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
        f"FINAL ready=1 coverage={coverage['percent_covered']} recovery_diff=0.0 TEST300_labels=0 artifact={args.output}"
    )
    return 0
