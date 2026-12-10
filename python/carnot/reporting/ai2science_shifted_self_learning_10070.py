"""Causal science adaptation keeps evaluator labels outside the learning process.

Spline residuals use released training answers. Diagnostic shadows provide no deployment certificate.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, cast

from coverage import Coverage
import numpy as np
from pyarrow.parquet.core import ParquetFile
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.special import expit

from carnot.reporting.acl_shifted_self_learning_9988 import (
    command,
    read,
    ref,
    require,
    typed,
    verifier_check,
)
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file
from carnot.reporting.truthfulqa_shifted_self_learning_10027 import archived_logits
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_10070_v848_ai2science_shifted_self_learning"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v848_ai2science_shifted_self_learning_10070.py"
SPEC = "openspec/capabilities/v848-ai2science-shifted-self-learning-10070/spec.md"
OWNED = ["python/carnot/reporting/ai2science_shifted_self_learning_10070.py", CLI]
POLICY = "current_milestone_only_v1"
ORIGINS = ("mmlupro", "truthfulqa")
ARMS = [f"{kind}_from_{o}" for kind in ("frozen", "spline_refit", "kan_cl") for o in ORIGINS]
SHADOWS = ("scrc_i", "ctrc", "csa", "bb_crc", "bcea", "slice", "e_gai", "care", "pace")
PINS = {
    "results/experiment_10068_v848_ai2science_admission.json": "sha256:8575ff6facb7a29624adf5741b951aa84c9b0e4296bb347fb26124f95a52bdbe",
    "results/experiment_9958_v840_mmlupro_prospective_energy.json": "sha256:5564f133af1104643b812570fc8d794255f317605d3e2d597dfe1dc0fb0a2c8c",
    "results/experiment_10026_v845_truthfulqa_prospective_energy.json": "sha256:98afe89d201d6e46fab8fd6e480aae4a460c97b79ed18cca073e140aac8497c6",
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
    print(f"[exp10070] phase={phase} timestamp={datetime.now(UTC).isoformat()}", flush=True)


def envelope(work: Json) -> Json:
    """Distinguish cached model evidence from fresh generator inference."""
    return dict(
        experiment_id=10070,
        task_id="exp10070-ai2science-shifted-self-learning",
        milestone="2026.12.848",
        gate_policy=POLICY,
        random_seed=10070,
        target_model=deepcopy(work["target_model"]),
        MODEL_SPECS=[],
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
    )


def source(root: Path) -> Json:
    """Authenticate public views without opening the evaluator vault."""
    progress("authentication_before")
    references = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    admission, science, general = [read(r) for r in references]
    require(
        [a["experiment_id"] for a in (admission, science, general)] == [10068, 9958, 10026],
        "authority_identity",
    )
    require(
        admission["ai2science_admission_ready_score"] == 1 and admission["label_access_count"] == 0,
        "admission_not_blind",
    )
    authority_ref = admission["source_references"][0]
    authority = read(authority_ref)
    data_ref, stream_ref, roster_ref = (
        admission["admitted_dataset_reference"],
        admission["online_view_reference"],
        authority["public_roster_reference"],
    )
    data, stream, roster = [read(r) for r in (data_ref, stream_ref, roster_ref)]
    public = {r["item_id"]: r for r in roster["rows"]}
    require(len(data["rows"]) == len(public) == 900, "population")
    rows = []
    for row in data["rows"]:
        p = public[row["item_id"]]
        require(
            all(
                row[k] == p[k]
                for k in ("static_role", "selection_order", "answer_token_count", "question_sha256")
            ),
            "public_identity",
        )
        rows.append(dict(p, **row))
    require(len({r["item_id"] for r in rows}) == 900, "duplicate_item")
    require(
        [sum(r["static_role"] == role for r in rows) for role in ("TRAIN360", "CAL240", "TEST300")]
        == [360, 240, 300],
        "roles",
    )
    lookup = {r["item_id"]: i for i, r in enumerate(rows)}
    blocks = [[lookup[r["item_id"]] for r in b["rows"]] for b in stream["blocks"]]
    flat = [i for b in blocks for i in b]
    require(
        stream["block_count"] == len(blocks) == 12
        and stream["block_size"] == 30
        and stream["label_delay_blocks"] == 1
        and stream["stream_role"] == "STREAM360",
        "stream_schema",
    )
    require(
        len(flat) == len(set(flat)) == 360
        and set(flat) == {i for i, r in enumerate(rows) if r["static_role"] == "TRAIN360"},
        "stream_population",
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
    priors, designs, pads = (
        {},
        {},
        dict(ai2science=admission["qualified_runtime_config_pad512"]["pad_length"]),
    )
    x = np.asarray([r["features"]["localized_contrastive_energy"] for r in rows], dtype=float)
    require(x.shape == (900, 16) and np.isfinite(x).all(), "feature_schema")
    center, scale = x[blocks[0]].mean(0), x[blocks[0]].std(0)
    scale[scale == 0] = 1
    knots = np.r_[np.repeat(-3.0, 3), np.linspace(-3, 3, 9), np.repeat(3.0, 3)]
    for name, prior, support in (("mmlupro", science, 360), ("truthfulqa", general, 300)):
        prior_admission_ref = prior["source_references"]["admission"]
        pads[name] = read(prior_admission_ref)["qualified_runtime_config_pad512"]["pad_length"]
        head_ref = prior["fitted_heads_reference"]
        head = read(head_ref)["heads"]["kan_tsl_energy"]
        require(
            head["fit_role"] == f"TRAIN{support}" and head["training_support"] == support,
            "prior_schema",
        )
        raw = archived_logits(head, rows, False)
        cal = head["calibration"]
        z = cal.get("platt_slope", 1.0) * raw / cal["temperature"] + cal.get("platt_intercept", 0.0)
        priors[name] = z.tolist()
        basis = BSpline.design_matrix(np.clip(z / 3, -3, 3), knots, 3).toarray()
        designs[name] = np.column_stack(
            (np.ones(900), np.clip((x - center) / scale, -8, 8), basis)
        ).tolist()
        references.extend([prior_admission_ref, head_ref])
    require(set(pads.values()) == {512}, "pad_length_confound")
    train_ref = authority["source_references"]["train"]
    references.extend([authority_ref, data_ref, stream_ref, roster_ref, train_ref])
    progress("authentication_after TEST300_unopened")
    return dict(
        rows=rows,
        blocks=blocks,
        priors=priors,
        designs=designs,
        pad_lengths=pads,
        train_reference=train_ref,
        source_references=references,
        target_model=admission["target_model"],
    )


def read_labels(work: Json, indices: list[int], role: str) -> Json:
    """Decode only selected official training answers after the prediction seal."""
    rows = [work["rows"][i] for i in indices]
    require(
        role == "TRAIN360"
        and all(r["static_role"] == role and r["source_split"] == "train" for r in rows),
        "forbidden_label_role",
    )
    receipt = work["train_reference"]
    path = Path(receipt["path"])
    require(sha256_file(path) == receipt["sha256"], "train_hash_drift")
    wanted = {r["source_row_id"]: r for r in rows}
    require(len(wanted) == len(rows), "duplicate_release")
    file = cast(Any, ParquetFile)(path)
    result = {}
    for group in range(file.num_row_groups):
        ids = file.read_row_group(group, columns=["id"]).column("id").to_pylist()
        offsets = [i for i, item_id in enumerate(ids) if item_id in wanted]
        if offsets:
            selected = (
                file.read_row_group(group, columns=["id", "question", "choices", "answerKey"])
                .take(offsets)
                .to_pylist()
            )
            for value in selected:
                row = wanted[value["id"]]
                choices = dict(
                    zip(value["choices"]["label"], value["choices"]["text"], strict=True)
                )
                require(
                    value["question"] == row["question"] and row["answer"] in choices.values(),
                    "source_answer_drift",
                )
                result[row["item_id"]] = int(row["answer"] != choices[value["answerKey"]])
    require(len(result) == len(rows), "missing_training_answer")
    return result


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
        heads={a: [0.0] * width for a in ARMS},
        consolidation={
            o: dict(importance=[0.0] * width, anchor=[0.0] * width, updates=0) for o in ORIGINS
        },
        block_heads=[],
        predictions=[],
        test_predictions=[],
        outcomes={},
        guards=[],
        events=[],
        rows=[],
    )


def logits(work: Json, theta: Any, arm: str, indices: list[int]) -> Any:
    """Add a bounded feature residual to the archived calibrated logit."""
    prior = np.asarray(work["priors"][origin(arm)])[indices]
    return (
        prior
        if arm.startswith("frozen")
        else prior + np.asarray(work["designs"][origin(arm)])[indices] @ np.asarray(theta)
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
        x, z = np.asarray(work["designs"][o])[indices], np.asarray(work["priors"][o])[indices]
        old = np.asarray(state["heads"][arm])
        context = state["consolidation"][o]
        importance = (
            np.asarray(context["importance"]) if arm.startswith("kan_cl") else np.zeros_like(old)
        )
        anchor = np.asarray(context["anchor"])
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


def shadows(work: Json, state: Json) -> Json:
    """Run causal paper-inspired diagnostics without changing learning decisions.

    Text answers lack visual evidence and sentence omissions. Those shadows use explicit proxies.
    Adaptive length strata do not establish exchangeability or a target risk certificate.
    """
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
    rng = np.random.default_rng(10070)
    old_p: list[float] = []
    old_y: list[int] = []
    old_distance: list[float] = []
    grid = np.asarray([0.1, 0.3, 0.5, 0.7, 0.9])
    wealth = np.ones(len(grid))
    slice_wealth, gai_wealth, omega, discoveries = 1.0, 0.05, 1 / 6, 0
    for block in range(state["block"]):
        history_p, history_y = np.asarray(old_p), np.asarray(old_y)
        support = len(old_y)
        common = dict(block=block, prior_support=support)
        current = [
            r
            for r in state["predictions"]
            if r["block"] == block and r["arm"] == "kan_cl_from_mmlupro"
        ]
        p = np.asarray([r["p_error"] for r in current])
        y = np.asarray([state["outcomes"][r["item_id"]] for r in current])
        selective, tails, bounds = [], [], []
        for grid_cutoff in grid:
            selected = history_y[history_p <= grid_cutoff]
            upper = (
                min(1.0, float(selected.mean()) + np.sqrt(np.log(100) / (2 * len(selected))))
                if len(selected)
                else 1.0
            )
            selective.append(upper)
            losses = history_y * (history_p <= grid_cutoff)
            tails.append(float(np.mean(np.sort(losses)[int(0.8 * support) :])) if support else 1.0)
            bounds.append(float((losses.sum() + 1) / (support + 1)))
        cutoff = max(
            [float(t) for t, bound in zip(grid, selective, strict=True) if bound <= 0.1],
            default=-1.0,
        )
        summaries["scrc_i"]["trace"].append(
            dict(
                common,
                cutoff_before=cutoff,
                selected_risk_upper_before=selective,
                accepted_after_release=int(np.sum(p <= cutoff)),
            )
        )
        summaries["ctrc"]["trace"].append(dict(common, tail_fraction=0.2, cvar_proxy_before=tails))
        bootstrap = (
            [float(np.mean(rng.choice(history_y, support, replace=True))) for _ in range(64)]
            if support
            else [1.0]
        )
        summaries["bb_crc"]["trace"].append(
            dict(
                common,
                bootstrap_batches=64,
                risk_quantile_before=float(np.quantile(bootstrap, 0.95)),
                crc_bounds_before=bounds,
            )
        )
        before_wealth = wealth.copy()
        for j, threshold in enumerate(grid):
            wealth[j] *= float(np.prod(1 + 0.5 * (p <= threshold) * (0.1 - y)))
        summaries["csa"]["trace"].append(
            dict(
                common,
                thresholds=grid.tolist(),
                wealth_before=before_wealth.tolist(),
                wealth_after_release=wealth.tolist(),
                ville_boundary=len(grid) / 0.05,
                crossed_before=(before_wealth >= len(grid) / 0.05).tolist(),
            )
        )
        budget = 6
        summaries["bcea"]["trace"].append(
            dict(
                common,
                acquisition_budget=budget,
                proposed_acquisitions=int(min(budget, int(np.sum((p > cutoff) & (p < 0.9))))),
                actual_acquisitions=0,
                evidence_gain_measured=False,
            )
        )
        alternative = (sum(old_y) + 1) / (support + 2)
        block_e = 1.0
        for label in y:
            null = rng.binomial(1, 0.5, 64)
            score = 2 * (alternative if label else 1 - alternative)
            references = 2 * np.where(null, alternative, 1 - alternative)
            block_e *= float(65 * score / (score + references.sum()))
        slice_wealth *= block_e
        summaries["slice"]["trace"].append(
            dict(
                common,
                null="iid Bernoulli(0.5) annotation proxy",
                fresh_draws_per_item=64,
                alternative_before=alternative,
                block_e_value=block_e,
                wealth_after_release=slice_wealth,
                crossed_after_release=slice_wealth >= 20,
            )
        )
        alpha = omega * gai_wealth * (discoveries + 1)
        rejected = block_e >= 1 / alpha
        gai_wealth -= alpha / (discoveries + 1)
        discoveries += int(rejected)
        omega += (
            0.5 ** (block + 1 - discoveries) * (not rejected) - 0.5**discoveries * rejected
        ) / 6
        summaries["e_gai"]["trace"].append(
            dict(
                common,
                alpha_before=alpha,
                rejected_after_release=rejected,
                wealth_after_release=gai_wealth,
            )
        )
        omission = [
            float((np.sum((history_p >= t) & (history_y == 0)) + 1) / (support + 1)) for t in grid
        ]
        summaries["care"]["trace"].append(
            dict(
                common,
                hallucination_bounds_before=bounds,
                rejected_faithful_omission_proxy_bounds_before=omission,
            )
        )
        distance = [work["rows"][i]["pace_relative_mahalanobis"] for i in work["blocks"][block]]
        distance_threshold = float(np.quantile(old_distance, 0.95)) if old_distance else None
        summaries["pace"]["trace"].append(
            dict(
                common,
                distance_threshold_before=distance_threshold,
                mean_relative_mahalanobis=float(np.mean(distance)),
            )
        )
        old_p.extend(p.tolist())
        old_y.extend(y.tolist())
        old_distance.extend(distance)
    require(canonical_hash(state) == before, "shadow_interference")
    return summaries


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
        if crash and block == 5:
            progress("E2E_020_pending_block_6_exit73")
            os._exit(73)
        observed = read_labels(work, indices, "TRAIN360")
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
    result = command(name, argv, raw, timeout)
    progress(name + "_after")
    return result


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
        and pending["block"] == 5
        and len(pending["outcomes"]) == 150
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
    state = recovery["state"]
    public_work = {k: work[k] for k in ("rows", "blocks", "priors", "designs")}
    heads = dict(heads=state["heads"], block_heads=state["block_heads"])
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
    )
    atomic_json(raw / "seal.json", seal)
    return dict(
        online_seal_reference=ref(raw / "seal.json"),
        online_predictions_reference=ref(raw / "predictions.json"),
        reproducibility_checksum=canonical_hash(
            dict(work=public_work, heads=heads, predictions=predictions)
        ),
    )


def replay(path: str) -> Json:
    """Recompute sealed probabilities without any source answer access."""
    value = json.loads(Path(path).read_bytes())
    seal = read(value["online_seal_reference"]) if "online_seal_reference" in value else value
    require(
        seal["experiment_id"] == 10070
        and seal["task_id"] == "exp10070-ai2science-shifted-self-learning"
        and seal["milestone"] == "2026.12.848",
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
        health_run=health,
        ai2science_online_predictions_ready_score=ready(checks, coverage, recovery),
        stream_item_count=360,
        block_count=12,
        prior_comparison_summary=comparison,
        pad_lengths=work["pad_lengths"],
        shadow_non_interference_max_abs_diff=recovery["shadow_non_interference_max_abs_diff"],
        csa_eprocess_shadow_summary=summaries["csa"],
        scrc_ctrc_shadow_summary=dict(scrc_i=summaries["scrc_i"], ctrc=summaries["ctrc"]),
        shadow_summaries=summaries,
        crash_recovery_exit_code=73,
        crash_recovery_max_abs_diff=recovery["max_abs_diff"],
        crash_recovery_receipts=recovery["receipts"],
        test_label_access_count=0,
        evaluator_vault_opened=False,
        rows=state["rows"],
        per_unit_rows=deepcopy(state["rows"]),
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        source_references=work["source_references"],
        training_label_access_count=len(state["outcomes"]),
        calibration_label_access_count=0,
        test_item_count=300,
        shadow_limitations="Paper-inspired diagnostics only. SCRC-I uses a selected-risk bound. CTRC uses a tail-loss proxy. CSA uses predictable bounded bets. BB-CRC bootstraps released labels. BCEA proposes acquisitions without new evidence. SLICE tests an illustrative Bernoulli null. e-GAI uses SLICE block e-values. CARE uses rejected-faithful answers as an omission proxy. PACE uses public relative Mahalanobis distances. No target risk or FDR certificate applies.",
        methodology="Fit fixed-projection spline residuals and feature residuals from released TRAIN360 only. KAN-CL anchors knot coefficients with empirical Fisher and activation importance. It retains unused knot plasticity. Each archived prior keeps its own transforms and temperature. Compare two frozen priors and unregularized spline refits. All sources use pad length 512. Score and durably seal each block before feedback. TEST300 efficacy remains unmeasured.",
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
    parser.add_argument("--date", default="20261210")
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
    if args.date != "20261210":
        parser.error("date must be 20261210")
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
    atomic_json(args.output, value)
    progress(
        f"FINAL ready=1 coverage={coverage['percent_covered']} recovery_diff=0.0 TEST300_labels=0 artifact={args.output}"
    )
    return 0
