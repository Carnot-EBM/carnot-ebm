"""REQ-REPORT-10041: causal CodeAgent adaptation using two archived warm starts.

Only released TRAIN180 scalars enter fitting. Paper-inspired shadows are
separate diagnostic adaptations, without a target coverage certificate.
"""

from __future__ import annotations

import argparse
import ast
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
import pyarrow as pa
from pyarrow.parquet.core import ParquetFile
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import ks_2samp

from carnot.reporting.acl_shifted_self_learning_9988 import (
    TARGET_MODEL,
    canonical_hash,
    command,
    read,
    ref,
    require,
    sha256_file,
    typed,
    verifier_check,
)
from carnot.reporting.current_work_receipt import atomic_json
from carnot.testing.code_importers import code_importers
from carnot.reporting.truthfulqa_shifted_self_learning_10027 import archived_logits

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_10041_v846_codeagent_shifted_self_learning"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v846_codeagent_shifted_self_learning_10041.py"
OWNED = ["python/carnot/reporting/codeagent_shifted_self_learning_10041.py", CLI]
POLICY = "current_milestone_only_v1"
FROZEN = [
    f"frozen_{kind}_from_{origin}"
    for kind in ("localized_energy", "probability_length_rich", "combined_rich", "kan_tsl")
    for origin in ("readme", "acl")
]
ADAPTIVE = [
    f"adaptive_{kind}_from_{origin}"
    for kind in (
        "localized_energy",
        "probability_length_rich",
        "combined_rich",
        "kan_tsl_refit",
        "kan_cl",
        "kan_tsl_1d_legacy",
    )
    for origin in ("readme", "acl")
]
ARMS = FROZEN + ADAPTIVE
REFIT = tuple(a for a in ADAPTIVE if "kan" in a and "legacy" not in a)
CL = tuple(a for a in REFIT if "kan_cl" in a)
REQUIRED = {
    "owned_pytest",
    "coverage_combine",
    "owned_statement_coverage",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "importer_check",
    "zero_exp10040_imports",
    "recovery",
    "cold_replay",
    "verifier_check",
    "row_lint",
}
PINS = {
    "results/experiment_10039_v846_codeagent_admission.json": "sha256:f24f1a438339d0307924c132f1b5bb7acc68e4c356637e118286901e0926bb2d",
    "results/experiment_9907_v836_readme_prospective_energy.json": "sha256:6c22ae7a85657b94843afb5c8e52b1e819340248b918dbfab84750e4317d12a6",
    "results/experiment_9987_v842_acl_prospective_energy.json": "sha256:4f34c1c2d5b5c4301df05375116a396083ac6e3307ad2287fd9795128ef230f4",
}


def envelope() -> Json:
    """Keep cached model provenance distinct from loading generator weights."""
    return dict(
        experiment_id=10041,
        task_id="exp10041-codeagent-shifted-self-learning",
        milestone="2026.12.846",
        gate_policy=POLICY,
        random_seed=10041,
        target_model=deepcopy(TARGET_MODEL),
        MODEL_SPECS=[],
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
    )


def progress(phase: str) -> None:
    """Flush each boundary so an operator can distinguish work from a stall."""
    print("[exp10041] " + phase, flush=True)


def source(root: Path) -> Json:
    """Authenticate public views and both priors without decoding evaluator annotations."""
    progress("authentication_before Exp10039 Exp9907 Exp9987")
    references = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    admission, readme, acl = [read(r) for r in references]
    require(
        [a["experiment_id"] for a in (admission, readme, acl)] == [10039, 9907, 9987],
        "authority_identity",
    )
    require(
        admission["label_access_count"] == 0 and admission["codeagent_admission_ready_score"] == 1,
        "admission_not_blind",
    )
    authority_ref = admission["source_references"][0]
    authority = read(authority_ref)
    data_ref, stream_ref, static_ref = [
        admission[k]
        for k in ("admitted_features_reference", "stream_view_reference", "split_views_reference")
    ]
    data, stream, static = [read(r) for r in (data_ref, stream_ref, static_ref)]
    roster_ref = authority["public_roster_reference"]
    public = {r["item_id"]: r for r in read(roster_ref)["rows"]}
    raw_rows = data["rows"]
    require(
        len(raw_rows) == len({r["item_id"] for r in raw_rows}) == len(public) == 510, "population"
    )
    rows = []
    for row in raw_rows:
        p = public[row["item_id"]]
        require(
            all(
                row[k] == p[k]
                for k in ("static_role", "selection_order", "answer_token_count", "context_sha256")
            ),
            "public_feature_identity",
        )
        rows.append(dict(row))
    for role, count in (("TRAIN180", 180), ("CAL150", 150), ("TEST180", 180)):
        selected = [r for r in rows if r["static_role"] == role]
        require(len(selected) == count and selected == static["splits"][role]["rows"], "roles")
    lookup = {r["item_id"]: i for i, r in enumerate(rows)}
    blocks = [[lookup[r["item_id"]] for r in b["rows"]] for b in stream["blocks"]]
    flat = [i for b in blocks for i in b]
    require(
        stream["block_count"] == 6
        and stream["block_size"] == 30
        and stream["label_delay_blocks"] == 1
        and stream["stream_role"] == "STREAM180"
        and len(blocks) == 6
        and all(len(b) == 30 for b in blocks)
        and len(flat) == len(set(flat)) == 180
        and set(flat) == {i for i, r in enumerate(rows) if r["static_role"] == "TRAIN180"},
        "stream_order",
    )
    for block, view in enumerate(stream["blocks"]):
        require(
            view["block_id"] == block
            and view["fit_blocks"] == list(range(block))
            and view["stratum_counts"] == dict(short=10, medium=10, long=10),
            "causal_view",
        )
        for j, (i, row) in enumerate(zip(blocks[block], view["rows"], strict=True)):
            require(
                all(row[k] == raw_rows[i][k] for k in raw_rows[i])
                and row["stream_order"] == block * 30 + j,
                "feature_view_drift",
            )
    priors = {
        name: read(a["fitted_heads_reference"]) for name, a in (("readme", readme), ("acl", acl))
    }
    for key, width in (("localized_contrastive_energy", 16), ("probability_length_rich", 14)):
        x = np.asarray([r["features"][key] for r in rows], dtype=float)
        require(x.shape == (510, width) and np.isfinite(x).all(), "feature_schema")
    label_ref = authority["source_references"]["train2"]
    require(sha256_file(Path(label_ref["path"])) == label_ref["sha256"], "label_hash_drift")
    references.extend(
        [
            authority_ref,
            data_ref,
            stream_ref,
            static_ref,
            roster_ref,
            label_ref,
            readme["fitted_heads_reference"],
            acl["fitted_heads_reference"],
        ]
    )
    progress("authentication_after Exp10039 Exp9907 Exp9987 TEST180_unopened")
    return dict(
        rows=rows,
        blocks=blocks,
        prior_heads=priors,
        label_reference=label_ref,
        source_references=references,
    )


def read_labels(reference: Json, rows: list[Json], role: str) -> Json:
    """Decode only just-released TRAIN180 metadata; heldout scalar values stay in Arrow."""
    require(
        role == "TRAIN180"
        and all(
            r["static_role"] == role and r["item_id"].startswith("lettucedetect-code-agent:train2:")
            for r in rows
        ),
        "forbidden_label_role",
    )
    path = Path(reference["path"])
    require(sha256_file(path) == reference["sha256"], "label_hash_drift")
    offsets = {int(r["item_id"].rsplit(":", 1)[1]): r["item_id"] for r in rows}
    require(len(offsets) == len(rows) and all(i >= 0 for i in offsets), "release_offsets")
    file = cast(Any, ParquetFile)(path)
    result, base = {}, 0
    for group in range(file.num_row_groups):
        size = file.metadata.row_group(group).num_rows
        chosen = sorted(i for i in offsets if base <= i < base + size)
        if chosen:
            column = file.read_row_group(group, columns=["metadata"]).column("metadata")
            selected = column.take(
                pa.array([i - base for i in chosen], type=pa.int64())
            ).to_pylist()
            for i, value in zip(chosen, selected, strict=True):
                label = json.loads(value)["is_hallucinated"]
                require(type(label) is bool, "nonbinary_source_label")
                result[offsets[i]] = int(label)
        base += size
    require(len(result) == len(rows), "missing_source_label")
    return result


def prepare(work: Json) -> Json:
    """Preserve source heads and fix residual transforms on first-block public inputs."""
    rows = work["rows"]
    priors, designs, transforms = {}, {}, {}
    for origin in ("readme", "acl"):
        for key in (
            "localized_contrastive_energy",
            "probability_length_rich",
            "combined_rich",
            "kan_tsl_energy",
        ):
            h = work["prior_heads"][origin]["heads"][key]
            support = 360 if origin == "readme" else 300
            require(
                h["fit_role"] == f"TRAIN{support}" and h["training_support"] == support,
                "prior_schema",
            )
            raw = archived_logits(h, rows, key == "combined_rich")
            cal = h["calibration"]
            priors[origin + ":" + key] = (
                cal.get("platt_slope", 1.0) * raw / cal["temperature"]
                + cal.get("platt_intercept", 0.0)
            ).tolist()
    for key in (
        "localized_contrastive_energy",
        "probability_length_rich",
        "readme:combined_rich",
        "acl:combined_rich",
    ):
        if "combined" in key:
            x = np.asarray(
                [
                    r["features"]["localized_contrastive_energy"]
                    + r["features"]["probability_length_rich"][1:]
                    for r in rows
                ]
            )
        else:
            x = np.asarray([r["features"][key] for r in rows])
        center, scale = x[work["blocks"][0]].mean(0), x[work["blocks"][0]].std(0)
        scale[scale == 0] = 1
        designs[key] = np.column_stack(
            (np.ones(len(rows)), np.clip((x - center) / scale, -8, 8))
        ).tolist()
        transforms[key] = dict(mean=center.tolist(), scale=scale.tolist())
    knots = np.r_[np.repeat(-3.0, 3), np.linspace(-3, 3, 9), np.repeat(3.0, 3)]
    for origin in ("readme", "acl"):
        designs[origin + ":legacy"] = (
            BSpline.design_matrix(
                np.clip(np.asarray(priors[origin + ":kan_tsl_energy"]) / 3, -3, 3), knots, 3
            )
            .toarray()
            .tolist()
        )
    return dict(
        work, priors=priors, designs=designs, transforms=transforms, spline_knots=knots.tolist()
    )


def kind(arm: str) -> str:
    """Match each adaptive head to its corresponding source head."""
    if "combined" in arm:
        return "combined_rich"
    if "probability" in arm:
        return "probability_length_rich"
    return "localized_contrastive_energy"


def origin(arm: str) -> str:
    """Separate same-regime and cross-regime fitting and consolidation states."""
    return arm.rsplit("_from_", 1)[1]


def prior_kind(arm: str) -> str:
    """Preserve archived KAN predictions for both spline adaptation variants."""
    key = "kan_tsl_energy" if "kan" in arm else kind(arm)
    return origin(arm) + ":" + key


def design_kind(arm: str) -> str:
    """Keep the legacy spline input fixed while full refits learn feature projections."""
    if "legacy" in arm:
        return origin(arm) + ":legacy"
    return origin(arm) + ":" + kind(arm) if "combined" in arm else kind(arm)


def refit_parts(work: Json, theta: Any, arm: str, indices: list[int]) -> tuple[Any, Any, Any, Any]:
    """Recompute the spline on the learned feature projection, so hidden features can adapt."""
    phi = np.asarray(work["designs"]["localized_contrastive_energy"])[indices]
    width = phi.shape[1]
    eta = np.asarray(work["priors"][prior_kind(arm)])[indices] + phi @ theta[:width]
    t = eta / 3
    knots = np.asarray(work["spline_knots"])
    basis = BSpline.design_matrix(np.clip(t, -3, 3), knots, 3).toarray()
    spline = BSpline(knots, theta[width:-1], 3)
    slope = 1 + spline.derivative()(np.clip(t, -3, 3)) * ((t > -3) & (t < 3)) / 3
    return eta, basis, slope, phi


def logits(work: Json, theta: Any, arm: str, indices: list[int]) -> Any:
    """A zero residual exactly preserves the selected archived prior."""
    prior = np.asarray(work["priors"][prior_kind(arm)])[indices]
    if arm in FROZEN:
        return prior
    phi = np.asarray(work["designs"][design_kind(arm)])[indices]
    w = np.asarray(theta)
    if arm in REFIT:
        eta, basis, _, phi = refit_parts(work, w, arm, indices)
        return (eta + basis @ w[phi.shape[1] : -1]) * np.exp(-w[-1])
    return prior + phi @ w


def objective(
    theta: Any, work: Json, arm: str, indices: list[int], targets: Any, context: Json | None = None
) -> tuple[float, Any]:
    """Use analytic ridge-logistic gradients with an explicit bounded temperature."""
    w = np.asarray(theta)
    phi = np.asarray(work["designs"][design_kind(arm)])[indices]
    z = logits(work, w, arm, indices)
    error = expit(z) - np.asarray(targets)
    gradient = phi.T @ error / len(indices)
    if arm in REFIT:
        _, basis, slope, phi = refit_parts(work, w, arm, indices)
        factor = np.exp(-w[-1])
        gradient = np.r_[
            phi.T @ (error * slope) * factor / len(indices),
            basis.T @ error * factor / len(indices),
            -np.mean(error * z),
        ]
    penalty = 0.0
    if arm in CL:
        width = phi.shape[1]
        coefficients = w[width:-1]
        previous = context or {}
        importance = np.asarray(previous.get("importance", np.zeros(len(coefficients))))
        anchor = np.asarray(previous.get("anchor", np.zeros(len(coefficients))))
        require(
            importance.shape == anchor.shape == coefficients.shape
            and np.isfinite(importance).all()
            and np.isfinite(anchor).all()
            and np.all(importance >= 0),
            "knot_importance",
        )
        delta = coefficients - anchor
        penalty = float(0.5 * np.sum(importance * delta**2))
        gradient[width:-1] += importance * delta
    gradient += 0.01 * w
    return float(
        np.mean(np.logaddexp(0, z) - np.asarray(targets) * z) + 0.005 * (w @ w) + penalty
    ), gradient


def initial(work: Json) -> Json:
    """Initialize residuals at zero and retain knot-local consolidation state."""
    width = len(work["spline_knots"]) - 4
    heads = {
        a: [0.0]
        * (len(work["designs"][design_kind(a)][0]) + int(a in REFIT) + (width if a in REFIT else 0))
        for a in ARMS
    }
    return dict(
        request_hash=canonical_hash(work),
        block=0,
        phase="predict",
        heads=heads,
        kan_cl={
            o: dict(
                anchor=[0.0] * width,
                importance=[0.0] * width,
                fisher=[0.0] * width,
                activation_mass=[0.0] * width,
                updates=0,
                history=[],
            )
            for o in ("readme", "acl")
        },
        block_heads=[],
        predictions=[],
        test_predictions=[],
        outcomes={},
        guards=[],
        events=[],
        rows=[],
    )


def predict(work: Json, state: Json, indices: list[int], role: str, block: int) -> list[Json]:
    """This path has no outcome argument and can safely seal TEST predictions."""
    result = []
    for arm in ARMS:
        ps = expit(logits(work, state["heads"][arm], arm, indices))
        for i, p in zip(indices, ps, strict=True):
            row = work["rows"][i]
            result.append(
                dict(
                    item_id=row["item_id"],
                    arm=arm,
                    role=role,
                    block=block,
                    p_error=float(p),
                    decision=typed(float(p), row["answer_token_count"] == 0),
                )
            )
    return result


def update(work: Json, state: Json, observed: Json) -> None:
    """Fit on released blocks only; released-training logloss accepts or rolls back each candidate."""
    block = state["block"]
    require(
        set(observed) == {work["rows"][i]["item_id"] for i in work["blocks"][block]},
        "release_scope",
    )
    require(
        set(state["outcomes"])
        == {work["rows"][i]["item_id"] for b in work["blocks"][:block] for i in b},
        "unreleased_training_label",
    )
    indices = [i for b in work["blocks"][: block + 1] for i in b]
    y = np.asarray(
        [
            observed.get(
                work["rows"][i]["item_id"], state["outcomes"].get(work["rows"][i]["item_id"])
            )
            for i in indices
        ]
    )
    require(all(v in (0, 1) for v in y), "unreleased_training_label")
    for arm in ADAPTIVE:
        progress(f"fit_before block={block} arm={arm}")
        old = np.asarray(state["heads"][arm])
        bounds: list[tuple[float | None, float | None]] = [(None, None)] * len(old)
        if arm in REFIT:
            bounds[-1] = (float(np.log(0.5)), float(np.log(4.0)))
        context = state["kan_cl"][origin(arm)]
        mask = np.ones_like(old)
        if arm in CL:
            width = len(work["designs"][design_kind(arm)][0])
            mask[width:-1] = np.exp(-0.1 * np.asarray(context["importance"]))

        def masked(delta: Any) -> tuple[float, Any]:
            loss, gradient = objective(old + mask * delta, work, arm, indices, y, context)
            return loss, gradient * mask

        if arm in REFIT:
            bounds[-1] = (float(np.log(0.5) - old[-1]), float(np.log(4.0) - old[-1]))
        result = minimize(
            masked,
            np.zeros_like(old),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options=dict(maxiter=250, gtol=1e-7, ftol=1e-12),
        )
        result.x = old + mask * result.x
        require(np.isfinite(result.x).all(), "nonfinite_fit")
        losses = []
        for theta in (old, result.x):
            z = logits(work, theta, arm, indices)
            losses.append(float(np.mean(np.logaddexp(0, z) - y * z)))
        accepted = losses[1] <= losses[0]
        if accepted:
            state["heads"][arm] = result.x.tolist()
        state["guards"].append(
            dict(
                arm=arm,
                block=block,
                accepted=accepted,
                before_loss=losses[0],
                candidate_loss=losses[1],
                after_loss=losses[1] if accepted else losses[0],
                optimizer_success=bool(result.success),
                training_support=len(indices),
            )
        )
        progress(f"fit_after block={block} arm={arm} accepted={accepted}")
    update_importance(work, state, observed)
    for arm in ARMS:
        predictions = [r for r in state["predictions"] if r["block"] == block and r["arm"] == arm]
        p = np.asarray([r["p_error"] for r in predictions])
        target = np.asarray([observed[r["item_id"]] for r in predictions])
        state["rows"].append(
            dict(
                arm=arm,
                block=block,
                n=30,
                brier=float(np.mean((p - target) ** 2)),
                logloss=float(
                    -np.mean(
                        target * np.log(np.maximum(p, 1e-15))
                        + (1 - target) * np.log(np.maximum(1 - p, 1e-15))
                    )
                ),
            )
        )


def update_importance(work: Json, state: Json, observed: Json) -> None:
    """Consolidate only just-released knot evidence, preserving unused knot plasticity."""
    for arm in CL:
        indices = work["blocks"][state["block"]]
        theta = np.asarray(state["heads"][arm])
        _, basis, _, phi = refit_parts(work, theta, arm, indices)
        target = np.asarray([observed[work["rows"][i]["item_id"]] for i in indices])
        error = expit(logits(work, theta, arm, indices)) - target
        scores = error[:, None] * basis * np.exp(-theta[-1])
        cl = state["kan_cl"][origin(arm)]
        block_fisher = np.mean(scores**2, axis=0)
        block_mass = np.mean(np.abs(basis), axis=0)
        fisher = np.asarray(cl["fisher"]) + block_fisher
        mass = np.asarray(cl["activation_mass"]) + block_mass
        importance = np.asarray(cl["importance"]) + 0.5 * (
            block_fisher / max(float(block_fisher.mean()), 1e-12)
            + block_mass / max(float(block_mass.mean()), 1e-12)
        )
        cl.update(
            fisher=fisher.tolist(),
            activation_mass=mass.tolist(),
            importance=importance.tolist(),
            anchor=theta[phi.shape[1] : -1].tolist(),
            updates=cl["updates"] + 1,
        )
        cl["history"].append(
            dict(
                block=state["block"],
                released_support=30 * (state["block"] + 1),
                importance=importance.tolist(),
                anchor=cl["anchor"].copy(),
            )
        )


def save(path: Path, state: Json) -> None:
    """Bind each durable state to its exact JSON content."""
    atomic_json(path, dict(state=state, sha256=canonical_hash(state)))


def drive(work: Json, directory: Path, crash: bool = False, with_shadows: bool = False) -> Json:
    """A pending release survives hard exit, preventing duplicated or early feedback."""
    progress("README->CodeAgent stream_before blocks=6; ACL->CodeAgent stream_before blocks=6")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "state.json"
    state = initial(work)
    if path.exists():
        envelope = json.loads(path.read_bytes())
        state = envelope["state"]
        require(
            envelope["sha256"] == canonical_hash(state)
            and state["request_hash"] == canonical_hash(work),
            "checkpoint_or_request_drift",
        )
    require(state["phase"] in ("predict", "release", "done"), "invalid_phase")
    require(len(state["outcomes"]) == state["block"] * 30, "checkpoint_release_drift")

    def mark(name: str, start: float) -> None:
        end = time.monotonic()
        with (directory / "subphase_timings.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    dict(
                        name=name,
                        start_monotonic_s=start,
                        end_monotonic_s=end,
                        duration_s=end - start,
                    )
                )
                + "\n"
            )
            stream.flush()

    while state["block"] < 6:
        block = state["block"]
        indices = work["blocks"][block]
        step = time.monotonic()
        if state["phase"] == "predict":
            state["block_heads"].append(deepcopy(state["heads"]))
            state["predictions"].extend(predict(work, state, indices, "STREAM180", block))
            state["events"].append(
                dict(
                    kind="seal",
                    block=block,
                    sha256=canonical_hash(state["predictions"]),
                    prediction_count=30 * len(ARMS),
                    released_support=len(state["outcomes"]),
                )
            )
            state["phase"] = "release"
            save(path, state)
            mark(f"block_{block}_predict_seal_save", step)
        if crash and block == 5:
            progress("five_blocks_complete pending_block_six_durable hard_exit=73")
            os._exit(73)
        step = time.monotonic()
        observed = read_labels(
            work["label_reference"], [work["rows"][i] for i in indices], "TRAIN180"
        )
        mark(f"block_{block}_restricted_label_release", step)
        step = time.monotonic()
        update(work, state, observed)
        mark(f"block_{block}_six_arm_fit", step)
        step = time.monotonic()
        state["outcomes"].update(observed)
        state["events"].append(dict(kind="release", block=block, item_ids=list(observed)))
        state["block"] += 1
        state["phase"] = "predict" if state["block"] < 6 else "done"
        save(path, state)
        if with_shadows:
            atomic_json(directory / "diagnostics.json", shadows(work, state))
        mark(f"block_{block}_durable_save", step)
        progress(f"block={block + 1}/6 predictions_sealed feedback_applied checkpoint_durable")
        if state["block"] % 3 == 0:
            progress(f"three_block_checkpoint={state['block']} durable")
    test = [i for i, r in enumerate(work["rows"]) if r["static_role"] == "TEST180"]
    state["test_predictions"] = predict(work, state, test, "TEST180", 6)
    save(path, state)
    progress("README->CodeAgent stream_after blocks=6; ACL->CodeAgent stream_after blocks=6")
    return state


def recover(work: Json, raw: Path) -> Json:
    """Run real independent OS children with the mandated 0/73/0 exit sequence."""
    progress("shadow_non_interference_verification_before enabled_vs_disabled")
    progress("E2E-020 fresh_subprocess_crash_recovery_before")
    atomic_json(raw / "request.json", work)
    receipts = []
    for name, directory, crash in [
        ("full", raw / "full", False),
        ("crash", raw / "resume", True),
        ("resume", raw / "resume", False),
    ]:
        argv = [
            "env",
            "OPENBLAS_NUM_THREADS=1",
            "OMP_NUM_THREADS=1",
            sys.executable,
            "-u",
            str(ROOT / CLI),
            "--worker",
            str(raw / "request.json"),
            "--raw",
            str(directory),
        ] + (["--shadows"] if name == "full" else [])
        receipts.append(command(name, argv + (["--crash"] if crash else []), raw / "logs", 240))
        if crash:
            checkpoint = json.loads((directory / "state.json").read_bytes())
            atomic_json(raw / "crash_checkpoint.json", checkpoint)
    serialized = [(raw / p / "state.json").read_bytes() for p in ("full", "resume")]
    full, resumed = [json.loads(value)["state"] for value in serialized]
    bit_exact = serialized[0] == serialized[1]
    difference = max(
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
        and full == resumed
        and bit_exact
        and checkpoint["state"]["block"] == 5
        and checkpoint["state"]["phase"] == "release"
        and len(checkpoint["state"]["outcomes"]) == 150
        and difference == 0.0
    )
    progress(f"E2E-020 exit73 recovery after passed={passed} diff={difference}")
    progress(f"shadow_non_interference_verification_after diff={difference}")
    return dict(
        state=full,
        passed=passed,
        max_abs_diff=difference,
        shadow_noninterference_max_abs_diff=difference,
        shadows_enabled_vs_disabled_verified=full == resumed,
        checkpoint_bytes_identical=bit_exact,
        receipts=receipts,
        subphase_timings_s=[
            json.loads(line)
            for line in (raw / "full/subphase_timings.jsonl").read_text().splitlines()
        ],
        complete_state_hash=canonical_hash(full),
        resumed_state_hash=canonical_hash(resumed),
        checkpoint_references=[
            ref(raw / p) for p in ("full/state.json", "resume/state.json", "crash_checkpoint.json")
        ],
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Run only owned checks and real importers, measuring every owned statement."""
    raw.mkdir(parents=True, exist_ok=True)
    config = raw / "coverage.ini"
    config.write_text(
        "[run]\nparallel=true\npatch=subprocess, _exit\ninclude="
        + ",".join(str(ROOT / p) for p in OWNED)
        + "\n[report]\nexclude_lines=\n"
    )
    progress("AST_importer_check_before")
    existing = code_importers(ROOT, OWNED, TEST)
    progress("AST_importer_check_after")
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
            ],
        ),
        ("spec_coverage", [py, "scripts/check_spec_coverage.py", *tests]),
    ]
    checks = []
    for name, argv in jobs:
        progress(name + "_before")
        checks.append(command(name, argv, raw / "logs", 300))
        progress(name + "_after")
    checks.extend(
        [
            dict(
                name="importer_check", passed=all(p in tests for p in existing), observed=existing
            ),
            dict(name="zero_exp10040_imports", passed=no_static_imports([ROOT / p for p in OWNED])),
        ]
    )
    progress("owned_statement_coverage_before")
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
        excluded=sum(len(f["excluded"]) for f in files),
        per_file=files,
        data_reference=ref(raw / ".coverage"),
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and missing_count == 0 and coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    progress(
        f"owned_statement_coverage_after percent={coverage['percent_covered']} excluded={coverage['excluded']}"
    )
    return checks, coverage


def ready(checks: list[Json], coverage: Json, recovery: Json) -> int:
    """Exclude historical health and elapsed measurements from readiness."""
    return int(
        REQUIRED <= {c["name"] for c in checks}
        and all(c["passed"] for c in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("excluded") == 0
        and recovery["passed"]
    )


def ocp_shadows(work: Json, state: Json) -> Json:
    """Evaluate delayed diagnostic recursions without touching learner decisions.

    Portfolio wealth uses the paper's two-asset returns, frozen within a block.
    Localization uses public log length and earlier released residuals. Synthetic
    logging tests the IPW recursion; it supplies no actual counterfactual outcomes.
    Delayed binary sets are diagnostic adaptations, with no theorem claim.
    """
    progress("four_ocp_shadows_before")
    before = canonical_hash(state)
    rng = np.random.default_rng(10041)
    by_id = {r["item_id"]: r for r in work["rows"]}
    traces: dict[str, list[Json]] = {k: [] for k in ("ipw", "up", "olcp")}
    history: list[Json] = []
    radius, wealth, missed, level = 0.5, 1.0, 0, 0.1
    initial_lengths = np.log1p([work["rows"][i]["answer_token_count"] for i in work["blocks"][0]])
    length_scale = max(float(initial_lengths.std()), 1e-12)
    for block in range(state["block"]):
        current = [
            r for r in state["predictions"] if r["block"] == block and r["arm"] == ADAPTIVE[0]
        ]
        p = np.asarray([r["p_error"] for r in current])
        propensities = np.clip(0.2 + 0.6 * (1 - p), 0.2, 0.8)
        logged = rng.random(len(p)) < propensities
        fraction = (missed + 0.5) / (len(history) + 1)
        portfolio_radius = max(0.0, wealth * (fraction - 0.1) / 0.09)
        local_radii = []
        residuals = np.asarray(
            [abs(r["p_error"] - state["outcomes"][r["item_id"]]) for r in history]
        )
        previous_lengths = np.asarray(
            [np.log1p(by_id[r["item_id"]]["answer_token_count"]) for r in history]
        )
        for row in current:
            q = 1.0
            if history:
                distance = (
                    previous_lengths - np.log1p(by_id[row["item_id"]]["answer_token_count"])
                ) / length_scale
                weights = np.exp(-0.5 * np.minimum(distance**2, 700))
                order = np.argsort(residuals)
                cdf = np.cumsum(weights[order]) / weights.sum()
                position = min(int(np.searchsorted(cdf, 1 - level)), len(order) - 1)
                q = float(residuals[order[position]])
            local_radii.append(q)
        # All block parameters above precede this block's diagnostic feedback.
        y = np.asarray([state["outcomes"][r["item_id"]] for r in current])
        score = abs(p - y)
        ipw_feedback = float(np.mean(logged / propensities * ((score > radius) - 0.1)))
        next_radius = float(radius + 0.1 * ipw_feedback)
        traces["ipw"].append(
            dict(
                block=block,
                prior_support=len(history),
                radius_before=radius,
                radius_after_release=next_radius,
                propensities=propensities.tolist(),
                observed_mask=logged.tolist(),
                propensity_min=float(propensities.min()),
                ipw_excess_miscoverage=ipw_feedback,
                true_miscoverage=float(np.mean(score > radius)),
                binary_set_mean_size=float(np.mean((p <= radius).astype(int) + (1 - p <= radius))),
            )
        )
        portfolio_misses = int(np.sum(score > portfolio_radius))
        next_wealth = float(
            wealth
            * (fraction / 0.1) ** portfolio_misses
            * ((1 - fraction) / 0.9) ** (len(p) - portfolio_misses)
        )
        traces["up"].append(
            dict(
                block=block,
                prior_support=len(history),
                portfolio_fraction_before=fraction,
                wealth_before=wealth,
                wealth_after_release=next_wealth,
                radius_before=portfolio_radius,
                miscoverage_after_release=portfolio_misses / len(p),
                binary_set_mean_size=float(
                    np.mean((p <= portfolio_radius).astype(int) + (1 - p <= portfolio_radius))
                ),
            )
        )
        local_errors = score > np.asarray(local_radii)
        proposal = float(level + 0.05 * (0.1 - np.mean(local_errors)))
        next_level = float(np.clip(proposal, 0, 1))
        traces["olcp"].append(
            dict(
                block=block,
                prior_support=len(history),
                nominal_level_before=level,
                nominal_level_after_release=next_level,
                radii_before=local_radii,
                mean_radius_before=float(np.mean(local_radii)),
                lower_projection_correction=max(-proposal, 0.0),
                upper_projection_correction=max(proposal - 1, 0.0),
                miscoverage_after_release=float(np.mean(local_errors)),
                binary_set_mean_size=float(
                    np.mean((p <= local_radii).astype(int) + (1 - p <= local_radii))
                ),
            )
        )
        radius, wealth, level = next_radius, next_wealth, next_level
        missed += portfolio_misses
        history.extend(current)
        progress(f"four_ocp_shadows block={block + 1}/6")
    require(canonical_hash(state) == before, "ocp_shadow_interference")
    common = dict(
        non_interfering=True,
        affects_predictions=False,
        affects_updates=False,
        learner_state_hash_before=before,
        learner_state_hash_after=canonical_hash(state),
        formal_guarantee_claimed=False,
        target_model=deepcopy(TARGET_MODEL),
    )
    definitions = [
        (
            "counterfactual_ipw_ocp_shadow_summary",
            "ipw",
            "2609.30811",
            "Synthetic Bernoulli logging with known positive propensities; block-delayed IPW diagnostic only. No real counterfactual labels or adaptive logging experiment.",
        ),
        (
            "universal_portfolio_ocp_shadow_summary",
            "up",
            "2602.03168",
            "UP-OCP two-asset wealth and radius mapping, frozen within each block; no learning-rate tuning. Delayed binary diagnostic; no per-item coverage theorem claim.",
        ),
        (
            "online_localized_conformal_prediction_shadow_summary",
            "olcp",
            "2605.05497",
            "OLCP Gaussian public log-length kernel, bandwidth one in frozen standardized length; cumulative prior residual window; projected level update step 0.05 after each block. No OLCP-Hedge reproduction.",
        ),
    ]
    progress("four_ocp_shadows_after")
    return {
        name: dict(
            common, citation="https://arxiv.org/abs/" + paper, methodology=method, trace=traces[key]
        )
        for name, key, paper, method in definitions
    }


def no_static_imports(paths: list[Path]) -> bool:
    """Inspect literal imports so the sealed static experiment remains independent."""
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import | ast.ImportFrom):
                names = [a.name for a in node.names]
                if isinstance(node, ast.ImportFrom):
                    names.append(node.module or "")
            elif isinstance(node, ast.Call):
                names = [
                    a.value
                    for a in node.args
                    if isinstance(a, ast.Constant) and isinstance(a.value, str)
                ]
            if any("codeagent_prospective_energy_10040" in name for name in names):
                return False
    return True


def shadows(work: Json, state: Json) -> Json:
    """Use only earlier released scores to set diagnostic thresholds.

    The configuration comparisons change archived heads, not generator settings.
    Plug-in values are empirical diagnostics: exchangeability and the paper's
    common score kernel are unverified. CPV treats each block as one trajectory.
    """
    progress("diagnostic_shadows_before")
    before = canonical_hash(state)
    common = dict(
        non_interfering=True,
        affects_predictions=False,
        affects_updates=False,
        learner_state_hash_before=before,
        learner_state_hash_after=before,
        formal_guarantee_claimed=False,
    )
    config, pace, cost, cpv = [], [], [], []
    history: list[Json] = []
    block_scores: list[float] = []
    radius = 0.5
    rng = np.random.default_rng(10041)
    inputs = np.asarray([r["input_covariates"] for r in work["rows"]])
    anchor = inputs[work["blocks"][0]]
    mean = anchor.mean(0)
    covariance = np.cov(anchor, rowvar=False, ddof=0) + np.eye(anchor.shape[1]) * 1e-6
    relative = np.linalg.inv(covariance) - np.diag(1 / np.diag(covariance))
    centered = inputs - mean
    distances = np.einsum("ij,jk,ik->i", centered, relative, centered)
    for block, indices in enumerate(work["blocks"][: state["block"]]):
        current = [
            r for r in state["predictions"] if r["block"] == block and r["arm"] == ADAPTIVE[0]
        ]
        p = np.asarray([r["p_error"] for r in current])
        previous = np.asarray(
            [abs(r["p_error"] - state["outcomes"][r["item_id"]]) for r in history]
        )
        past_indices = [i for b in work["blocks"][:block] for i in b]
        old_targets = np.asarray(
            [state["outcomes"][work["rows"][i]["item_id"]] for i in past_indices]
        )
        source_scores = [
            abs(
                expit(
                    np.asarray(work["priors"][origin + ":localized_contrastive_energy"])[
                        past_indices
                    ]
                )
                - old_targets
            )
            for origin in ("readme", "acl")
        ]
        fragility = np.asarray(
            [max(0.0, float(np.mean(s > 0.5)) - 0.1) if len(s) else 0.0 for s in source_scores]
        )
        weights = np.exp(4 * fragility)
        weights /= weights.sum()
        mosaic = np.asarray(
            [source_scores[int(rng.choice(2, p=weights))][i] for i in range(len(history))]
        )
        rank = int(np.ceil((len(mosaic) + 1) * 0.9))
        q = float(np.sort(mosaic)[rank - 1]) if rank <= len(mosaic) else 1.0
        old_p = np.asarray([r["p_error"] for r in history])
        tv = None
        if history:
            h1 = np.histogram(old_p, bins=np.linspace(0, 1, 51))[0] / len(old_p)
            h2 = np.histogram(p, bins=np.linspace(0, 1, 51))[0] / len(p)
            tv = float(0.5 * np.abs(h1 - h2).sum())
        threshold = (
            float(np.quantile(distances[past_indices], 0.95, method="higher"))
            if past_indices
            else float(np.quantile(distances[work["blocks"][0]], 0.95, method="higher"))
        )
        pace.append(
            dict(
                block=block,
                prior_support=len(history),
                reference_public_count=30,
                relative_mahalanobis=distances[indices].tolist(),
                threshold_before=threshold,
                proactive_flags=(distances[indices] > threshold).tolist(),
            )
        )
        # Six blocks cannot reach the ten trajectories needed for CRC at alpha=.1.
        crc_q = 1.0
        # Current outcomes enter diagnostics only after every before-release quantity is fixed.
        y = np.asarray([state["outcomes"][r["item_id"]] for r in current])
        residual = abs(p - y)
        discrepancy = float(ks_2samp(previous, residual).statistic) if history else None
        config.append(
            dict(
                block=block,
                prior_support=len(history),
                fragility_weights=weights.tolist(),
                fragility_before=fragility.tolist(),
                mosaic_radius_before=q,
                predictor_histogram_tv_before=tv,
                label_free_plugin_lower_before=max(0.0, 0.9 - tv) if tv is not None else None,
                score_ks_after_release=discrepancy,
                score_plugin_lower_after_release=max(0.0, 0.9 - discrepancy)
                if discrepancy is not None
                else None,
                mosaic_miscoverage_after_release=float(np.mean(residual > q)),
            )
        )
        costs = 1 + np.log1p([work["rows"][i]["answer_token_count"] for i in indices])
        costs /= max(float(costs.mean()), 1e-12)
        weighted_error = float(np.mean(costs * (residual > radius)))
        next_radius = float(np.clip(radius + 0.05 * (weighted_error - 0.1), 0, 1))
        cost.append(
            dict(
                block=block,
                prior_support=len(history),
                radius_before=radius,
                radius_after_release=next_radius,
                weighted_violation_after_release=weighted_error,
                violation_frequency_after_release=float(np.mean(residual > radius)),
            )
        )
        cpv.append(
            dict(
                block=block,
                prior_support=len(history),
                prior_trajectory_count=len(block_scores),
                radius_before=crc_q,
                trajectory_loss_after_release=int(np.any(residual > crc_q)),
                finite_sample_risk_upper_before=(sum(s > crc_q for s in block_scores) + 1)
                / (len(block_scores) + 1),
            )
        )
        block_scores.append(float(residual.max()))
        radius = next_radius
        history.extend(current)
        progress(f"diagnostic_shadows block={block + 1}/6")
    ocp = ocp_shadows(work, state)
    tracks = {
        "cost_aware_aci": dict(
            citation="https://arxiv.org/abs/2605.24463",
            trace=cost,
            methodology="Block-delayed weighted violation recursion; length is a declared cost proxy.",
        ),
        "cpv_trajectory_crc": dict(
            trace=cpv,
            methodology="Block trajectory maximum residual, binary any-miss loss, CRC correction (sum(loss)+1)/(n+1); full sets at insufficient support.",
        ),
        "up_ocp": ocp["universal_portfolio_ocp_shadow_summary"],
        "olcp": ocp["online_localized_conformal_prediction_shadow_summary"],
        "counterfactual_ipw_ocp": ocp["counterfactual_ipw_ocp_shadow_summary"],
    }
    require(canonical_hash(state) == before, "shadow_interference")
    progress("diagnostic_shadows_after zero_interference")
    return dict(
        config_shift_shadow_summary=dict(
            common,
            trace=config,
            citation="https://arxiv.org/abs/2608.01460",
            methodology="Score KS plug-in max(0,0.9-KS) after release; label-free histogram TV before release assumes an unverified invariant kernel. Mos-F-inspired mosaic weights exp(4*past undercoverage). Archived head contrasts confound source domain and context length; no generator configuration intervention.",
        ),
        pace_shadow_summary=dict(
            common,
            trace=pace,
            methodology="Causal public first-block covariance versus diagonal covariance; threshold uses earlier public inputs. Relative-Mahalanobis diagnostic, no trained PACE reproduction.",
        ),
        diagnostic_shadows_summary=dict(common, tracks=tracks),
        pace_and_config_shift_shadow_summary=dict(common, pace_trace=pace, config_trace=config),
        **martingale_shadows(work, state),
    )


def martingale_shadows(work: Json, state: Json) -> Json:
    """Compute SLICE Eq.8 and clipped-Kelly e-CRC without learner writes.

    SLICE tests an illustrative fixed Bernoulli(0.5) annotation null with fresh
    simulations, not an authenticated generator simulator. The deliberately
    length-shifted stream is not assumed exchangeable, so neither diagnostic
    certifies target deployment risk. e-CRC follows 2606.29054v1 Eq.2.1.
    """
    before = canonical_hash(state)
    common = dict(
        non_interfering=True,
        affects_predictions=False,
        affects_updates=False,
        formal_guarantee_claimed=False,
        learner_state_hash_before=before,
        learner_state_hash_after=before,
    )
    rng = np.random.default_rng(10041)
    trace, ecrc = [], []
    wealth = 1.0
    history: list[int] = []
    portfolios: Json = {}
    for block in range(state["block"]):
        prior_support = len(history)
        alternative = (sum(history) + 1) / (len(history) + 2)
        indices = work["blocks"][block]
        labels = [state["outcomes"][work["rows"][i]["item_id"]] for i in indices]
        for y in labels:
            references = rng.binomial(1, 0.5, 64)
            score = 2 * (alternative if y else 1 - alternative)
            reference_scores = 2 * np.where(references, alternative, 1 - alternative)
            e_value = float(65 * score / (score + reference_scores.sum()))
            wealth *= e_value
            trace.append(
                dict(
                    block=block,
                    prior_support=prior_support,
                    alternative_before=alternative,
                    observed_score=score,
                    reference_scores=reference_scores.tolist(),
                    e_value=e_value,
                    wealth_after_release=wealth,
                    shift_flag=wealth >= 20,
                )
            )
        cells = []
        for arm in ADAPTIVE[:2]:
            current = [r for r in state["predictions"] if r["block"] == block and r["arm"] == arm]
            p = np.asarray([r["p_error"] for r in current])
            for alpha in (0.05, 0.1, 0.2):
                for cutoff in (0.1, 0.3, 0.5):
                    key = f"{arm}:{alpha}:{cutoff}"
                    account = portfolios.setdefault(key, dict(wealth=1.0, losses=[]))
                    past = np.asarray(account["losses"], dtype=float)
                    mu = float(past.mean()) if len(past) else alpha
                    variance = float(past.var()) if len(past) else 0.25
                    bet = float(
                        np.clip((alpha - mu) / (variance + (alpha - mu) ** 2 + 1e-6), 0, 0.5)
                    )
                    before_wealth = account["wealth"]
                    accepted = p <= cutoff
                    losses = np.asarray(labels)[accepted]
                    account["wealth"] *= float(np.prod(1 + bet * (alpha - losses)))
                    account["losses"].extend(losses.tolist())
                    for beta in (0.2, 0.5, 0.8):
                        cells.append(
                            dict(
                                arm=arm,
                                alpha=alpha,
                                beta=beta,
                                cutoff=cutoff,
                                prior_emit_count=len(past),
                                kelly_bet_before=bet,
                                wealth_before=before_wealth,
                                wealth_after_release=account["wealth"],
                                risk_test_crossed_before=before_wealth >= 20,
                                abstention_after_release=float(1 - accepted.mean()),
                                budget_met_after_release=bool(1 - accepted.mean() <= beta),
                                base_risk_after_release=float(np.mean(labels)),
                                feasibility_boundary=alpha + beta * (1 - alpha),
                                empirically_infeasible_after_release=bool(
                                    np.mean(labels) > alpha + beta * (1 - alpha)
                                ),
                            )
                        )
        ecrc.append(dict(block=block, prior_support=prior_support, cells=cells))
        history.extend(labels)
    return dict(
        slice_martingale_shadow_summary=dict(
            common,
            citation="https://arxiv.org/abs/2610.13855v2",
            null_model="iid Bernoulli(0.5); illustrative annotation null only",
            methodology="Fresh K=64 null draws per observation; positive predictable likelihood-ratio score from earlier blocks; Eq.8 normalization and product martingale; alarm at 20. No target distribution theorem claim.",
            trace=trace,
        ),
        **safety_shadows(work, state, trace),
        ecrc_shadow_summary=dict(
            common,
            citation="https://arxiv.org/abs/2606.29054v1",
            methodology="Block-predictable Kelly bet clipped [0,0.5], wealth product 1+kappa*(alpha-loss), threshold 20; alpha/beta/score-cutoff phase diagram; empirical feasibility boundary only; no exchangeability certificate or multiple-grid selection claim.",
            trace=ecrc,
        ),
    )


def safety_shadows(work: Json, state: Json, slice_trace: list[Json]) -> Json:
    """Track risk-aversion testing wealth and dual unflagged-risk bounds as observers.

    CARE's omission loss needs sentence annotations that this stream lacks. A
    rejected faithful answer is an explicit omission proxy, not medical CARE.
    CRC corrections on changing prequential predictors are descriptive bounds;
    exchangeability is not certified for this adaptive delayed stream.
    """
    before = canonical_hash(state)
    common = dict(
        non_interfering=True,
        affects_predictions=False,
        affects_updates=False,
        learner_state_hash_before=before,
        learner_state_hash_after=before,
        formal_guarantee_claimed=False,
    )
    wealth, omega, discoveries = 0.05, 1 / 6, 0
    egai, care = [], []
    history: list[Json] = []
    for block in range(state["block"]):
        alpha = omega * wealth * (discoveries + 1)
        block_e = float(np.prod([r["e_value"] for r in slice_trace if r["block"] == block]))
        rejected = block_e >= 1 / alpha
        next_wealth = wealth - alpha / (discoveries + 1)
        discoveries += int(rejected)
        next_omega = omega + (1 / 6) * (
            0.5 ** (block + 1 - discoveries) * (not rejected) - 0.5**discoveries * rejected
        )
        egai.append(
            dict(
                block=block,
                prior_support=30 * block,
                alpha_before=alpha,
                omega_before=omega,
                wealth_before=wealth,
                block_e_value_after_release=block_e,
                rejected_after_release=rejected,
                wealth_after_release=next_wealth,
                discoveries_after_release=discoveries,
                omega_after_release=next_omega,
            )
        )
        wealth, omega = next_wealth, next_omega
        old_p = np.asarray([r["p_error"] for r in history])
        old_y = np.asarray([state["outcomes"][r["item_id"]] for r in history])
        accepted_cutoff, rejected_cutoff = -1.0, 2.0
        hall_bound = omit_bound = 1 / (len(history) + 1)
        for cutoff in (0.0, 0.1, 0.3, 0.5, 1.0):
            bound = float((np.sum((old_p <= cutoff) & (old_y == 1)) + 1) / (len(history) + 1))
            if bound <= 0.1:
                accepted_cutoff, hall_bound = cutoff, bound
        for cutoff in (1.0, 0.9, 0.7, 0.5, 0.0):
            bound = float((np.sum((old_p >= cutoff) & (old_y == 0)) + 1) / (len(history) + 1))
            if bound <= 0.1:
                rejected_cutoff, omit_bound = cutoff, bound
        current = [
            r for r in state["predictions"] if r["block"] == block and r["arm"] == ADAPTIVE[0]
        ]
        p = np.asarray([r["p_error"] for r in current])
        y = np.asarray([state["outcomes"][r["item_id"]] for r in current])
        care.append(
            dict(
                block=block,
                prior_support=len(history),
                accept_cutoff_before=accepted_cutoff,
                reject_cutoff_before=rejected_cutoff,
                hallucination_bound_before=hall_bound,
                omission_proxy_bound_before=omit_bound,
                safe_before=bool(hall_bound <= 0.1 and omit_bound <= 0.1),
                unflagged_hallucination_after_release=float(
                    np.mean((p <= accepted_cutoff) & (y == 1))
                ),
                omission_proxy_after_release=float(np.mean((p >= rejected_cutoff) & (y == 0))),
            )
        )
        history.extend(current)
    require(canonical_hash(state) == before, "safety_shadow_interference")
    return dict(
        e_gai_shadow_summary=dict(
            common,
            citation="https://arxiv.org/abs/2506.01452",
            methodology="e-LORD Eq8/9; alpha=.05, omega1=1/6, phi=psi=.5; block products of SLICE e-values test only its illustrative Bernoulli null. No target FDR claim.",
            trace=egai,
        ),
        care_dual_bound_shadow_summary=dict(
            common,
            citation="https://arxiv.org/abs/2606.08969",
            methodology="Separate (sum(loss)+1)/(n+1) CRC bounds over earlier releases for unflagged hallucination and rejected-faithful omission proxy; independent threshold grids at alpha=.1. No sentence omission labels or formal adaptive-stream certificate.",
            trace=care,
        ),
    )


def export(work: Json, recovery: Json, raw: Path) -> Json:
    """Seal predictions and their replay authority before any TEST annotation access."""
    progress("prediction_sealing_before TEST180_unopened")
    state = recovery["state"]
    atomic_json(raw / "replay_work.json", work)
    atomic_json(
        raw / "online_heads.json",
        dict(heads=state["heads"], block_heads=state["block_heads"], kan_cl=state["kan_cl"]),
    )
    atomic_json(
        raw / "online_predictions.json",
        dict(
            rows=state["predictions"] + state["test_predictions"],
            test_labels_accessed=False,
            label_access_roles=["TRAIN180"],
        ),
    )
    seal = dict(
        envelope(),
        prediction_reference=ref(raw / "online_predictions.json"),
        heads_reference=ref(raw / "online_heads.json"),
        work_reference=ref(raw / "replay_work.json"),
        checkpoint_references=recovery["checkpoint_references"],
    )
    seal["seal_checksum"] = canonical_hash(seal)
    atomic_json(raw / "sealed_online_predictions.json", seal)
    atomic_json(raw / "shadow_traces.json", shadows(work, state))
    progress(
        "SLICE/e-CRC/PACE shadow non-interference_after diff="
        + str(recovery["shadow_noninterference_max_abs_diff"])
    )
    progress("prediction_sealing_after SHA256_written TEST180_access_count=0")
    return dict(
        online_prediction_reference=ref(raw / "online_predictions.json"),
        online_seal_reference=ref(raw / "sealed_online_predictions.json"),
        sealed_online_predictions_reference=ref(raw / "sealed_online_predictions.json"),
        shadow_traces_reference=ref(raw / "shadow_traces.json"),
    )


def replay(path: str) -> Json:
    """Recompute all sealed probabilities without requesting any outcome reader."""
    seal = json.loads(Path(path).read_bytes())
    require(
        seal["seal_checksum"]
        == canonical_hash({k: v for k, v in seal.items() if k != "seal_checksum"}),
        "seal_checksum",
    )
    work, heads, rows = [
        read(seal[k]) for k in ("work_reference", "heads_reference", "prediction_reference")
    ]
    expected = []
    for block, saved in enumerate(heads["block_heads"]):
        expected.extend(predict(work, dict(heads=saved), work["blocks"][block], "STREAM180", block))
    test = [i for i, r in enumerate(work["rows"]) if r["static_role"] == "TEST180"]
    expected.extend(predict(work, dict(heads=heads["heads"]), test, "TEST180", 6))
    require(expected == rows["rows"], "prediction_replay_drift")
    return dict(passed=True, max_abs_diff=0.0, prediction_count=len(expected))


def publish(path: Path, value: Json) -> None:
    """Reject an incorrect identity before replacing an artifact with complete bytes."""
    require(
        type(value["experiment_id"]) is int
        and value["experiment_id"] == 10041
        and value["task_id"] == "exp10041-codeagent-shifted-self-learning"
        and value["milestone"] == "2026.12.846"
        and type(value["random_seed"]) is int
        and value["random_seed"] == 10041
        and value["gate_policy"] == POLICY,
        "artifact_identity",
    )
    value["reproducibility_checksum"] = canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    atomic_json(path, value)


def build(
    work: Json,
    recovery: Json,
    references: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    phases: Json,
    date: str,
    started: float,
) -> Json:
    """Report observed prequential losses and keep every heldout efficacy claim null."""
    state = recovery["state"]
    score = ready(checks, coverage, recovery)
    metrics = {
        a: float(np.mean([r["brier"] for r in state["rows"] if r["arm"] == a])) for a in ARMS
    }
    return dict(
        envelope(),
        run_date=date,
        duration_s=time.monotonic() - started,
        inference_substrate="cached_features_v846_codeagent_causal_self_learning",
        generated_tokens=0,
        verdict_class="null",
        honest_verdict="complete_null_v846_codeagent_online_predictions"
        if score
        else "pending_owned_gates_pre_audit_only",
        codeagent_online_predictions_ready_score=score,
        stream_block_count=6,
        block_count=6,
        block_size=30,
        stream_item_count=180,
        released_item_count=len(state["outcomes"]),
        test180_label_access_count=0,
        evaluator_vault_opened=False,
        label_access_count=len(state["outcomes"]),
        label_access_roles=["TRAIN180"],
        label_access_audit=dict(
            TRAIN180=180,
            CAL150=0,
            TEST180=0,
            scope="Per causal trajectory; crash/resume replays only permitted releases. Arrow selects TRAIN metadata offsets before Python decoding.",
        ),
        stream_schedule=dict(block_count=6, block_size=30, label_delay_blocks=1),
        shadow_non_interference_max_abs_diff=recovery["shadow_noninterference_max_abs_diff"],
        exit_73_recovery_max_abs_diff=recovery["max_abs_diff"],
        shadow_noninterference_max_abs_diff=recovery["shadow_noninterference_max_abs_diff"],
        shadow_noninterference_verified=recovery["shadows_enabled_vs_disabled_verified"],
        e2e_020_exit73_recovery_max_abs_diff=recovery["max_abs_diff"],
        e2e_020_exit_code_observed=recovery["receipts"][1]["exit_code"],
        exit73_recovery_summary={k: v for k, v in recovery.items() if k != "state"},
        kan_cl_summary=dict(
            state["kan_cl"],
            citation="https://arxiv.org/abs/2605.12306",
            methodology="Separate archived KAN priors, full feature projection, bounded residual temperature, cumulative per-block normalized Fisher and activation-mass knot anchors, masked coordinate optimization; no backbone update.",
        ),
        shadow_diagnostics_summary=read(references["shadow_traces_reference"]),
        **read(references["shadow_traces_reference"]),
        **references,
        source_references=work["source_references"],
        rows=state["rows"],
        per_unit_rows=[
            dict(
                r,
                released_label=state["outcomes"][r["item_id"]],
                brier=(r["p_error"] - state["outcomes"][r["item_id"]]) ** 2,
            )
            for r in state["predictions"]
        ],
        prequential_brier_by_arm=metrics,
        warm_start_comparison_summary=dict(
            readme_brier=metrics[ADAPTIVE[0]],
            readme_same_code_family_cross_length=dict(
                source="lettucedetect-readme",
                prior_experiment=9907,
                source_pad_length=512,
                target_pad_length=1024,
            ),
            acl_same_length_cross_domain=dict(
                source="lettucedetect-acl",
                prior_experiment=9987,
                source_pad_length=1024,
                target_pad_length=1024,
            ),
            acl_brier=metrics[ADAPTIVE[1]],
            scope="STREAM180 only, descriptive; source regime and padding are confounded; zero TEST180 efficacy claims.",
        ),
        owned_statement_coverage=coverage,
        gate_check_summary=deepcopy(checks),
        health_run=health,
        runner_identity=dict(
            cli=CLI,
            pid=os.getpid(),
            python=sys.executable,
            code_references=[ref(ROOT / p) for p in OWNED],
            clock_origin="runner_entry_before_numerical_imports",
        ),
        phase_timing_basis="runner_entry monotonic disjoint append-only spans; elapsed times are measurements",
        phase_timings_s=deepcopy(phases),
        task_timestamps={},
        task_clock_reference={},
        methodology="Deterministic CPU fitting on pinned cached logits without generator loading. README L_pad=512 and ACL L_pad=1024 priors retain source transforms, combined layouts and temperatures. Six delayed blocks seal predictions before releasing TRAIN180 feedback. Every adaptive fit uses only earlier or just-released support with released-training logloss rollback, independent of frozen priors and diagnostic shadows. Source Parquet selects allowed metadata offsets before Python outcome decoding. TEST180 and CAL150 annotations and evaluator vault remain unopened. SLICE tests an illustrative annotation null; e-CRC phase diagrams and PACE/configuration/OCP shadows have no formal target guarantee. Final online TEST predictions are SHA256 sealed for Exp10042; no efficacy claim.",
    )


def health_run(raw: Path) -> Json:
    """Measure repository health after gates, with a non-gating safety cap."""
    receipt = command(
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
        passed=["repository_health"] if receipt["passed"] else [],
        failed=[] if receipt["passed"] else ["repository_health"],
        timeouts=["repository_health"] if receipt["timed_out"] else [],
        failure_details=failures,
        wall_time_s=receipt["wall_time_s"],
        affects_gate=False,
    )


def main(
    argv: list[str] | None = None, started: float | None = None, utc_origin: str | None = None
) -> int:
    """Own the entry clock and publish only after scientific and code checks pass."""
    began = time.monotonic() if started is None else started
    started_utc = utc_origin or datetime.now(UTC).isoformat()
    progress("runner_entry")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261210")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--crash", action="store_true")
    parser.add_argument("--shadows", action="store_true")
    parser.add_argument("--verify", type=str)
    args = parser.parse_args(argv)
    if args.worker:
        require(args.raw is not None, "worker_needs_raw")
        drive(dict(json.loads(args.worker.read_bytes())), args.raw, args.crash, args.shadows)
        return 0
    if args.verify:
        print(json.dumps(replay(args.verify)), flush=True)
        return 0
    if args.date != "20261210":
        parser.error("date must be 20261210")
    raw = args.raw or ROOT / "results/raw" / NAME / str(time.time_ns())
    atomic_json(
        raw / "runner_entry.json",
        dict(started_at_utc=started_utc, start_monotonic_s=began, pid=os.getpid()),
    )
    phases: Json = {}

    def boundary(name: str) -> None:
        end = time.monotonic() - began
        start = next(reversed(phases.values()))["end_s"] if phases else 0.0
        require(name not in phases, "duplicate_phase")
        phases[name] = dict(start_s=start, end_s=end, duration_s=end - start)
        with (raw / "phase_timings.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(name=name, **phases[name])) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        progress(name + "_after")

    boundary("launch")
    progress("input_load_before")
    work = prepare(source(ROOT))
    boundary("input_load")
    progress("compute_before")
    recovery = recover(work, raw / "recovery")
    references = export(work, recovery, raw / "sealed")
    require(time.monotonic() - began < 3300, "measurement_safety_budget")
    boundary("compute")
    progress("owned_gates_before")
    checks, coverage = qualify(raw / "checks")
    checks.append(dict(name="recovery", passed=recovery["passed"]))
    boundary("owned_gates")
    progress("cold_replay_before")
    checks.append(
        command(
            "cold_replay",
            [
                sys.executable,
                str(ROOT / CLI),
                "--verify",
                references["online_seal_reference"]["path"],
            ],
            raw / "artifact_gates",
            120,
        )
    )
    boundary("cold_replay")
    health: Json = dict(ran=[], passed=[], failed=[], timeouts=[], affects_gate=False)
    candidate = raw / "candidate.json"
    progress("artifact_gates_before")
    publish(
        candidate,
        build(work, recovery, references, checks, coverage, health, phases, args.date, began),
    )
    for name, command_argv in [
        (
            "verifier_check",
            [sys.executable, "scripts/adversarial_verify.py", str(candidate), "--json"],
        ),
        (
            "row_lint",
            [sys.executable, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
        ),
    ]:
        progress(name + "_before")
        receipt = command(name, command_argv, raw / "artifact_gates", 120)
        progress(name + "_after")
        checks.append(verifier_check(receipt) if name == "verifier_check" else receipt)
    require(ready(checks, coverage, recovery) == 1, "owned_gates_failed")
    boundary("artifact_gates")
    progress("post_gate_health_before affects_gate=false")
    health = health_run(raw / "health")
    boundary("health_run")
    progress("publication_before")
    require(time.monotonic() - began < 4800, "publication_safety_budget")
    value = build(work, recovery, references, checks, coverage, health, phases, args.date, began)
    value["task_timestamps"] = dict(
        started_at_utc=started_utc,
        ended_at_utc=datetime.now(UTC).isoformat(),
        wall_time_s=time.monotonic() - began,
    )
    value["task_clock_reference"] = dict(
        clock="time.monotonic", origin_s=began, utc_origin=started_utc, scope="runner_entry"
    )
    value["phase_timing_log_reference"] = ref(raw / "phase_timings.jsonl")
    publish(candidate, value)
    # Verify the final candidate, including readiness and health, before canonical replacement.
    for name, command_argv in [
        (
            "final_verifier",
            [sys.executable, "scripts/adversarial_verify.py", str(candidate), "--json"],
        ),
        (
            "final_row_lint",
            [sys.executable, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
        ),
    ]:
        progress(name + "_before")
        receipt = command(name, command_argv, raw / "publication", 120)
        progress(name + "_after")
        receipt = verifier_check(receipt) if name == "final_verifier" else receipt
        require(receipt["passed"], name + "_failed")
    boundary("publication")
    value["phase_timings_s"] = deepcopy(phases)
    value["phase_timing_log_reference"] = ref(raw / "phase_timings.jsonl")
    value["duration_s"] = time.monotonic() - began
    value["task_timestamps"]["ended_at_utc"] = datetime.now(UTC).isoformat()
    value["task_timestamps"]["wall_time_s"] = value["duration_s"]
    publish(candidate, value)
    publish(args.output, value)
    progress(
        f"FINAL experiment=10041 ready={value['codeagent_online_predictions_ready_score']} coverage={coverage['percent_covered']} recovery_diff={recovery['max_abs_diff']} TEST180_labels=0 verdict=null artifact={args.output}"
    )
    return 0
