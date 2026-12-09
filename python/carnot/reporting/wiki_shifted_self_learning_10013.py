"""REQ-REPORT-10013: causal Wikipedia adaptation using two archived warm starts.

Only released TRAIN360 scalars enter fitting. Paper-inspired shadows are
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

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_10013_v844_wiki_shifted_self_learning"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v844_wiki_shifted_self_learning_10013.py"
OWNED = ["python/carnot/reporting/wiki_shifted_self_learning_10013.py", CLI]
POLICY = "current_milestone_only_v1"
FROZEN = ["frozen_fever_prior", "frozen_acl_prior"]
ADAPTIVE = [
    "adaptive_localized_energy_from_fever",
    "adaptive_localized_energy_from_acl",
    "adaptive_probability_length_rich_from_fever",
    "adaptive_probability_length_rich_from_acl",
    "adaptive_kan_cl_refit",
]
ARMS = FROZEN + ADAPTIVE
REFIT = ("adaptive_kan_cl_refit",)
REQUIRED = {
    "owned_pytest",
    "coverage_combine",
    "owned_statement_coverage",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "importer_check",
    "zero_exp10012_imports",
    "recovery",
    "cold_replay",
    "verifier_check",
    "row_lint",
}
PINS = {
    "results/experiment_10011_v844_wiki_admission.json": "sha256:5cd7f2293a4c50af80dde3e3a426fbbac9da1fbe1b6809a67fab9e4eb31178b1",
    "results/experiment_9838_v831_fever_prospective_energy.json": "sha256:65a9104290c62c9c3d0983afcd3ccdd9ee96889ed52325ed41db66339ee2e830",
    "results/experiment_9987_v842_acl_prospective_energy.json": "sha256:4f34c1c2d5b5c4301df05375116a396083ac6e3307ad2287fd9795128ef230f4",
}


def envelope() -> Json:
    """Keep cached model provenance distinct from loading generator weights."""
    return dict(
        experiment_id=10013,
        task_id="exp10013-wiki-shifted-self-learning",
        milestone="2026.12.844",
        gate_policy=POLICY,
        random_seed=10013,
        target_model=deepcopy(TARGET_MODEL),
        MODEL_SPECS=[],
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
    )


def progress(phase: str) -> None:
    """Flush each boundary so an operator can distinguish work from a stall."""
    print("[exp10013] " + phase, flush=True)


def source(root: Path) -> Json:
    """Authenticate public features and heads without opening evaluator outcomes."""
    progress("authentication_before")
    references = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    admission, fever, acl = [read(r) for r in references]
    require(
        [a["experiment_id"] for a in (admission, fever, acl)] == [10011, 9838, 9987],
        "authority_identity",
    )
    require(
        admission["label_access_count"] == 0 and admission["wiki_admission_ready_score"] == 1,
        "admission_not_blind",
    )
    authority_ref = admission["source_references"][0]
    authority = read(authority_ref)
    data_ref, stream_ref = (
        admission["admitted_dataset_reference"],
        admission["online_stream_reference"],
    )
    data, stream = read(data_ref), read(stream_ref)
    roster_ref = authority["public_roster_reference"]
    public = {r["item_id"]: r for r in read(roster_ref)["rows"]}
    feature_refs = [
        r for r in admission["source_references"] if r["path"].endswith("/features.json")
    ]
    require(len(feature_refs) == 3, "source_feature_shards")
    matched = {r["item_id"]: r for reference in feature_refs for r in read(reference)["rows"]}
    raw_rows = data["rows"]
    require(
        len(raw_rows) == len({r["item_id"] for r in raw_rows}) == len(matched) == 900
        and set(public) == set(matched),
        "population",
    )
    strata = {r["item_id"]: r["answer_length_stratum"] for b in stream["blocks"] for r in b["rows"]}
    rows = []
    for row in raw_rows:
        original, p = matched[row["item_id"]], public[row["item_id"]]
        require(
            row["static_role"] == p["static_role"]
            and row["selection_order"] == original["selection_order"] == p["selection_order"]
            and row["answer_token_count"] == len(original["token_ids"]) == p["answer_token_count"]
            and row["context_sha256"] == p["context_sha256"],
            "public_feature_identity",
        )
        groups = dict(
            row["features"],
            **{
                k: original["features"][k]
                for k in ("localized_contrastive_energy", "probability_length_rich")
            },
        )
        rows.append(
            dict(row, features=groups, evidence_length_tertile=strata.get(row["item_id"], "long"))
        )
    require(
        [sum(r["static_role"] == role for r in rows) for role in ("TRAIN360", "CAL240", "TEST300")]
        == [360, 240, 300],
        "roles",
    )
    lookup = {r["item_id"]: i for i, r in enumerate(rows)}
    blocks = [[lookup[r["item_id"]] for r in b["rows"]] for b in stream["blocks"]]
    flat = [i for b in blocks for i in b]
    require(
        stream["block_count"] == 12
        and stream["block_size"] == 30
        and stream["label_delay_blocks"] == 1
        and len(blocks) == 12
        and all(len(b) == 30 for b in blocks)
        and len(flat) == len(set(flat)) == 360
        and set(flat) == {i for i, r in enumerate(rows) if r["static_role"] == "TRAIN360"},
        "stream_order",
    )
    for block, view in enumerate(stream["blocks"]):
        require(
            view["block_id"] == block
            and view["fit_blocks"] == list(range(block))
            and view["stratum_counts"] == dict(short=10, medium=10, long=10),
            "causal_view",
        )
        for i, row in zip(blocks[block], view["rows"], strict=True):
            require(all(row[k] == raw_rows[i][k] for k in raw_rows[i]), "feature_view_drift")
    priors = {
        name: read(a["fitted_heads_reference"]) for name, a in (("fever", fever), ("acl", acl))
    }
    for key, width in (("localized_contrastive_energy", 16), ("probability_length_rich", 14)):
        x = np.asarray([r["features"][key] for r in rows], dtype=float)
        require(x.shape == (900, width) and np.isfinite(x).all(), "feature_schema")
    label_refs = {split: authority["source_references"][split] for split in ("train1", "train2")}
    references.extend(
        [
            authority_ref,
            data_ref,
            stream_ref,
            roster_ref,
            *feature_refs,
            *label_refs.values(),
            fever["fitted_heads_reference"],
            acl["fitted_heads_reference"],
        ]
    )
    progress("authentication_after TEST300_unopened")
    return dict(
        rows=rows,
        blocks=blocks,
        prior_heads=priors,
        label_reference=label_refs,
        source_references=references,
    )


def read_labels(references: Json, rows: list[Json], role: str) -> Json:
    """Select only released TRAIN360 metadata bytes before parsing outcomes."""
    require(
        role == "TRAIN360"
        and all(
            r["static_role"] == role
            and r["item_id"].startswith(
                ("lettucedetect-wikipedia:train1:", "lettucedetect-wikipedia:train2:")
            )
            for r in rows
        ),
        "forbidden_label_role",
    )
    result = {}
    for split in sorted({r["item_id"].split(":")[1] for r in rows}):
        reference = references[split]
        path = Path(reference["path"])
        require(sha256_file(path) == reference["sha256"], "label_hash_drift")
        offsets = {
            int(r["item_id"].rsplit(":", 1)[1]): r["item_id"]
            for r in rows
            if r["item_id"].split(":")[1] == split
        }
        file = cast(Any, ParquetFile)(path)
        base = 0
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
    """Keep archived source transforms; freeze residual scales before feedback."""
    rows = work["rows"]
    priors, designs, transforms = {}, {}, {}
    for origin in ("fever", "acl"):
        for key in ("localized_contrastive_energy", "probability_length_rich"):
            h = work["prior_heads"][origin]["heads"][key]
            x = np.asarray([r["features"][key] for r in rows])
            require(
                h["fit_role"] == ("TRAIN450" if origin == "fever" else "TRAIN300")
                and h["training_support"] == (450 if origin == "fever" else 300)
                and len(h["weights"]) == len(h["mean"]) == len(h["std"]) == x.shape[1]
                and np.all(np.asarray(h["std"]) > 0),
                "prior_schema",
            )
            priors[origin + ":" + key] = (
                (h["bias"] + ((x - h["mean"]) / h["std"]) @ np.asarray(h["weights"]))
                / h["calibration"]["temperature"]
            ).tolist()
    for key in ("localized_contrastive_energy", "probability_length_rich"):
        x = np.asarray([r["features"][key] for r in rows])
        center = x[work["blocks"][0]].mean(0)
        scale = x[work["blocks"][0]].std(0)
        scale[scale == 0] = 1
        designs[key] = np.column_stack(
            (np.ones(len(rows)), np.clip((x - center) / scale, -8, 8))
        ).tolist()
        transforms[key] = dict(mean=center.tolist(), scale=scale.tolist())
    knots = np.r_[np.repeat(-3.0, 3), np.linspace(-3, 3, 9), np.repeat(3.0, 3)]
    designs["scale"] = np.ones((len(rows), 1)).tolist()
    return dict(
        work, priors=priors, designs=designs, transforms=transforms, spline_knots=knots.tolist()
    )


def kind(arm: str) -> str:
    """Use the same feature set for each source's matched control."""
    return "probability_length_rich" if "probability" in arm else "localized_contrastive_energy"


def origin(arm: str) -> str:
    """Keep each warm-start and its consolidation state independent."""
    return "acl" if "acl" in arm else "fever"


def prior_kind(arm: str) -> str:
    """Retain the archived temperature and matching source-feature head."""
    return origin(arm) + ":" + kind(arm)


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
    phi = np.asarray(work["designs"][kind(arm)])[indices]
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
    phi = np.asarray(work["designs"][kind(arm)])[indices]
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
    if arm in REFIT:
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
        * (len(work["designs"][kind(a)][0]) + int(a in REFIT) + (width if a in REFIT else 0))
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
            for o in ("fever", "acl")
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
        result = minimize(
            objective,
            old,
            args=(work, arm, indices, y, state["kan_cl"][origin(arm)]),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options=dict(maxiter=500, gtol=1e-7, ftol=1e-12),
        )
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
    for arm in REFIT:
        indices = work["blocks"][state["block"]]
        theta = np.asarray(state["heads"][arm])
        _, basis, _, phi = refit_parts(work, theta, arm, indices)
        target = np.asarray([observed[work["rows"][i]["item_id"]] for i in indices])
        error = expit(logits(work, theta, arm, indices)) - target
        scores = error[:, None] * basis * np.exp(-theta[-1])
        cl = state["kan_cl"][origin(arm)]
        fisher = np.asarray(cl["fisher"]) + np.mean(scores**2, axis=0)
        mass = np.asarray(cl["activation_mass"]) + np.mean(np.abs(basis), axis=0)
        importance = 0.5 * (
            fisher / max(float(fisher.mean()), 1e-12) + mass / max(float(mass.mean()), 1e-12)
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


def drive(work: Json, directory: Path, crash: bool = False) -> Json:
    """A pending release survives hard exit, preventing duplicated or early feedback."""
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

    while state["block"] < 12:
        block = state["block"]
        indices = work["blocks"][block]
        step = time.monotonic()
        if state["phase"] == "predict":
            state["block_heads"].append(deepcopy(state["heads"]))
            state["predictions"].extend(predict(work, state, indices, "STREAM360", block))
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
            work["label_reference"], [work["rows"][i] for i in indices], "TRAIN360"
        )
        mark(f"block_{block}_restricted_label_release", step)
        step = time.monotonic()
        update(work, state, observed)
        mark(f"block_{block}_six_arm_fit", step)
        step = time.monotonic()
        state["outcomes"].update(observed)
        state["events"].append(dict(kind="release", block=block, item_ids=list(observed)))
        state["block"] += 1
        state["phase"] = "predict" if state["block"] < 12 else "done"
        save(path, state)
        mark(f"block_{block}_durable_save", step)
        progress(f"block={block + 1}/12 predictions_sealed feedback_applied checkpoint_durable")
        if state["block"] % 3 == 0:
            progress(f"three_block_checkpoint={state['block']} durable")
    test = [i for i, r in enumerate(work["rows"]) if r["static_role"] == "TEST300"]
    state["test_predictions"] = predict(work, state, test, "TEST300", 12)
    save(path, state)
    return state


def recover(work: Json, raw: Path) -> Json:
    """Run real independent OS children with the mandated 0/73/0 exit sequence."""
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
        ]
        receipts.append(command(name, argv + (["--crash"] if crash else []), raw / "logs", 240))
        if crash:
            checkpoint = json.loads((directory / "state.json").read_bytes())
            atomic_json(raw / "crash_checkpoint.json", checkpoint)
    full, resumed = [
        json.loads((raw / p / "state.json").read_bytes())["state"] for p in ("full", "resume")
    ]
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
        and checkpoint["state"]["block"] == 5
        and checkpoint["state"]["phase"] == "release"
        and len(checkpoint["state"]["outcomes"]) == 150
        and difference == 0.0
    )
    progress(f"E2E-020 exit73 recovery after passed={passed} diff={difference}")
    return dict(
        state=full,
        passed=passed,
        max_abs_diff=difference,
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
    checks = [command(name, argv, raw / "logs", 300) for name, argv in jobs]
    checks.extend(
        [
            dict(
                name="importer_check", passed=all(p in tests for p in existing), observed=existing
            ),
            dict(name="zero_exp10012_imports", passed=no_static_imports([ROOT / p for p in OWNED])),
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
    rng = np.random.default_rng(10013)
    by_id = {r["item_id"]: r for r in work["rows"]}
    traces: dict[str, list[Json]] = {k: [] for k in ("ipw", "up", "olcp")}
    history: list[Json] = []
    radius, wealth, missed, level = 0.5, 1.0, 0, 0.1
    initial_lengths = np.log1p([work["rows"][i]["answer_token_count"] for i in work["blocks"][0]])
    length_scale = max(float(initial_lengths.std()), 1e-12)
    for block in range(12):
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
        progress(f"four_ocp_shadows block={block + 1}/12")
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
            if any("wiki_prospective_energy_10012" in name for name in names):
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
    rng = np.random.default_rng(10013)
    inputs = np.asarray([r["input_covariates"] for r in work["rows"]])
    anchor = inputs[work["blocks"][0]]
    mean = anchor.mean(0)
    covariance = np.cov(anchor, rowvar=False, ddof=0) + np.eye(anchor.shape[1]) * 1e-6
    relative = np.linalg.inv(covariance) - np.diag(1 / np.diag(covariance))
    centered = inputs - mean
    distances = np.einsum("ij,jk,ik->i", centered, relative, centered)
    for block, indices in enumerate(work["blocks"]):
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
            for origin in ("fever", "acl")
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
        crc_q = 1.0
        for candidate in sorted(set([0.0, 1.0, *block_scores])):
            bound = (sum(s > candidate for s in block_scores) + 1) / (len(block_scores) + 1)
            if bound <= 0.1:
                crc_q = candidate
                break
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
        progress(f"diagnostic_shadows block={block + 1}/12")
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
    )


def export(work: Json, recovery: Json, raw: Path) -> Json:
    """Seal predictions and their replay authority before any TEST annotation access."""
    progress("prediction_sealing_before TEST300_unopened")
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
            label_access_roles=["TRAIN360"],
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
    atomic_json(raw / "online_prediction_seal.json", seal)
    atomic_json(raw / "shadow_traces.json", shadows(work, state))
    progress("prediction_sealing_after SHA256_written TEST300_access_count=0")
    return dict(
        online_prediction_reference=ref(raw / "online_predictions.json"),
        online_seal_reference=ref(raw / "online_prediction_seal.json"),
        sealed_online_predictions_reference=ref(raw / "online_prediction_seal.json"),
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
        expected.extend(predict(work, dict(heads=saved), work["blocks"][block], "STREAM360", block))
    test = [i for i, r in enumerate(work["rows"]) if r["static_role"] == "TEST300"]
    expected.extend(predict(work, dict(heads=heads["heads"]), test, "TEST300", 12))
    require(expected == rows["rows"], "prediction_replay_drift")
    return dict(passed=True, max_abs_diff=0.0, prediction_count=len(expected))


def publish(path: Path, value: Json) -> None:
    """Reject an incorrect identity before replacing an artifact with complete bytes."""
    require(
        type(value["experiment_id"]) is int
        and value["experiment_id"] == 10013
        and value["task_id"] == "exp10013-wiki-shifted-self-learning"
        and value["milestone"] == "2026.12.844"
        and type(value["random_seed"]) is int
        and value["random_seed"] == 10013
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
    """Report prequential stream performance while held-out efficacy stays blinded."""
    state = recovery["state"]
    score = ready(checks, coverage, recovery)
    metrics = {
        a: float(np.mean([r["brier"] for r in state["rows"] if r["arm"] == a])) for a in ARMS
    }
    fever, acl = metrics[ADAPTIVE[0]], metrics[ADAPTIVE[1]]
    return dict(
        envelope(),
        run_date=date,
        duration_s=time.monotonic() - started,
        inference_substrate="cached_features_v844_wikipedia_causal_self_learning",
        generated_tokens=0,
        verdict_class="null" if score else "disqualified",
        honest_verdict="complete_null_v844_wiki_online_predictions"
        if score
        else "disqualified_owned_gates",
        wiki_online_predictions_ready_score=score,
        stream_item_count=360,
        block_count=12,
        test300_label_access_count=0,
        label_access_count=len(state["outcomes"]),
        label_access_roles=["TRAIN360"],
        label_access_audit=dict(
            TRAIN360=360,
            CAL240=0,
            TEST300=0,
            scope="Per causal trajectory; recovery replays the same permitted releases.",
        ),
        stream_schedule=dict(block_count=12, block_size=30, label_delay_blocks=1),
        e2e_020_recovery_max_abs_diff=recovery["max_abs_diff"],
        e2e_020_exit_code_observed=recovery["receipts"][1]["exit_code"],
        exit73_recovery_summary={k: v for k, v in recovery.items() if k != "state"},
        kan_cl_summary=dict(
            state["kan_cl"],
            citation="https://arxiv.org/abs/2605.12306",
            methodology="FEVER-initialized full-vector spline refit, bounded temperature, cumulative per-knot Fisher and activation-mass quadratic anchors; no backbone update.",
        ),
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
            fever_brier=fever,
            acl_brier=acl,
            fever_minus_acl_brier=fever - acl,
            descriptive_winner="fever" if fever < acl else "acl" if acl < fever else "tie",
            scope="STREAM360 prequential evidence only; no TEST300 efficacy claim.",
            by_block=[
                dict(
                    block=b,
                    **{
                        origin + "_brier": next(
                            r["brier"] for r in state["rows"] if r["block"] == b and r["arm"] == arm
                        )
                        for origin, arm in zip(("fever", "acl"), ADAPTIVE[:2], strict=True)
                    },
                )
                for b in range(12)
            ],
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
        methodology="Deterministic CPU fitting on authenticated cached logits, without loading or invoking the generator. FEVER Wikipedia Gold L_pad=512 and ACL L_pad=1024 warm starts retain source transforms and temperatures. Twelve length-balanced blocks predict before TRAIN360 scalar release; cumulative residual logistic heads and spline KAN-CL use released-training loss rollback. Frozen baselines receive zero updates. Arrow selects allowed row offsets before metadata JSON decoding; CAL240 and TEST300 outcomes remain unopened. All final TEST probabilities and earlier prequential probabilities are SHA256-sealed. Paper-inspired diagnostics have no effect on decisions and make no formal coverage or generalization claim.",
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
    parser.add_argument("--date", default="20261209")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--crash", action="store_true")
    parser.add_argument("--verify", type=str)
    args = parser.parse_args(argv)
    if args.worker:
        require(args.raw is not None, "worker_needs_raw")
        drive(dict(json.loads(args.worker.read_bytes())), args.raw, args.crash)
        return 0
    if args.verify:
        print(json.dumps(replay(args.verify)), flush=True)
        return 0
    if args.date != "20261209":
        parser.error("date must be 20261209")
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
        receipt = command(name, command_argv, raw / "artifact_gates", 120)
        checks.append(verifier_check(receipt) if name == "verifier_check" else receipt)
    require(ready(checks, coverage, recovery) == 1, "owned_gates_failed")
    boundary("artifact_gates")
    progress("post_gate_health_before affects_gate=false")
    health = health_run(raw / "health")
    boundary("health_run")
    progress("publication_before")
    require(time.monotonic() - began < 4800, "publication_safety_budget")
    boundary("publication")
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
        receipt = command(name, command_argv, raw / "publication", 120)
        receipt = verifier_check(receipt) if name == "final_verifier" else receipt
        require(receipt["passed"], name + "_failed")
    publish(args.output, value)
    progress(
        f"FINAL experiment=10013 ready={value['wiki_online_predictions_ready_score']} coverage={coverage['percent_covered']} recovery_diff={recovery['max_abs_diff']} winner={value['warm_start_comparison_summary']['descriptive_winner']} artifact={args.output}"
    )
    return 0
