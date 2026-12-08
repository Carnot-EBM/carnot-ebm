"""REQ-REPORT-9959: causal cached-feature adaptation with sealed held-out scores.

Numerical helpers are locally adapted from the read-only V838 reference. Only
released TRAIN360 scalars enter fitting; descriptive shadows confer no certificate.
"""

from __future__ import annotations

import argparse
import ast
from copy import deepcopy
from datetime import UTC, datetime
import hashlib
import json
import mmap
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
from scipy.stats import beta

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9959_v840_mmlupro_shifted_self_learning"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v840_mmlupro_shifted_self_learning_9959.py"
OWNED = ["python/carnot/reporting/mmlupro_shifted_self_learning_9959.py", CLI]
POLICY = "current_milestone_only_v1"
FROZEN = ["frozen_prmbench_prior", "frozen_nlifever_prior"]
ADAPTIVE = [
    "adaptive_localized_energy",
    "adaptive_nlifever_warm_localized_energy",
    "adaptive_probability_length_rich",
    "adaptive_nlifever_probability_length_rich",
    "adaptive_kan_cl_refit",
    "adaptive_nlifever_kan_cl_refit",
]
ARMS = FROZEN + ADAPTIVE
REFIT = ("adaptive_kan_cl_refit", "adaptive_nlifever_kan_cl_refit")
REQUIRED = {
    "owned_pytest",
    "coverage_combine",
    "owned_statement_coverage",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "importer_check",
    "zero_exp9958_imports",
    "recovery",
    "cold_replay",
    "verifier_check",
    "row_lint",
}
PINS = {
    "results/experiment_9957_v840_mmlupro_admission.json": "sha256:50b24f2d4f81ee750e2c1cf9cce3eb6803b5bde54cba1c29b2baaa26377747c8",
    "results/experiment_9940_v839_mmlupro_cohort_authority.json": "sha256:0d079174c6e4559be2fcb7deb499ef1c956e33a845245613952926142c72cd4a",
    "results/experiment_9868_v833_prmbench_prospective_energy.json": "sha256:b2e4586b63b935718be789a441ed7093ce8c7200daf905af3a9eb1ff96063d75",
    "results/experiment_9933_v838_nlifever_prospective_energy.json": "sha256:336196c8f8a574c567e585dd8bea1f0bc56b9edf3cbd9ca13f05862e1007f62c",
}


def progress(phase: str) -> None:
    """Flush phase boundaries and child heartbeats for the operator."""
    print("[exp9959] " + phase, flush=True)


def require(condition: Any, message: str) -> None:
    """Reject invalid evidence before it influences predictions."""
    if not condition:
        raise ValueError(message)


def canonical_hash(value: Any) -> str:
    """Stable JSON bytes bind checkpoints without depending on dictionary order."""
    return (
        "sha256:"
        + hashlib.sha256(
            json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
    )


def sha256_file(path: Path) -> str:
    """Hash opaque bytes, so authentication never decodes forbidden labels."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def atomic_json(path: Path, value: Json) -> None:
    """Atomically replace flushed JSON and sync its containing directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    os.fsync(descriptor)
    os.close(descriptor)


def ref(path: Path) -> Json:
    """Bind every sidecar to its actual bytes rather than its filename alone."""
    return dict(path=str(path.resolve()), sha256=sha256_file(path))


def read(reference: Json) -> Json:
    """Public evidence is usable only while its authenticated bytes stay fixed."""
    path = Path(reference["path"])
    require("label" not in str(path.resolve()).lower(), "use_restricted_label_reader")
    require(sha256_file(path) == reference["sha256"], "evidence_hash_drift")
    return dict(json.loads(path.read_bytes()))


def typed(probability: float, empty: bool) -> str:
    """Empty answers cannot be accepted even when a score appears confident."""
    return (
        "abstain"
        if empty
        else "accept"
        if probability <= 0.1
        else ("reject" if probability >= 0.9 else "abstain")
    )


def source(root: Path) -> Json:
    """Authenticate public features and source heads before any TRAIN label release.

    The stream order is the admitted domain-shift schedule, not static roster
    order. Labels remain opaque while their archive and roles are authenticated.
    """
    progress("authenticate_before")
    references = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    admission, authority, reasoning, factual = [read(r) for r in references]
    require(
        [d["experiment_id"] for d in (admission, authority, reasoning, factual)]
        == [9957, 9940, 9868, 9933],
        "authority_identity",
    )
    require(
        admission["milestone"] == "2026.12.840"
        and admission["mmlupro_admission_ready_score"] == 1
        and admission["label_access_count"] == 0,
        "admission_label_exposure",
    )
    features = read(admission["admitted_features_reference"])
    stream = read(admission["stream360_reference"])
    roster = read(authority["public_roster_reference"])["rows"]
    public = {r["item_id"]: r for r in roster}
    raw_rows = features["rows"]
    require(len(raw_rows) == len({r["item_id"] for r in raw_rows}) == 900, "population")
    require(set(public) == {r["item_id"] for r in raw_rows}, "roster_drift")
    rows = [
        dict(
            r,
            static_role=r["role"],
            answer_token_count=public[r["item_id"]]["token_counts"]["answer"],
            evidence_length_tertile="short"
            if public[r["item_id"]]["token_counts"]["answer"] <= 10
            else "medium"
            if public[r["item_id"]]["token_counts"]["answer"] <= 20
            else "long",
        )
        for r in raw_rows
    ]
    require(
        [sum(r["static_role"] == role for r in rows) for role in ("TRAIN360", "CAL240", "TEST300")]
        == [360, 240, 300],
        "roles",
    )
    require(
        all(
            public[r["item_id"]]["role"] == r["static_role"]
            and public[r["item_id"]]["domain"] == r["domain"]
            for r in rows
        ),
        "public_roles",
    )
    require(len({r["domain"] for r in rows}) == 8, "domain_count")
    lookup = {r["item_id"]: i for i, r in enumerate(rows)}
    blocks = [[lookup[r["item_id"]] for r in b["rows"]] for b in stream["blocks"]]
    train = {i for i, r in enumerate(rows) if r["static_role"] == "TRAIN360"}
    flat = [i for b in blocks for i in b]
    require(
        stream["protocol"]
        == dict(block_count=12, block_size=30, label_delay_blocks=1, domain_count=8)
        and len(blocks) == 12
        and all(len(b) == 30 for b in blocks)
        and len(flat) == len(set(flat)) == 360
        and set(flat) == train,
        "stream_order",
    )
    for b, view in enumerate(stream["blocks"]):
        require(view["block_id"] == b and view["fit_blocks"] == list(range(b)), "causal_view")
        for i, r in zip(blocks[b], view["rows"], strict=True):
            require(
                {k: r[k] for k in raw_rows[i]} == raw_rows[i] and r["stream_block"] == b,
                "feature_view_drift",
            )
    priors = {}
    for key, artifact, pin in [
        (
            "prmbench",
            reasoning,
            "sha256:56beb38035c0ed65e823648251adc744283f1b1eb7800f1d28ffad793d61df24",
        ),
        (
            "nlifever",
            factual,
            "sha256:4348103397d6a6ac2ba46d498a6dd72749d6f2809888d2a41f165c8f723d5842",
        ),
    ]:
        head = artifact["fitted_heads_reference"]
        require(head["sha256"] == pin, "head_pin")
        priors[key] = read(head)
        references.append(head)
    for key, width in [("localized_contrastive_energy", 16), ("probability_length_rich", 14)]:
        x = np.asarray([r["features"][key] for r in rows], dtype=float)
        require(x.shape == (900, width) and np.isfinite(x).all(), "feature_schema")
    references.extend(
        [
            admission["admitted_features_reference"],
            admission["stream360_reference"],
            authority["public_roster_reference"],
        ]
    )
    progress("authenticate_after")
    return dict(
        rows=rows,
        blocks=blocks,
        prior_heads=priors,
        feature_names=features["feature_names"],
        label_reference=authority["evaluator_labels_reference"],
        source_references=references,
        target_model="not_applicable_no_model_load",
    )


def read_labels(reference: Json, rows: list[Json], role: str) -> Json:
    """Decode only requested scalar slices; TEST objects are never deserialized.

    Hashing and mmap treat the vault as opaque bytes. The producer writes sorted
    objects, so each permitted item ID precedes its one-byte binary label.
    """
    require(
        role == "TRAIN360" and all(r["static_role"] == role for r in rows),
        "forbidden_label_role",
    )
    path = Path(reference["path"])
    require(sha256_file(path) == reference["sha256"], "label_hash_drift")
    result = {}
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mem:
        for row in rows:
            token = b'"item_id": ' + json.dumps(row["item_id"]).encode()
            start = mem.find(token)
            require(start >= 0 and mem.find(token, start + 1) == -1, "missing_or_duplicate_label")
            end = mem.find(b"}", start)
            pos = mem.find(b'"y": ', start, end)
            require(pos >= 0, "missing_label")
            scalar = mem[pos + 5 : pos + 6]
            require(
                scalar in (b"0", b"1") and mem[pos + 6 : pos + 7] in (b",", b"}", b"\n"),
                "nonbinary_label",
            )
            result[row["item_id"]] = int(scalar)
    return result


def prepare(work: Json) -> Json:
    """Keep archived source transforms; freeze residual scales before feedback."""
    rows = work["rows"]
    priors, designs, transforms = {}, {}, {}
    for origin in ("prmbench", "nlifever"):
        for key in ("localized_contrastive_energy", "probability_length_rich"):
            h = work["prior_heads"][origin]["heads"][key]
            x = np.asarray([r["features"][key] for r in rows])
            require(
                h["fit_role"] == ("TRAIN300" if origin == "prmbench" else "TRAIN360")
                and h["training_support"] == (300 if origin == "prmbench" else 360)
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
    return "nlifever" if "nlifever" in arm else "prmbench"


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
            for o in ("prmbench", "nlifever")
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
    while state["block"] < 12:
        block = state["block"]
        indices = work["blocks"][block]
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
        if crash and block == 6:
            progress("six_blocks_complete pending_block_seven_durable hard_exit=73")
            os._exit(73)
        observed = read_labels(
            work["label_reference"], [work["rows"][i] for i in indices], "TRAIN360"
        )
        update(work, state, observed)
        state["outcomes"].update(observed)
        state["events"].append(dict(kind="release", block=block, item_ids=list(observed)))
        state["block"] += 1
        state["phase"] = "predict" if state["block"] < 12 else "done"
        save(path, state)
        progress(f"block={block + 1}/12 predictions_sealed feedback_applied checkpoint_durable")
        if state["block"] % 3 == 0:
            progress(f"three_block_checkpoint={state['block']} durable")
    test = [i for i, r in enumerate(work["rows"]) if r["static_role"] == "TEST300"]
    state["test_predictions"] = predict(work, state, test, "TEST300", 12)
    save(path, state)
    return state


def command(name: str, argv: list[str], raw: Path, timeout: float) -> Json:
    """Report child progress and kill its process group if its safety budget expires."""
    raw.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    progress(name + "_subprocess_before")
    out, err = raw / (name + ".stdout"), raw / (name + ".stderr")
    timed_out = False
    with out.open("w") as stdout, err.open("w") as stderr:
        proc = subprocess.Popen(
            argv,
            cwd="/tmp" if name == "cold_replay" else ROOT,
            stdout=stdout,
            stderr=stderr,
            text=True,
            start_new_session=True,
            env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            if name == "cold_replay"
            else None,
        )
        while True:
            remaining = timeout - (time.monotonic() - began)
            if remaining <= 0:
                timed_out = True
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                break
            try:
                proc.wait(timeout=min(45.0, remaining))
                break
            except subprocess.TimeoutExpired:
                progress(name + "_subprocess_heartbeat")
    progress(name + "_subprocess_after")
    return dict(
        name=name,
        argv=argv,
        passed=proc.returncode == 0 and not timed_out,
        exit_code=proc.returncode,
        timed_out=timed_out,
        wall_time_s=time.monotonic() - began,
        stdout_reference=ref(out),
        stderr_reference=ref(err),
    )


def code_importers(root: Path, owned: list[str], test: str) -> list[str]:
    """Find actual Python imports rather than matching historical artifact filenames."""
    stems = {Path(path).stem for path in owned}
    consumers = []
    for base in ("python", "tests", "scripts"):
        for path in (root / base).rglob("*.py"):
            relative = str(path.relative_to(root))
            if relative in [*owned, test]:
                continue
            source_text = path.read_text(errors="replace")
            if not any(stem in source_text for stem in stems):
                continue
            try:
                tree = ast.parse(source_text)
            except SyntaxError:
                consumers.append(relative)
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import | ast.ImportFrom):
                    names = [alias.name for alias in node.names]
                    if isinstance(node, ast.ImportFrom):
                        names.append(node.module or "")
                elif (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name | ast.Attribute)
                    and (node.func.id if isinstance(node.func, ast.Name) else node.func.attr)
                    in ("__import__", "import_module")
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    names = [node.args[0].value]
                else:
                    continue
                if any(name.rsplit(".", 1)[-1] in stems for name in names):
                    consumers.append(relative)
                    break
    return sorted(consumers)


def no_static_imports(paths: list[Path]) -> bool:
    """Inspect static and literal dynamic imports for forbidden static ownership."""
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or "", *[a.name for a in node.names]]
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name | ast.Attribute)
                and (node.func.id if isinstance(node.func, ast.Name) else node.func.attr)
                in ("__import__", "import_module")
            ):
                names = [
                    a.value
                    for a in node.args
                    if isinstance(a, ast.Constant) and isinstance(a.value, str)
                ]
            if any("9958" in name for name in names):
                return False
    return True


def verifier_check(result: Json) -> Json:
    """Use the raw verifier report; never rewrite or waive a finding."""
    try:
        report = json.loads(Path(result["stdout_reference"]["path"]).read_bytes())
        reports = report["reports"]
        result["passed"] = (
            bool(reports)
            and result["exit_code"] in (0, 1)
            and not result["timed_out"]
            and all(
                bool(r.get("loaded"))
                and int(r.get("max_severity", 99)) <= 0
                and all(f.get("severity") == "info" for f in r.get("flags", []))
                for r in reports
            )
        )
        result["verifier_report"] = report
        result["max_severity"] = max([r["max_severity"] for r in reports], default=-1)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
        result["passed"] = False
    return result


def recover(work: Json, raw: Path) -> Json:
    """Run real independent OS children with the mandated 0/73/0 exit sequence."""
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
        and checkpoint["state"]["block"] == 6
        and checkpoint["state"]["phase"] == "release"
        and len(checkpoint["state"]["outcomes"]) == 180
        and difference == 0.0
    )
    progress(f"E2E-020 exit73 recovery after passed={passed} diff={difference}")
    return dict(
        state=full,
        passed=passed,
        max_abs_diff=difference,
        receipts=receipts,
        complete_state_hash=canonical_hash(full),
        resumed_state_hash=canonical_hash(resumed),
        checkpoint_references=[
            ref(raw / p) for p in ("full/state.json", "resume/state.json", "crash_checkpoint.json")
        ],
    )


def corrupted_feedback_ocp(work: Json, state: Json) -> Json:
    """Corrupt only diagnostic miscoverage bits after block predictions are sealed.

    Wang et al. study flipped coverage feedback, not flipped training labels.
    These block-delayed scalar recursions compare clean, corrupted and boundary
    filtered feedback on the same cached learner. They do not reproduce the
    paper's active compensation scheme or certify an adaptive base learner.
    """
    progress("corrupted_feedback_ocp_before")
    before = canonical_hash(state)
    rng = np.random.default_rng(9959)
    radii = {name: 0.5 for name in ("clean", "corrupted", "boundary_filtered")}
    trace = []
    for block in range(12):
        current = [
            r for r in state["predictions"] if r["block"] == block and r["arm"] == ADAPTIVE[0]
        ]
        p = np.asarray([r["p_error"] for r in current])
        y = np.asarray([state["outcomes"][r["item_id"]] for r in current])
        flips = rng.random(len(current)) < 0.2
        paths = {}
        for name, radius in radii.items():
            truth = abs(p - y) > radius
            observed = np.logical_xor(truth, flips)
            feedback = truth if name == "clean" else observed
            if name == "boundary_filtered":
                feedback = (
                    np.ones(len(p), dtype=bool)
                    if radius < 0
                    else (np.zeros(len(p), dtype=bool) if radius >= 1 else observed)
                )
            next_radius = float(radius + 0.1 * (np.mean(feedback) - 0.1))
            paths[name] = dict(
                radius_before=radius,
                radius_after_release=next_radius,
                true_miscoverage=float(np.mean(truth)),
                observed_miscoverage=float(np.mean(feedback)),
                binary_set_mean_size=float(np.mean((p <= radius).astype(int) + (1 - p <= radius))),
            )
            radii[name] = next_radius
        trace.append(
            dict(block=block, prior_support=30 * block, flip_count=int(flips.sum()), paths=paths)
        )
    require(canonical_hash(state) == before, "corrupted_shadow_interference")
    progress("corrupted_feedback_ocp_after")
    return dict(
        citation="https://arxiv.org/abs/2605.20515",
        seed=9959,
        flip_probability=0.2,
        non_interfering=True,
        affects_predictions=False,
        affects_updates=False,
        learner_state_hash_before=before,
        learner_state_hash_after=canonical_hash(state),
        trace=trace,
        methodology="Block-delayed diagnostic of clean, flipped miscoverage-bit and boundary-filtered OCP; no active compensation reproduction or theorem claim.",
    )


def shadows(work: Json, state: Json) -> Json:
    """Measure causal diagnostic proxies without changing a prediction or update.

    Adaptive training residuals are not held-out conformal calibration. Cached
    entropy differences are not topic-transition semantic entropy production.
    """
    progress("shadows_before")
    before = canonical_hash(state)
    traces: list[Json] = []
    history: list[Json] = []
    wealth = np.ones(11)
    thresholds = np.linspace(0, 1, 11)
    radius = 0.9
    by_id = {r["item_id"]: r for r in work["rows"]}
    for block in range(12):
        current = [
            r for r in state["predictions"] if r["block"] == block and r["arm"] == ADAPTIVE[0]
        ]
        p = np.asarray([r["p_error"] for r in current])
        residuals = np.asarray(
            [abs(r["p_error"] - state["outcomes"][r["item_id"]]) for r in history]
        )
        q = float(np.quantile(residuals, 0.9, method="higher")) if len(history) else 1.0
        groups = []
        for group in ("all", "short", "medium", "long"):
            prior = [
                r
                for r in history
                if group == "all" or by_id[r["item_id"]]["evidence_length_tertile"] == group
            ]
            accepted = [r for r in prior if r["p_error"] <= 0.1]
            errors = sum(state["outcomes"][r["item_id"]] for r in accepted)
            upper = (
                1.0
                if not accepted or errors == len(accepted)
                else float(beta.isf(0.05 / 4, errors + 1, len(accepted) - errors))
            )
            groups.append(
                dict(
                    group=group,
                    support=len(accepted),
                    errors=errors,
                    risk_upper=upper,
                    diagnostic_certified=bool(accepted) and upper <= 0.1,
                )
            )
        previous_scores = np.asarray([r["p_error"] for r in history])
        ks = (
            float(
                np.max(
                    np.abs(
                        np.mean(previous_scores[:, None] <= thresholds, axis=0)
                        - np.mean(p[:, None] <= thresholds, axis=0)
                    )
                )
            )
            if history
            else None
        )
        y = np.asarray([state["outcomes"][r["item_id"]] for r in current])
        width = 1 + int(np.sum(p <= q)) + int(np.sum(1 - p <= q))
        e_before = wealth.copy()
        for j, t in enumerate(thresholds):
            wealth[j] *= float(np.prod(1 + 0.5 * (0.1 - y[p <= t])))
        radius_next = float(np.clip(radius + 0.05 * (np.mean(abs(p - y) > radius) - 0.1), 0, 1))
        traces.append(
            dict(
                block=block,
                prior_support=len(history),
                hg_crc_groups=groups,
                csa=dict(
                    grid=thresholds.tolist(),
                    e_before=e_before.tolist(),
                    e_after_release=wealth.tolist(),
                    bonferroni_boundary=220.0,
                    null_assumption_verified=False,
                ),
                configshift=dict(
                    score_cdf_grid_discrepancy=ks, configuration_intervention_performed=False
                ),
                entropyproduction=dict(
                    cached_bipartite_proxy_mean=float(
                        np.mean(
                            [
                                by_id[r["item_id"]]["features"]["semantic_residual_energy"][0]
                                for r in current
                            ]
                        )
                    ),
                    semantic_topic_transition_metric_measured=False,
                ),
                residual_q90=q,
                miscoverage_after_release=float(np.mean(abs(p - y) > q)),
                binary_set_mean_size=(width - 1) / 30,
                ocrc_radius_before=radius,
                ocrc_radius_after_release=radius_next,
                accepted_prior_support=sum(r["p_error"] <= 0.1 for r in history),
                current_mean_absolute_prior_drift=float(
                    np.mean(
                        abs(
                            p
                            - expit(
                                logits(
                                    work,
                                    state["block_heads"][block][FROZEN[0]],
                                    FROZEN[0],
                                    work["blocks"][block],
                                )
                            )
                        )
                    )
                ),
                pacr_conditional_slope=float(
                    np.mean(
                        [
                            by_id[r["item_id"]]["features"]["probability_length_rich"][11]
                            for r in current
                        ]
                    )
                ),
                delta_prm_gain=float(
                    np.mean(
                        [
                            by_id[r["item_id"]]["features"]["localized_contrastive_energy"][15]
                            for r in current
                        ]
                    )
                ),
            )
        )
        history.extend(current)
        radius = radius_next
        progress(f"shadows block={block + 1}/12")
    definitions = {
        840: [("2605.20515", "Corrupted-Feedback OCP diagnostic", "ocrc_radius_before")],
        839: [("admitted semantic residual", "MMLU-Pro residual proxy", "entropyproduction")],
        838: [
            ("2607.24562", "HG-CRC", "hg_crc_groups"),
            ("2605.20270", "CSA", "csa"),
            ("2608.01460", "ConfigShift", "configshift"),
            ("2512.05156", "EntropyProduction", "entropyproduction"),
        ],
        837: [("2510.05566", "DS-CP residual proxy", "residual_q90")],
        836: [("cached replay", "KAC / model-shift proxy", "current_mean_absolute_prior_drift")],
        835: [("PACR", "conditional token slope", "pacr_conditional_slope")],
        834: [("admitted likelihood gain", "DeltaPRM", "delta_prm_gain")],
        833: [("2611.17059", "CA-OCRC fixed delay proxy", "ocrc_radius_before")],
        832: [("2610.35821", "e-Closure bounded betting proxy", "csa")],
        831: [("2611.37953", "LACI local residual proxy", "residual_q90")],
        830: [("SAFER ICLR2026", "group CP upper diagnostic", "hg_crc_groups")],
        829: [("2512.12844", "SCRC accepted support diagnostic", "accepted_prior_support")],
        828: [("2504.15240", "Conformalized-KAN binary sets proxy", "binary_set_mean_size")],
        827: [("2611.28579", "abstention shift diagnostic", "miscoverage_after_release")],
        826: [("2610.28937", "Model-Shift audit", "current_mean_absolute_prior_drift")],
        825: [("2606.15953", "DASC binary set proxy", "binary_set_mean_size")],
    }
    require(canonical_hash(state) == before, "shadow_interference")
    progress("shadows_after")
    return {
        f"v{version}_shadows_summary": dict(
            non_interfering=True,
            affects_predictions=False,
            affects_updates=False,
            learner_state_hash_before=before,
            learner_state_hash_after=canonical_hash(state),
            methodology="Descriptive cached-feature causal proxies only; no paper reproduction or target certificate. Thresholds use prior released TRAIN360; after-release outcomes are diagnostic.",
            tracks=[
                dict(
                    paper=paper,
                    name=name,
                    trace=[
                        dict(block=t["block"], prior_support=t["prior_support"], value=t[key])
                        for t in traces
                    ],
                )
                for paper, name, key in tracks
            ],
        )
        for version, tracks in definitions.items()
    }


def export(work: Json, recovery: Json, raw: Path) -> Json:
    """Seal all prequential and frozen TEST scores together with replay authority."""
    progress("prediction_sealing_before")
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
            label_access_roles=["TRAIN360"],
            test_labels_accessed=False,
        ),
    )
    seal = dict(
        prediction_reference=ref(raw / "online_predictions.json"),
        heads_reference=ref(raw / "online_heads.json"),
        work_reference=ref(raw / "replay_work.json"),
        checkpoint_references=recovery["checkpoint_references"],
    )
    seal["seal_checksum"] = canonical_hash(seal)
    atomic_json(raw / "online_prediction_seal.json", seal)
    diagnostic = dict(
        shadows_summary=shadows(work, state),
        corrupted_feedback_ocp_shadow_summary=corrupted_feedback_ocp(work, state),
    )
    atomic_json(raw / "shadow_traces.json", diagnostic)
    progress("prediction_sealing_after")
    return dict(
        online_prediction_reference=ref(raw / "online_predictions.json"),
        online_seal_reference=ref(raw / "online_prediction_seal.json"),
        shadow_traces_reference=ref(raw / "shadow_traces.json"),
    )


def replay(path: str) -> Json:
    """Recompute every sealed score in a fresh process without label decoding."""
    seal = json.loads(Path(path).read_bytes())
    require(
        seal["seal_checksum"]
        == canonical_hash({k: v for k, v in seal.items() if k != "seal_checksum"}),
        "seal_checksum",
    )
    work = read(seal["work_reference"])
    heads = read(seal["heads_reference"])
    rows = read(seal["prediction_reference"])["rows"]
    expected = []
    for block, saved in enumerate(heads["block_heads"]):
        expected.extend(predict(work, dict(heads=saved), work["blocks"][block], "STREAM360", block))
    test = [i for i, r in enumerate(work["rows"]) if r["static_role"] == "TEST300"]
    expected.extend(predict(work, dict(heads=heads["heads"]), test, "TEST300", 12))
    require(expected == rows, "prediction_replay_drift")
    return dict(passed=True, max_abs_diff=0.0, prediction_count=len(expected))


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
            dict(name="zero_exp9958_imports", passed=no_static_imports([ROOT / p for p in OWNED])),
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


def publish(path: Path, value: Json) -> None:
    """Reject the V837 count alias defect before checksumming an artifact."""
    require(
        [k for k, v in value.items() if type(v) in (int, float) and v == 360]
        == ["label_access_count"],
        "top_level_label_count_alias",
    )
    require(
        type(value["experiment_id"]) is int
        and value["experiment_id"] == 9959
        and value["task_id"] == "exp9959-mmlupro-shifted-self-learning"
        and value["milestone"] == "2026.12.840",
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
    phases: list[Json],
    date: str,
    started: float,
) -> Json:
    """Report measured prequential adaptation while TEST efficacy stays blinded."""
    state = recovery["state"]
    score = ready(checks, coverage, recovery)
    metrics = {
        a: float(np.mean([r["brier"] for r in state["rows"] if r["arm"] == a])) for a in ARMS
    }
    # A completed blind prediction deliverable makes no held-out efficacy claim.
    verdict = "null" if score else "disqualified"
    return dict(
        experiment_id=9959,
        task_id="exp9959-mmlupro-shifted-self-learning",
        milestone="2026.12.840",
        run_date=date,
        duration_s=time.monotonic() - started,
        gate_policy=POLICY,
        inference_substrate="no_model_load_v840_mmlupro_shifted_learning",
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        target_model="not_applicable_no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        random_seed=9959,
        honest_verdict=f"complete_{verdict}_v840_mmlupro_shifted_learning",
        verdict_class=verdict,
        mmlupro_online_predictions_ready_score=score,
        label_access_count=len(state["outcomes"]),
        test300_label_access_count=0,
        label_access_roles=["TRAIN360"],
        stream_schedule=dict(block_count=12, block_size=30, label_delay_blocks=1, domain_count=8),
        label_access_audit=dict(
            CAL240=0,
            TEST300=0,
            TRAIN360=len(state["outcomes"]),
            scope="per causal trajectory; independent recovery/test trajectories replay the same releases",
        ),
        exit73_recovery_summary={k: v for k, v in recovery.items() if k != "state"},
        exit73_recovery_error=recovery["max_abs_diff"],
        kan_cl_summary=dict(
            state["kan_cl"],
            citation="https://arxiv.org/abs/2605.12306",
            formula="independent source-specific per-knot quadratic anchor; cumulative empirical Fisher and activation mass normalized separately; lambda=1",
            scope="cached full-vector spline head; no backbone theorem claim",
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
            prmbench_brier=metrics[ADAPTIVE[0]],
            nlifever_brier=metrics[ADAPTIVE[1]],
            nlifever_adapts_faster_descriptively=metrics[ADAPTIVE[1]] < metrics[ADAPTIVE[0]],
            by_block=[
                dict(
                    block=b,
                    prmbench_brier=next(
                        r["brier"]
                        for r in state["rows"]
                        if r["block"] == b and r["arm"] == ADAPTIVE[0]
                    ),
                    nlifever_brier=next(
                        r["brier"]
                        for r in state["rows"]
                        if r["block"] == b and r["arm"] == ADAPTIVE[1]
                    ),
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
        ),
        phase_timings_s=deepcopy(phases),
        phase_timing_basis="runner_entry monotonic disjoint append-only spans; no disk mtime; wall time is descriptive",
        preconditions_checked=dict(
            upstream_authenticated=True,
            roles_validated=True,
            no_model_load=True,
            no_test_labels=True,
        ),
        methodology="Deterministic CPU cached-feature synthesis; no model weights loaded or inference invoked. V833 PRMBench reasoning and V838 NLI-FEVER factual priors retain archived transforms and temperature, with matched energy/probability/KAN-CL adaptation for both sources. Twelve causally sealed thirty-item blocks release TRAIN360 scalars only, then cumulative ridge-logistic and full-vector cubic-spline refits; KAN-CL uses knot-local importance anchors. First-block public residual transforms freeze before feedback. A released-training logloss guard is not held-out validation. TEST300 scores freeze after block12 without labels; no TEST efficacy or formal conformal certificate is claimed.",
    )


def health_run(raw: Path) -> Json:
    """Run the requested full repository suite once with a non-gating safety cap."""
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


def main(argv: list[str] | None = None) -> int:
    """Own the phase clock, qualification, bounded health run and final publication."""
    began = time.monotonic()
    started_utc = datetime.now(UTC).isoformat()
    progress("runner_entry")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261208")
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
    if args.date != "20261208":
        parser.error("date must be 20261208")
    raw = args.raw or ROOT / "results" / "raw" / NAME / str(time.time_ns())
    atomic_json(
        raw / "runner_entry.json",
        dict(started_utc=started_utc, start_monotonic_s=began, pid=os.getpid()),
    )
    phases: list[Json] = []

    def boundary(name: str) -> None:
        end = time.monotonic()
        start = phases[-1]["end_monotonic_s"] if phases else began
        span = dict(name=name, start_monotonic_s=start, end_monotonic_s=end, duration_s=end - start)
        phases.append(span)
        with (raw / "phase_timings.jsonl").open("a") as stream:
            stream.write(json.dumps(span) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        progress(name + " complete")

    work = prepare(source(ROOT))
    boundary("authentication")
    recovery = recover(work, raw / "recovery")
    references = export(work, recovery, raw / "sealed")
    require(time.monotonic() - began < 3300, "measurement_safety_budget")
    boundary("measurement_recovery_shadows_sealing")
    checks, coverage = qualify(raw / "checks")
    checks.append(dict(name="recovery", passed=recovery["passed"]))
    boundary("owned_gates")
    candidate = raw / "candidate.json"
    health: Json = dict(ran=[], passed=[], failed=[], timeouts=[], affects_gate=False)
    for stage in ("preflight", "final"):
        publish(
            candidate,
            build(work, recovery, references, checks, coverage, health, phases, args.date, began),
        )
        jobs = [
            (
                "cold_replay",
                [
                    sys.executable,
                    str(ROOT / CLI),
                    "--verify",
                    references["online_seal_reference"]["path"],
                ],
            ),
            (
                "verifier_check",
                [sys.executable, "scripts/adversarial_verify.py", str(candidate), "--json"],
            ),
            (
                "row_lint",
                [
                    sys.executable,
                    "scripts/verdict_row_consistency_lint.py",
                    "--strict",
                    str(candidate),
                ],
            ),
        ]
        for name, command_argv in jobs:
            receipt = command(name, command_argv, raw / stage, 120)
            if name == "verifier_check":
                receipt = verifier_check(receipt)
            checks[:] = [r for r in checks if r["name"] != name] + [receipt]
        require(ready(checks, coverage, recovery) == 1, "owned_gates_failed")
        boundary(stage + "_artifact_gates")
        if stage == "preflight":
            progress("post_gate_health_before affects_gate=false")
            health = health_run(raw / "health")
            boundary("post_gate_health")
    require(time.monotonic() - began < 4800, "publication_safety_budget")
    boundary("publication_prepared")
    value = build(work, recovery, references, checks, coverage, health, phases, args.date, began)
    value["phase_timing_log_reference"] = ref(raw / "phase_timings.jsonl")
    publish(candidate, value)
    # All final schema and checks are concrete before canonical replacement.
    publish(args.output, value)
    progress(
        f"FINAL experiment=9959 ready={value['mmlupro_online_predictions_ready_score']} verdict={value['honest_verdict']} coverage={coverage['percent_covered']} recovery_diff={recovery['max_abs_diff']} artifact={args.output}"
    )
    return 0
