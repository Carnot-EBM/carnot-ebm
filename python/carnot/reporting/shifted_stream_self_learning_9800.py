"""REQ-REPORT-9800: learn from released shifted blocks without opening TEST targets.

The source prior remains an offset, so new features cannot silently replace its
meaning. Checkpoints bind the public request and seal predictions before release.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import mmap
import os
from pathlib import Path
import sys
import time
from typing import Any

from coverage import Coverage
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.special import expit

from carnot.reporting.current_work_receipt import (
    atomic_json,
    build_current_work_receipt,
    canonical_hash,
    sha256_file,
)
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.v828_contract import verifier_check
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9800_v828_shifted_stream_self_learning"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_shifted_stream_self_learning_9800.py"
OWNED = ["python/carnot/reporting/shifted_stream_self_learning_9800.py", CLI]
POLICY = "current_milestone_only_v1"
PINS = {
    "results/experiment_9796_v828_contract.json": "sha256:f170b580a3c5659f8e6d286363f652e7bd9d79000fd6fd884d951c5a97f2254a",
    "results/experiment_9763_v825_halueval_general_cohort_authority.json": "sha256:73010f146c68a226ad63a199a4f3bf627fde7ad975b9b58f827439e7f3bd93da",
    "results/experiment_9797_v828_halueval_admission.json": "sha256:2f89297229a9ea661e05d88ca297049b0c2bda2bb41c01c7a6805e55aa16cc4a",
    "results/experiment_9755_v824_prospective_static_energy.json": "sha256:89c07cce2e399e42669f09492464fbe51336f28d6994147c40a55a7eda9755d8",
}
ADAPTIVE = [
    "adaptive_localized_energy",
    "adaptive_scale_bias",
    "adaptive_kan_tsl",
    "adaptive_probability_length_rich",
    "adaptive_highdim_spline",
]
FROZEN = ["frozen_ragtruth_prior", "frozen_halueval_localized", "frozen_halueval_probability"]
ARMS = FROZEN + ADAPTIVE
REQUIRED = {
    "owned_pytest",
    "zero_preexisting_importers",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "owned_statement_coverage",
    "recovery",
    "cold_replay",
    "verifier_check",
    "row_lint",
}


def progress(phase: str) -> None:
    """Flush boundaries so a blocked child cannot look like a silent experiment."""
    print("[exp9800] " + phase, flush=True)


def require(condition: Any, message: str) -> None:
    """Fail before a bad authority or checkpoint can affect a scientific claim."""
    if not condition:
        raise ValueError(message)


def ref(path: Path) -> Json:
    """Bind every sidecar to its actual bytes rather than its filename alone."""
    return dict(path=str(path.resolve()), sha256=sha256_file(path))


def read(reference: Json) -> Json:
    """Public evidence is usable only while its authenticated bytes stay fixed."""
    path = Path(reference["path"])
    require("label" not in path.name, "use_restricted_label_reader")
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


def validate(rows: list[Json], blocks: list[list[int]]) -> None:
    """Check full identities and the length shift without consulting outcomes."""
    require(len(rows) == len({r["item_id"] for r in rows}) == 900, "population")
    require(
        [sum(r["static_role"] == role for r in rows) for role in ("TRAIN450", "CAL150", "TEST300")]
        == [450, 150, 300],
        "roles",
    )
    stream = [i for b in blocks for i in b]
    ordered = sorted(
        [i for i, r in enumerate(rows) if r["static_role"] == "TRAIN450"],
        key=lambda i: (rows[i]["answer_tokens"], rows[i]["selection_order"]),
    )
    require(
        len(blocks) == 15 and all(len(b) == 30 for b in blocks) and stream == ordered,
        "stream_order",
    )
    require(
        all(
            r["online_role"]
            == ("STREAM450" if r["static_role"] == "TRAIN450" else r["static_role"])
            for r in rows
        ),
        "online_roles",
    )
    for key, count in (
        ("raw_energy", 4),
        ("localized_contrastive_energy", 16),
        ("probability_length_rich", 14),
    ):
        x = np.asarray([r["features"][key] for r in rows], dtype=float)
        require(x.shape == (900, count) and np.isfinite(x).all(), "invalid_features")


def source(root: Path) -> Json:
    """Authenticate retained authorities and compare all feature-view identities locally."""
    references = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    contract, cohort, admission, prior = [read(r) for r in references]
    require(
        contract["contract_ready_score"]
        == cohort["cohort_authority_ready_score"]
        == admission["admission_ready_score"]
        == prior["static_predictions_ready_score"]
        == 1
        and cohort["independent_cohort_verified"],
        "upstream_not_ready",
    )
    require(contract["retained_exp9763_reference"] == references[1], "retention_drift")
    static = read(admission["static_feature_view_reference"])
    online = read(admission["online_stream_view_reference"])
    roster = read(cohort["public_roster_reference"])["rows"]
    rows = [r for role in ("TRAIN450", "CAL150", "TEST300") for r in static["splits"][role]]
    lookup = {r["item_id"]: i for i, r in enumerate(rows)}
    blocks = [[lookup[r["item_id"]] for r in block] for block in online["blocks"]]
    validate(rows, blocks)
    fields = [
        "item_id",
        "static_role",
        "online_role",
        "answer_tokens",
        "selection_order",
        "stream_order",
        "stream_block",
    ]
    require(
        [{k: r[k] for k in fields} for r in rows] == [{k: r[k] for k in fields} for r in roster],
        "public_identity_drift",
    )
    require(
        [rows[i] for b in blocks for i in b] == [r for b in online["blocks"] for r in b]
        and [r for r in rows if r["static_role"] == "TEST300"] == online["test"]
        and static["feature_names"] == online["feature_names"],
        "view_drift",
    )
    references += [
        admission["static_feature_view_reference"],
        admission["online_stream_view_reference"],
        cohort["public_roster_reference"],
        prior["fitted_heads_reference"],
    ]
    return dict(
        rows=rows,
        blocks=blocks,
        feature_names=static["feature_names"],
        prior_heads=read(prior["fitted_heads_reference"]),
        label_reference=cohort["evaluator_label_reference"],
        source_references=references,
    )


def read_labels(reference: Json, rows: list[Json], role: str) -> Json:
    """Decode only requested scalar slices; TEST objects are never deserialized.

    Hashing and mmap treat the vault as opaque bytes. The producer writes sorted
    objects, so each permitted item ID precedes its one-byte binary label.
    """
    require(
        role in ("TRAIN450", "CAL150") and all(r["static_role"] == role for r in rows),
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
            pos = mem.find(b'"label": ', start, end)
            require(pos >= 0, "missing_label")
            scalar = mem[pos + 9 : pos + 10]
            require(
                scalar in (b"0", b"1") and mem[pos + 10 : pos + 11] in (b",", b"}", b"\n"),
                "nonbinary_label",
            )
            result[row["item_id"]] = int(scalar)
    return result


def prepare(work: Json) -> Json:
    """Fix feature scales from the first public block, before any stream feedback."""
    rows = work["rows"]
    raw = np.asarray([r["features"]["raw_energy"] for r in rows])
    saved = work["prior_heads"]
    cols = saved["heads"]["raw_energy"]["feature_indices"]
    mean, scale = [np.asarray(saved["transform"][k])[cols] for k in ("mean", "scale")]
    z = (raw - mean) / scale
    prior = np.column_stack((np.ones(len(rows)), z)) @ np.asarray(
        saved["heads"]["raw_energy"]["coefficients"]
    )
    prior /= saved["heads"]["raw_energy"]["temperature"]
    designs, transforms = {}, {}
    for key in ("localized_contrastive_energy", "probability_length_rich"):
        x = np.asarray([r["features"][key] for r in rows])
        center, spread = x[work["blocks"][0]].mean(0), x[work["blocks"][0]].std(0)
        spread[spread == 0] = 1
        standardized = np.clip((x - center) / spread, -8, 8)
        designs[key] = np.column_stack((np.ones(len(rows)), standardized)).tolist()
        transforms[key] = dict(mean=center.tolist(), scale=spread.tolist(), clip=[-8, 8])
    knots = np.r_[np.repeat(-3.0, 3), np.linspace(-3, 3, 9), np.repeat(3.0, 3)]
    scalar = np.clip(prior / 3, -3, 3)
    designs["kan"] = BSpline.design_matrix(scalar, knots, 3).toarray().tolist()
    local = np.asarray(designs["localized_contrastive_energy"])[:, 1:]
    designs["highdim"] = np.column_stack(
        (
            np.ones(len(rows)),
            *[
                BSpline.design_matrix(np.clip(local[:, j], -3, 3), knots, 3).toarray()
                for j in range(local.shape[1])
            ],
        )
    ).tolist()
    designs["scale"] = np.ones((len(rows), 1)).tolist()
    cal = [i for i, r in enumerate(rows) if r["static_role"] == "CAL150"]
    known = read_labels(work["label_reference"], [rows[i] for i in cal], "CAL150")
    return dict(
        work,
        prior=prior.tolist(),
        designs=designs,
        transforms=transforms,
        spline_knots=knots.tolist(),
        cal=cal,
        guard_labels=[known[rows[i]["item_id"]] for i in cal],
    )


def kind(arm: str) -> str:
    """Use the same localized design for both online and frozen target controls."""
    return (
        "scale"
        if arm == "adaptive_scale_bias"
        else "kan"
        if arm == "adaptive_kan_tsl"
        else "highdim"
        if arm == "adaptive_highdim_spline"
        else "probability_length_rich"
        if "probability" in arm
        else "localized_contrastive_energy"
    )


def logits(work: Json, theta: Any, arm: str, indices: list[int]) -> Any:
    """The offset preserves the archived prior at zero residual coefficients."""
    prior = np.asarray(work["prior"])[indices]
    if arm == "frozen_ragtruth_prior":
        return prior
    phi = np.asarray(work["designs"][kind(arm)])[indices]
    w = np.asarray(theta)
    if arm == "adaptive_scale_bias":
        return prior * np.exp(-w[-1]) + w[0]
    if arm == "adaptive_kan_tsl":
        return (prior + phi @ w[:-1]) * np.exp(-w[-1])
    return prior + phi @ w


def objective(
    theta: Any, work: Json, arm: str, indices: list[int], targets: Any
) -> tuple[float, Any]:
    """Use analytic ridge-logistic gradients with an explicit bounded temperature."""
    w = np.asarray(theta)
    phi = np.asarray(work["designs"][kind(arm)])[indices]
    z = logits(work, w, arm, indices)
    error = expit(z) - np.asarray(targets)
    gradient = phi.T @ error / len(indices)
    if arm in ("adaptive_scale_bias", "adaptive_kan_tsl"):
        factor = np.exp(-w[-1])
        temp = -float(np.mean(error * (z - w[0] if arm == "adaptive_scale_bias" else z)))
        gradient = np.r_[gradient if arm == "adaptive_scale_bias" else gradient * factor, temp]
    gradient += 0.01 * w
    return float(np.mean(np.logaddexp(0, z) - np.asarray(targets) * z) + 0.005 * (w @ w)), gradient


def initial(work: Json) -> Json:
    """A zero residual makes each arm's first predictions the exact source prior."""
    heads = {
        a: [0.0]
        * (len(work["designs"][kind(a)][0]) + int(a in ("adaptive_scale_bias", "adaptive_kan_tsl")))
        for a in ARMS
    }
    return dict(
        request_hash=canonical_hash(work),
        block=0,
        phase="predict",
        heads=heads,
        predictions=[],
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
                    decision=typed(float(p), row["answer_tokens"] == 0),
                )
            )
    return result


def update(work: Json, state: Json, observed: Json) -> None:
    """Fit on released blocks only; the calibration set accepts or rolls back each candidate."""
    block = state["block"]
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
        if arm in ("adaptive_scale_bias", "adaptive_kan_tsl"):
            bounds[-1] = (float(np.log(0.5)), float(np.log(4.0)))
        result = minimize(
            objective,
            old,
            args=(work, arm, indices, y),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options=dict(maxiter=500, gtol=1e-7, ftol=1e-12),
        )
        require(np.isfinite(result.x).all(), "nonfinite_fit")
        losses = []
        for theta in (old, result.x):
            z = logits(work, theta, arm, work["cal"])
            losses.append(float(np.mean(np.logaddexp(0, z) - np.asarray(work["guard_labels"]) * z)))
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
    if block == 0:
        for frozen, adaptive in zip(FROZEN[1:], [ADAPTIVE[0], ADAPTIVE[3]], strict=True):
            state["heads"][frozen] = state["heads"][adaptive].copy()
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


def save(path: Path, state: Json) -> None:
    """Sync the directory as well as file data before evaluator feedback is allowed."""
    atomic_json(path, dict(sha256=canonical_hash(state), state=state))
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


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
    while state["block"] < 15:
        block = state["block"]
        indices = work["blocks"][block]
        if state["phase"] == "predict":
            state["predictions"].extend(predict(work, state, indices, "STREAM450", block))
            state["events"].append(
                dict(kind="seal", block=block, sha256=canonical_hash(state["predictions"]))
            )
            state["phase"] = "release"
            save(path, state)
        if crash and block == 7:
            progress("seven_blocks_complete pending_block_eight_durable hard_exit=73")
            os._exit(73)
        observed = read_labels(
            work["label_reference"], [work["rows"][i] for i in indices], "TRAIN450"
        )
        update(work, state, observed)
        state["outcomes"].update(observed)
        state["events"].append(dict(kind="release", block=block, item_ids=list(observed)))
        state["block"] += 1
        state["phase"] = "predict" if state["block"] < 15 else "done"
        save(path, state)
        progress(f"block={block + 1}/15 predictions_sealed feedback_applied checkpoint_durable")
    return state


def recover(work: Json, raw: Path) -> Json:
    """Compare fresh uninterrupted and restarted processes, including their whole state."""
    raw.mkdir(parents=True, exist_ok=True)
    atomic_json(raw / "request.json", work)
    receipts, checkpoint = [], {}
    for name, directory, crash in (
        ("full", raw / "full", False),
        ("crash", raw / "resume", True),
        ("resume", raw / "resume", False),
    ):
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
        receipt = command(name, argv + (["--crash"] if crash else []), raw / "logs", 180)
        receipts.append(receipt)
        if crash:
            checkpoint = json.loads((directory / "state.json").read_bytes())["state"]
    full, resumed = [
        json.loads((raw / p / "state.json").read_bytes())["state"] for p in ("full", "resume")
    ]
    difference = max(
        abs(a["p_error"] - b["p_error"])
        for a, b in zip(full["predictions"], resumed["predictions"], strict=True)
    )
    passed = (
        [r["exit_code"] for r in receipts] == [0, 73, 0]
        and not any(r["timed_out"] for r in receipts)
        and canonical_hash(full) == canonical_hash(resumed)
        and checkpoint["block"] == 7
        and checkpoint["phase"] == "release"
        and len(checkpoint["outcomes"]) == 210
        and difference == 0.0
    )
    return dict(
        state=full,
        e2e_020_exit_code=receipts[1]["exit_code"],
        e2e_020_resume_max_abs_diff=difference,
        e2e_020_recovery_passed=passed,
        receipts=receipts,
        crash_checkpoint_block=checkpoint["block"],
        complete_state_hash=canonical_hash(full),
        resumed_state_hash=canonical_hash(resumed),
    )


TRACKS = {
    "v828_shadows": [
        ("2506.14067", "ExAUL adversarial-bandit abstention", "bandit"),
        ("2604.27914", "Geometry-Calibrated CA", "geometry"),
        ("2504.15240", "Conformalized-KANs", "kan"),
    ],
    "v827_shadows": [
        ("2610.34329", "SHIFT-JEV gain gate", "gain"),
        ("2605.14098", "Pause-and-Reflect", "pause"),
        ("2611.06320", "D2D-CP", "d2d"),
    ],
    "v826_shadows": [
        ("2611.28579", "Adversarial-Injection abstention", "injection"),
        ("2610.28937", "Model-Shift audit", "shift"),
        ("2610.27740", "Streaming Residual-Quantile OCP", "residual"),
    ],
    "v825_shadows": [
        ("2606.15953", "DASC", "dasc"),
        ("2606.15964", "PromptShift-CRC", "crc"),
        ("2607.26577", "Simultaneous Coverage-Efficiency OCP", "efficiency"),
        ("2611.21542", "Phase-Transition guard", "phase"),
    ],
}
FORMULAS = {
    "bandit": "prior cumulative Brier selects arm; abstain if p+prior residual q90>.5",
    "geometry": "radius=q90*(1+abs(logit(p))/10); abstain if p+radius>.5",
    "kan": "KAN residual-q90 binary set {y:abs(p-y)<=q90}",
    "gain": "allow diagnostic proposal only if prior cumulative energy Brier < frozen Brier",
    "pause": "pause when prior block residual mean > prior-history residual mean",
    "d2d": "diagnostic radius is max(prior two block residual q90)",
    "injection": "abstain when p+q90+.1>.5 for declared .1 corruption budget",
    "shift": "mean abs(current adaptive p-current frozen p), labels unused",
    "residual": "q<-clip(q+.05*(released miscoverage-.1),0,1); next-block use only",
    "dasc": "binary set at prior residual q90; accept only singleton {0}",
    "crc": "prior released empirical risk at p<=.1; no accepted support disables gate",
    "efficiency": "prior-q90 set coverage and mean set size, measured after feedback",
    "phase": "flag current score variance >2*previous block variance; initial false",
}


def shadows(work: Json, state: Json) -> Json:
    """Paper-inspired causal proxies document limits and never feed the primary learner."""
    before = canonical_hash(state)
    traces: dict[str, list[Json]] = {key: [] for key in FORMULAS}
    residuals: list[float] = []
    previous_residuals: list[list[float]] = []
    cumulative = {a: 0.0 for a in ARMS}
    q, previous_variance = 0.9, None
    for block in range(15):
        lookup = {
            a: [r for r in state["predictions"] if r["block"] == block and r["arm"] == a]
            for a in ARMS
        }
        ps = {a: np.asarray([r["p_error"] for r in lookup[a]]) for a in ARMS}
        p = ps[ADAPTIVE[0]]
        y = np.asarray([state["outcomes"][r["item_id"]] for r in lookup[ADAPTIVE[0]]])
        quantile = float(np.quantile(residuals, 0.9, method="higher")) if residuals else 1.0
        current = np.abs(p - y)
        sets = np.column_stack((p <= quantile, 1 - p <= quantile))
        selected = min(ARMS, key=lambda a: (cumulative[a], a))
        accepted = p <= 0.1
        prior_crc = [
            state["outcomes"][r["item_id"]]
            for r in state["predictions"]
            if r["arm"] == ADAPTIVE[0] and r["block"] < block and r["p_error"] <= 0.1
        ]
        values: Json = dict(
            bandit=dict(
                selected_from_past=selected, abstained=int(np.sum(ps[selected] + quantile > 0.5))
            ),
            geometry=dict(
                abstained=int(
                    np.sum(
                        p
                        + quantile
                        * (1 + np.abs(np.log(np.maximum(p, 1e-15) / np.maximum(1 - p, 1e-15))) / 10)
                        > 0.5
                    )
                )
            ),
            kan=dict(
                set_size=float(
                    np.mean(
                        (ps[ADAPTIVE[2]] <= quantile).astype(int)
                        + (1 - ps[ADAPTIVE[2]] <= quantile).astype(int)
                    )
                )
            ),
            gain=dict(enabled=cumulative[ADAPTIVE[0]] < cumulative[FROZEN[0]]),
            pause=dict(
                paused=bool(
                    previous_residuals and np.mean(previous_residuals[-1]) > np.mean(residuals)
                )
            ),
            d2d=dict(
                radius=max(
                    [float(np.quantile(v, 0.9, method="higher")) for v in previous_residuals[-2:]],
                    default=1.0,
                )
            ),
            injection=dict(abstained=int(np.sum(p + quantile + 0.1 > 0.5)), corruption_budget=0.1),
            shift=dict(mean_abs_score_shift=float(np.mean(np.abs(p - ps[FROZEN[0]])))),
            residual=dict(threshold_before=q, miscoverage=float(np.mean(current > q))),
            dasc=dict(accepted=int(np.sum(sets[:, 0] & ~sets[:, 1]))),
            crc=dict(
                prior_support=len(prior_crc),
                enabled=bool(prior_crc) and float(np.mean(prior_crc)) <= 0.1,
            ),
            efficiency=dict(
                coverage=float(np.mean(current <= quantile)),
                set_size=float(sets.sum(1).mean()),
                primary_accept_count=int(accepted.sum()),
            ),
            phase=dict(
                flagged=previous_variance is not None and float(np.var(p)) > 2 * previous_variance
            ),
        )
        for key, value in values.items():
            traces[key].append(
                dict(
                    block=block,
                    prior_residual_support=len(residuals),
                    residual_q90=quantile,
                    **value,
                )
            )
        q = float(np.clip(q + 0.05 * (np.mean(current > q) - 0.1), 0, 1))
        residuals.extend(current.tolist())
        previous_residuals.append(current.tolist())
        previous_variance = float(np.var(p))
        for arm in ARMS:
            cumulative[arm] += float(np.mean((ps[arm] - y) ** 2))
    require(canonical_hash(state) == before, "shadow_interference")
    return {
        group: dict(
            non_interfering=True,
            learner_state_hash_before=before,
            learner_state_hash_after=canonical_hash(state),
            methodology="HONEST_HEURISTIC: descriptive paper-inspired proxies; "
            "no paper reproduction or distribution-free coverage guarantee",
            affects_predictions=False,
            affects_updates=False,
            tracks=[
                dict(paper_arxiv=paper, name=name, formula=FORMULAS[key], trace=traces[key])
                for paper, name, key in tracks
            ],
        )
        for group, tracks in TRACKS.items()
    }


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Measure only owned files, including hard-exit children, without exclusions."""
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
            ],
        ),
        ("spec_coverage", [py, "scripts/check_spec_coverage.py", *tests]),
    ]
    checks = [command(name, argv, raw / "logs", 300) for name, argv in jobs]
    checks.append(dict(name="zero_preexisting_importers", passed=not existing, observed=existing))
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
            observed=coverage,
            passed=bool(total) and missing_count == 0 and coverage["excluded"] == 0,
        )
    )
    return checks, coverage


def ready(checks: list[Json], coverage: Json, recovery: Json) -> int:
    """No historical outcome or elapsed measurement participates in readiness."""
    return int(
        REQUIRED <= {c["name"] for c in checks}
        and all(c["passed"] for c in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("excluded") == 0
        and recovery["e2e_020_recovery_passed"]
    )


def publish(path: Path, value: Json) -> None:
    """Checksum the whole artifact, excluding only the checksum field itself."""
    value["reproducibility_checksum"] = canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    atomic_json(path, value)


def build(
    work: Json,
    recovery: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    raw: Path,
    date: str,
    phases: Json,
    started: int,
) -> Json:
    """Report stream evidence only; blinded TEST scores cannot establish generalization."""
    state = recovery["state"]
    test = [i for i, r in enumerate(work["rows"]) if r["static_role"] == "TEST300"]
    heads = dict(
        heads=state["heads"],
        prior_heads=work["prior_heads"],
        transforms=work["transforms"],
        spline_knots=work["spline_knots"],
        feature_names=work["feature_names"],
        completed_blocks=15,
        model="RAGTruth raw-energy offset plus released-block residual",
        gate_policy=POLICY,
        phase_timings_s=deepcopy(phases),
        runner_identity=dict(cli=CLI, pid=os.getpid()),
    )
    atomic_json(raw / "fitted_online_heads.json", heads)
    prediction_rows = predict(work, state, test, "TEST300", 15)
    atomic_json(
        raw / "online_prediction_seal.json",
        dict(
            rows=prediction_rows,
            test300_labels_accessed=False,
            gate_policy=POLICY,
            phase_timings_s=deepcopy(phases),
            runner_identity=dict(cli=CLI, pid=os.getpid()),
        ),
    )
    head_ref, seal_ref = (
        ref(raw / "fitted_online_heads.json"),
        ref(raw / "online_prediction_seal.json"),
    )
    atomic_json(
        raw / "stream_predictions.json", dict(rows=state["predictions"], outcomes=state["outcomes"])
    )
    stream_ref = ref(raw / "stream_predictions.json")
    metrics = {
        a: float(np.mean([r["brier"] for r in state["rows"] if r["arm"] == a])) for a in ARMS
    }
    # Compare only the fourteen blocks after target controls obtain their first feedback.
    comparable = {
        a: float(np.mean([r["brier"] for r in state["rows"] if r["arm"] == a and r["block"] > 0]))
        for a in ARMS
    }
    positive = comparable[ADAPTIVE[0]] < min(comparable[a] for a in FROZEN)
    verdict = "positive" if positive else "null"
    score = ready(checks, coverage, recovery)
    receipt = build_current_work_receipt(
        run_id=raw.name,
        owner_pid=os.getpid(),
        events=[],
        inference_substrate="cpu_shifted_stream_self_learning_v828",
        inference_substrate_details=dict(
            operation="delayed_cached_feature_logistic_updates",
            generated_tokens=0,
            recovery_receipts=recovery["receipts"],
        ),
        inference_substrate_class="no_model_load",
        execution_venue="host",
        started_monotonic_ns=started,
        ended_monotonic_ns=time.monotonic_ns(),
        sidecar_references=[head_ref, seal_ref, stream_ref],
    )
    return dict(
        experiment_id=9800,
        milestone="2026.12.828",
        task_id="exp9800-shifted-stream-self-learning",
        run_date=date,
        duration_s=max(phases.values()),
        phase_timings_s=deepcopy(phases),
        runner_identity=dict(cli=CLI, pid=os.getpid(), python=sys.executable),
        task_classification="synthesis_only",
        random_seed=9763,
        MODEL_SPECS=[],
        target_model="not_applicable_no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        inference_substrate="cpu_shifted_stream_self_learning_v828",
        inference_substrate_class="no_model_load",
        gate_policy=POLICY,
        health_run=health,
        honest_verdict=(
            "complete_" + verdict + "_v828_shifted_learning"
            if score
            else "partial_current_code_qualification"
        ),
        verdict_class=verdict if score else "partial",
        online_predictions_ready_score=score,
        test300_labels_accessed=False,
        label_access_roles=["TRAIN450", "CAL150"],
        **{
            k: recovery[k]
            for k in ("e2e_020_recovery_passed", "e2e_020_exit_code", "e2e_020_resume_max_abs_diff")
        },
        block_acceptance_summary=state["guards"],
        **shadows(work, state),
        fitted_online_heads_reference=head_ref,
        online_prediction_seal_reference=seal_ref,
        stream_predictions_reference=stream_ref,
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
        distribution_shift=dict(
            source_domain="RAGTruth",
            target_domain="HaluEval/general",
            ragtruth_train_log1p_length_mean=work["prior_heads"]["transform"]["mean"][0],
            ragtruth_train_log1p_length_scale=work["prior_heads"]["transform"]["scale"][0],
            stream_block_mean_answer_tokens=[
                float(np.mean([work["rows"][i]["answer_tokens"] for i in block]))
                for block in work["blocks"]
            ],
        ),
        stream_brier_by_arm=metrics,
        comparable_blocks_2_through_15_brier=comparable,
        frozen_halueval_protocol="use gated block-one fitted heads, freeze thereafter; block-one uses prior",
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        preconditions_checked=dict(
            upstream_authenticated=True,
            roles_validated=True,
            no_model_load=True,
            no_test_labels=True,
        ),
        sample_size_budget=dict(
            stream=450,
            calibration=150,
            blinded_test=300,
            independent_unit="HaluEval/general item",
            blocks=15,
            block_size=30,
        ),
        current_work_receipts=[receipt],
        methodology="Deterministic CPU synthesis of cached public features. V824 RAGTruth prior "
        "offset; cumulative released-block ridge logistic fits, Platt scale/bias and cubic B-spline "
        "coefficients plus temperature; CAL150 logloss nonincrease gates. Public first-block "
        "feature scales only. No TEST efficacy evaluation or formal shadow coverage claim.",
        claim_scope="descriptive prequential TRAIN450 shift adaptation only; TEST300 remains blinded",
    )


def replay(path: Path) -> Json:
    """Recompute predictions from exported coefficients in a fresh process."""
    value = json.loads(path.read_bytes())
    require(
        value["reproducibility_checksum"]
        == canonical_hash({k: v for k, v in value.items() if k != "reproducibility_checksum"}),
        "artifact_checksum",
    )
    work = prepare(source(ROOT))
    heads = read(value["fitted_online_heads_reference"])
    seal = read(value["online_prediction_seal_reference"])
    require(
        heads["prior_heads"] == work["prior_heads"]
        and heads["transforms"] == work["transforms"]
        and heads["spline_knots"] == work["spline_knots"]
        and heads["feature_names"] == work["feature_names"],
        "export_transform_drift",
    )
    state = initial(work)
    state["heads"] = heads["heads"]
    indices = [i for i, r in enumerate(work["rows"]) if r["static_role"] == "TEST300"]
    expected = predict(work, state, indices, "TEST300", 15)
    require(
        expected == seal["rows"]
        and not value["test300_labels_accessed"]
        and value["label_access_roles"] == ["TRAIN450", "CAL150"],
        "prediction_seal_drift",
    )
    return dict(passed=True, max_abs_diff=0.0, prediction_count=len(expected))


def health_run(raw: Path) -> Json:
    """Run the requested repository suite once, with a hard non-gating safety cap."""
    receipt = command(
        "repository_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], raw, 600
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
    """Qualify owned code first; keep historical suite results outside every gate."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261204")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--crash", action="store_true")
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    began, started = time.monotonic(), time.monotonic_ns()
    if args.worker:
        require(args.raw is not None, "worker_needs_raw")
        drive(dict(json.loads(args.worker.read_bytes())), args.raw, args.crash)
        return 0
    if args.verify:
        print(json.dumps(replay(args.verify)), flush=True)
        return 0
    if args.date != "20261204":
        parser.error("date must be 20261204")
    raw = args.raw or args.output.parent / "raw" / NAME / str(time.time_ns())
    progress("authentication_and_calibration_before")
    work = prepare(source(ROOT))
    phases = {"01_authentication_complete": time.monotonic() - began}
    progress("authentication_after fresh_recovery_before")
    recovery = recover(work, raw)
    phases["02_recovery_complete"] = time.monotonic() - began
    progress("fresh_recovery_after owned_gates_before")
    checks, coverage = qualify(raw / "checks")
    checks.append(
        dict(
            name="recovery",
            passed=recovery["e2e_020_recovery_passed"],
            observed={k: v for k, v in recovery.items() if k != "state"},
        )
    )
    phases["03_owned_gates_complete"] = time.monotonic() - began
    candidate = raw / "candidate.json"
    for stage in ("preflight", "qualified"):
        value = build(
            work,
            recovery,
            checks,
            coverage,
            dict(affects_gate=False),
            raw,
            args.date,
            phases,
            started,
        )
        publish(candidate, value)
        for name, argv_ in (
            ("cold_replay", [str(ROOT / CLI), "--verify", str(candidate)]),
            ("verifier_check", ["scripts/adversarial_verify.py", str(candidate), "--json"]),
            ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
        ):
            receipt = command(name, [sys.executable, *argv_], raw / "qa" / stage, 120)
            if name == "verifier_check":
                receipt = verifier_check(receipt)
                receipt["max_severity"] = max(
                    [
                        0,
                        *[
                            r["max_severity"]
                            for r in receipt.get("verifier_report", {}).get("reports", [])
                        ],
                    ]
                )
            checks[:] = [r for r in checks if r["name"] != name] + [receipt]
    phases["04_artifact_gates_complete"] = time.monotonic() - began
    progress("current_gates_after historical_health_before")
    health = health_run(raw / "health")
    phases["05_health_complete"] = time.monotonic() - began
    progress("historical_health_after publication_before")
    value = build(work, recovery, checks, coverage, health, raw, args.date, phases, started)
    publish(args.output, value)
    progress("publication_after " + value["honest_verdict"])
    return int(not value["online_predictions_ready_score"])
