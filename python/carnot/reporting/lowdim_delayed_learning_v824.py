"""REQ-REPORT-9756: small energy updates with blind, recoverable block release.

The evaluator exposes only approved scalars. Frozen baseline functions keep
historical behavior; small heads use a stricter current-CAL logloss guard.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import mmap
import os
from pathlib import Path
import time
from typing import Any

from coverage import Coverage
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from carnot.memory import human_online_9099 as learner
from carnot.reporting import lowdim_delayed_shadows_v824 as shadows
from carnot.reporting import online_methods_9132 as frozen
from carnot.reporting.current_work_receipt import (
    atomic_json,
    build_current_work_receipt,
    canonical_hash,
    sha256_file,
)
from carnot.reporting.ragtruth_admission_v824 import blind, health_run, read, ref, require
from carnot.reporting.ragtruth_cohort_runner_v824 import command
from carnot.reporting.static_energy_v822 import objective
from carnot.testing.code_importers import code_importers
from carnot.verify.direct_atomic_state_8376 import sync_directory

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9756_v824_lowdim_delayed_learning"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_lowdim_delayed_learning_v824_9756.py"
SPEC = "openspec/capabilities/research-reporting-v824-9756/spec.md"
OWNED = [
    "python/carnot/reporting/lowdim_delayed_learning_v824.py",
    "python/carnot/reporting/lowdim_delayed_shadows_v824.py",
    CLI,
]
POLICY, SEED = "current_milestone_only_v1", 8249756
PINS = {
    "results/experiment_9750_v824_ragtruth_cohort_authority.json": "sha256:5b9a8c5319d5c38c70c1cce6e12dfd7ae1245e052f835bb158502d76465f55c0",
    "results/experiment_9754_v824_ragtruth_admission.json": "sha256:464b75c7742333a94811452410a9a90c803a2a5476f57557982a8a649cf83593",
}
LOW = ["adaptive_raw_energy", "energy_scale_bias", "frozen_raw_energy", "donor_raw_energy"]
BASE = list(learner.arms(dict(feature_count=7)))
ARMS = LOW + BASE
REQUIRED = {
    "owned_tests",
    "zero_preexisting_importers",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "owned_statement_coverage",
    "recovery",
    "adversarial",
    "row_lint",
}


def progress(phase: str) -> None:
    """Flush phase boundaries so child work remains visible to operators."""
    print("[exp9756] " + phase, flush=True)


def population(rows: list[Json]) -> None:
    """Validate public cohort identities independently of any fitted static heads."""
    groups: Json = {}
    for row in rows:
        groups.setdefault(row["qid"], []).append(row)
    require(
        len(rows)
        == len({r["unit_id"] for r in rows})
        == len({r["response_id"] for r in rows})
        == 900
        and len(groups) == 300
        and [
            sum(r["static_role"] == role for r in rows) for role in ["TRAIN150", "CAL50", "TEST100"]
        ]
        == [450, 150, 300]
        and all(
            len(g) == 3
            and len({r["sibling"] for r in g}) == 3
            and len({r["static_role"] for r in g}) == 1
            for g in groups.values()
        ),
        "population_or_role_drift",
    )


def typed(probability: float, empty: bool) -> str:
    """Keep empty answers in the abstention slot at the frozen probability cuts."""
    return (
        "abstain"
        if empty
        else "accept"
        if probability <= 0.1
        else "reject"
        if probability >= 0.9
        else "abstain"
    )


def labels(reference: Json, rows: list[Json], allowed: set[str]) -> Json:
    """Capture only approved bytes; TEST and future block values stay opaque."""
    require(
        "TEST100" not in allowed and all(r["online_role"] in allowed for r in rows),
        "forbidden_label_role",
    )
    path = Path(reference["path"])
    require(sha256_file(path) == reference["sha256"], "label_hash")
    result = {}
    with (
        path.open("rb") as stream,
        mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as memory,
    ):
        for row in rows:
            token = json.dumps(row["response_id"]).encode() + b": "
            start = memory.find(token)
            require(
                start >= 0 and memory.find(token, start + 1) == -1, "missing_or_duplicate_label"
            )
            offset = start + len(token)
            value = memory[offset : offset + 1]
            require(value in (b"0", b"1"), "nonbinary_label")
            result[row["unit_id"]] = int(value)
    return result


def source(root: Path) -> Json:
    """Authenticate public features and identities before exposing permitted targets."""
    references = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    cohort, admission = [read(r) for r in references]
    require(
        cohort["cohort_authority_ready_score"] == admission["admission_ready_score"] == 1
        and cohort["independent_cohort_verified"] is True,
        "upstream_not_ready",
    )
    public_ref, online_ref = (
        cohort["public_roster_reference"],
        admission["online_features_reference"],
    )
    public, online = read(public_ref), read(online_ref)["data"]
    blind(public)
    blind(online)
    rows = online["rows"]
    population(rows)
    keys = ["qid", "unit_id", "response_id", "sibling", "online_role"]
    require(
        [{k: r[k] for k in keys} for r in rows]
        == [{k: r[k] for k in keys} for r in public["rows"]],
        "public_identity_drift",
    )
    require(
        online["fit_role"] == "TRAIN100"
        and online["fit_qids"]
        == sorted({r["qid"] for r in rows if r["online_role"] == "TRAIN100"}),
        "initial_roster",
    )
    return dict(
        rows=rows,
        streams=online["stream_roster"],
        evaluator_label_reference=cohort["evaluator_label_reference"],
        source_references=[*references, public_ref, online_ref],
    )


def loss(logits: Any, targets: Any) -> float:
    """Use stable logloss so a saturated prediction cannot hide guard damage."""
    z, y = np.asarray(logits), np.asarray(targets)
    return float(np.mean(np.logaddexp(0, z) - y * z))


def prepare(work: Json) -> Json:
    """Fit transforms and all initial coefficients on the 300 TRAIN100 answers."""
    rows, streams = work["rows"], work["streams"]
    roles = {
        role: [i for i, r in enumerate(rows) if r["online_role"] == role]
        for role in ["TRAIN100", "CAL50", "TEST100", *[f"STREAM{i:02}" for i in range(1, 11)]]
    }
    require(
        [len(v) for v in roles.values()] == [300, 150, 300] + [15] * 10
        and len(streams) == 10
        and all(
            len(s) == len(set(s)) == 5
            and set(s) == {rows[i]["qid"] for i in roles[f"STREAM{b + 1:02}"]}
            for b, s in enumerate(streams)
        ),
        "online_roster",
    )
    known_rows = [rows[i] for i in roles["TRAIN100"] + roles["CAL50"]]
    known = labels(work["evaluator_label_reference"], known_rows, {"TRAIN100", "CAL50"})
    x = np.asarray([r["features"] for r in rows], dtype=float)
    train, cal = roles["TRAIN100"], roles["CAL50"]
    y = [known[rows[i]["unit_id"]] for i in train]
    guard = [known[rows[i]["unit_id"]] for i in cal]
    progress("initial_fit_before")
    fit = frozen.fit_initial(x[train], y)
    transformed = frozen.transform(x, fit["transform"])
    raw = x[:, [0, 4, 5, 6]]
    median = np.nanmedian(raw[train], axis=0)
    raw = np.where(np.isnan(raw), median, raw)
    mean, scale = raw[train].mean(axis=0), raw[train].std(axis=0)
    scale[scale == 0] = 1
    phi = np.column_stack((np.ones(len(rows)), (raw - mean) / scale))
    result = minimize(
        objective,
        np.zeros(5),
        args=(phi[train], np.asarray(y)),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=2000, gtol=1e-7, ftol=1e-12),
    )
    require(
        np.isfinite(result.x).all()
        and np.max(np.abs(objective(result.x, phi[train], np.asarray(y))[1])) < 1e-6,
        "initial_nonconvergence",
    )
    tau = min([0.5, 1.0, 2.0, 4.0], key=lambda t: loss(phi[cal] @ result.x / t, guard))
    theta = (result.x / tau).tolist()
    initial = {arm: theta.copy() for arm in LOW}
    initial["energy_scale_bias"] = [0.0, 1.0]
    designs = dict(
        raw=phi.tolist(),
        scale=np.column_stack((np.ones(len(rows)), phi @ theta)).tolist(),
        spline=frozen.design(transformed, True).tolist(),
        linear=frozen.design(transformed, False).tolist(),
    )
    progress("initial_fit_after")
    return dict(
        work,
        roles=roles,
        initial=initial,
        baseline_initial=fit["initial"],
        designs=designs,
        known=known,
        guard_labels=guard,
        fit=fit,
        raw_transform=dict(
            median=median.tolist(), mean=mean.tolist(), scale=scale.tolist(), temperature=tau
        ),
    )


def request(work: Json, block: int) -> Json:
    """Reuse the frozen baseline update interface with strictly past TRAIN donors."""
    rows, streams = work["rows"], work["streams"]
    train_qids = sorted({rows[i]["qid"] for i in work["roles"]["TRAIN100"]})
    lookup = {q: [r for r in rows if r["qid"] == q] for q in train_qids}
    donor_qids = [train_qids[(block * 5 + g + 1) % 100] for g in range(5)]
    indices = [i for q in streams[block] for i, r in enumerate(rows) if r["qid"] == q]
    cal = work["roles"]["CAL50"]
    return dict(
        feature_count=7,
        initial=work["baseline_initial"],
        donor_qids=donor_qids,
        donor_labels=[[work["known"][r["unit_id"]] for r in lookup[q]] for q in donor_qids],
        online_design={
            k: np.asarray(work["designs"][k])[indices].reshape(5, 3, -1).tolist()
            for k in ["spline", "linear"]
        },
        guard_design={
            k: np.asarray(work["designs"][k])[cal].tolist() for k in ["spline", "linear"]
        },
        guard_labels=work["guard_labels"],
    )


def initial(work: Json) -> Json:
    """Keep initial anchors fixed while coefficients and accumulators continue."""
    return dict(
        request_hash=canonical_hash(work),
        block=0,
        phase="predict",
        coefficients=deepcopy(work["initial"]),
        accumulators={a: [0.0] * len(work["initial"][a]) for a in LOW},
        legacy=learner.initial(request(work, 0)),
        rows=[],
        retention_rows=[],
        guards=[],
        block_rows=[],
        events=[],
        outcomes={},
    )


def predict(work: Json, state: Json, indices: list[int], role: str, block: int) -> list[Json]:
    """Emit all siblings for every arm without accepting an outcome argument."""
    result = []
    for arm in ARMS:
        kind = (
            "scale"
            if arm == "energy_scale_bias"
            else "raw"
            if arm in LOW
            else "linear"
            if arm == "adaptive_linear"
            else "spline"
        )
        theta = state["coefficients"][arm] if arm in LOW else state["legacy"]["coefficients"][arm]
        scale = (
            np.exp(-state["legacy"]["temperature"]["u"])
            if arm == "temperature_only_spline"
            else 1.0
        )
        ps = expit(scale * (np.asarray(work["designs"][kind])[indices] @ theta))
        for i, p in zip(indices, ps, strict=True):
            row = work["rows"][i]
            result.append(
                dict(
                    unit_id=row["unit_id"],
                    qid=row["qid"],
                    sibling=row["sibling"],
                    arm=arm,
                    block=block,
                    role=role,
                    p_error=float(p),
                    decision=typed(float(p), row["answer_tokens"] == 0),
                )
            )
    return result


def update(state: Json, work: Json, block: int, observed: Json, *, crash: bool = False) -> None:
    """Apply original sibling updates; rejected candidates retain all prior state."""
    req = request(work, block)
    legacy = learner.initial(req)
    for key in ["coefficients", "accumulators", "temperature"]:
        legacy[key] = deepcopy(state["legacy"][key])
    legacy.update(pending=list(range(5)), query=5)
    cal, ys = work["roles"]["CAL50"], work["guard_labels"]
    start = len(state["guards"])
    for group, qid in enumerate(work["streams"][block]):
        indices = [i for i, r in enumerate(work["rows"]) if r["qid"] == qid]
        targets = [observed[work["rows"][i]["unit_id"]] for i in indices]
        learner.feedback(legacy, req, group, targets)
        for arm in ["adaptive_raw_energy", "energy_scale_bias", "donor_raw_energy"]:
            kind = "scale" if arm == "energy_scale_bias" else "raw"
            phi = np.asarray(work["designs"][kind])
            before = deepcopy([state["coefficients"][arm], state["accumulators"][arm]])
            theta, acc = (np.asarray(v) for v in before)
            target = req["donor_labels"][group] if arm == "donor_raw_energy" else targets
            for i, y in zip(indices, target, strict=True):
                theta, acc = learner.step(theta, acc, work["initial"][arm], phi[i], y, False)
            prior, candidate = loss(phi[cal] @ before[0], ys), loss(phi[cal] @ theta, ys)
            accepted = candidate <= prior
            if accepted:
                state["coefficients"][arm], state["accumulators"][arm] = (
                    theta.tolist(),
                    acc.tolist(),
                )
            state["guards"].append(
                dict(
                    arm=arm,
                    block=block,
                    qid=qid,
                    passed=accepted,
                    before_loss=prior,
                    candidate_loss=candidate,
                    after_loss=candidate if accepted else prior,
                    before_parameters=before,
                    candidate_parameters=[theta.tolist(), acc.tolist()],
                    after_parameters=deepcopy(
                        [state["coefficients"][arm], state["accumulators"][arm]]
                    ),
                )
            )
        if crash and block == 4 and group == 0:
            progress("real_hard_exit block=5 uncommitted_feedback=1")
            os._exit(73)
    state["legacy"] = legacy
    for arm in ARMS:
        checks = [
            g
            for g in (state["guards"][start:] if arm in LOW else legacy["rollback_checks"])
            if g["arm"] == arm
        ]
        accepted_count = sum(bool(g["passed"]) for g in checks)
        predictions = [r for r in state["rows"] if r["block"] == block and r["arm"] == arm]
        ps = np.asarray([r["p_error"] for r in predictions])
        target_array = np.asarray([observed[r["unit_id"]] for r in predictions])
        theta = state["coefficients"][arm] if arm in LOW else legacy["coefficients"][arm]
        state["block_rows"].append(
            dict(
                arm=arm,
                block=block,
                accepted=accepted_count,
                attempted=len(checks),
                guard_acceptance_rate=accepted_count / len(checks) if checks else None,
                guard_checks=checks if arm in BASE else [],
                parameter_count=2
                if arm == "energy_scale_bias"
                else 1
                if arm == "temperature_only_spline"
                else len(theta),
                parameter_norm=float(
                    np.linalg.norm(
                        [legacy["temperature"]["u"]] if arm == "temperature_only_spline" else theta
                    )
                ),
                logloss=float(
                    -np.mean(
                        target_array * np.log(np.maximum(ps, 1e-15))
                        + (1 - target_array) * np.log(np.maximum(1 - ps, 1e-15))
                    )
                ),
                brier=float(np.mean((ps - target_array) ** 2)),
            )
        )


def save(path: Path, state: Json) -> None:
    """Sync both bytes and directory entries before allowing a label release."""
    atomic_json(path, dict(sha256=canonical_hash(state), state=state))
    sync_directory(path.parent)


def drive(work: Json, directory: Path, *, crash: bool = False) -> Json:
    """Resume a sealed release or the next block without duplicating predictions."""
    path = directory / "state.json"
    state = initial(work)
    if path.exists():
        envelope = json.loads(path.read_bytes())
        state = envelope["state"]
        require(
            envelope["sha256"] == canonical_hash(state)
            and state["request_hash"] == canonical_hash(work),
            "checkpoint_hash_or_request",
        )
    while state["block"] < 10:
        block = state["block"]
        role = f"STREAM{block + 1:02}"
        indices = [
            i for q in work["streams"][block] for i, r in enumerate(work["rows"]) if r["qid"] == q
        ]
        if state["phase"] == "predict":
            state["rows"].extend(predict(work, state, indices, role, block))
            state["events"].append(
                dict(
                    kind="seal",
                    block=block,
                    prediction_count=len(state["rows"]),
                    prediction_hash=canonical_hash(state["rows"]),
                )
            )
            state["phase"] = "release"
            save(path, state)
            progress(f"block={block + 1} predictions_durable labels_still_hidden")
        observed = labels(
            work["evaluator_label_reference"], [work["rows"][i] for i in indices], {role}
        )
        state["events"].append(dict(kind="release", block=block, unit_ids=list(observed)))
        update(state, work, block, observed, crash=crash)
        state["outcomes"].update(observed)
        state["retention_rows"].extend(
            predict(work, state, work["roles"]["TEST100"], "TEST100", block)
        )
        state["block"] += 1
        state["phase"] = "predict" if state["block"] < 10 else "done"
        save(path, state)
        progress(f"block={block + 1} update_and_retention_durable")
    return state


def recover(work: Json, raw: Path) -> Json:
    """Use three fresh processes and compare complete serialized final states."""
    atomic_json(raw / "request.json", work)
    py = str(ROOT / ".venv/bin/python")
    receipts = []
    for name, directory, crash in [
        ("uninterrupted", raw / "full", False),
        ("hard_exit", raw / "resume", True),
        ("resumed", raw / "resume", False),
    ]:
        progress(name + "_before")
        argv = [py, "-u", CLI, "--worker", str(raw / "request.json"), "--raw", str(directory)]
        receipt = command(name, argv + (["--crash"] if crash else []), raw / "logs", 180)
        receipts.append(receipt)
        progress(name + "_after")
        if crash:
            checkpoint = read(ref(directory / "state.json"))["state"]
    full = read(ref(raw / "full/state.json"))["state"]
    resumed = read(ref(raw / "resume/state.json"))["state"]
    exact = (
        [r["returncode"] for r in receipts] == [0, 73, 0]
        and not any(r["timed_out"] for r in receipts)
        and canonical_hash(full) == canonical_hash(resumed)
        and checkpoint["block"] == 4
        and checkpoint["phase"] == "release"
    )
    return dict(
        state=full,
        recovery_exact=exact,
        receipts=receipts,
        complete_hash=canonical_hash(full),
        resumed_hash=canonical_hash(resumed),
        crash_checkpoint=dict(
            block=checkpoint["block"],
            phase=checkpoint["phase"],
            prediction_count=len(checkpoint["rows"]),
        ),
        checkpoint_references=[ref(raw / "full/state.json"), ref(raw / "resume/state.json")],
    )


def importers() -> list[str]:
    """Include every existing consumer test in gating if a consumer appears."""
    return code_importers(ROOT, OWNED, TEST)


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Trace only owned production files, including genuine hard-exit children."""
    raw.mkdir(parents=True, exist_ok=True)
    config = raw / "coverage.ini"
    config.write_text(
        "[run]\nparallel = true\npatch = subprocess, _exit\ninclude = "
        + ",".join(str(ROOT / p) for p in OWNED)
        + "\n[report]\nexclude_lines =\n"
    )
    py, existing = str(ROOT / ".venv/bin/python"), importers()
    tests = sorted({TEST, *(p for p in existing if p.startswith("tests/"))})
    commands = [
        (
            "owned_tests",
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
    checks = [command(name, argv, raw / "logs", 180) for name, argv in commands]
    checks.append(dict(name="zero_preexisting_importers", passed=not existing, observed=existing))
    cov = Coverage(data_file=str(raw / ".coverage"), config_file=str(config))
    cov.load()
    files: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), excluded=excluded, missing=missing)
        )
    total, missing_count = (
        sum(f["statements"] for f in files),
        sum(len(f["missing"]) for f in files),
    )
    coverage = dict(
        percent_covered=100.0 * (total - missing_count) / total if total else 0.0,
        excluded=sum(len(f["excluded"]) for f in files),
        per_file=files,
        data_reference=ref(raw / ".coverage"),
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and not missing_count and not coverage["excluded"],
            observed=coverage,
        )
    )
    return checks, coverage


def ready(checks: list[Json], coverage: Json, recovery_exact: bool) -> int:
    """Historical health and elapsed durations cannot change current readiness."""
    return int(
        REQUIRED <= {c["name"] for c in checks}
        and all(c["passed"] for c in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("excluded") == 0
        and bool(coverage.get("per_file"))
        and all(
            f["statements"] and not f["missing"] and not f["excluded"] for f in coverage["per_file"]
        )
        and recovery_exact
    )


def publish(path: Path, value: Json) -> None:
    """Seal the primary bytes only after checking finite values and size."""
    value["reproducibility_checksum"] = canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    require(
        len(json.dumps(value, indent=2, sort_keys=True, allow_nan=False).encode()) < 10_000_000,
        "primary exceeds 10 MB",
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
    """Report causal stream measurements and seals without a TEST efficacy claim."""
    state = recovery["state"]
    atomic_json(raw / "predictions.json", dict(rows=state["rows"]))
    atomic_json(raw / "retention_predictions.json", dict(rows=state["retention_rows"]))
    prediction_ref = ref(raw / "predictions.json")
    retention_ref = ref(raw / "retention_predictions.json")
    score = ready(checks, coverage, recovery["recovery_exact"])
    metrics = {
        arm: float(np.mean([r["logloss"] for r in state["block_rows"] if r["arm"] == arm]))
        for arm in ARMS
    }
    positive = all(
        metrics[a] < min(metrics["frozen_raw_energy"], metrics["donor_raw_energy"]) for a in LOW[:2]
    )
    verdict = "positive" if positive else "null"
    receipts = [
        build_current_work_receipt(
            run_id=raw.name,
            owner_pid=os.getpid(),
            events=[],
            inference_substrate="cpu_deterministic_delayed_learning_v824",
            inference_substrate_details=dict(
                operation="ten_arm_delayed_learning_and_fresh_child_recovery",
                generated_tokens=0,
                test_label_access_count=0,
                recovery_receipts=recovery["receipts"],
            ),
            inference_substrate_class="no_model_load",
            execution_venue="host",
            started_monotonic_ns=started,
            ended_monotonic_ns=time.monotonic_ns(),
            sidecar_references=[prediction_ref, retention_ref],
        )
    ]
    rates = {
        arm: [
            dict(
                block=r["block"],
                accepted=r["accepted"],
                attempted=r["attempted"],
                rate=r["guard_acceptance_rate"],
            )
            for r in state["block_rows"]
            if r["arm"] == arm
        ]
        for arm in ARMS
    }
    rows = []
    for arm in ARMS:
        for qid in [q for s in work["streams"] for q in s]:
            predictions = [r for r in state["rows"] if r["arm"] == arm and r["qid"] == qid]
            ps = np.asarray([r["p_error"] for r in predictions])
            ys = np.asarray([state["outcomes"][r["unit_id"]] for r in predictions])
            rows.append(
                dict(
                    arm=arm,
                    qid=qid,
                    block=predictions[0]["block"],
                    answer_count=3,
                    brier=float(np.mean((ps - ys) ** 2)),
                    logloss=float(
                        -np.mean(
                            ys * np.log(np.maximum(ps, 1e-15))
                            + (1 - ys) * np.log(np.maximum(1 - ps, 1e-15))
                        )
                    ),
                )
            )
    return dict(
        experiment_id=9756,
        milestone="2026.12.824",
        task_id="exp9756-lowdim-delayed-learning",
        run_date=date,
        duration_s=(time.monotonic_ns() - started) / 1e9,
        phase_timings_s=phases,
        phase_timing_basis="monotonic elapsed seconds from invocation start",
        task_classification="synthesis_only",
        random_seed=SEED,
        MODEL_SPECS=[],
        inference_substrate="cpu_deterministic_delayed_learning_v824",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=POLICY,
        health_run=health,
        honest_verdict="complete_" + verdict + "_v824_lowdim_learning",
        verdict_class=verdict,
        online_predictions_ready_score=score,
        guard_acceptance_rates=rates,
        recovery_exact=recovery["recovery_exact"],
        recovery_evidence={k: v for k, v in recovery.items() if k != "state"},
        online_prediction_seal=prediction_ref["sha256"],
        online_prediction_reference=prediction_ref,
        retention_prediction_seal=retention_ref["sha256"],
        retention_prediction_reference=retention_ref,
        data_reference=dict(
            source_references=work["source_references"],
            evaluator_label_reference=work["evaluator_label_reference"],
            fit_qids=sorted({work["rows"][i]["qid"] for i in work["roles"]["TRAIN100"]}),
            stream_roster=work["streams"],
            label_protocol="TRAIN100/CAL50 initial; sealed block only release; TEST never decoded",
        ),
        shadow_summary=shadows.summarize(state),
        rows=rows,
        per_unit_rows=state["rows"],
        block_rows=state["block_rows"],
        stream_logloss_by_arm=metrics,
        final_parameters=dict(
            lowdim=state["coefficients"],
            baselines=state["legacy"]["coefficients"],
            temperature=state["legacy"]["temperature"],
        ),
        guard_trace=state["guards"],
        event_trace=state["events"],
        gate_check_summary=checks,
        owned_statement_coverage=coverage,
        current_work_receipts=receipts,
        code_references=[ref(ROOT / p) for p in [*OWNED, TEST, SPEC]],
        test_label_access_count=0,
        training_label_access_count=450,
        stream_label_access_count=150,
        methodology="TRAIN100-only initialization, ten continuous blocks with all3 sibling predictions durable before block labels; low-dimensional anchored AdaGrad guarded on current CAL50 logloss, unchanged six Exp9132 baseline feedback functions and their original fixed-initial CAL guard. Fixed TRAIN100 donors preserve sibling slots. 50 qids provide prequential descriptive results only; all TEST100 predictions remain blind for Exp9757. No model load or generated tokens. Shadows are descriptive proxies with no theorem or promotion claim.",
    )


def main(argv: list[str] | None = None) -> int:
    """Run blind learning and current gates before one bounded historical health run."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261203")
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--crash", action="store_true")
    args = parser.parse_args(argv)
    if args.worker:
        drive(json.loads(args.worker.read_bytes()), args.raw, crash=args.crash)
        return 0
    if args.date != "20261203":
        parser.error("date must be 20261203")
    began, started = time.monotonic(), time.monotonic_ns()
    raw = args.raw or args.output.parent / "raw" / NAME / str(time.time_ns())
    progress("authentication_and_initialization_before")
    work = prepare(source(ROOT))
    phases = {"01_initialization_complete": time.monotonic() - began}
    progress("authentication_and_initialization_after recovery_before")
    recovery = recover(work, raw / "recovery")
    phases["02_learning_and_recovery_complete"] = time.monotonic() - began
    progress("recovery_after owned_gates_before")
    checks, coverage = qualify(raw / "checks")
    checks.append(
        dict(name="recovery", passed=recovery["recovery_exact"], receipts=recovery["receipts"])
    )
    phases["03_owned_gates_complete"] = time.monotonic() - began
    candidate = raw / "candidate.json"
    publish(
        candidate,
        build(
            work,
            recovery,
            checks,
            coverage,
            dict(affects_gate=False),
            raw,
            args.date,
            phases,
            started,
        ),
    )
    py = str(ROOT / ".venv/bin/python")
    for name, arguments in [
        ("adversarial", ["scripts/adversarial_verify.py", str(candidate), "--json"]),
        ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]:
        checks.append(command(name, [py, *arguments], raw / "qa", 180))
    phases["04_artifact_gates_complete"] = time.monotonic() - began
    progress("owned_gates_after health_run_before")
    health = health_run(raw / "health")
    phases["05_health_run_complete"] = time.monotonic() - began
    progress("health_run_after publication_before")
    value = build(work, recovery, checks, coverage, health, raw, args.date, phases, started)
    publish(args.output, value)
    progress("publication_after " + value["honest_verdict"])
    return int(not value["online_predictions_ready_score"])
