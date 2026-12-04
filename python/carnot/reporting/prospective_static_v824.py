"""REQ-REPORT-9755: fit seven frozen arms while TEST outcome values remain opaque.

The label gateway captures only public TRAIN/CAL IDs. Exact prediction file bytes
are sealed before any later experiment may evaluate the held-out cohort.
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
from pathlib import Path
import tempfile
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
from carnot.reporting.logit_methods_9126 import protocol
from carnot.reporting.ragtruth_admission_v824 import blind, health_run, read, ref, require
from carnot.reporting.ragtruth_cohort_runner_v824 import command
from carnot.reporting.static_energy_v822 import donors, objective, temperature
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9755_v824_prospective_static_energy"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_prospective_static_v824_9755.py"
SPEC = "openspec/capabilities/research-reporting-v824-9755/spec.md"
OWNED = ["python/carnot/reporting/prospective_static_v824.py", CLI]
SEED = 8249755
POLICY = "current_milestone_only_v1"
ARMS = dict(
    raw_energy=[0, 4, 5, 6],
    raw_energy_donor=[0, 4, 5, 6],
    probability_length=[0, 1, 2, 3],
    combined=list(range(7)),
    combined_donor=list(range(7)),
    prevalence=[],
    kan_tsl_energy=[0, 4, 5, 6],
)
PINS = {
    "results/experiment_9750_v824_ragtruth_cohort_authority.json": "sha256:5b9a8c5319d5c38c70c1cce6e12dfd7ae1245e052f835bb158502d76465f55c0",
    "results/experiment_9754_v824_ragtruth_admission.json": "sha256:464b75c7742333a94811452410a9a90c803a2a5476f57557982a8a649cf83593",
}
REQUIRED = {
    "owned_tests",
    "zero_preexisting_importers",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "owned_statement_coverage",
    "cold_replay",
    "adversarial",
    "row_lint",
}


def progress(phase: str) -> None:
    """Flush fitting and child boundaries to make ongoing work visible."""
    print("[exp9755] " + phase, flush=True)


def population(rows: list[Json]) -> dict[str, list[int]]:
    """Validate every identity and all three disjoint question-level split rosters."""
    roles = {
        k: [i for i, r in enumerate(rows) if r["static_role"] == k]
        for k in ["TRAIN150", "CAL50", "TEST100"]
    }
    groups: Json = {}
    for r in rows:
        groups.setdefault(r["qid"], []).append(r)
    require(
        len(rows)
        == len({r["unit_id"] for r in rows})
        == len({r["response_id"] for r in rows})
        == 900
        and len(groups) == 300
        and [len(v) for v in roles.values()] == [450, 150, 300]
        and all(
            len(g) == 3
            and len({r["sibling"] for r in g}) == 3
            and len({r["static_role"] for r in g}) == 1
            for g in groups.values()
        ),
        "population_or_role_drift",
    )
    return roles


def training_labels(reference: Json, rows: list[Json]) -> Json:
    """Decode only approved one-byte targets; never deserialize the evaluator JSON.

    The authenticated producer uses sorted, indented atomic_json. Mapping and
    hashing treat the entire file as opaque bytes; only approved scalar slices
    become Python labels. TEST tokens are never requested, sliced or decoded.
    """
    roles = population(rows)
    path = Path(reference["path"])
    require(sha256_file(path) == reference["sha256"], "evaluator_hash_drift")
    labels = {}
    with (
        path.open("rb") as stream,
        mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as memory,
    ):
        require(memory.find(b'"labels": {') >= 0, "missing_label_container")
        for i in roles["TRAIN150"] + roles["CAL50"]:
            row = rows[i]
            token = json.dumps(row["response_id"]).encode() + b": "
            start = memory.find(token)
            require(
                start >= 0 and memory.find(token, start + 1) == -1, "missing_or_duplicate_label"
            )
            offset = start + len(token)
            value = memory[offset : offset + 1]
            require(value in (b"0", b"1"), "nonbinary_training_label")
            labels[row["unit_id"]] = int(value)
    return labels


def source(root: Path) -> Json:
    """Authenticate public roles/features before requesting any permitted outcome."""
    references = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    cohort, admission = [read(r) for r in references]
    require(
        cohort["cohort_authority_ready_score"] == admission["admission_ready_score"] == 1
        and cohort["independent_cohort_verified"] is True,
        "upstream_not_ready",
    )
    public_ref, static_ref = (
        cohort["public_roster_reference"],
        admission["static_features_reference"],
    )
    public, static = read(public_ref), read(static_ref)["data"]
    blind(public)
    blind(static)
    rows = static["rows"]
    population(rows)
    identity = ["unit_id", "response_id", "qid", "sibling", "static_role"]
    require(
        [{k: r[k] for k in identity} for r in rows]
        == [{k: r[k] for k in identity} for r in public["rows"]],
        "public_identity_drift",
    )
    require(
        static["fit_role"] == "TRAIN150"
        and static["feature_names"] == protocol()["features"]
        and static["fit_qids"]
        == sorted({r["qid"] for r in rows if r["static_role"] == "TRAIN150"}),
        "frozen_feature_protocol_drift",
    )
    label_ref = cohort["evaluator_label_reference"]
    labels = training_labels(label_ref, rows)
    return dict(
        rows=rows,
        labels=labels,
        source_references=[*references, public_ref, static_ref],
        evaluator_label_reference=label_ref,
        test_label_access_count=0,
        training_label_access_count=len(labels),
    )


def typed(probability: float, empty: bool) -> str:
    """Keep empty answers in the abstention slot at the inherited probability cuts."""
    return (
        "abstain"
        if empty
        else "accept"
        if probability <= 0.1
        else "reject"
        if probability >= 0.9
        else "abstain"
    )


def tsl(theta: Any, phi: Any, labels: Any) -> tuple[float, Any]:
    """Binary TSL jointly differentiates spline coefficients and log temperature."""
    coefficients, tau = theta[:-1], np.exp(theta[-1])
    logits = phi @ coefficients / tau
    residual = expit(logits) - labels
    penalty = coefficients.copy()
    penalty[0] = 0
    loss = float(np.mean(np.logaddexp(0, logits) - labels * logits) + 0.005 * (penalty @ penalty))
    gradient = np.r_[
        phi.T @ residual / (len(labels) * tau) + 0.01 * penalty, -np.mean(residual * logits)
    ]
    return loss, gradient


def fit(rows: list[Json], labels: Json, raw: Path) -> Json:
    """Fit original and donor heads on TRAIN, calibrate on CAL, seal all TEST slots."""
    roles = population(rows)
    require(
        set(labels) == {rows[i]["unit_id"] for i in roles["TRAIN150"] + roles["CAL50"]}
        and all(type(y) is int and y in (0, 1) for y in labels.values()),
        "training_calibration_labels",
    )
    x = np.asarray([r["features"] for r in rows], dtype=float)
    require(
        x.shape == (900, 7)
        and not np.isinf(x).any()
        and not np.isnan(x[roles["TRAIN150"]]).all(axis=0).any(),
        "feature_shape_or_missing",
    )
    median = np.nanmedian(x[roles["TRAIN150"]], axis=0)
    filled = np.where(np.isnan(x), median, x)
    mean, scale = filled[roles["TRAIN150"]].mean(0), filled[roles["TRAIN150"]].std(0)
    scale[scale == 0] = 1
    z = (filled - mean) / scale
    active = {k: [i for i in v if rows[i]["token_count"] > 0] for k, v in roles.items()}
    require(active["TRAIN150"] and active["CAL50"], "empty_training_or_calibration_support")
    slots: dict[str, int] = {}
    mapped = []
    for r in rows:
        slot = slots.get(r["qid"], 0)
        slots[r["qid"]] = slot + 1
        mapped.append(
            dict(
                r,
                sibling=slot,
                role={"TRAIN150": "TRAIN", "CAL50": "CAL", "TEST100": "TEST"}[r["static_role"]],
            )
        )
    donor_rows = donors(mapped, labels)
    changed = sum(r["changed"] for r in donor_rows)
    require(changed > 0, "donor_labels_unchanged")
    donor_labels = {r["unit_id"]: r["donor_label"] for r in donor_rows}
    heads: Json = dict(
        primary_arm="raw_energy",
        arms=ARMS,
        transform=dict(
            median=median.tolist(),
            mean=mean.tolist(),
            scale=scale.tolist(),
            fit_role="TRAIN150",
            fit_qids=sorted({rows[i]["qid"] for i in roles["TRAIN150"]}),
        ),
        heads={},
        donor_assignments=donor_rows,
        donor_protocol="cyclic sorted TRAIN qids; sealed public roster sibling positions fixed",
        protocol=protocol(),
        decision_encoding="escalate is encoded as abstain",
        kan_citation="https://arxiv.org/abs/2503.01195",
        kan_scope="binary scalar adaptation; not a paper benchmark reproduction",
    )
    predictions = []
    train, cal = active["TRAIN150"], active["CAL50"]
    cal_labels = np.asarray([labels[rows[i]["unit_id"]] for i in cal])
    raw_logits: Any = None
    for arm, columns in ARMS.items():
        progress("fit_before_" + arm)
        phi = np.column_stack((np.ones(len(rows)), z[:, columns]))
        extra: Json = {}
        bounds = None
        fun = objective
        initial = np.zeros(phi.shape[1])
        if arm == "kan_tsl_energy":
            center, spread = float(raw_logits[train].mean()), float(raw_logits[train].std())
            spread = spread or 1.0
            scalar = np.clip((raw_logits - center) / spread, -3, 3)
            knots = np.r_[np.repeat(-3.0, 3), np.linspace(-3, 3, 9), np.repeat(3.0, 3)]
            phi = np.column_stack(
                (np.ones(len(rows)), BSpline.design_matrix(scalar, knots, 3).toarray())
            )
            initial = np.zeros(phi.shape[1] + 1)
            bounds = [(None, None)] * phi.shape[1] + [(float(np.log(0.5)), float(np.log(4)))]
            fun = tsl
            extra = dict(
                input="TRAIN-standardized frozen raw_energy scalar",
                center=center,
                scale=spread,
                degree=3,
                grid_intervals=8,
                grid_range=[-3, 3],
                knots=knots.tolist(),
                extrapolation="clip to pre-registered grid",
                initial_training_temperature=1.0,
            )
        target = donor_labels if arm.endswith("_donor") else labels
        y = np.asarray([target[rows[i]["unit_id"]] for i in train], dtype=float)
        result = minimize(
            fun,
            initial,
            args=(phi[train], y),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options=dict(maxiter=2000, gtol=1e-7, ftol=1e-12),
        )
        loss, gradient = fun(result.x, phi[train], y)
        projected = gradient.copy()
        if bounds is not None:
            if (
                result.x[-1] <= np.log(0.5) + 1e-10
                and gradient[-1] > 0
                or result.x[-1] >= np.log(4) - 1e-10
                and gradient[-1] < 0
            ):
                projected[-1] = 0
        residual = float(np.max(np.abs(projected)))
        require(
            result.success
            and np.isfinite(result.x).all()
            and np.isfinite(loss)
            and np.isfinite(residual)
            and residual <= 1e-6,
            "nonconvergence:" + arm,
        )
        coefficients = result.x[:-1] if bounds is not None else result.x
        tau = float(np.exp(result.x[-1])) if bounds is not None else 1.0
        logits = phi @ coefficients / tau
        if arm == "raw_energy":
            raw_logits = logits.copy()
        selected, cal_losses = temperature(logits[cal], cal_labels)
        heads["heads"][arm] = dict(
            feature_indices=columns,
            coefficients=coefficients.tolist(),
            training_temperature=tau,
            temperature=selected,
            cal_losses=cal_losses,
            loss=loss,
            gradient_inf=residual,
            optimizer_success=bool(result.success),
            iterations=int(result.nit),
            training_support=len(train),
            calibration_support=len(cal),
            **extra,
        )
        for i in roles["TEST100"]:
            r = rows[i]
            probability = float(expit(logits[i] / selected))
            predictions.append(
                dict(
                    unit_id=r["unit_id"],
                    response_id=r["response_id"],
                    qid=r["qid"],
                    sibling=r["sibling"],
                    role="TEST100",
                    arm=arm,
                    seed=SEED,
                    raw_logit=float(logits[i]),
                    probability=probability,
                    decision=typed(probability, r["token_count"] == 0),
                    token_count=r["token_count"],
                    loss_eligible=r["token_count"] > 0,
                    status="completed",
                )
            )
        progress("fit_after_" + arm)
    heads_path, predictions_path = raw / "fitted_heads.json", raw / "static_predictions.json"
    atomic_json(heads_path, heads)
    atomic_json(
        predictions_path,
        dict(
            rows=predictions, fitted_heads_sha256=sha256_file(heads_path), test_label_access_count=0
        ),
    )
    progress("test_predictions_sealed_before_test_label_access")
    return dict(
        rows=predictions,
        heads=heads,
        donor_changed_label_count=changed,
        donor_change_rows=donor_rows,
        prediction_seal=sha256_file(predictions_path),
        fitted_heads_reference=ref(heads_path),
        static_prediction_reference=ref(predictions_path),
        train_cal_summary={
            k: dict(
                question_count=len(v) // 3,
                answer_count=len(v),
                nonempty_answer_count=len(active[k]),
                positive_label_count=sum(labels[rows[i]["unit_id"]] for i in v),
            )
            for k, v in roles.items()
            if k != "TEST100"
        },
    )


def importers() -> list[str]:
    """Find every pre-existing production or test consumer of the new code."""
    return code_importers(ROOT, OWNED, TEST)


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Run current checks and measure every owned production statement, with no exclusions."""
    raw.mkdir(parents=True, exist_ok=True)
    existing = importers()
    tests = sorted({TEST, *(p for p in existing if p.startswith("tests/"))})
    py = str(ROOT / ".venv/bin/python")
    commands = [
        (
            "owned_tests",
            [
                "env",
                "COVERAGE_FILE=" + str(raw / "coverage"),
                py,
                "-m",
                "coverage",
                "run",
                "--rcfile=/dev/null",
                "--include=" + ",".join(OWNED),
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
    ]
    checks = [command(name, argv, raw / "logs", 300) for name, argv in commands]
    checks.append(dict(name="zero_preexisting_importers", passed=not existing, observed=existing))
    cov = Coverage(data_file=str(raw / "coverage"), config_file=False)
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
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            observed=coverage,
            passed=bool(total) and not missing_count and not coverage["excluded"],
        )
    )
    return checks, coverage


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    """Reduce current-only evidence; elapsed time and historical health have no vote."""
    return int(
        len(data.get("rows", [])) == 2100
        and len(data.get("heads", {}).get("heads", {})) == 7
        and data.get("donor_changed_label_count", 0) > 0
        and REQUIRED <= {c["name"] for c in checks}
        and all(c["passed"] for c in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("excluded") == 0
        and bool(coverage.get("per_file"))
        and all(
            f["statements"] and not f["missing"] and not f["excluded"] for f in coverage["per_file"]
        )
    )


def publish(path: Path, value: Json) -> None:
    """Hash the entire primary payload and replace only complete finite JSON bytes."""
    value["reproducibility_checksum"] = canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    require(len(json.dumps(value, allow_nan=False).encode()) < 10_000_000, "primary exceeds 10 MB")
    atomic_json(path, value)


def build(
    work: Json,
    data: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    raw: Path,
    date: str,
    duration: float,
    phases: Json,
    started: int,
) -> Json:
    """Report sealed predictions and fitting receipts without a held-out efficacy claim."""
    score = ready(data, checks, coverage)
    verdict = "positive" if score else "null"
    atomic_json(raw / "work.json", work)
    receipt = build_current_work_receipt(
        run_id=raw.name,
        owner_pid=os.getpid(),
        events=[],
        inference_substrate="cpu_deterministic_static_fit_v824",
        inference_substrate_details=dict(
            operation="seven_binary_energy_and_control_heads",
            test_label_access_count=0,
            generated_tokens=0,
        ),
        inference_substrate_class="no_model_load",
        execution_venue="host",
        started_monotonic_ns=started,
        ended_monotonic_ns=time.monotonic_ns(),
    )
    rows = data.get("rows", [])
    return dict(
        experiment_id=9755,
        milestone="2026.12.824",
        task_id="exp9755-prospective-static-energy",
        run_date=date,
        duration_s=duration,
        phase_timings_s=phases,
        phase_timing_basis="monotonic elapsed seconds from invocation start",
        task_classification="synthesis_only",
        random_seed=SEED,
        MODEL_SPECS=[],
        inference_substrate="cpu_deterministic_static_fit_v824",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=POLICY,
        health_run=health,
        honest_verdict="complete_" + verdict + "_v824_prospective_static",
        verdict_class=verdict,
        static_predictions_ready_score=score,
        primary_arm="raw_energy",
        fitted_heads_reference=data.get("fitted_heads_reference"),
        static_prediction_reference=data.get("static_prediction_reference"),
        prediction_seal=data.get("prediction_seal"),
        donor_changed_label_count=data.get("donor_changed_label_count", 0),
        train_cal_summary=data.get("train_cal_summary", {}),
        rows=[
            dict(
                arm=arm,
                prediction_count=sum(r["arm"] == arm for r in rows),
                question_count=len({r["qid"] for r in rows if r["arm"] == arm}),
                status="sealed_blind",
                test_label_access_count=0,
            )
            for arm in ARMS
        ],
        per_unit_rows=rows,
        gate_check_summary=checks,
        owned_statement_coverage=coverage,
        current_work_receipts=[receipt],
        source_references=work.get("source_references", []),
        evaluator_label_reference=work.get("evaluator_label_reference"),
        work_reference=ref(raw / "work.json"),
        code_references=[ref(ROOT / p) for p in [*OWNED, TEST, SPEC]],
        test_label_access_count=0,
        training_label_access_count=work.get("training_label_access_count", 0),
        methodology="TRAIN150-only ridge .01 L-BFGS-B binary Gibbs and controls; CAL50-only temperature grid. Primary raw_energy; secondary 1D cubic B-spline with jointly optimized TSL temperature (arXiv:2503.01195 section 4.3 binary adaptation). Opaque evaluator hash and restricted TRAIN/CAL scalar projection; TEST100 labels never decoded. Prospective prediction readiness only; no held-out performance or superiority claim.",
    )


def replay(path: Path) -> Json:
    """Refit in private scratch and require bit-exact heads, predictions and readiness."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        require(checksum == canonical_hash(value), "artifact_checksum_drift")
        for reference in [*value["source_references"], *value["code_references"]]:
            require(
                sha256_file(Path(reference["path"])) == reference["sha256"], "source_or_code_drift"
            )
        for check in value["gate_check_summary"]:
            for key in ["stdout", "stderr"]:
                if key in check:
                    reference = check[key]
                    require(
                        sha256_file(Path(reference["path"])) == reference["sha256"],
                        "check_log_drift",
                    )
        work = source(ROOT)
        require(read(value["work_reference"]) == work, "work_projection_drift")
        with tempfile.TemporaryDirectory(prefix="exp9755-replay-") as scratch:
            data = fit(work["rows"], work["labels"], Path(scratch))
        for field in ["fitted_heads_reference", "static_prediction_reference"]:
            reference = value[field]
            require(
                sha256_file(Path(reference["path"]))
                == reference["sha256"]
                == data[field]["sha256"],
                "bit_exact_replay_drift",
            )
        score = ready(data, value["gate_check_summary"], value["owned_statement_coverage"])
        require(
            value["prediction_seal"] == data["prediction_seal"]
            and value["per_unit_rows"] == data["rows"]
            and value["static_predictions_ready_score"] == score
            and value["verdict_class"] == ("positive" if score else "null")
            and value["train_cal_summary"] == data["train_cal_summary"]
            and value["donor_changed_label_count"] == data["donor_changed_label_count"]
            and value["test_label_access_count"] == 0
            and value["primary_arm"] == "raw_energy",
            "readiness_or_prediction_drift",
        )
        return dict(passed=True, prediction_seal=data["prediction_seal"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None) -> int:
    """Fit and seal blind predictions, run current gates, then bounded historical health."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261203")
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    if args.verify:
        outcome = replay(args.verify)
        print(json.dumps(outcome), flush=True)
        return int(not outcome["passed"])
    if args.date != "20261203":
        parser.error("date must be 20261203")
    began, started = time.monotonic(), time.monotonic_ns()
    raw = args.raw or args.output.parent / "raw" / NAME / str(time.time_ns())
    progress("authentication_before")
    work: Json = {}
    data: Json = {}
    error = None
    try:
        work = source(ROOT)
        phases = {"01_authentication_complete": time.monotonic() - began}
        progress("authentication_after fit_before")
        data = fit(work["rows"], work["labels"], raw)
    except (OSError, ValueError, KeyError, TypeError) as failure:
        error = str(failure)
        phases = {"01_authentication_or_fit_failed": time.monotonic() - began}
        progress("fit_failed " + error)
    phases["02_fit_and_seal_complete"] = time.monotonic() - began
    progress("owned_gates_before")
    checks, coverage = qualify(raw / "checks")
    phases["03_owned_gates_complete"] = time.monotonic() - began
    candidate = raw / "candidate.json"
    publish(
        candidate,
        build(
            work,
            data,
            checks,
            coverage,
            dict(affects_gate=False),
            raw,
            args.date,
            time.monotonic() - began,
            phases,
            started,
        ),
    )
    py = str(ROOT / ".venv/bin/python")
    for name, command_args in [
        ("cold_replay", [CLI, "--verify", str(candidate)]),
        ("adversarial", ["scripts/adversarial_verify.py", str(candidate), "--json"]),
        ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]:
        checks.append(command(name, [py, *command_args], raw / "qa", 300))
    phases["04_artifact_gates_complete"] = time.monotonic() - began
    progress("owned_gates_after health_run_before")
    health = health_run(raw / "health")
    phases["05_health_run_complete"] = time.monotonic() - began
    progress("health_run_after publication_before")
    phases["06_publication_started"] = time.monotonic() - began
    value = build(
        work,
        data,
        checks,
        coverage,
        health,
        raw,
        args.date,
        time.monotonic() - began,
        phases,
        started,
    )
    value["fit_error"] = error
    publish(args.output, value)
    progress("publication_after " + value["honest_verdict"])
    return int(not value["static_predictions_ready_score"])
