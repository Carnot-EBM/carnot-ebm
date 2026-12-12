"""Fit retained MuSR heads and seal V855 calibration without TEST labels."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import UTC, datetime
import json
import math
import os
from pathlib import Path
import platform
import sys
import threading
import time
from typing import Any

from coverage import Coverage
import numpy as np

from carnot.reporting.current_work_receipt import canonical_hash
from carnot.reporting.dialogue_prospective_energy_9812 import publish, ref
from carnot.reporting.halueval_admission_9788 import require
from carnot.reporting.mmlu_admission_10134 import clock_state, read
from carnot.reporting.mmlu_admission_10134 import verifier_check as verifier_check
from carnot.reporting.musr_prospective_energy_10147 import CONTROL as CONTROL
from carnot.reporting.musr_prospective_energy_10147 import PRIMARY as PRIMARY
from carnot.reporting.musr_prospective_energy_10147 import TRAINED as TRAINED
from carnot.reporting.musr_prospective_energy_10147 import TRANSFERS as TRANSFERS
from carnot.reporting.musr_prospective_energy_10147 import authorized_annotations
from carnot.reporting.musr_prospective_energy_10147 import fit as retained_fit
from carnot.reporting.musr_prospective_energy_10147 import source as retained_source
from carnot.reporting.pad512_runtime_runner_9774 import command as retained_command
from carnot.reporting.qa_prospective_energy_9825 import cp_upper
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = 10157, "exp10157-musr-prospective-energy", "2026.12.855"
NAME = "experiment_10157_v855_musr_prospective_energy"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_musr_prospective_energy_10157.py"
SPEC = "openspec/capabilities/v855-musr-prospective-energy-10157/spec.md"
OWNED = ["python/carnot/reporting/musr_prospective_energy_10157.py", CLI]
POLICY, SEED = "current_milestone_only_v1", 10157
QA = ["cold_replay", "verifier_check", "row_lint"]
REQUIRED = [
    "ast_importers",
    "owned_pytest",
    "ruff",
    "format",
    "mypy",
    "spec",
    "owned_statement_coverage",
    *QA,
]
DIAGNOSTIC = dict(
    path=str(ROOT / "results/experiment_10147_v854_musr_prospective_energy.json"),
    sha256="sha256:fe368a52f2bc3c4494cfe193735b98c9d2578fe25ac06f66157231b33f11b8f9",
)


def progress(phase: str) -> None:
    print(f"[exp10157] phase={phase} timestamp={datetime.now(UTC).isoformat()}", flush=True)


def mark(clock: Json, name: str) -> None:
    end = time.monotonic() - clock["began"]
    clock["phases"][name] = dict(
        start_s=clock["boundary"], end_s=end, duration_s=end - clock["boundary"]
    )
    clock["boundary"] = end
    progress(name + "_after")


def heartbeat(stop: Any) -> None:
    while not stop.wait(45):
        progress("heartbeat")


def command(name: str, argv: list[str], raw: Path, timeout: float) -> Json:
    """Report each child boundary and retain its full output."""
    progress(name + "_subprocess_before")
    receipt = retained_command(name, argv, raw, timeout)
    progress(name + "_subprocess_after")
    return receipt


def source(root: Path) -> Json:
    """Authenticate retained inputs and diagnostic evidence without opening the vault."""
    work = retained_source(root)
    diagnostic = read(DIAGNOSTIC)
    reference = diagnostic["fitted_heads_reference"]
    require(
        reference["sha256"]
        == "sha256:0f9c26712219a9755b2fc4ab9b07bce201040c6ccb42da600db10cde87241dbd",
        "diagnostic_reference_drift",
    )
    work["diagnostic_heads"] = read(reference)["heads"]
    work["sources"].update(
        diagnostic_exp10147=DIAGNOSTIC,
        diagnostic_heads=reference,
        retained_fitter=ref(ROOT / "python/carnot/reporting/musr_prospective_energy_10147.py"),
    )
    return dict(work)


def difference(left: Any, right: Any) -> float:
    """Compare numeric leaves and require equal structure and metadata."""
    if isinstance(left, dict):
        require(isinstance(right, dict) and left.keys() == right.keys(), "diagnostic_head_drift")
        return max((difference(v, right[k]) for k, v in left.items()), default=0.0)
    if isinstance(left, list):
        require(isinstance(right, list) and len(left) == len(right), "diagnostic_head_drift")
        return max((difference(a, b) for a, b in zip(left, right, strict=True)), default=0.0)
    if type(left) in (int, float):
        require(
            type(right) in (int, float) and math.isfinite(left) and math.isfinite(right),
            "diagnostic_head_drift",
        )
        return float(abs(left - right))
    require(left == right, "diagnostic_head_drift")
    return 0.0


def parity(heads: Json, diagnostic: Json) -> float:
    """Require all 31 heads to match retained diagnostic parameters."""
    require(set(heads) == set(diagnostic) == set(TRAINED) | set(TRANSFERS), "diagnostic_head_drift")
    delta = difference(heads, diagnostic)
    require(delta <= 1e-12, "diagnostic_head_drift")
    return delta


def cic(p: Any, y: Any, cuts: list[float]) -> Json:
    """Calibrate simultaneous acceptance risk bounds on Pure-CAL90."""
    p, y = np.asarray(p), np.asarray(y)
    require(
        p.shape == (300,)
        and y.shape == (90,)
        and np.isfinite(p).all()
        and ((p >= 0) & (p <= 1)).all()
        and np.isin(y, [0, 1]).all()
        and bool(cuts)
        and all(math.isfinite(c) and 0 <= c <= 1 for c in cuts),
        "invalid_cic_calibration",
    )
    grid: list[Json] = []
    for cut in sorted(set(cuts)):
        selected = p[120:210] <= cut
        count, errors = int(selected.sum()), int(y[selected].sum())
        bound = cp_upper(errors, count, 0.05 / len(set(cuts)))
        grid.append(dict(threshold=float(cut), accepted_count=count, errors=errors, cp_upper=bound))
    valid = [
        r["threshold"]
        for r in grid
        if r["accepted_count"] > 0 and r["cp_upper"] is not None and r["cp_upper"] <= 0.1
    ]
    threshold = max(valid) if valid else None
    return dict(
        threshold=threshold,
        accepts=(p <= threshold).tolist() if threshold is not None else [False] * 300,
        grid=grid,
        alpha=0.1,
        delta=0.05,
        calibration_support=90,
        calibration_role="Pure-CAL90",
        threshold_source="TRAIN120 frozen candidates",
        multiplicity="Bonferroni over TRAIN-fixed candidates",
        bound="Clopper-Pearson",
        citation="https://arxiv.org/abs/2607.04430",
        fallback="abstain",
        alignment_criterion="Exact answer correctness",
        risk_scope="Error conditional on acceptance",
        target_certificate_claimed=False,
        sampling_assumptions_established=False,
        guarantee_condition="Requires exchangeable calibration and deployment items",
    )


def fit(work: Json) -> Json:
    """Reuse the retained fitter seed. Add CIC after parameters freeze."""
    progress("fitting_before retained_fitter_seed=10147")
    data = retained_fit(work)
    data["diagnostic_exp10147_max_abs_diff"] = parity(data["heads"], work["diagnostic_heads"])
    y = authorized_annotations(work["rows"][120:210], work)
    for arm in data["heads"]:
        progress("cic_before_" + arm)
        p = np.asarray([r["arms"][arm]["probability"] for r in data["predictions"]])
        lane = cic(p, y, data["choices"][arm]["cuts"]["fst_cp"])
        data["policies"][arm]["cic"] = lane
        for i, row in enumerate(data["predictions"]):
            row["arms"][arm]["accepts"]["cic"] = lane["accepts"][i]
        progress("cic_after_" + arm)
    progress("fitting_after TEST90_labels=0")
    return dict(data)


def envelope(work: Json, clock: Json) -> Json:
    require(
        type(clock["boundary"]) is float
        and math.isfinite(clock["boundary"])
        and clock["boundary"] > 0,
        "invalid_duration_s",
    )
    return dict(
        experiment_id=EXPERIMENT,
        task_id=TASK,
        milestone=MILESTONE,
        random_seed=SEED,
        gate_policy=POLICY,
        duration_s=clock["boundary"],
        MODEL_SPECS=[],
        target_model=work["target_model"],
        generated_tokens=0,
        inference_substrate="no_model_load_musr_prospective_static_v855",
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
        evaluator_vault_unopened=True,
        evaluator_vault_opened=False,
        test_label_access_count=0,
        runner_identity=dict(
            cli=CLI, executable=sys.executable, pid=os.getpid(), host=platform.node()
        ),
        phase_timings_s=deepcopy(clock["phases"]),
        task_timestamps=dict(
            started_at_utc=clock["started_at"],
            wall_time_s=clock["boundary"],
            ended_at_utc=datetime.now(UTC).isoformat(),
        ),
        task_clock_reference=dict(
            clock="time.monotonic", origin_s=clock["began"], utc_origin=clock["started_at"]
        ),
    )


def seal(work: Json, data: Json, raw: Path, clock: Json) -> Json:
    progress("seal_before")
    refs = {}
    for field, filename, payload in [
        (
            "fitted_heads_reference",
            "fitted_heads.json",
            {
                k: data[k]
                for k in [
                    "heads",
                    "choices",
                    "policies",
                    "folds",
                    "audit",
                    "frozen_parameters_sha256",
                ]
            },
        ),
        ("sealed_predictions_reference", "sealed_predictions.json", dict(rows=data["predictions"])),
    ]:
        publish(raw / filename, dict(envelope(work, clock), **payload))
        refs[field] = ref(raw / filename)
    progress("seal_after TEST90_labels=0")
    return refs


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    return int(
        len(data["heads"]) == 31
        and len(data["predictions"]) == 300
        and all(len(r["arms"]) == 31 for r in data["predictions"])
        and data["test_label_access_count"] == 0
        and data["evaluator_vault_opened"] is False
        and data["diagnostic_exp10147_max_abs_diff"] <= 1e-12
        and len(checks) == len(REQUIRED)
        and {r["name"] for r in checks} == set(REQUIRED)
        and all(r["passed"] for r in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("missing") == coverage.get("excluded") == 0
    )


def build(
    work: Json,
    data: Json,
    refs: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    date: str,
    clock: Json,
) -> Json:
    score = ready(data, checks, coverage)
    verdict = "null" if score else "disqualified"
    summaries = {
        name + "_calibration_summary": {
            arm: {k: v for k, v in policy[name].items() if k not in ["accepts", "grid"]}
            for arm, policy in data["policies"].items()
        }
        for name in ["cic", "shift_jev", "geoca", "tecp", "cpr"]
    }
    return dict(
        envelope(work, clock),
        **refs,
        **summaries,
        verdict_class=verdict,
        honest_verdict="complete_" + verdict + "_v855_musr_prospective_static",
        musr_static_predictions_ready_score=score,
        diagnostic_exp10147_max_abs_diff=data["diagnostic_exp10147_max_abs_diff"],
        retained_fitter_random_seed=10147,
        arm_count=31,
        in_domain_arm_count=11,
        zero_shot_transfer_arm_count=20,
        label_access_count=210,
        label_access_roles=["TRAIN120", "CAL90"],
        scientific_efficacy_measured=False,
        target_certificate_claimed=False,
        run_date=date,
        source_root=work["root"],
        source_references=work["sources"],
        code_references=[ref(ROOT / p) for p in [*OWNED, TEST, SPEC]],
        label_source_references=work["label_sources"],
        access_audit=data["audit"],
        health_run=health,
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        conformal_policy_summary=dict(
            calibration_role="Pure-CAL90",
            policy_names=sorted(data["policies"][PRIMARY]),
            test_efficacy_measured=False,
            details_reference=refs["fitted_heads_reference"],
            target_certificate_claimed=False,
        ),
        rows=[
            dict(arm=arm, calibration_role="Pure-CAL90", heldout_efficacy_evaluated=False, **v)
            for arm, v in data["diagnostics"].items()
        ],
        per_unit_rows=[
            dict(
                item_id=r["item_id"],
                static_role=r["static_role"],
                prediction_row=i,
                primary_probability=r["arms"][PRIMARY]["probability"],
                primary_action=r["arms"][PRIMARY]["bcea"]["action"],
            )
            for i, r in enumerate(data["predictions"])
        ],
        methodology="Eleven heads use TRAIN120 and five-fold temperatures. Twenty source heads stay unchanged. "
        "Pure-CAL90 calibrates policies. CIC uses simultaneous Clopper-Pearson bounds on TRAIN-fixed candidates. SHIFT-JEV uses TRAIN-fixed candidates and simultaneous binomial bounds. "
        "Its score uses frozen cross-context consistency. Option permutations and continual adaptation are absent. "
        "GeoCA uses logit geometry. TECP uses vocabulary entropy. CPR uses subtask paths without graph search. "
        "CompCRC uses disjoint selection and stage checks. BB-CRC, betting, and SLICE remain diagnostics. "
        "BCEA requests evidence without acquiring it. TEST90 efficacy and deployment guarantees remain unmeasured.",
    )


def replay(path: Path) -> Json:
    """Refit and compare semantic evidence, including rehashed aggregates."""
    progress("cold_replay_before")
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        require(checksum == canonical_hash(value), "artifact_checksum_drift")
        require(
            value["code_references"] == [ref(ROOT / p) for p in [*OWNED, TEST, SPEC]], "code_drift"
        )
        work = source(Path(value["source_root"]))
        data = fit(work)
        fitted = read(value["fitted_heads_reference"])
        predictions = read(value["sealed_predictions_reference"])
        require(
            all(
                fitted[k] == data[k]
                for k in [
                    "heads",
                    "choices",
                    "policies",
                    "folds",
                    "audit",
                    "frozen_parameters_sha256",
                ]
            )
            and predictions["rows"] == data["predictions"],
            "sealed_payload_drift",
        )
        for side in [fitted, predictions]:
            h = side.pop("reproducibility_checksum")
            require(
                h == canonical_hash(side)
                and all(
                    side[k] == value[k]
                    for k in [
                        "experiment_id",
                        "task_id",
                        "milestone",
                        "random_seed",
                        "gate_policy",
                        "target_model",
                        "test_label_access_count",
                        "evaluator_vault_unopened",
                        "task_clock_reference",
                    ]
                ),
                "sidecar_drift",
            )
        clock = dict(
            began=value["task_clock_reference"]["origin_s"],
            started_at=value["task_clock_reference"]["utc_origin"],
            boundary=value["task_timestamps"]["wall_time_s"],
            phases=value["phase_timings_s"],
        )
        expected = build(
            work,
            data,
            {k: value[k] for k in ["fitted_heads_reference", "sealed_predictions_reference"]},
            value["gate_check_summary"],
            value["owned_statement_coverage"],
            value["health_run"],
            value["run_date"],
            clock,
        )
        require(
            type(value["duration_s"]) is float
            and math.isfinite(value["duration_s"])
            and value["duration_s"] > 0
            and type(value["random_seed"]) is int
            and value["health_run"]["affects_gate"] is False
            and all(
                value.get(k) == v
                for k, v in expected.items()
                if k not in ["runner_identity", "task_timestamps"]
            ),
            "aggregate_drift",
        )
        progress("cold_replay_after passed=true")
        return dict(passed=True, arm_count=31, test_label_access_count=0)
    except (OSError, ValueError, KeyError, TypeError) as error:
        progress("cold_replay_after passed=false")
        return dict(passed=False, error=str(error))


def qualify(raw: Path) -> tuple[list[Json], Json]:
    progress("AST_importers_before")
    consumers = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in consumers if p.startswith("tests/"))})
    checks = [
        dict(
            name="ast_importers", passed=True, observed=consumers, tests=tests, method="python_AST"
        )
    ]
    progress("AST_importers_after")
    py = str(ROOT / ".venv/bin/python")
    jobs = [
        (
            "owned_pytest",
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
        ("spec", [py, "scripts/check_spec_coverage.py", *tests]),
    ]
    for name, argv in jobs:
        progress(name + "_before")
        checks.append(command(name, argv, raw / "logs", 330))
        progress(name + "_after")
    cov = Coverage(data_file=str(raw / "coverage"), config_file=False)
    cov.set_option("report:exclude_lines", [])
    cov.load()
    files: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), excluded=excluded, missing=missing)
        )
    total = sum(r["statements"] for r in files)
    missing_total = sum(len(r["missing"]) for r in files)
    coverage = dict(
        percent_covered=100.0 * (total - missing_total) / total if total else 0.0,
        missing=missing_total,
        excluded=sum(len(r["excluded"]) for r in files),
        per_file=files,
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and missing_total == coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    return checks, coverage


def run_checks(candidate: Path, raw: Path) -> list[Json]:
    py = str(ROOT / ".venv/bin/python")
    checks = []
    for name, argv in [
        ("verifier_check", [py, "scripts/adversarial_verify.py", "--json", str(candidate)]),
        ("row_lint", [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]:
        progress(name + "_before")
        result = command(name, argv, raw, 180)
        if name == "verifier_check":
            try:
                reports = json.loads(Path(result["stdout_reference"]["path"]).read_bytes())[
                    "reports"
                ]
                for report in reports:
                    for severity in ["warning", "critical"]:
                        report.setdefault(
                            severity + "_count",
                            sum(
                                f.get("severity")
                                in (
                                    {"warning", "warn"}
                                    if severity == "warning"
                                    else {"critical", "crit"}
                                )
                                for f in report["flags"]
                            ),
                        )
                result["verifier_report"] = dict(reports=reports)
                result["passed"] = bool(reports) and all(
                    verifier_check(r, result["timed_out"], result["exit_code"]) for r in reports
                )
            except (OSError, ValueError, KeyError, TypeError):
                result["passed"] = False
        checks.append(result)
        progress(name + "_after")
    return checks


def health_run(raw: Path) -> Json:
    """Run repository health once after gates, with a fixed safety cap."""
    progress("repository_health_before cap_s=120")
    receipt = command(
        "repository_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], raw, 120
    )
    failures = [
        line
        for key in ["stdout_reference", "stderr_reference"]
        for line in Path(receipt[key]["path"]).read_text(errors="replace").splitlines()
        if line.startswith(("FAILED ", "ERROR ", "E "))
    ]
    progress("repository_health_after")
    return dict(
        ran=[receipt["argv"]],
        receipts=[receipt],
        failed=[] if receipt["passed"] else [receipt["name"]],
        failure_details=failures,
        timeouts=[receipt["name"]] if receipt["timed_out"] else [],
        wall_time_s=receipt["wall_time_s"],
        cap_s=120,
        affects_gate=False,
    )


def main(argv: list[str] | None = None, clock: Json | None = None) -> int:
    """Fit, seal, qualify, and publish. Keep health separate from gates."""
    clock = clock if clock is not None else clock_state()
    progress("runner_start")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261212", choices=["20261212"])
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop,), daemon=True)
    thread.start()
    try:
        mark(clock, "launch")
        if args.verify:
            result = replay(args.verify)
            print(json.dumps(result), flush=True)
            return int(not result["passed"])
        work = source(ROOT)
        mark(clock, "authentication")
        data = fit(work)
        require(time.monotonic() - clock["began"] < 3300, "measurement_safety_timeout")
        mark(clock, "fitting_and_calibration")
        raw = (args.raw or args.output.parent / "raw" / NAME / str(time.time_ns())).resolve()
        refs = seal(work, data, raw, clock)
        mark(clock, "sealing")
        progress("owned_gates_before")
        checks, coverage = qualify(raw / "checks")
        mark(clock, "owned_gates")
        health: Json = dict(ran=[], failed=[], timeouts=[], affects_gate=False)
        candidate = raw / "candidate.json"
        publish(candidate, build(work, data, refs, checks, coverage, health, args.date, clock))
        progress("cold_replay_before")
        checks.append(
            command(
                "cold_replay",
                [
                    "env",
                    "--unset=PYTHONPATH",
                    str(ROOT / ".venv/bin/python"),
                    "-u",
                    str(ROOT / CLI),
                    "--verify",
                    str(candidate),
                ],
                raw / "cold",
                330,
            )
        )
        mark(clock, "cold_replay")
        for stage in ["preflight", "qualified"]:
            publish(candidate, build(work, data, refs, checks, coverage, health, args.date, clock))
            checks[:] = [r for r in checks if r["name"] not in QA[1:]] + run_checks(
                candidate, raw / stage
            )
        mark(clock, "artifact_gates")
        health = health_run(raw / "health")
        mark(clock, "health_run")
        value = build(work, data, refs, checks, coverage, health, args.date, clock)
        publish(args.output, value)
        require(args.output.stat().st_size < 10_000_000, "primary_size_limit")
        progress(
            f"publication_after verdict={value['verdict_class']} heads=31 TEST90_labels=0 coverage={coverage['percent_covered']}"
        )
        return int(not value["musr_static_predictions_ready_score"])
    finally:
        stop.set()
        thread.join()
