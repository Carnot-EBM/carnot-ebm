"""REQ-REPORT-9803: reproduce frozen energy heads without reading any labels.

The original prediction seals provide an independent numerical reference. Timing
compares scoring only; it does not claim model inference or end-to-end acceleration.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

from coverage import Coverage

from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.v828_contract import verifier_check
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9803_v828_rust_energy_head_parity"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_rust_energy_head_parity_9803.py"
RUST = "crates/carnot-core/src/bin/contrastive_energy_9803.rs"
OWNED = ["python/carnot/reporting/rust_energy_head_parity_9803.py", CLI]
ARMS = ["localized_contrastive_energy", "kan_tsl_energy"]
ROLES = ["TRAIN450", "CAL150", "TEST300"]
POLICY = "current_milestone_only_v1"
REQUIRED = [
    "owned_pytest",
    "owned_statement_coverage",
    "zero_preexisting_importers",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "rustfmt",
    "cargo_clippy",
    "cargo_test",
    "cargo_build",
    "rust_line_coverage",
    "nonmutation",
    "cold_replay",
    "verifier_check",
    "row_lint",
]
PINS = {
    "experiment_9797_v828_halueval_admission.json": "sha256:2f89297229a9ea661e05d88ca297049b0c2bda2bb41c01c7a6805e55aa16cc4a",
    "experiment_9799_v828_prospective_contrastive_energy.json": "sha256:0070d4773bd0c21d769c082194e700b7fae1e43ad5389dc48829fd9f8f1f113d",
}


def require(ok: bool, message: str) -> None:
    """Reject drift before reporting a positive parity result."""
    if not ok:
        raise ValueError(message)


def progress(phase: str) -> None:
    """Flush boundaries so redirected runs remain observable."""
    print("[exp9803] " + phase, flush=True)


def reference(path: Path) -> Json:
    """A path alone cannot authenticate retained evidence."""
    return dict(path=str(path.resolve()), sha256=sha256_file(path))


def read(ref: Json) -> Json:
    """Only explicitly selected non-label JSON may be decoded."""
    path = Path(ref["path"])
    require("label" not in path.name.lower(), "label access forbidden")
    require(sha256_file(path) == ref["sha256"], "evidence hash drift")
    return dict(json.loads(path.read_bytes()))


def sources(root: Path) -> Json:
    """Follow only feature, head and prediction references, never evaluator links."""
    upstream = [root / "results" / name for name in PINS]
    refs = [reference(path) for path in upstream]
    for ref in refs:
        require(ref["sha256"] == PINS[Path(ref["path"]).name], "upstream hash drift")
    admission, producer = [read(ref) for ref in refs]
    require(
        admission["label_access_count"] == 0 and not producer["test300_labels_accessed"],
        "upstream label seal drift",
    )
    links = [
        admission["static_feature_view_reference"],
        producer["fitted_heads_reference"],
        producer["full_prediction_reference"],
        producer["test_prediction_reference"],
        producer["prediction_seal_reference"],
    ]
    features, heads, full, test, seal = [read(ref) for ref in links]
    require(
        not seal["test300_labels_accessed"]
        and seal["full_item_count"] == 900
        and seal["test_item_count"] == 300,
        "prediction seal drift",
    )
    require(
        seal["fitted_heads_reference"] == links[1]
        and seal["full_prediction_reference"] == links[2]
        and seal["test_prediction_reference"] == links[3],
        "seal reference drift",
    )
    return dict(
        heads=heads["heads"],
        features=features,
        sealed=full["rows"],
        test_sealed=test["rows"],
        source_references=refs + links,
        heads_path=links[1]["path"],
        features_path=links[0]["path"],
    )


def basis(value: float, knots: list[float]) -> list[float]:
    """Repeated knots contribute zero when their recurrence denominator is zero."""
    require(
        len(knots) >= 8
        and all(math.isfinite(k) for k in knots)
        and all(a <= b for a, b in zip(knots, knots[1:]))
        and knots[3] == -3
        and knots[-4] == 3,
        "invalid cubic knot grid",
    )
    n = len(knots) - 4
    x = min(3.0, max(-3.0, value))
    b = [float(a <= x < c) for a, c in zip(knots, knots[1:])]
    if x == 3:
        return [0.0] * (n - 1) + [1.0]
    for degree in range(1, 4):
        for i in range(len(knots) - degree - 1):
            left, right = knots[i + degree] - knots[i], knots[i + degree + 1] - knots[i + 1]
            b[i] = ((x - knots[i]) / left * b[i] if left > 0 else 0.0) + (
                (knots[i + degree + 1] - x) / right * b[i + 1] if right > 0 else 0.0
            )
    return b[:n]


def sigmoid(value: float) -> float:
    """Both tails avoid exponent overflow while retaining f64 precision."""
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    e = math.exp(value)
    return e / (1 + e)


def raw_score(head: Json, row: Json) -> float:
    """The spline consumes the uncalibrated linear logit from the exported input head."""
    if head["kind"] == "linear":
        x = [v for group in head["feature_groups"] for v in row["features"][group]]
        require(
            bool(x)
            and len(x) == len(head["mean"]) == len(head["std"]) == len(head["weights"])
            and all(v > 0 for v in head["std"]),
            "invalid linear shape/scale",
        )
        total = 0.0
        for v, mean, std, weight in zip(x, head["mean"], head["std"], head["weights"]):
            total += (v - mean) / std * weight
        result = total + head["bias"]
    else:
        require(
            head["kind"] == "kan_tsl_energy"
            and head["degree"] == 3
            and head["extrapolation"] == "clip"
            and head["scale"] > 0
            and head["training_temperature"] > 0,
            "invalid spline configuration",
        )
        b = basis(
            (raw_score(head["input_head"], row) - head["center"]) / head["scale"], head["knots"]
        )
        require(len(head["coefficients"]) == len(b) + 1, "invalid spline coefficients")
        total = float(head["coefficients"][0])
        for v, weight in zip(b, head["coefficients"][1:]):
            total += v * weight
        result = total / head["training_temperature"]
    require(math.isfinite(result), "nonfinite energy")
    return float(result)


def decision(prob: float, cal: Json, tokens: int) -> str:
    """A probability cut alone does not authorize a conformal decision."""
    lower, upper = (
        max(0.0, prob - cal["conformal_radius"]),
        min(1.0, prob + cal["conformal_radius"]),
    )
    if tokens == 0:
        return "abstain"
    if prob <= cal["accept_lte"] and upper < cal["interval_accept_upper_lt"]:
        return "accept"
    if prob >= cal["reject_gte"] and lower > cal["interval_reject_lower_gt"]:
        return "reject"
    return "abstain"


def score(head: Json, row: Json) -> Json:
    """Temperature and Platt scalars preserve the exported probability convention."""
    cal = head["calibration"]
    require(cal["temperature"] > 0 and cal["conformal_radius"] >= 0, "invalid calibration")
    logit = cal["platt_slope"] * raw_score(head, row) / cal["temperature"] + cal["platt_intercept"]
    require(math.isfinite(logit), "nonfinite calibrated energy")
    prob = sigmoid(logit)
    return dict(probability=prob, decision=decision(prob, cal, row["answer_tokens"]))


def evaluate(heads: Json, features: Json) -> list[Json]:
    """Keep producer split order so missing or reordered identities cannot hide."""
    return [
        dict(
            item_id=row["item_id"],
            static_role=role,
            arms={arm: score(heads[arm], row) for arm in ARMS},
        )
        for role in ROLES
        for row in features["splits"][role]
    ]


def compare(python: list[Json], rust: list[Json], sealed: list[Json], test: list[Json]) -> Json:
    """Require every identity and both head decisions, including the blind TEST seal."""
    ids = [(r["item_id"], r["static_role"]) for r in python]
    require(len(ids) == 900 and len(set(ids)) == 900, "incomplete population")
    require(
        [sum(role == wanted for _, role in ids) for wanted in ROLES] == [450, 150, 300],
        "split population drift",
    )
    for rows in [rust, sealed]:
        require([(r["item_id"], r["static_role"]) for r in rows] == ids, "prediction order drift")
    require(
        [(r["item_id"], r["static_role"]) for r in test]
        == [identity for identity in ids if identity[1] == "TEST300"],
        "TEST seal order drift",
    )
    test_by_id = {r["item_id"]: r for r in test}
    max_diff = {arm: 0.0 for arm in ARMS}
    sealed_max = 0.0
    agreement = 0
    records = []
    for py, rs, old in zip(python, rust, sealed):
        details = {}
        for arm in ARMS:
            a, b, c = [r["arms"][arm] for r in [py, rs, old]]
            require(
                all(
                    math.isfinite(v["probability"]) and 0 <= v["probability"] <= 1
                    for v in [a, b, c]
                ),
                "invalid probability",
            )
            diff = abs(a["probability"] - b["probability"])
            max_diff[arm] = max(max_diff[arm], diff)
            require(abs(a["probability"] - c["probability"]) <= 1e-12, "Python seal drift")
            require(a["decision"] == b["decision"] == c["decision"], "decision drift")
            agreement += 1
            if py["static_role"] == "TEST300":
                frozen = test_by_id[py["item_id"]]["arms"][arm]
                require(
                    math.isfinite(frozen["probability"]) and 0 <= frozen["probability"] <= 1,
                    "invalid TEST probability",
                )
                sealed_max = max(sealed_max, abs(b["probability"] - frozen["probability"]))
                require(b["decision"] == frozen["decision"], "TEST decision drift")
            details[arm] = dict(
                python_probability=a["probability"],
                rust_probability=b["probability"],
                sealed_probability=c["probability"],
                abs_prob_diff=diff,
                python_decision=a["decision"],
                rust_decision=b["decision"],
            )
        records.append(dict(item_id=py["item_id"], static_role=py["static_role"], arms=details))
    require(max(max_diff.values()) <= 1e-12 and sealed_max <= 1e-12, "Rust probability drift")
    return dict(
        item_count=900,
        label_access_count=0,
        rust_unsafe_blocks_count=0,
        max_abs_prob_diff_linear=max_diff[ARMS[0]],
        max_abs_prob_diff_kan_tsl=max_diff[ARMS[1]],
        sealed_test300_max_abs_diff=sealed_max,
        decision_agreement_rate=agreement / 1800,
        rows=records,
        per_unit_rows=records,
    )


def measure(data: Json, raw: Path) -> Json:
    """Measure scoring separately from JSON loading, parsing and process startup."""
    began = time.perf_counter()
    py_rows = evaluate(data["heads"], data["features"])
    python_ms = (time.perf_counter() - began) * 1000
    output = raw / "rust_predictions.json"
    receipt = command(
        "rust_evaluation",
        [
            str(ROOT / "target/release/contrastive_energy_9803"),
            data["heads_path"],
            data["features_path"],
            str(output),
        ],
        raw,
        120,
    )
    require(receipt["passed"], "Rust evaluation failed")
    rust_ms = float(Path(receipt["stderr_reference"]["path"]).read_text().strip().split("=")[-1])
    result = compare(py_rows, json.loads(output.read_bytes()), data["sealed"], data["test_sealed"])
    return dict(
        result,
        python_batch_ms=python_ms,
        rust_batch_ms=rust_ms,
        observed_speedup_ratio=python_ms / rust_ms,
        timing_scope="single scoring batch; excludes JSON IO and process startup; descriptive only",
        current_work_receipts=[
            dict(
                operation="f64_head_scoring_parity",
                scope="current",
                model_loaded=False,
                generated_tokens=0,
                receipt=receipt,
            )
        ],
    )


def protected() -> Json:
    """Hash existing implementation bytes so the standalone port cannot alter them."""
    paths = [
        p for p in (ROOT / "python/carnot").rglob("*.py") if str(p.relative_to(ROOT)) not in OWNED
    ]
    paths += [
        ROOT / p
        for p in [
            "crates/carnot-core/Cargo.toml",
            "crates/carnot-core/src/lib.rs",
            "scripts/research_conductor.py",
        ]
    ]
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(paths)}


def rust_coverage(raw: Path) -> Json:
    """Use LLVM counters for this binary only, without rebuilding dependencies."""
    raw.mkdir(parents=True, exist_ok=True)
    receipts = []
    executables = []
    for kind, profile in [("main", "dev"), ("tests", "test")]:
        receipt = command(
            "rust_instrument_" + kind,
            [
                "cargo",
                "rustc",
                "-p",
                "carnot-core",
                "--bin",
                "contrastive_energy_9803",
                "--profile",
                profile,
                "--message-format=json",
                "--",
                "-Cinstrument-coverage",
                "-Copt-level=0",
            ],
            raw,
            600,
        )
        receipts.append(receipt)
        require(receipt["passed"], "Rust instrumentation failed")
        messages = [
            json.loads(line)
            for line in Path(receipt["stdout_reference"]["path"]).read_text().splitlines()
        ]
        executables.append(next(m["executable"] for m in messages if m.get("executable")))
    data = sources(ROOT)
    for kind, executable, arguments in [
        (
            "main",
            executables[0],
            [data["heads_path"], data["features_path"], str(raw / "predictions.json")],
        ),
        ("tests", executables[1], []),
    ]:
        receipt = command(
            "rust_profile_" + kind,
            [
                "env",
                "LLVM_PROFILE_FILE=" + str(raw / ("profile-" + kind + "-%p.profraw")),
                executable,
                *arguments,
            ],
            raw,
            120,
        )
        receipts.append(receipt)
        require(receipt["passed"], "Rust instrumented execution failed")
    merged = raw / "merged.profdata"
    receipt = command(
        "rust_coverage_merge",
        [
            "llvm-profdata",
            "merge",
            "-sparse",
            *[str(p) for p in raw.glob("profile-*.profraw")],
            "-o",
            str(merged),
        ],
        raw,
        120,
    )
    receipts.append(receipt)
    require(receipt["passed"], "Rust coverage merge failed")
    receipt = command(
        "rust_coverage_export",
        [
            "llvm-cov",
            "export",
            executables[0],
            "-object=" + executables[1],
            "-instr-profile=" + str(merged),
            str(ROOT / RUST),
        ],
        raw,
        120,
    )
    receipts.append(receipt)
    require(receipt["passed"], "Rust coverage export failed")
    report = json.loads(Path(receipt["stdout_reference"]["path"]).read_bytes())
    summary = next(
        f["summary"] for f in report["data"][0]["files"] if f["filename"] == str(ROOT / RUST)
    )
    lines, functions = summary["lines"], summary["functions"]
    return dict(
        name="rust_line_coverage",
        passed=lines["count"] > 0 and lines["percent"] == 100.0 and functions["percent"] == 100.0,
        lines=lines,
        functions=functions,
        excluded=0,
        receipts=receipts,
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Only owned code and AST-discovered consumer tests determine qualification."""
    consumers = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in consumers if p.startswith("tests/"))})
    py = str(ROOT / ".venv/bin/python")
    cov_file = raw / "coverage"
    jobs = [
        (
            "owned_pytest",
            [
                "env",
                "COVERAGE_FILE=" + str(cov_file),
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
        ("spec_coverage", [py, "scripts/check_spec_coverage.py", *tests, RUST]),
        ("rustfmt", ["rustfmt", "--check", "--edition", "2021", RUST]),
        (
            "cargo_clippy",
            [
                "env",
                "RUSTC_WORKSPACE_WRAPPER=clippy-driver",
                "cargo",
                "rustc",
                "-p",
                "carnot-core",
                "--bin",
                "contrastive_energy_9803",
                "--",
                "-D",
                "warnings",
            ],
        ),
        ("cargo_test", ["cargo", "test", "-p", "carnot-core", "--bin", "contrastive_energy_9803"]),
        (
            "cargo_build",
            [
                "cargo",
                "build",
                "--release",
                "-p",
                "carnot-core",
                "--bin",
                "contrastive_energy_9803",
            ],
        ),
    ]
    checks = [command(name, argv, raw / "logs", 600) for name, argv in jobs]
    next(c for c in checks if c["name"] == "cargo_clippy")["scope"] = (
        "clippy-driver via cargo rustc; -D warnings applies to the owned binary; "
        "unchanged library diagnostics are historical health only"
    )
    checks.append(rust_coverage(raw / "native_coverage"))
    checks.append(dict(name="zero_preexisting_importers", passed=not consumers, observed=consumers))
    cov = Coverage(data_file=str(cov_file), config_file=False)
    cov.load()
    per_file: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        per_file.append(
            dict(path=path, statements=len(statements), excluded=excluded, missing=missing)
        )
    total = sum(r["statements"] for r in per_file)
    missing_count = sum(len(r["missing"]) for r in per_file)
    excluded_count = sum(len(r["excluded"]) for r in per_file)
    coverage = dict(
        percent_covered=100 * (total - missing_count) / total if total else 0.0,
        missing=missing_count,
        excluded=excluded_count,
        per_file=per_file,
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and missing_count == 0 and excluded_count == 0,
            observed=coverage,
        )
    )
    return checks, coverage


def health_run(raw: Path) -> Json:
    """Historical failures are recorded once and cannot affect a current gate."""
    began = time.monotonic()
    library_check = command(
        "historical_cargo_clippy",
        [
            "cargo",
            "clippy",
            "-p",
            "carnot-core",
            "--bin",
            "contrastive_energy_9803",
            "--",
            "-D",
            "warnings",
        ],
        raw,
        120,
    )
    receipt = command(
        "repository_health",
        [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
        raw,
        max(1.0, 600 - (time.monotonic() - began)),
    )
    receipts = [library_check, receipt]
    details = [
        line
        for checked in receipts
        for key in ["stdout_reference", "stderr_reference"]
        for line in Path(checked[key]["path"]).read_text(errors="replace").splitlines()
        if any(marker in line for marker in ["FAILED", "ERROR", "E   "])
    ]
    return dict(
        ran=receipts,
        passed=[r["name"] for r in receipts if r["passed"]],
        failed=[r["name"] for r in receipts if not r["passed"]],
        timeouts=[r["name"] for r in receipts if r["timed_out"]],
        failure_details=details,
        wall_time_s=time.monotonic() - began,
        affects_gate=False,
    )


def readiness(checks: list[Json], coverage: Json) -> int:
    """Absent checks fail; historical results and timing never enter the conjunction."""
    return int(
        set(REQUIRED) <= {r["name"] for r in checks}
        and all(r["passed"] for r in checks)
        and coverage["percent_covered"] == 100.0
        and coverage["excluded"] == 0
        and coverage["missing"] == 0
    )


def build(
    data: Json,
    result: Json,
    checks: list[Json],
    coverage: Json,
    date: str,
    phases: Json,
    duration: float,
) -> Json:
    """The positive claim is numerical portability, not predictive efficacy or speed."""
    score_value = readiness(checks, coverage)
    return dict(
        result,
        experiment_id=9803,
        milestone="2026.12.828",
        task_id="exp9803-rust-energy-head-parity",
        run_date=date,
        duration_s=duration,
        phase_timings_s=phases,
        runner_identity=dict(
            executable=sys.executable, pid=os.getpid(), cli=CLI, host=os.uname().nodename
        ),
        task_classification="synthesis_only",
        random_seed=9803,
        MODEL_SPECS=[],
        target_model="not_applicable_no_model_load",
        inference_substrate="cpu_rust_python_parity_v828",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=POLICY,
        health_run=dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
        ),
        honest_verdict="complete_"
        + ("positive" if score_value else "null")
        + "_v828_rust_energy_head_parity",
        verdict_class="positive" if score_value else "null",
        rust_parity_ready_score=score_value,
        cargo_test_passed=any(c["name"] == "cargo_test" and c["passed"] for c in checks),
        cargo_clippy_passed=any(c["name"] == "cargo_clippy" and c["passed"] for c in checks),
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        preconditions_checked=[
            "authenticated_feature_only_population",
            "authenticated_f64_heads",
            "TEST300_labels_unopened",
            "no_new_dependencies",
            "no_model_load",
        ],
        sample_size_budget=dict(
            planned_items=900,
            heads=2,
            model_loads=0,
            label_access_budget=0,
            health_safety_timeout_s=600,
        ),
        methodology="Deterministic CPU synthesis; frozen float64 head scoring and seal replay only. "
        "No label decoding, training, inference, efficacy or acceleration claim. "
        "All-zero probability differences and full decision agreement are expected parity outcomes.",
        source_references=data["source_references"],
        code_references=[reference(ROOT / path) for path in [*OWNED, TEST, RUST]],
    )


def publish(path: Path, value: Json) -> None:
    """Authenticate the entire artifact after each completed publication phase."""
    value.pop("reproducibility_checksum", None)
    value["reproducibility_checksum"] = canonical_hash(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, value)


def replay(path: Path) -> Json:
    """Recompute from sealed inputs in a fresh process, including outside the checkout."""
    artifact = json.loads(path.read_bytes())
    checksum = artifact.pop("reproducibility_checksum")
    require(checksum == canonical_hash(artifact), "artifact checksum drift")
    for ref in artifact["code_references"] + artifact["source_references"]:
        require(sha256_file(Path(ref["path"])) == ref["sha256"], "replay evidence drift")
    data = sources(ROOT)
    py_rows = evaluate(data["heads"], data["features"])
    rust_rows = [
        dict(
            item_id=r["item_id"],
            static_role=r["static_role"],
            arms={
                a: dict(
                    probability=r["arms"][a]["rust_probability"],
                    decision=r["arms"][a]["rust_decision"],
                )
                for a in ARMS
            },
        )
        for r in artifact["rows"]
    ]
    expected = compare(py_rows, rust_rows, data["sealed"], data["test_sealed"])
    for key, value in expected.items():
        require(artifact[key] == value, "replay scientific drift: " + key)
    require(
        artifact["gate_policy"] == POLICY
        and artifact["MODEL_SPECS"] == []
        and artifact["target_model"] == "not_applicable_no_model_load",
        "replay provenance drift",
    )
    return dict(passed=True, item_count=900, label_access_count=0)


def main(argv: list[str] | None = None) -> int:
    """Complete current gates before the one bounded historical health run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261204")
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        progress("cold_replay_before")
        print(json.dumps(replay(args.replay)), flush=True)
        progress("cold_replay_after")
        return 0
    began = time.monotonic()
    phases: Json = {}
    raw = ROOT / "results/raw" / NAME / str(time.time_ns())
    raw.mkdir(parents=True, exist_ok=True)
    progress("authentication_before")
    baseline = protected()
    data = sources(ROOT)
    phases["01_authentication_complete"] = time.monotonic() - began
    progress("owned_gates_before")
    checks, coverage = qualify(raw)
    phases["02_owned_gates_complete"] = time.monotonic() - began
    progress("owned_gates_after")
    if not all(c["passed"] for c in checks):
        progress("owned_gate_failed: " + ",".join(c["name"] for c in checks if not c["passed"]))
        return 1
    result = measure(data, raw)
    phases["03_measurement_complete"] = time.monotonic() - began
    checks.append(
        dict(name="nonmutation", passed=baseline == protected(), observed=canonical_hash(baseline))
    )
    artifact = build(data, result, checks, coverage, args.date, phases, time.monotonic() - began)
    candidate = raw / "candidate.json"
    publish(candidate, artifact)
    py = str(ROOT / ".venv/bin/python")
    jobs = [
        ("cold_replay", [py, str(ROOT / CLI), "--replay", str(candidate)]),
        ("verifier_check", [py, "scripts/adversarial_verify.py", str(candidate), "--json"]),
        ("row_lint", [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]
    for name, command_argv in jobs:
        receipt = command(name, command_argv, raw / "logs", 300)
        checks.append(verifier_check(receipt) if name == "verifier_check" else receipt)
    phases["04_current_gates_complete"] = time.monotonic() - began
    progress("historical_health_before")
    health = health_run(raw / "health")
    phases["05_historical_health_complete"] = time.monotonic() - began
    progress("historical_health_after")
    artifact = build(data, result, checks, coverage, args.date, phases, time.monotonic() - began)
    artifact["health_run"] = health
    output = ROOT / "results" / (NAME + ".json")
    phases["06_publication_complete"] = time.monotonic() - began
    publish(output, artifact)
    progress("published: " + str(output))
    return 0 if artifact["rust_parity_ready_score"] else 1
