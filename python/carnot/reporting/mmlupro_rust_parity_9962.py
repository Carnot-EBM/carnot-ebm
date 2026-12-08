"""REQ-MMLURUST-9962: safe native replay of frozen MMLU-Pro production heads.

Replay establishes numerical deployment parity, not target-domain validity.
Frozen calibration diagnostics require no evaluator annotation access.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import UTC, datetime
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any

from coverage import Coverage
import numpy as np

from carnot.reporting import tool_rust_parity_9924 as reference_scorer
from carnot.reporting import mmlupro_prospective_energy_9958 as producer
from carnot.reporting.summ_rust_parity_9898 import decision
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.mmlupro_admission_9957 import verifier_check
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9962_v840_mmlupro_rust_parity"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v840_mmlupro_rust_parity_9962.py"
RUST = "crates/carnot-core/src/bin/contrastive_energy_9962.rs"
SPEC = "openspec/capabilities/v840-mmlupro-rust-parity-9962/spec.md"
OWNED = ["python/carnot/reporting/mmlupro_rust_parity_9962.py", CLI]
CORE = producer.ARMS
METHODS = reference_scorer.METHODS
ALPHAS = reference_scorer.ALPHAS
ROLES = reference_scorer.ROLES
POLICY = "current_milestone_only_v1"
REQUIRED = reference_scorer.REQUIRED
PHASES = [
    "01_authentication",
    "02_owned_gates",
    "03_measurement",
    "04_artifact_gates",
    "05_health_run",
    "06_publication",
]
require, read, reference = (
    reference_scorer.require,
    reference_scorer.read,
    reference_scorer.reference,
)
accept = reference_scorer.accept
write_operands = reference_scorer.write_operands
unsafe_scan = reference_scorer.unsafe_scan
readiness = reference_scorer.readiness


def progress(message: str) -> None:
    """Flush execution boundaries so supervision can distinguish work from stalls."""
    print("[exp9962] " + message, flush=True)


def mark(clock: Json, phase: str, path: Path) -> None:
    """Append a closed monotonic span; earlier spans cannot be rewritten."""
    end = time.monotonic() - clock["began"]
    require(phase not in clock["phases"] and end >= clock["boundary"], "invalid phase sequence")
    span = dict(start_s=clock["boundary"], end_s=end, duration_s=end - clock["boundary"])
    with path.open("a") as stream:
        stream.write(json.dumps(dict(phase=phase, **span)) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    clock["phases"][phase] = span
    clock["boundary"] = end
    progress(phase + "_after")


def sources(root: Path) -> Json:
    """Authenticate public features and prediction seals without following vault links."""
    progress("source_authentication_before")
    refs = [reference(root / "results" / n) for n in PINS]
    require(all(r["sha256"] == PINS[Path(r["path"]).name] for r in refs), "upstream hash drift")
    admitted, frozen = [read(r) for r in refs]
    require(
        admitted["label_access_count"] == frozen["test300_label_access_count"] == 0
        and frozen["cal240_touched_before_pure_cert"] is False,
        "label seal drift",
    )
    links = [
        admitted["admitted_features_reference"],
        frozen["fitted_heads_reference"],
        frozen["full_prediction_reference"],
        frozen["prediction_seal_reference"],
    ]
    features, fitted, sealed, seal = [read(r) for r in links]
    require(
        seal["full_item_count"] == 900
        and seal["predictions_per_item"] == 21
        and seal["payload_sha256"] == canonical_hash(sealed["rows"])
        and seal["fitted_heads_reference"] == links[1]
        and seal["full_prediction_reference"] == links[2]
        and set(fitted["heads"]) == set(fitted["policies"]) == set(CORE),
        "prediction seal drift",
    )
    rows = deepcopy(features["rows"])
    for row in rows:
        row.update(
            cid=row["question_id"], static_role=row["role"], evidence_length_tertile=row["domain"]
        )
    producer.population(rows)
    for row, expected in zip(rows, sealed["rows"], strict=True):
        require(
            all(row[k] == expected[k] for k in ["item_id", "cid", "static_role"]), "alignment drift"
        )
        row["features"]["raw_energy"] = row["features"]["legacy_raw_energy"]
    policies = {}
    anchor = None
    for arm in [producer.PRIMARY, *[a for a in CORE if a != producer.PRIMARY]]:
        progress("numeric_calibration_operands_" + arm)
        policy = fitted["policies"][arm]
        residuals = residual_operands(rows, sealed["rows"], arm, policy["dscp"], anchor)
        if anchor is None:
            anchor = residuals
        policies[arm] = {
            **{m: policy["lane_a"][m]["targets"] for m in METHODS[:3]},
            **{m: policy[m]["targets"] for m in METHODS[3:]},
            "hgcrc": policy["hgcrc"]["groups"],
            "csa": [
                dict(threshold=t["threshold"], certified=t["crossed"])
                for t in policy["csa"]["grid"]
            ],
            "clift": [
                dict(
                    polarity=t["polarity"],
                    certified=t["chosen"] is not None,
                    threshold=(
                        t["polarity"] * t["chosen"]["threshold"]
                        if t["chosen"] is not None
                        else None
                    ),
                )
                for t in policy["clift"]["bank"]
            ],
            "dscp": {
                **{k: policy["dscp"][k] for k in ["center", "scale"]},
                "residuals": residuals,
                "score_grid": [r["arms"][arm]["probability"] for r in sealed["rows"][360:600]],
            },
        }
    progress("source_authentication_after")
    return dict(
        input=dict(
            heads=fitted["heads"],
            policies=policies,
            rows=[
                {k: r[k] for k in ["item_id", "static_role", "evidence_length_tertile", "features"]}
                for r in rows
            ],
        ),
        sealed=sealed["rows"],
        frozen=fitted,
        source_references=refs + links,
    )


def evaluate(data: Json) -> Json:
    """Independently score Python batches, then apply frozen numerical policies."""
    source = data["input"]
    output = [
        dict(item_id=r["item_id"], static_role=r["static_role"], arms={}) for r in source["rows"]
    ]
    x = reference_scorer.covariates(source["rows"])
    for arm in CORE:
        progress("python_scoring_" + arm)
        head, policy = source["heads"][arm], source["policies"][arm]
        raw = producer.raw_score(head, source["rows"])
        probabilities = producer.probability(head, source["rows"])
        z = (x - policy["dscp"]["center"]) / policy["dscp"]["scale"]
        for i, row in enumerate(source["rows"]):
            p = float(probabilities[i])
            output[i]["arms"][arm] = dict(
                probability=p,
                raw_score=float(raw[i]),
                decision=decision(p),
                selective_accept={m: {a: accept(policy[m][a], p) for a in ALPHAS} for m in METHODS},
                hgcrc_accept=accept(policy["hgcrc"][row["evidence_length_tertile"]], p),
                csa_accept=[accept(t, p) for t in policy["csa"]],
                clift_accept=[accept(t, t["polarity"] * p) for t in policy["clift"]],
                multialpha_accept={a: accept(policy["fst_cp"][a], p) for a in ALPHAS},
                dscp=reference_scorer.dscp(policy["dscp"], z, i, p),
            )
    return dict(rows=output)


PINS = {
    "experiment_9957_v840_mmlupro_admission.json": "sha256:50b24f2d4f81ee750e2c1cf9cce3eb6803b5bde54cba1c29b2baaa26377747c8",
    "experiment_9958_v840_mmlupro_prospective_energy.json": "sha256:5564f133af1104643b812570fc8d794255f317605d3e2d597dfe1dc0fb0a2c8c",
}


def compare(data: Json, python: Json, rust: Json) -> Json:
    """Compare independent scores and every deployed decision to upstream seals."""
    ids = [(r["item_id"], r["static_role"]) for r in data["input"]["rows"]]
    breakdown: Json = {}
    for output in [python, rust]:
        require(
            [(r["item_id"], r["static_role"]) for r in output["rows"]] == ids,
            "prediction order drift",
        )
        require(all(set(r["arms"]) == set(CORE) for r in output["rows"]), "head drift")
    for arm in CORE:
        splits = {}
        policy = data["frozen"]["policies"][arm]
        for role in ROLES:
            indices = [
                i for i, row in enumerate(data["input"]["rows"]) if row["static_role"] == role
            ]
            py = [python["rows"][i]["arms"][arm]["probability"] for i in indices]
            rs = [rust["rows"][i]["arms"][arm]["probability"] for i in indices]
            sealed = [data["sealed"][i]["arms"][arm]["probability"] for i in indices]
            diff = max(
                reference_scorer.numeric_diff(py, rs),
                reference_scorer.numeric_diff(py, sealed),
                reference_scorer.numeric_diff(rs, sealed),
            )
            require(math.isfinite(diff) and diff <= 1e-12, "probability drift")
            ds_max = 0.0
            for i in indices:
                expected = data["sealed"][i]["arms"][arm]
                for output in [python, rust]:
                    actual = output["rows"][i]["arms"][arm]
                    p = expected["probability"]
                    selected = {
                        m: {a: accept(data["input"]["policies"][arm][m][a], p) for a in ALPHAS}
                        for m in METHODS
                    }
                    require(
                        actual["decision"] == decision(p)
                        and actual["selective_accept"] == selected
                        and actual["selective_accept"]["fst_cp"] == expected["fst_cp_accept"]
                        and actual["hgcrc_accept"] == expected["hgcrc_accept"]
                        and actual["multialpha_accept"] == selected["fst_cp"]
                        and actual["clift_accept"]
                        == [
                            accept(t, t["polarity"] * p)
                            for t in data["input"]["policies"][arm]["clift"]
                        ]
                        and actual["csa_accept"]
                        == [
                            bool(t["crossed"] and p <= t["threshold"])
                            for t in policy["csa"]["grid"]
                        ],
                        "certification decision drift",
                    )
                    ds = actual["dscp"]
                    d = reference_scorer.numeric_diff(
                        ds["pvalues"], policy["dscp"]["label_candidate_pvalues"][i]
                    )
                    require(math.isfinite(d) and d <= 1e-12, "DS pvalue drift")
                    require(
                        math.isfinite(actual["raw_score"])
                        and abs(actual["raw_score"] - expected["raw_score"]) <= 1e-9,
                        "raw score drift",
                    )
                    ds_max = max(ds_max, d)
                    require(
                        ds["prediction_set"] == policy["dscp"]["prediction_sets"][i]
                        and math.isfinite(ds["effective_size"])
                        and abs(
                            ds["effective_size"] - policy["dscp"]["effective_calibration_sizes"][i]
                        )
                        <= 1e-9,
                        "DS decision drift",
                    )
            splits[role] = dict(
                item_count=len(indices),
                max_abs_prob_diff=diff,
                max_abs_dscp_pvalue_diff=ds_max,
                decision_agreement_rate=1.0,
            )
        breakdown[arm] = dict(
            splits=splits,
            max_abs_prob_diff=max(v["max_abs_prob_diff"] for v in splits.values()),
            decision_agreement_rate=1.0,
        )
    return dict(
        item_count=900,
        head_count=21,
        label_access_count=0,
        unsafe_block_count=0,
        max_abs_prob_diff_all_heads=max(v["max_abs_prob_diff"] for v in breakdown.values()),
        decision_agreement_rate=1.0,
        parity_breakdown=breakdown,
        rows=[dict(head=a, item_count=900, status="completed") for a in CORE],
        per_unit_rows=[
            dict(item_id=p["item_id"], static_role=p["static_role"], python=p, rust=r)
            for p, r in zip(python["rows"], rust["rows"], strict=True)
        ],
    )


def measure(data: Json, raw: Path) -> Json:
    """Exclude JSON input/output and process startup from descriptive scoring time."""
    write_operands(raw / "operands.json", data["input"])
    progress("python_batch_before")
    began = time.perf_counter()
    python = evaluate(data)
    python_ms = (time.perf_counter() - began) * 1000
    progress("python_batch_after")
    receipt = command(
        "rust_evaluation",
        [
            str(ROOT / "target/release/contrastive_energy_9962"),
            str(raw / "operands.json"),
            str(raw / "rust_predictions.json"),
        ],
        raw / "logs",
        120,
    )
    require(receipt["passed"], "Rust evaluation failed")
    rust_ms = float(Path(receipt["stderr_reference"]["path"]).read_text().strip().split("=")[-1])
    result = compare(data, python, json.loads((raw / "rust_predictions.json").read_bytes()))
    return dict(
        result,
        python_batch_ms=python_ms,
        rust_batch_ms=rust_ms,
        observed_speedup_ratio=python_ms / rust_ms,
        timing_scope="one CPU float64 batch; excludes operand IO and process startup; descriptive only",
        current_work_receipts=[
            dict(
                operation="f64_mmlupro_parity",
                model_loaded=False,
                generated_tokens=0,
                receipt=receipt,
            )
        ],
    )


def protected() -> Json:
    """Preserve frozen reference code and the operator-owned conductor."""
    return {
        p: sha256_file(ROOT / p)
        for p in [
            "crates/carnot-core/src/bin/contrastive_energy_9937.rs",
            "python/carnot/reporting/nlifever_rust_parity_9937.py",
            "scripts/experiments/experiment_9937_v838_nlifever_rust_parity.py",
            "scripts/research_conductor.py",
            "Cargo.toml",
            "crates/carnot-core/Cargo.toml",
        ]
    }


def build(
    data: Json,
    result: Json,
    checks: list[Json],
    coverage: Json,
    date: str,
    phases: Json,
    duration: float,
) -> Json:
    """Readiness uses complete owned checks and numerical parity, never timing."""
    score = int(
        readiness(checks, coverage)
        and result.get("item_count") == 900
        and result.get("head_count") == 21
        and result.get("label_access_count") == result.get("unsafe_block_count") == 0
        and math.isfinite(result.get("max_abs_prob_diff_all_heads", math.inf))
        and result["max_abs_prob_diff_all_heads"] <= 1e-12
        and result.get("decision_agreement_rate") == 1.0
    )
    verdict = "positive" if score else "disqualified"
    return dict(
        result,
        experiment_id=9962,
        task_id="exp9962-mmlupro-rust-parity",
        milestone="2026.12.840",
        run_date=date,
        duration_s=duration,
        gate_policy=POLICY,
        inference_substrate="no_model_load_v840_mmlupro_rust_parity",
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        target_model="not_applicable_no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        random_seed=9962,
        phase_timings_s=deepcopy(phases),
        phase_timing_basis="append-only disjoint closed monotonic spans since runner entry; no preparation clock or disk mtime; final span ends before atomic commit",
        runner_identity=dict(
            executable=sys.executable, pid=os.getpid(), cli=CLI, host=os.uname().nodename
        ),
        honest_verdict="complete_" + verdict + "_v840_mmlupro_rust_parity",
        verdict_class=verdict,
        mmlupro_rust_parity_ready_score=score,
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        health_run=dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
        ),
        methodology="Independent Python and zero-unsafe native Rust float64 replay of 900 admitted MMLU-Pro items and all 21 frozen heads. "
        "Apply Pure-CAL240 Primary-First FST-CP, evidence-length HG-CRC, DS-CP, frozen CSA crossing thresholds, "
        "e-Closure, SAFER, SCoRE, SCRC, CLIFT polarity bank and multi-alpha nesting. Numeric DS residuals are recovered from sealed TRAIN/CAL rank equations; "
        "TEST decisions never enter scorer operands. No evaluator annotation files are opened. "
        "CSA applies frozen certificates; no annotation-dependent e-process is refitted. "
        "Single batch CPU scoring timings are descriptive and never gate. No efficacy, exchangeability or target certificate claim.",
        source_references=data["source_references"],
        code_references=[reference(ROOT / p) for p in [*OWNED, TEST, RUST, SPEC, *protected()]],
    )


publish = reference_scorer.publish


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
                "contrastive_energy_9962",
                "--features",
                "serde_json/float_roundtrip",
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
    write_operands(raw / "operands.json", data["input"])
    for kind, executable, arguments in [
        (
            "main",
            executables[0],
            [str(raw / "operands.json"), str(raw / "predictions.json")],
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
    invalid = command(
        "rust_profile_invalid_usage",
        ["env", "LLVM_PROFILE_FILE=" + str(raw / "profile-invalid-%p.profraw"), executables[0]],
        raw,
        120,
    )
    invalid["passed"] = (
        not invalid["passed"] and not invalid["timed_out"] and invalid["exit_code"] != 0
    )
    invalid["expected_nonzero_exit"] = True
    receipts.append(invalid)
    require(invalid["passed"], "invalid CLI did not fail closed")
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
                "contrastive_energy_9962",
                "--features",
                "serde_json/float_roundtrip",
                "--",
                "-D",
                "warnings",
            ],
        ),
        (
            "cargo_test",
            [
                "cargo",
                "test",
                "-p",
                "carnot-core",
                "--bin",
                "contrastive_energy_9962",
                "--features",
                "serde_json/float_roundtrip",
            ],
        ),
        (
            "cargo_build",
            [
                "cargo",
                "build",
                "--release",
                "-p",
                "carnot-core",
                "--bin",
                "contrastive_energy_9962",
                "--features",
                "serde_json/float_roundtrip",
            ],
        ),
    ]
    checks = [command(name, argv, raw / "logs", 600) for name, argv in jobs]
    next(c for c in checks if c["name"] == "cargo_clippy")["scope"] = (
        "clippy-driver -D warnings on the owned binary; full cargo clippy library diagnostics are health only"
    )
    checks.append(unsafe_scan(ROOT / RUST))
    checks.append(rust_coverage(raw / "native_coverage"))
    checks.append(
        dict(
            name="ast_importer_check",
            passed=all(p in tests for p in consumers if p.startswith("tests/")),
            observed=consumers,
            inspection="Python AST import inspection",
        )
    )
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
    receipts = []
    for name, argv in [
        ("historical_workspace_fmt", ["cargo", "fmt", "--check"]),
        (
            "historical_library_clippy",
            [
                "cargo",
                "clippy",
                "--workspace",
                "--exclude",
                "carnot-python",
                "--",
                "-D",
                "warnings",
            ],
        ),
        ("historical_cargo_test", ["cargo", "test", "--workspace", "--exclude", "carnot-python"]),
    ]:
        receipts.append(command(name, argv, raw, 30))
    receipt = command(
        "repository_health",
        [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
        raw,
        120,
    )
    receipts.append(receipt)
    details = [
        line
        for checked in receipts
        for key in ["stdout_reference", "stderr_reference"]
        for line in Path(checked[key]["path"]).read_text(errors="replace").splitlines()
        if any(marker in line for marker in ["FAILED", "ERROR", "E   ", "error:", "Diff in"])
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


def replay(path: Path) -> Json:
    """Recompute science in a fresh native process and authenticate all retained bytes."""
    artifact = json.loads(path.read_bytes())
    checksum = artifact.pop("reproducibility_checksum")
    require(checksum == canonical_hash(artifact), "artifact checksum drift")
    for ref in artifact["code_references"] + artifact["source_references"]:
        require(sha256_file(Path(ref["path"])) == ref["sha256"], "replay evidence drift")
    data = sources(ROOT)
    with TemporaryDirectory(prefix="exp9962-cold-") as directory:
        fresh = measure(data, Path(directory))
    for key in [
        "item_count",
        "head_count",
        "label_access_count",
        "unsafe_block_count",
        "decision_agreement_rate",
        "parity_breakdown",
        "max_abs_prob_diff_all_heads",
        "rows",
        "per_unit_rows",
    ]:
        actual = read(artifact[key])["rows"] if key == "per_unit_rows" else artifact[key]
        require(actual == fresh[key], "replay scientific drift: " + key)
    expected = build(
        data,
        fresh,
        artifact["gate_check_summary"],
        artifact["owned_statement_coverage"],
        artifact["run_date"],
        artifact["phase_timings_s"],
        artifact["duration_s"],
    )
    for key in [
        "mmlupro_rust_parity_ready_score",
        "verdict_class",
        "honest_verdict",
        "milestone",
        "task_id",
        "experiment_id",
        "gate_policy",
        "MODEL_SPECS",
        "target_model",
    ]:
        require(
            type(artifact[key]) is type(expected[key]) and artifact[key] == expected[key],
            "replay identity/readiness drift: " + key,
        )
    return dict(passed=True, item_count=900, label_access_count=0)


def main(argv: list[str] | None = None) -> int:
    """Start time at entry, qualify owned work, then record health and publish."""
    clock: Json = dict(began=time.monotonic(), boundary=0.0, phases={})
    started_at = datetime.now(UTC).isoformat()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261208")
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        progress("cold_replay_before")
        print(json.dumps(replay(args.replay)), flush=True)
        progress("cold_replay_after")
        return 0
    raw = ROOT / "results/raw" / NAME / str(time.time_ns())
    raw.mkdir(parents=True, exist_ok=True)
    event_path = raw / "phase_events.jsonl"
    progress("01_authentication_before")
    baseline = protected()
    data = sources(ROOT)
    mark(clock, PHASES[0], event_path)
    progress("02_owned_gates_before")
    checks, coverage = qualify(raw)
    mark(clock, PHASES[1], event_path)
    if not all(c["passed"] for c in checks):
        progress("owned_gate_failed: " + ",".join(c["name"] for c in checks if not c["passed"]))
        return 1
    progress("03_measurement_before")
    result = measure(data, raw)
    mark(clock, PHASES[2], event_path)
    require(clock["boundary"] <= 3300, "measurement safety deadline exceeded")
    checks.append(
        dict(name="nonmutation", passed=baseline == protected(), observed=canonical_hash(baseline))
    )
    candidate = raw / "candidate.json"
    py = str(ROOT / ".venv/bin/python")
    progress("04_artifact_gates_before")
    for stage in ["preflight", "qualified"]:
        artifact = build(
            data, result, checks, coverage, args.date, clock["phases"], clock["boundary"]
        )
        artifact["work_directory"] = str(raw)
        publish(candidate, artifact)
        jobs = [
            (
                "cold_replay",
                ["env", "--unset=PYTHONPATH", py, str(ROOT / CLI), "--replay", str(candidate)],
            ),
            ("verifier_check", [py, "scripts/adversarial_verify.py", str(candidate), "--json"]),
            (
                "row_lint",
                [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
            ),
        ]
        current = []
        for name, arguments in jobs:
            receipt = command(name, arguments, raw / "logs" / stage, 300)
            current.append(verifier_check(receipt) if name == "verifier_check" else receipt)
        checks[:] = [
            c for c in checks if c["name"] not in {"cold_replay", "verifier_check", "row_lint"}
        ] + current
    mark(clock, PHASES[3], event_path)
    progress("05_health_run_before")
    health = health_run(raw / "health")
    mark(clock, PHASES[4], event_path)
    progress("06_publication_before")
    artifact = build(data, result, checks, coverage, args.date, clock["phases"], clock["boundary"])
    artifact.update(
        health_run=health,
        work_directory=str(raw),
        task_started_at=started_at,
        task_started_monotonic_ns=round(clock["began"] * 1e9),
    )
    mark(clock, PHASES[5], event_path)
    require(clock["boundary"] <= 4800, "process safety deadline exceeded")
    artifact.update(
        phase_timings_s=deepcopy(clock["phases"]),
        duration_s=clock["boundary"],
        phase_events_reference=reference(event_path),
        task_ended_at=datetime.now(UTC).isoformat(),
        task_ended_monotonic_ns=round((clock["began"] + clock["boundary"]) * 1e9),
    )
    publish(ROOT / "results" / (NAME + ".json"), artifact)
    progress(
        "published verdict="
        + artifact["verdict_class"]
        + " probability_diff="
        + str(artifact["max_abs_prob_diff_all_heads"])
        + " owned_coverage="
        + str(coverage["percent_covered"])
    )
    return 0 if artifact["mmlupro_rust_parity_ready_score"] else 1


def residual_operands(
    rows: list[Json], sealed: list[Json], arm: str, policy: Json, anchor: list[float] | None = None
) -> list[float]:
    """Recover omitted numeric CAL residuals from sealed TRAIN/CAL rank equations.

    This inverts retained calibration diagnostics, never annotation records.
    TEST scores and ranks do not participate in reconstruction.
    """
    x = reference_scorer.covariates(rows[:600])
    z = (x - policy["center"]) / policy["scale"]
    weights = np.exp(-0.5 * np.minimum(np.mean((z[:, None] - z[None, 360:600]) ** 2, axis=2), 1400))
    weights[np.arange(360, 600), np.arange(240)] = 0.0
    p = np.asarray([r["arms"][arm]["probability"] for r in sealed[:600]])
    low, high = np.minimum(p[360:], 1 - p[360:]), np.maximum(p[360:], 1 - p[360:])
    scores = np.stack([p, 1 - p], axis=1)
    lower = low[None, None, :] >= scores[:, :, None]
    delta = (high[None, None, :] >= scores[:, :, None]).astype(float) - lower
    matrix = (weights[:, None, :] * delta).reshape(-1, 240)
    rhs = (
        np.asarray(policy["label_candidate_pvalues"][:600]) * (1 + weights.sum(1)[:, None])
        - 1
        - (weights[:, None, :] * lower).sum(2)
    ).ravel()
    solution, _, rank, _ = np.linalg.lstsq(matrix, rhs, rcond=None)
    require(anchor is not None or rank == 240, "unidentified CAL residual system")
    masses = np.rint(solution)
    if anchor is not None:
        q = np.asarray([r["arms"][producer.PRIMARY]["probability"] for r in sealed[360:600]])
        values = np.where(np.asarray(anchor) == q, p[360:], 1 - p[360:])
        masses = (values == high).astype(float)
    require(
        bool(np.isin(masses, [0, 1]).all() and np.max(np.abs(matrix @ masses - rhs)) <= 1e-10),
        "DS numeric residual reconstruction drift",
    )
    return list(np.where(masses > 0, high, low).tolist())
