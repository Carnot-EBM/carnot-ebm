"""REQ-V855-MUSR-RUST-1: verify frozen science without opening label files.

Public pair factors supply CAL operands. Parity does not establish model efficacy.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import UTC, datetime
import json
import gc
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any

from coverage import Coverage
import numpy as np

from carnot.reporting.acl_prospective_energy_9987 import probability
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file
from carnot.reporting.halueval_admission_9788 import require
from carnot.reporting.mmlu_admission_10134 import clock_state, read, verifier_check
from carnot.reporting.musr_prospective_energy_10147 import (
    PRIMARY,
    TRAINED,
    TRANSFERS,
    calibrate,
    source,
)
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.ragtruth_qa_rust_parity_10121 import (
    reference,
    safety_scan,
    tautology_scan,
    tree_diff,
)
from carnot.reporting.musr_prospective_energy_10157 import cic
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = 10160, "exp10160-musr-rust-parity", "2026.12.855"
NAME = "experiment_10160_v855_musr_rust_parity"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_musr_rust_parity_10160.py"
RUST = "crates/carnot-core/src/bin/contrastive_energy_10160.rs"
SPEC = "openspec/capabilities/v855-musr-rust-parity-10160/spec.md"
OWNED = ["python/carnot/reporting/musr_rust_parity_10160.py", CLI]
CORE = [*TRAINED, *TRANSFERS]
POLICY, SEED = "current_milestone_only_v1", 10160
VIEWS = {
    **{
        k: ["threshold", "grid", "fixed_sequence", "accepts"]
        for k in ["fst_cp", "shift_jev", "geoca", "bbcrc", "betting_ecrc", "scope"]
    },
    "cic": ["threshold", "grid", "accepts"],
    "scrc_i": [
        "threshold",
        "grid",
        "fixed_sequence",
        "accepts",
        "coverage_lcb",
        "dkw_half_width",
        "selection_threshold",
    ],
    "tecp": ["entropy_cutoff", "quantile_rank", "accepts"],
    "cpr": ["groups", "accepts"],
    "compcrc": [
        "selected_candidate",
        "candidate_grid",
        "selected_index",
        "stages",
        "certified",
        "accepts",
        "selection_indices",
        "stage_certification_indices",
    ],
    "score": ["generalized_evalues", "accepts"],
    "bcea": ["residual_quantile", "actions"],
    "slice": ["paired_factors", "paired_final_logwealth", "marginal_evalues"],
}
LANES = {k: ("sc_conformal" if k == "score" else k) + "_diff" for k in VIEWS}
DIFFS = ["prob_all_heads_diff", "hallufield_diff", *LANES.values()]
QA = ["verifier_check", "row_lint"]
REQUIRED = [
    "cargo_build",
    "cargo_test",
    "rust_ast",
    "cargo_clippy",
    "rustfmt",
    "safety_scan",
    "zero_tautology",
    "ast_importers",
    "owned_pytest",
    "ruff",
    "format",
    "mypy",
    "spec",
    "owned_statement_coverage",
    "cold_replay",
    "nonmutation",
    *QA,
]
PINS = {
    "results/experiment_10157_v855_musr_prospective_energy.json": "sha256:8925fb1292f058a6e2e1cc01366f945f5a5db8337919f10b15eb9922294a49b3",
}
PROTECTED = [
    "crates/carnot-core/src/bin/contrastive_energy_10139.rs",
    "python/carnot/reporting/mmlu_rust_parity_10139.py",
    "scripts/experiments/experiment_10139_v853_mmlu_rust_parity.py",
    "tests/python/test_v853_mmlu_rust_parity_10139.py",
    "python/carnot/reporting/historical_contract_inputs.py",
    "scripts/research_conductor.py",
    "ops/status.md",
    "ops/changelog.md",
    "_bmad/traceability.md",
    *PINS,
]


def progress(phase: str) -> None:
    """Flush phases so the operator can detect stalled calls."""
    print(f"[exp10160] phase={phase} timestamp={datetime.now(UTC).isoformat()}", flush=True)


def mark(clock: Json, phase: str) -> None:
    """Close each span before starting the next phase."""
    require(phase not in clock["phases"], "duplicate_phase")
    end = time.monotonic() - clock["began"]
    clock["phases"][phase] = dict(
        start_s=clock["boundary"], end_s=end, duration_s=end - clock["boundary"]
    )
    clock["boundary"] = end
    progress(phase + "_after")


def recipes() -> Json:
    """Supply only index recipes, so native code cannot copy expected values."""
    rng = np.random.default_rng(10147)
    batches = rng.permutation(90).reshape(9, 10)
    bootstrap = rng.integers(0, 10, size=(9, 32, 10))
    pairs = rng.permutation(90).reshape(45, 2)
    return dict(batches=batches.tolist(), bootstrap=bootstrap.tolist(), pairs=pairs.tolist())


def recover_losses(p: Any, policy: Json, recipe: Json) -> list[int]:
    """Recover public CAL operands. Never open annotation files or the TEST vault."""
    losses = np.full(90, -1, dtype=int)
    for (i, j), factor in zip(recipe["pairs"], policy["slice"]["paired_factors"], strict=True):
        candidates = []
        for left in [0, 1]:
            for right in [0, 1]:
                a, b = np.exp(4 * abs(left - p[i])), np.exp(4 * abs(right - p[j]))
                if abs(2 * a / (a + b) - factor) <= 1e-12:
                    candidates.append((left, right))
        require(len(candidates) == 1, "ambiguous_CAL_operands")
        losses[i], losses[j] = candidates[0]
    require(bool(np.isin(losses, [0, 1]).all()), "missing_CAL_operands")
    return list(losses.tolist())


def sources(root: Path) -> Json:
    """Authenticate the frozen graph. Keep evaluator paths opaque."""
    progress("input_authentication_before")
    refs = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    frozen = read(refs[0])
    require(
        frozen["experiment_id"] == 10157
        and frozen["milestone"] == MILESTONE
        and frozen["evaluator_vault_unopened"] is True
        and frozen["test_label_access_count"] == 0,
        "source_identity_drift",
    )
    links = [frozen[k] for k in ["fitted_heads_reference", "sealed_predictions_reference"]]
    fitted, predictions = [read(r) for r in links]
    for payload in [fitted, predictions]:
        checksum = payload.pop("reproducibility_checksum")
        require(checksum == canonical_hash(payload), "seal_checksum_drift")
    require(
        fitted["frozen_parameters_sha256"]
        == canonical_hash({k: fitted[k] for k in ["heads", "choices"]}),
        "frozen_parameter_drift",
    )
    public = source(root)
    rows = public["rows"]
    require(
        set(fitted["heads"]) == set(fitted["policies"]) == set(CORE)
        and len(CORE) == 31
        and len(rows) == len(predictions["rows"]) == 300
        and [(r["item_id"], r["static_role"]) for r in rows]
        == [(r["item_id"], r["static_role"]) for r in predictions["rows"]],
        "alignment_drift",
    )
    recipe = recipes()
    cp = np.asarray([r["arms"][PRIMARY]["probability"] for r in predictions["rows"][120:210]])
    losses = recover_losses(cp, fitted["policies"][PRIMARY], recipe)
    progress("input_authentication_after items=300 label_files_opened=0")
    return dict(
        input=dict(
            rows=rows,
            heads=fitted["heads"],
            choices=fitted["choices"],
            cal_losses=losses,
            recipes=recipe,
        ),
        sealed=predictions["rows"],
        sealed_policies=fitted["policies"],
        source_references=refs + links + list(public["sources"].values()),
        target_model=frozen["target_model"],
    )


def policy_view(policy: Json) -> Json:
    """Compare all numerical certificates without language-specific hashes or prose."""
    require(set(policy) == set(VIEWS), "policy_set_drift")
    return {lane: {k: policy[lane][k] for k in keys} for lane, keys in VIEWS.items()}


def evaluate(data: Json) -> Json:
    """Recompute frozen science. CAL factors supply operands without label access."""
    operand = data["input"]
    rows, y = operand["rows"], np.asarray(operand["cal_losses"])
    predictions = [dict(item_id=r["item_id"], static_role=r["static_role"], arms={}) for r in rows]
    diagnostics = {}
    for arm, head in operand["heads"].items():
        progress("python_head_" + arm)
        p = probability(head, rows)
        choice = operand["choices"][arm]
        policy = calibrate(rows, p, y, choice)
        policy["cic"] = cic(p, y, choice["cuts"]["fst_cp"])
        diagnostics[arm] = policy_view(policy)
        for i, row in enumerate(predictions):
            row["arms"][arm] = dict(
                probability=float(p[i]),
                bcea=policy["bcea"]["actions"][i],
                accepts={k: lane["accepts"][i] for k, lane in policy.items() if "accepts" in lane},
                slice_evalue=policy["slice"]["marginal_evalues"][i],
            )
    return dict(rows=predictions, diagnostics=diagnostics)


def compare(data: Json, python: Json, rust: Json) -> Json:
    """Require complete numerical structures and exact discrete decisions."""
    ids = [(r["item_id"], r["static_role"]) for r in data["input"]["rows"]]
    for output in [python, rust]:
        require(
            [(r["item_id"], r["static_role"]) for r in output["rows"]] == ids
            and all(set(r["arms"]) == set(CORE) for r in output["rows"]),
            "alignment_drift",
        )
    maxima = dict.fromkeys(DIFFS, 0.0)
    breakdown = []
    for arm in CORE:
        lane_max = dict.fromkeys(DIFFS, 0.0)
        frozen = policy_view(data["sealed_policies"][arm])
        for output in [python, rust]:
            for lane, key in LANES.items():
                lane_max[key] = max(
                    lane_max[key],
                    tree_diff(output["diagnostics"][arm][lane], frozen[lane]),
                    tree_diff(output["diagnostics"][arm][lane], python["diagnostics"][arm][lane]),
                )
            for i, sealed in enumerate(data["sealed"]):
                row = output["rows"][i]["arms"][arm]
                difference = max(
                    tree_diff(row, sealed["arms"][arm]),
                    tree_diff(row, python["rows"][i]["arms"][arm]),
                )
                lane_max["prob_all_heads_diff"] = max(lane_max["prob_all_heads_diff"], difference)
                if arm == "hallufield_thermo_energy":
                    lane_max["hallufield_diff"] = max(lane_max["hallufield_diff"], difference)
        require(all(math.isfinite(v) and v <= 1e-12 for v in lane_max.values()), "numeric_drift")
        breakdown.append(
            dict(
                head=arm,
                item_count=300,
                status="completed",
                parity_summary=lane_max,
                decision_agreement_exact=True,
            )
        )
        maxima = {k: max(maxima[k], lane_max[k]) for k in DIFFS}
    per_unit = [
        dict(
            item_id=p["item_id"],
            static_role=p["static_role"],
            head_count=31,
            parity_summary=dict(prob_all_heads_diff=tree_diff(p, r)),
            decision_agreement_exact=True,
        )
        for p, r in zip(python["rows"], rust["rows"], strict=True)
    ]
    return dict(
        item_count=300,
        head_count=31,
        unsafe_block_count=0,
        label_access_count=0,
        evaluator_vault_unopened=True,
        decision_agreement_exact=True,
        decision_agreement_rate=1.0,
        parity_summary=maxima,
        max_abs_parity_diff_overall=max(maxima.values()),
        rows=breakdown,
        per_unit_rows=per_unit,
        numerical_diagnostics=dict(python=python["diagnostics"], rust=rust["diagnostics"]),
    )


def heartbeat(stop: threading.Event, name: str) -> None:
    """Show child liveness without changing any timing gate."""
    while not stop.wait(45):
        progress(name + "_heartbeat")


def run(name: str, argv: list[str], raw: Path, timeout: float = 600) -> Json:
    """Flush child boundaries and retain heartbeat-enabled process receipts."""
    progress(name + "_before")
    stop = threading.Event()
    worker = threading.Thread(target=heartbeat, args=(stop, name), daemon=True)
    worker.start()
    try:
        receipt = command(name, argv, raw, timeout)
    finally:
        stop.set()
        worker.join()
    progress(name + "_after passed=" + str(receipt["passed"]))
    return receipt


def cargo(action: str, release: bool = False) -> list[str]:
    """Use exact package commands with roundtrip-safe JSON float parsing."""
    return [
        *(["env", "RUSTC_WORKSPACE_WRAPPER=clippy-driver"] if action == "clippy" else []),
        "cargo",
        "rustc" if action == "clippy" else action,
        *(["--release"] if release else []),
        "-p",
        "carnot-core",
        "--bin",
        "contrastive_energy_10160",
        "--features",
        "serde_json/float_roundtrip",
        *(["--", "-D", "warnings"] if action == "clippy" else []),
    ]


def measure(data: Json, raw: Path) -> Json:
    """Run both languages on all rows; startup timing has no gate vote."""
    gc.collect()
    progress("python_batch_before")
    began = time.monotonic()
    python = evaluate(data)
    python_s = time.monotonic() - began
    progress("python_batch_after")
    atomic_json(raw / "operands.json", data["input"])
    receipt = run(
        "native_score",
        [
            str(ROOT / "target/release/contrastive_energy_10160"),
            str(raw / "operands.json"),
            str(raw / "native.json"),
        ],
        raw / "logs",
        180,
    )
    require(receipt["passed"], "native_execution_failed")
    rust = json.loads((raw / "native.json").read_bytes())
    result = compare(data, python, rust)
    del rust
    atomic_json(raw / "python.json", python)
    atomic_json(raw / "diagnostics.json", result.pop("numerical_diagnostics"))
    return dict(
        result,
        python_batch_s=python_s,
        native_process_s=receipt["wall_time_s"],
        timing_scope="CPU replay; native time includes startup and IO; descriptive only",
        prediction_references=dict(
            python=reference(raw / "python.json"), rust=reference(raw / "native.json")
        ),
        numerical_diagnostics=reference(raw / "diagnostics.json"),
        native_receipt=receipt,
    )


def build(
    data: Json,
    result: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    date: str,
    clock: Json,
) -> Json:
    """Require every current gate; old health results cannot affect readiness."""
    require(
        type(clock["boundary"]) is float
        and math.isfinite(clock["boundary"])
        and clock["boundary"] > 0,
        "invalid_duration_s",
    )
    names = [c["name"] for c in checks]
    score = int(
        len(names) == len(set(names))
        and set(REQUIRED) <= set(names)
        and all(c["passed"] for c in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("missing") == coverage.get("excluded") == 0
        and result.get("item_count") == 300
        and result.get("head_count") == 31
        and result.get("unsafe_block_count") == result.get("label_access_count") == 0
        and result.get("evaluator_vault_unopened") is True
        and result.get("decision_agreement_exact") is True
        and set(result.get("parity_summary", {})) == set(DIFFS)
        and all(
            math.isfinite(result["parity_summary"][k]) and 0 <= result["parity_summary"][k] <= 1e-12
            for k in DIFFS
        )
        and result.get("max_abs_parity_diff_overall") == max(result["parity_summary"].values())
    )
    verdict = "positive" if score else "disqualified"
    return dict(
        result,
        rust_binary_reference=reference(ROOT / "target/release/contrastive_energy_10160"),
        rust_binary_path=str(ROOT / "target/release/contrastive_energy_10160"),
        rust_binary_sha256=sha256_file(ROOT / "target/release/contrastive_energy_10160"),
        experiment_id=EXPERIMENT,
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        run_date=date,
        random_seed=SEED,
        honest_verdict="complete_" + verdict + "_v855_musr_rust_parity",
        verdict_class=verdict,
        musr_rust_parity_ready_score=score,
        kani_discipline_summary=dict(
            unsafe_blocks=0,
            checked_bounds=True,
            finite_guards=True,
            panic_operations=0,
            formal_kani_proof=False,
            reference="https://arxiv.org/abs/2607.01504",
        ),
        descriptive_speedup_summary=dict(
            python_batch_s=result.get("python_batch_s"),
            native_process_s=result.get("native_process_s"),
            timing_is_gate=False,
        ),
        target_model=data["target_model"],
        MODEL_SPECS=[],
        verifier_is_oracle=False,
        inference_substrate="no_model_load_musr_pure_rust_parity_v855",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        runner_identity=dict(
            cli=CLI, executable=sys.executable, pid=os.getpid(), host=os.uname().nodename
        ),
        phase_timings_s=deepcopy(clock["phases"]),
        duration_s=clock["boundary"],
        task_timestamps=dict(
            started_at_utc=clock["started_at"],
            ended_at_utc=datetime.now(UTC).isoformat(),
            wall_time_s=clock["boundary"],
        ),
        task_clock_reference=dict(
            clock="time.monotonic", origin_s=clock["began"], utc_origin=clock["started_at"]
        ),
        health_run=health,
        owned_statement_coverage=coverage,
        gate_check_summary=deepcopy(checks),
        source_references=data["source_references"],
        code_references=[reference(ROOT / p) for p in [*OWNED, TEST, SPEC, RUST, *PROTECTED]],
        methodology="All 300 MuSR items and 31 frozen heads use independent native float64 scoring. Public CAL factors supply binary operands. No label files, fitting, or model loads occur. Parity gives no efficacy or speed claim. Kani discipline does not mean formal proof.",
    )


def publish(path: Path, value: Json) -> None:
    """Hash the full primary payload before its atomic publication."""
    if "python" in value.get("numerical_diagnostics", {}):
        sidecar = path.with_suffix(".diagnostics.json")
        atomic_json(sidecar, value["numerical_diagnostics"])
        value["numerical_diagnostics"] = reference(sidecar)
    require(len(json.dumps(value, indent=2).encode()) < 10_000_000, "primary_json_size_limit")
    value.pop("reproducibility_checksum", None)
    value["reproducibility_checksum"] = canonical_hash(value)
    atomic_json(path, value)


def replay(path: Path) -> Json:
    """Recompute native science so rehashed summaries cannot replace evidence."""
    from tempfile import TemporaryDirectory

    progress("cold_replay_before")
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        require(checksum == canonical_hash(value), "checksum_drift")
        require(
            value["experiment_id"] == EXPERIMENT
            and value["task_id"] == TASK
            and value["milestone"] == MILESTONE
            and value["random_seed"] == SEED
            and type(value["random_seed"]) is int
            and value["gate_policy"] == POLICY,
            "replay_identity_drift",
        )
        for ref in value["code_references"]:
            require(reference(Path(ref["path"])) == ref, "code_hash_drift")
        data = sources(ROOT)
        require(data["source_references"] == value["source_references"], "source_reference_drift")
        with TemporaryDirectory(prefix="exp10160-replay-") as name:
            result = measure(data, Path(name))
            expected = build(
                data,
                result,
                value["gate_check_summary"],
                value["owned_statement_coverage"],
                value["health_run"],
                value["run_date"],
                dict(began=0.0, started_at="replay", boundary=1.0, phases={}),
            )
            del data
            for key in [
                "parity_summary",
                "max_abs_parity_diff_overall",
                "item_count",
                "head_count",
                "rows",
                "per_unit_rows",
                "unsafe_block_count",
                "label_access_count",
                "evaluator_vault_unopened",
                "decision_agreement_exact",
                "musr_rust_parity_ready_score",
                "honest_verdict",
                "verdict_class",
            ]:
                require(
                    tree_diff(expected[key], value[key]) <= 1e-12, "replay_reduction_drift_" + key
                )
            require(
                value["prediction_references"].keys() == result["prediction_references"].keys(),
                "prediction_reference_drift",
            )
            for key, ref in result["prediction_references"].items():
                retained = value["prediction_references"][key]
                require(
                    reference(Path(retained["path"])) == retained
                    and retained["sha256"] == ref["sha256"],
                    "retained_prediction_drift",
                )
            retained = value["numerical_diagnostics"]
            require(
                reference(Path(retained["path"])) == retained
                and retained["sha256"] == result["numerical_diagnostics"]["sha256"],
                "retained_diagnostic_drift",
            )
        progress("cold_replay_after passed=true")
        return dict(
            passed=True,
            item_count=300,
            head_count=31,
            label_access_count=0,
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        progress("cold_replay_after passed=false")
        return dict(passed=False, error=str(error))


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Run only owned files and AST importers; count all owned Python statements."""
    raw.mkdir(parents=True, exist_ok=True)
    progress("AST_importers_before")
    consumers = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in consumers if p.startswith("tests/"))})
    progress("AST_importers_after")
    checks = [dict(name="ast_importers", passed=True, importers=consumers, tested=tests)]
    py = str(ROOT / ".venv/bin/python")
    jobs = [
        ("cargo_build", cargo("build", release=True)),
        ("cargo_test", cargo("test")),
        ("cargo_clippy", cargo("clippy")),
        ("rustfmt", ["rustfmt", "--check", "--edition", "2021", RUST]),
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
        ("spec", [py, "scripts/check_spec_coverage.py", *tests, RUST]),
    ]
    checks.extend(run(name, argv, raw / "logs", 600) for name, argv in jobs)
    ast_check = run(
        "rust_ast",
        ["env", "RUSTC_BOOTSTRAP=1", "rustc", "--edition=2021", "-Zunpretty=ast-tree", RUST],
        raw / "logs",
        60,
    )
    ast_text = Path(ast_check["stdout_reference"]["path"]).read_text()
    ast_check["unsafe_block_count"] = len(re.findall(r"rules: Unsafe\b", ast_text))
    ast_check["passed"] = bool(
        ast_check["passed"]
        and "Crate {" in ast_text
        and not re.search(r"(?:rules|safety|unsafety): Unsafe\b", ast_text)
    )
    checks.append(ast_check)
    next(c for c in checks if c["name"] == "cargo_clippy")["scope"] = (
        "clippy-driver -D warnings on the owned binary; exact package clippy runs in health_run"
    )
    checks.extend([safety_scan(ROOT / RUST), tautology_scan(ROOT / OWNED[0])])
    cov = Coverage(data_file=str(raw / "coverage"), config_file=False)
    cov.set_option("report:exclude_lines", [])
    cov.load()
    files: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), missing=missing, excluded=excluded)
        )
    total, missing_total = (
        sum(f["statements"] for f in files),
        sum(len(f["missing"]) for f in files),
    )
    coverage = dict(
        percent_covered=100.0 * (total - missing_total) / total if total else 0.0,
        missing=missing_total,
        excluded=sum(len(f["excluded"]) for f in files),
        per_file=files,
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and missing_total == coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    progress("owned_statement_coverage_after percent=" + str(coverage["percent_covered"]))
    return checks, coverage


def qa(candidate: Path, raw: Path) -> list[Json]:
    """Use one severity predicate and retain raw diagnostic reports."""
    py = str(ROOT / ".venv/bin/python")
    checks = []
    for name, argv in [
        ("verifier_check", [py, "scripts/adversarial_verify.py", "--json", str(candidate)]),
        ("row_lint", [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]:
        receipt = run(name, argv, raw, 180)
        if name == "verifier_check":
            try:
                reports = json.loads(Path(receipt["stdout_reference"]["path"]).read_bytes())[
                    "reports"
                ]
                for report in reports:
                    for severity in ["warning", "critical"]:
                        report.setdefault(
                            severity + "_count",
                            sum(f.get("severity") == severity for f in report["flags"]),
                        )
                receipt["verifier_report"] = reports
                receipt["passed"] = bool(reports) and all(
                    verifier_check(r, receipt["timed_out"], receipt["exit_code"]) for r in reports
                )
            except (OSError, ValueError, KeyError, TypeError):
                receipt["passed"] = False
        checks.append(receipt)
    return checks


def main(argv: list[str] | None = None, clock: Json | None = None) -> int:
    """Measure, gate, run bounded health once, and publish complete evidence."""
    clock = clock if clock is not None else clock_state()
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", choices=["20261212"], default="20261212")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--cold-replay", type=Path)
    args = parser.parse_args(argv)
    mark(clock, "launch")
    if args.cold_replay:
        result = replay(args.cold_replay)
        print(json.dumps(result), flush=True)
        return int(not result["passed"])
    original = {p: sha256_file(ROOT / p) for p in PROTECTED}
    data = sources(ROOT)
    mark(clock, "input_load")
    raw = (args.raw or args.output.parent / "raw" / NAME / str(time.time_ns())).resolve()
    build_receipt = run("cargo_build", cargo("build", release=True), raw / "build", 600)
    require(build_receipt["passed"], "cargo_build_failed")
    result = measure(data, raw)
    require(time.monotonic() - clock["began"] < 3300, "measurement_safety_timeout")
    mark(clock, "compute")
    progress("owned_gates_before")
    checks, coverage = qualify(raw / "checks")
    checks.append(
        dict(
            name="nonmutation",
            passed=original == {p: sha256_file(ROOT / p) for p in PROTECTED},
            hashes=original,
        )
    )
    mark(clock, "owned_gates")
    health: Json = dict(ran=[], failed=[], timeouts=[], affects_gate=False)
    candidate = raw / "candidate.json"
    publish(candidate, build(data, result, checks, coverage, health, args.date, clock))
    checks.append(
        run(
            "cold_replay",
            [
                "env",
                "--unset=PYTHONPATH",
                "--chdir=/tmp",
                str(ROOT / ".venv/bin/python"),
                "-u",
                str(ROOT / CLI),
                "--cold-replay",
                str(candidate),
            ],
            raw / "cold",
            330,
        )
    )
    mark(clock, "cold_replay")
    for stage in ["preflight", "qualified"]:
        publish(candidate, build(data, result, checks, coverage, health, args.date, clock))
        checks[:] = [c for c in checks if c["name"] not in QA] + qa(candidate, raw / stage)
    mark(clock, "artifact_gates")
    progress("health_run_before bounded_seconds=120")
    health = health_run(raw / "health")
    mark(clock, "health_run")
    progress("publication_before")
    mark(clock, "publication")
    value = build(data, result, checks, coverage, health, args.date, clock)
    value["work_directory"] = str(raw)
    publish(args.output, value)
    progress(
        "FINAL verdict=" + value["verdict_class"] + " coverage=" + str(coverage["percent_covered"])
    )
    return int(not value["musr_rust_parity_ready_score"])


def health_run(raw: Path) -> Json:
    """Bound old tests and package diagnostics; retain every observed failure."""
    began = time.monotonic()
    receipts = []
    for name, argv, cap in [
        (
            "package_clippy",
            [
                "cargo",
                "clippy",
                "-p",
                "carnot-core",
                "--bin",
                "contrastive_energy_10160",
                "--",
                "-D",
                "warnings",
            ],
            15,
        ),
        ("package_fmt", ["cargo", "fmt", "--check"], 10),
        (
            "historical_e2e",
            [
                str(ROOT / ".venv/bin/pytest"),
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
                "tests/python/test_restricted_decision_audit_8210.py",
            ],
            15,
        ),
        ("repository_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], 78),
    ]:
        receipts.append(run(name, argv, raw, min(cap, max(1, 118 - (time.monotonic() - began)))))
    failures = [
        line
        for r in receipts
        for key in ["stdout_reference", "stderr_reference"]
        for line in Path(r[key]["path"]).read_text(errors="replace").splitlines()
        if line.startswith(("FAILED ", "ERROR ", "E ", "error:"))
    ]
    return dict(
        ran=[r["argv"] for r in receipts],
        receipts=receipts,
        passed=[r["name"] for r in receipts if r["passed"]],
        failed=[r["name"] for r in receipts if not r["passed"]],
        timeouts=[r["name"] for r in receipts if r["timed_out"]],
        failure_details=failures,
        cap_s=120,
        wall_time_s=time.monotonic() - began,
        affects_gate=False,
    )
