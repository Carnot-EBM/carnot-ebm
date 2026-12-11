"""REQ-V849-AI2SCIENCE-RUST-1: compare independent Rust and Python science.

Public CAL pair diagnostics supply numerical loss operands. No annotation file
is needed. Deployment parity does not establish efficacy or hardware speedup.
"""

from __future__ import annotations

import argparse
import ast
from copy import deepcopy
from datetime import UTC, datetime
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

from coverage import Coverage
import numpy as np
from pygments import lex
from pygments.lexers import RustLexer
from pygments.token import Comment, String

from carnot.reporting.acl_prospective_energy_9987 import probability, raw_score
from carnot.reporting.ai2science_admission_10068 import clock_state, read, verifier_check
from carnot.reporting.ai2science_prospective_energy_10069 import (
    ARMS,
    PRIMARY,
    bcea_actions,
    calibrate,
    population,
)
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file
from carnot.reporting.halueval_admission_9788 import require
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = 10079, "exp10079-ai2science-rust-parity-closure", "2026.12.849"
NAME = "experiment_10079_v849_ai2science_rust_parity_closure"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v849_ai2science_rust_parity_closure_10079.py"
RUST = "crates/carnot-core/src/bin/contrastive_energy_10079.rs"
SPEC = "openspec/capabilities/v849-ai2science-rust-parity-closure-10079/spec.md"
OWNED = ["python/carnot/reporting/ai2science_rust_parity_closure_10079.py", CLI]
CORE, ALPHAS = ARMS, ["0.1", "0.2", "0.4"]
POLICY, SEED = "current_milestone_only_v1", 10079
DIFFS = [
    "prob_all_heads",
    "scrc_ctrc",
    "bbcrc_bcea",
    "ecrc_slice",
    "fst_cp",
]
QA = ["verifier_check", "row_lint"]
REQUIRED = [
    "cargo_build",
    "cargo_test",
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
    "nonmutation",
    "cold_replay",
    *QA,
]
PINS = {
    10068: (
        "results/experiment_10068_v848_ai2science_admission.json",
        "sha256:8575ff6facb7a29624adf5741b951aa84c9b0e4296bb347fb26124f95a52bdbe",
    ),
    10069: (
        "results/experiment_10069_v848_ai2science_prospective_energy.json",
        "sha256:2a1fefb839291ac0407fc0f1aa5b19919fe569c1e5c9483cdd784f96788c7c24",
    ),
}
PROTECTED = [
    "crates/carnot-core/src/bin/contrastive_energy_10072.rs",
    "python/carnot/reporting/ai2science_rust_parity_10072.py",
    "tests/python/test_v848_ai2science_rust_parity_10072.py",
    "crates/carnot-core/src/bin/contrastive_energy_10044.rs",
    "python/carnot/reporting/truthfulqa_rust_parity_10030.py",
    "python/carnot/reporting/codeagent_rust_parity_10044.py",
    "python/carnot/reporting/historical_contract_inputs.py",
    "scripts/research_conductor.py",
    "ops/status.md",
    "ops/changelog.md",
    "_bmad/traceability.md",
    "Cargo.toml",
    "crates/carnot-core/Cargo.toml",
]


def progress(phase: str) -> None:
    """Flush timestamps so the operator can detect a stalled phase."""
    print(f"[exp10079] phase={phase} timestamp={datetime.now(UTC).isoformat()}", flush=True)


def mark(clock: Json, phase: str) -> None:
    """Close adjacent spans so each phase owns its elapsed time."""
    require(phase not in clock["phases"], "duplicate_phase")
    end = time.monotonic() - clock["began"]
    clock["phases"][phase] = dict(
        start_s=clock["boundary"], end_s=end, duration_s=end - clock["boundary"]
    )
    clock["boundary"] = end
    progress(phase + "_after")


def reference(path: Path) -> Json:
    """Bind exact bytes so changed evidence cannot pass authentication."""
    return dict(path=str(path.resolve()), sha256=sha256_file(path))


def recipes() -> Json:
    """Retain random index recipes, never expected numerical outputs."""
    rng = np.random.default_rng(10069)
    batches = rng.permutation(240).reshape(24, 10)
    bootstrap = rng.integers(0, 10, size=(24, 32, 10))
    weights = rng.dirichlet(np.ones(10), size=24)
    pairs = rng.permutation(240).reshape(120, 2)
    orders = {}
    for n in range(241):
        rng = np.random.default_rng(10069)
        orders[str(n)] = [rng.permutation(n).tolist() for _ in range(20)]
    return dict(
        batches=batches.tolist(),
        bootstrap=bootstrap.tolist(),
        weights=weights.tolist(),
        pairs=pairs.tolist(),
        orders=orders,
        source_seed=10069,
    )


def recover_losses(p: Any, policy: Json, recipe: Json) -> list[int]:
    """Recover unique CAL binary operands from public disjoint pair factors."""
    losses = np.full(240, -1, dtype=int)
    factors = policy["ecrc_and_slice"]["slice"]["paired_factors"]
    for (i, j), factor in zip(recipe["pairs"], factors, strict=True):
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
    """Follow pinned public links only; annotation references stay opaque."""
    progress("input_authentication_before")
    refs = [dict(path=str(root / p), sha256=h) for p, h in PINS.values()]
    admission, frozen = [read(r) for r in refs]
    require(
        admission["experiment_id"] == 10068
        and frozen["experiment_id"] == 10069
        and admission["milestone"] == frozen["milestone"] == "2026.12.848"
        and admission["ai2science_admission_ready_score"] == 1
        and frozen["ai2science_static_predictions_ready_score"] == 1
        and frozen["test_label_access_count"] == admission["label_access_count"] == 0
        and frozen["evaluator_vault_opened"] is admission["evaluator_vault_opened"] is False,
        "source_identity_or_custody_drift",
    )
    links = [
        admission["static_view_reference"],
        frozen["fitted_heads_reference"],
        frozen["full_prediction_reference"],
        frozen["prediction_seal_reference"],
    ]
    static, fitted, predictions, seal = [read(r) for r in links]
    require(
        seal["payload_sha256"] == canonical_hash(predictions["rows"])
        and seal["fitted_heads_reference"] == links[1]
        and seal["full_prediction_reference"] == links[2]
        and seal["fitted_parameters_sha256"] == canonical_hash(fitted["heads"])
        and seal["test_evaluation_performed"] is False,
        "prediction_seal_drift",
    )
    rows = [r for role in ["TRAIN360", "CAL240", "TEST300"] for r in static["splits"][role]["rows"]]
    population(rows)
    require(
        [(r["item_id"], r["static_role"]) for r in rows]
        == [(r["item_id"], r["static_role"]) for r in predictions["rows"]]
        and set(fitted["heads"]) == set(fitted["policies"]) == set(CORE),
        "alignment_drift",
    )
    recipe = recipes()
    cp = np.asarray([r["arms"][PRIMARY]["probability"] for r in predictions["rows"][360:600]])
    losses = recover_losses(cp, fitted["policies"][PRIMARY], recipe)
    progress("input_authentication_after items=900 heads=26 annotation_files_opened=0")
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
        source_references=refs + links,
        target_model=frozen["target_model"],
    )


def policy_view(policy: Json) -> Json:
    """Select every numerical lane without copying unrelated citation text."""
    return dict(
        fst_cp=policy["fst_cp"]["targets"],
        scrc_i={
            k: policy["scrc_i"][k]
            for k in [
                "selection_threshold",
                "selection_rate",
                "coverage_lcb",
                "dkw_half_width",
                "targets",
            ]
        },
        ctrc={k: policy["ctrc"][k] for k in ["tail_level", "dkw_half_width", "targets"]},
        bbcrc={k: policy["bbcrc"][k]["targets"] for k in ["bb_crc", "rbwa_crc"]},
        bcea=dict(residual_quantile=policy["bcea"]["residual_quantile"]),
        ecrc=policy["ecrc_and_slice"]["ecrc"]["targets"],
        slice={
            k: policy["ecrc_and_slice"]["slice"][k]
            for k in ["paired_factors", "paired_final_logwealth", "marginal_evalues"]
        },
    )


def evaluate(data: Json) -> Json:
    """Recompute policies from features and CAL operands without refitting heads."""
    source = data["input"]
    rows = [
        dict(item_id=r["item_id"], static_role=r["static_role"], arms={}) for r in source["rows"]
    ]
    diagnostics = {}
    for arm in CORE:
        progress("python_head_" + arm)
        head = source["heads"][arm]
        p = probability(head, source["rows"])
        raw = raw_score(head, source["rows"])
        policy = calibrate(
            p[360:600], source["cal_losses"], source["choices"][arm]["threshold_sequence"], p
        )
        view = policy_view(policy)
        diagnostics[arm] = view
        actions = [
            a
            for lo, hi in [(0, 360), (360, 600), (600, 900)]
            for a in bcea_actions(
                p[lo:hi], view["fst_cp"]["0.1"]["threshold"], view["bcea"]["residual_quantile"]
            )
        ]
        lanes = {
            k: view[k] if k in ["fst_cp", "ecrc"] else view[k]["targets"]
            for k in ["fst_cp", "scrc_i", "ctrc", "ecrc"]
        }
        lanes.update(view["bbcrc"])
        for i, row in enumerate(rows):
            accepts = {
                k: {
                    a: bool(v[a]["threshold"] is not None and p[i] <= v[a]["threshold"])
                    for a in ALPHAS
                }
                for k, v in lanes.items()
            }
            row["arms"][arm] = dict(
                probability=float(p[i]),
                raw_score=float(raw[i]),
                accepts=accepts,
                bcea=actions[i],
                slice_evalue=view["slice"]["marginal_evalues"][i],
            )
    return dict(rows=rows, diagnostics=diagnostics)


def tree_diff(left: Any, right: Any) -> float:
    """Require complete structures and exact discrete values before comparing floats."""
    if isinstance(left, dict) and isinstance(right, dict):
        require(left.keys() == right.keys(), "mapping_drift")
        return max((tree_diff(left[k], right[k]) for k in left), default=0.0)
    if isinstance(left, list) and isinstance(right, list):
        require(len(left) == len(right), "array_drift")
        return max((tree_diff(a, b) for a, b in zip(left, right, strict=True)), default=0.0)
    if type(left) is float or type(right) is float:
        require(
            type(left) in (int, float)
            and type(right) in (int, float)
            and math.isfinite(left)
            and math.isfinite(right),
            "nonfinite_or_type_drift",
        )
        return float(abs(left - right))
    require(type(left) is type(right) and left == right, "decision_drift")
    return 0.0


def compare(data: Json, python: Json, rust: Json) -> Json:
    """Compare both languages with all authenticated upstream predictions and policies."""
    ids = [(r["item_id"], r["static_role"]) for r in data["input"]["rows"]]
    for output in [python, rust]:
        require(
            [(r["item_id"], r["static_role"]) for r in output["rows"]] == ids
            and all(set(r["arms"]) == set(CORE) for r in output["rows"]),
            "prediction_alignment_drift",
        )
    breakdown: Json = {}
    per_unit = []
    for arm in CORE:
        lane_max = {k: 0.0 for k in DIFFS}
        frozen = policy_view(data["sealed_policies"][arm])
        for output in [python, rust]:
            d = output["diagnostics"][arm]
            for lane, key in [
                ("fst_cp", DIFFS[4]),
                ("scrc_i", DIFFS[1]),
                ("ctrc", DIFFS[1]),
                ("bbcrc", DIFFS[2]),
                ("bcea", DIFFS[2]),
                ("ecrc", DIFFS[3]),
                ("slice", DIFFS[3]),
            ]:
                lane_max[key] = max(
                    lane_max[key],
                    tree_diff(d[lane], frozen[lane]),
                    tree_diff(d[lane], python["diagnostics"][arm][lane]),
                )
        for i, sealed in enumerate(data["sealed"]):
            original = sealed["arms"][arm]
            for output in [python, rust]:
                row = output["rows"][i]["arms"][arm]
                lane_max[DIFFS[0]] = max(
                    lane_max[DIFFS[0]], abs(row["probability"] - original["probability"])
                )
                lane_max[DIFFS[2]] = max(
                    lane_max[DIFFS[2]], tree_diff(row["bcea"], original["bcea"])
                )
                require(
                    tree_diff(row, python["rows"][i]["arms"][arm]) <= 1e-12, "native_item_drift"
                )
                require(
                    tree_diff(row["bcea"], original["bcea"]) <= 1e-12
                    and tree_diff(
                        {k: v["0.1"] for k, v in row["accepts"].items()}, original["accepts"]
                    )
                    == 0
                    and abs(row["slice_evalue"] - original["slice_evalue"]) <= 1e-12,
                    "sealed_decision_drift",
                )
        require(
            all(math.isfinite(x) and x <= 1e-12 for x in lane_max.values()), "lane_numeric_drift"
        )
        breakdown[arm] = dict(
            head=arm,
            item_count=900,
            decision_agreement_rate=1.0,
            status="completed",
            parity_summary=lane_max,
        )
    for py, native in zip(python["rows"], rust["rows"], strict=True):
        per_unit.append(
            dict(
                item_id=py["item_id"],
                static_role=py["static_role"],
                head_count=26,
                max_abs_diff=tree_diff(py, native),
                decision_agreement_rate=1.0,
            )
        )
    return dict(
        item_count=900,
        head_count=26,
        unsafe_block_count=0,
        test_label_access_count=0,
        evaluator_vault_opened=False,
        decision_agreement_rate=1.0,
        parity_summary={k: max(v["parity_summary"][k] for v in breakdown.values()) for k in DIFFS},
        max_abs_parity_diff_overall=max(
            v["parity_summary"][k] for v in breakdown.values() for k in DIFFS
        ),
        rows=list(breakdown.values()),
        per_unit_rows=per_unit,
        numerical_diagnostics=dict(python=python["diagnostics"], rust=rust["diagnostics"]),
    )


def run(name: str, argv: list[str], raw: Path, timeout: float = 600) -> Json:
    """Flush child boundaries and retain heartbeat-enabled process receipts."""
    progress(name + "_before")
    receipt = command(name, argv, raw, timeout)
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
        "contrastive_energy_10079",
        "--features",
        "serde_json/float_roundtrip",
        *(["--", "-D", "warnings"] if action == "clippy" else []),
    ]


def measure(data: Json, raw: Path) -> Json:
    """Run both languages on all rows; startup timing has no gate vote."""
    progress("python_batch_before")
    began = time.monotonic()
    python = evaluate(data)
    python_s = time.monotonic() - began
    progress("python_batch_after")
    atomic_json(raw / "operands.json", data["input"])
    receipt = run(
        "native_score",
        [
            str(ROOT / "target/release/contrastive_energy_10079"),
            str(raw / "operands.json"),
            str(raw / "native.json"),
        ],
        raw / "logs",
        180,
    )
    require(receipt["passed"], "native_execution_failed")
    rust = json.loads((raw / "native.json").read_bytes())
    result = compare(data, python, rust)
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


def safety_scan(path: Path) -> Json:
    """Strip comments and strings so text examples cannot hide code violations."""
    code = "".join(
        v for t, v in lex(path.read_text(), RustLexer()) if t not in Comment and t not in String
    )
    counts = {
        "unsafe_block_count": len(re.findall(r"\bunsafe\s*\{", code)),
        "panic_operation_count": len(
            re.findall(r"\b(?:unwrap|expect|panic|unreachable|todo|unimplemented)\s*[!(]", code)
        ),
        "index_operation_count": len(re.findall(r"\b(?!in\b)\w+\s*\[", code)),
    }
    return dict(name="safety_scan", passed=not any(counts.values()), **counts)


def tautology_scan(path: Path) -> Json:
    """Reject self-comparisons because they cannot establish independent parity."""
    tree = ast.parse(path.read_text())
    count = sum(
        isinstance(n, ast.Compare) and any(ast.dump(n.left) == ast.dump(v) for v in n.comparators)
        for n in ast.walk(tree)
    )
    return dict(name="zero_tautology", passed=count == 0, count=count)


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
    names = [c["name"] for c in checks]
    score = int(
        len(names) == len(set(names))
        and set(REQUIRED) <= set(names)
        and all(c["passed"] for c in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("missing") == coverage.get("excluded") == 0
        and result.get("item_count") == 900
        and result.get("head_count") == 26
        and result.get("unsafe_block_count") == result.get("test_label_access_count") == 0
        and result.get("evaluator_vault_opened") is False
        and result.get("decision_agreement_rate") == 1.0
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
        experiment_id=EXPERIMENT,
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        run_date=date,
        random_seed=SEED,
        honest_verdict="complete_" + verdict + "_v849_ai2science_rust_parity_closure",
        verdict_class=verdict,
        ai2science_rust_parity_closure_ready_score=score,
        target_model=data["target_model"],
        MODEL_SPECS=[],
        verifier_is_oracle=False,
        inference_substrate="independent_python_and_safe_rust_float64_cpu_replay",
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
        methodology="All 900 ARC items and 26 frozen heads. Independent native float64 scoring and CAL risk statistics. No fitting, annotation access, model load, efficacy claim, hardware speedup claim, or formal Kani proof.",
    )


def publish(path: Path, value: Json) -> None:
    """Hash the full primary payload before its atomic publication."""
    require(len(json.dumps(value).encode()) < 10_000_000, "primary_json_size_limit")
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
        retained = {k: read(r) for k, r in value["prediction_references"].items()}
        retained_diagnostics = read(value["numerical_diagnostics"])
        with TemporaryDirectory(prefix="exp10079-replay-") as name:
            result = measure(data, Path(name))
            require(
                retained.keys() == result["prediction_references"].keys(),
                "prediction_reference_drift",
            )
            for key, ref in result["prediction_references"].items():
                require(tree_diff(retained[key], read(ref)) <= 1e-12, "retained_prediction_drift")
            require(
                tree_diff(retained_diagnostics, read(result["numerical_diagnostics"])) <= 1e-12,
                "retained_diagnostic_drift",
            )
        expected = build(
            data,
            result,
            value["gate_check_summary"],
            value["owned_statement_coverage"],
            value["health_run"],
            value["run_date"],
            clock_state(),
        )
        for key in [
            "parity_summary",
            "max_abs_parity_diff_overall",
            "item_count",
            "head_count",
            "rows",
            "per_unit_rows",
            "unsafe_block_count",
            "test_label_access_count",
            "evaluator_vault_opened",
            "decision_agreement_rate",
            "ai2science_rust_parity_closure_ready_score",
            "honest_verdict",
            "verdict_class",
        ]:
            require(tree_diff(expected[key], value[key]) <= 1e-12, "replay_reduction_drift_" + key)
        progress("cold_replay_after passed=true")
        return dict(passed=True, item_count=900, head_count=26, test_label_access_count=0)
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
    parser.add_argument("--date", choices=["20261211"], default="20261211")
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
    progress("health_run_before bounded_seconds=300")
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
    return int(not value["ai2science_rust_parity_closure_ready_score"])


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
                "contrastive_energy_10079",
                "--",
                "-D",
                "warnings",
            ],
            20,
        ),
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
            100,
        ),
        ("repository_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], 180),
    ]:
        receipts.append(run(name, argv, raw, min(cap, max(1, 300 - (time.monotonic() - began)))))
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
        cap_s=300,
        wall_time_s=time.monotonic() - began,
        affects_gate=False,
    )
