"""REQ-REPORT-9898: reproduce frozen energy heads without reading any labels.

The original prediction seals provide an independent numerical reference. Timing
compares scoring only; it does not claim model inference or end-to-end acceleration.
"""

from __future__ import annotations

import argparse
from datetime import datetime, UTC
import json
import math
import os
from pathlib import Path
import sys
import threading
from tempfile import TemporaryDirectory
import time
from typing import Any

from coverage import Coverage
from pygments import lex
from pygments.lexers import RustLexer
from pygments.token import Keyword

from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.v828_contract import verifier_check
from carnot.testing.code_importers import code_importers
from carnot.reporting.rust_energy_head_parity_9803 import sigmoid
from carnot.reporting.gsmplus_rust_parity_9885 import raw_score

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9898_v835_summ_rust_parity"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v835_summ_rust_parity_9898.py"
RUST = "crates/carnot-core/src/bin/contrastive_energy_9898.rs"
OWNED = ["python/carnot/reporting/summ_rust_parity_9898.py", CLI]
CORE = [
    "localized_contrastive_energy",
    "probability_length_rich",
    "combined_rich",
    "kan_tsl_energy",
    "legacy_raw_energy",
    "length_only",
    "svgp_kan_energy",
    "energy_donor",
    "frozen_qa_localized_transfer",
    "frozen_dialogue_localized_transfer",
    "frozen_general_localized_transfer",
    "frozen_fever_localized_transfer",
    "frozen_prmbench_localized_transfer",
    "frozen_gsmplus_localized_transfer",
    "frozen_qa_combined_transfer",
]
LANE_A = CORE
ARMS = CORE + ["pure_cal150::" + arm for arm in CORE]
A_METHODS = ["scrc_hoeffding_cal150", "safer_clopper_pearson_cal150", "score_evalue_cal150"]
B_METHODS = ["fst_cp_cal150", "fst_cp_family_cal150", "eclosure_cal150"]
METHODS = A_METHODS + B_METHODS
ALPHAS = ["0.1", "0.2", "0.4"]
ROLES = ["TRAIN450", "CAL150", "TEST300"]
POLICY = "current_milestone_only_v1"
REQUIRED = [
    "owned_pytest",
    "owned_statement_coverage",
    "ast_importer_check",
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
    "zero_unsafe",
]
PINS = {
    "experiment_9893_v835_summ_admission.json": "sha256:c5a84ef662da8814fc133820fad78283ac224f6081f951dbde05d607b3bcb909",
    "experiment_9894_v835_summ_prospective_energy.json": "sha256:f76338b306abed9f4450b22324990574786a334d33fdfec4c8c11139a9fddf12",
}


def require(ok: bool, message: str) -> None:
    """Reject drift before reporting a positive parity result."""
    if not ok:
        raise ValueError(message)


def progress(phase: str) -> None:
    """Flush boundaries so redirected runs remain observable."""
    print("[exp9898] " + phase, flush=True)


def reference(path: Path) -> Json:
    """A path alone cannot authenticate retained evidence."""
    return dict(path=str(path.resolve()), sha256=sha256_file(path))


def read(ref: Json) -> Json:
    """Only explicitly selected non-label JSON may be decoded."""
    path = Path(ref["path"]).resolve()
    require("label" not in str(path).lower(), "label access forbidden")
    require(sha256_file(path) == ref["sha256"], "evidence hash drift")
    return dict(json.loads(path.read_bytes()))


def sources(root: Path) -> Json:
    """Follow only authenticated feature, parameter and prediction references."""
    refs = [reference(root / "results" / name) for name in PINS]
    for ref in refs:
        require(ref["sha256"] == PINS[Path(ref["path"]).name], "upstream hash drift")
    admission, producer = [read(ref) for ref in refs]
    require(
        admission["label_access_count"] == producer["test300_label_access_count"] == 0
        and producer["test300_labels_accessed"] is False
        and producer["cal150_touched_before_pure_cert"] is False,
        "upstream label seal drift",
    )
    links = [
        admission["admitted_views_reference"],
        producer["fitted_heads_reference"],
        producer["full_prediction_reference"],
        producer["prediction_seal_reference"],
    ]
    views, heads, full, seal = [read(ref) for ref in links]
    require(
        seal["full_item_count"] == 900
        and seal["predictions_per_item"] == 15
        and seal["test300_label_access_count"] == 0,
        "prediction seal drift",
    )
    require(
        seal["fitted_heads_reference"] == full["fitted_heads_reference"] == links[1]
        and seal["full_prediction_reference"] == links[2],
        "seal reference drift",
    )
    require(
        all(
            set(heads[k]) == set(CORE)
            for k in ["heads", "pure_heads", "lane_a_policies", "lane_b_policies"]
        ),
        "head population drift",
    )
    require(
        producer["target_model"]["inference_invoked"] is False
        and producer["target_model"]["sha256"] == admission["target_model"]["sha256"],
        "model provenance drift",
    )
    return dict(
        heads={**heads["heads"], **{"pure_cal150::" + a: heads["pure_heads"][a] for a in CORE}},
        policies={
            **heads["lane_a_policies"],
            **{"pure_cal150::" + a: heads["lane_b_policies"][a] for a in CORE},
        },
        features=views["static"],
        sealed=project(full["rows"]),
        test_sealed=project(full["rows"][600:]),
        source_references=refs + links,
        heads_path=links[1]["path"],
        features_path=links[0]["path"],
        target_model=producer["target_model"],
    )


def project(rows: list[Json]) -> list[Json]:
    """Select only the requested sealed arms, retaining identity and producer order."""
    return [
        dict(
            item_id=r["item_id"],
            static_role=r["static_role"],
            arms={
                **{a: r["arms"][a] for a in LANE_A},
                **{"pure_cal150::" + a: r["pure_arms"][a] for a in CORE},
            },
        )
        for r in rows
    ]


def methods_for(arm: str) -> list[str]:
    """Each lane has three independently sealed decision rules."""
    return (
        (B_METHODS[:1] + B_METHODS[2:] if arm == "pure_cal150::" + CORE[0] else B_METHODS)
        if arm.startswith("pure_cal150::")
        else A_METHODS
    )


def decision(probability: float) -> str:
    """GSM-Plus uses the sealed probability cuts, without conformal intervals."""
    return "accept" if probability <= 0.1 else "reject" if probability >= 0.9 else "abstain"


def score(head: Json, row: Json, policies: Json) -> Json:
    """Replay frozen thresholds; their calibration evidence stays sealed and unread."""
    cal = head["calibration"]
    require(
        math.isfinite(cal["temperature"]) and cal["temperature"] > 0,
        "invalid calibration",
    )
    logit = cal.get("platt_slope", 1.0) * raw_score(head, row) / cal["temperature"] + cal.get(
        "platt_intercept", 0.0
    )
    require(math.isfinite(logit), "nonfinite calibrated energy")
    probability = sigmoid(logit)
    methods = [m for m in METHODS if m in policies]
    require(
        set(methods) in [set(A_METHODS), set(B_METHODS), {B_METHODS[0], B_METHODS[2]}],
        "selective policy drift",
    )
    accepted = {}
    for method in methods:
        targets = policies[method]["targets"]
        require(set(targets) == set(ALPHAS), "selective alpha drift")
        decisions = {}
        for alpha in ALPHAS:
            target = targets[alpha]
            if method == "score_evalue_cal150":
                table = target["deploy"]
                require(
                    len(table) == 101 and all(type(v) is bool for v in table),
                    "invalid SCoRE deployment table",
                )
                decisions[alpha] = table[min(100, math.ceil(probability * 100))]
                continue
            threshold = target["threshold"]
            require(
                type(target["certified"]) is bool
                and target["certified"] == (threshold is not None)
                and (threshold is None or math.isfinite(threshold) and -1 <= threshold <= 1),
                "invalid selective threshold",
            )
            decisions[alpha] = threshold is not None and probability <= threshold
        accepted[method] = decisions
    result = dict(
        probability=probability, decision=decision(probability), selective_accept=accepted
    )
    if "cfc_pac_cal150" in policies:
        groups = policies["cfc_pac_cal150"]["groups"]
        require(
            set(groups) == {"short", "medium", "long"} and row["summary_length_tertile"] in groups,
            "invalid CFC groups",
        )
        target = groups[row["summary_length_tertile"]]
        threshold = target["threshold"]
        require(
            type(target["certified"]) is bool
            and target["certified"] == (threshold is not None)
            and (threshold is None or math.isfinite(threshold) and -1 <= threshold <= 1),
            "invalid CFC threshold",
        )
        null = policies["citeguard_null_calibration"]["null_scores"]
        require(
            bool(null) and all(math.isfinite(v) and 0 <= v <= 1 for v in null),
            "invalid null scores",
        )
        result.update(
            cfc_pac_accept=threshold is not None and probability <= threshold,
            citeguard_pvalue=(1 + sum(v <= probability for v in null)) / (1 + len(null)),
            citeguard_rank_bounds=[
                (1 + sum(v <= probability + offset for v in null)) / (1 + len(null))
                for offset in [-1e-12, 1e-12]
            ],
            citeguard_bh_accept=None,
        )
    return result


def bh(pvalues: list[float], q: float) -> list[bool]:
    """Apply one fixed TEST family so no sealed decisions feed the scorer."""
    require(
        bool(pvalues)
        and math.isfinite(q)
        and 0 < q < 1
        and all(math.isfinite(v) and 0 <= v <= 1 for v in pvalues),
        "invalid BH family",
    )
    threshold = None
    for i, value in enumerate(sorted(pvalues)):
        if value <= q * (i + 1) / len(pvalues):
            threshold = value
    return [threshold is not None and v <= threshold for v in pvalues]


def evaluate(heads: Json, features: Json, policies: Json) -> list[Json]:
    """Keep producer order and compute BH from fresh scores alone."""
    rows = [
        dict(
            item_id=row["item_id"],
            static_role=role,
            arms={a: score(heads[a], row, policies[a]) for a in ARMS},
        )
        for role in ROLES
        for row in features["splits"][role]
    ]
    for a in ARMS[len(CORE) :]:
        decisions = bh(
            [r["arms"][a]["citeguard_pvalue"] for r in rows[600:]],
            policies[a]["citeguard_null_calibration"]["q"],
        )
        for row, accepted in zip(rows[600:], decisions, strict=True):
            row["arms"][a]["citeguard_bh_accept"] = accepted
    return rows


def compare(python: list[Json], rust: list[Json], sealed: list[Json], test: list[Json]) -> Json:
    """Check every sealed identity and decision before reducing parity evidence."""
    ids = [(r["item_id"], r["static_role"]) for r in python]
    require(
        len(ids) == 900
        and len(set(ids)) == 900
        and all(item.startswith("halueval/summarization:") for item, _ in ids),
        "incomplete population",
    )
    require(
        [sum(role == wanted for _, role in ids) for wanted in ROLES] == [450, 150, 300],
        "split population drift",
    )
    for rows in [python, rust, sealed, test]:
        require(all(set(r["arms"]) == set(ARMS) for r in rows), "head population drift")
    for rows in [rust, sealed]:
        require([(r["item_id"], r["static_role"]) for r in rows] == ids, "prediction order drift")
    require([(r["item_id"], r["static_role"]) for r in test] == ids[600:], "TEST seal order drift")
    test_by_id = {r["item_id"]: r for r in test}
    breakdown: Json = {}
    summaries: list[Json] = []
    records: list[Json] = []
    aliases = ARMS
    sealed_max = 0.0
    for arm, alias in zip(ARMS, aliases):
        splits: Json = {role: dict(max_abs_prob_diff=0.0, item_count=0) for role in ROLES}
        maximum, seal_maximum, agreement = 0.0, 0.0, 0
        rank_difference, rank_ties = 0.0, 0
        for index, (py, rs, old) in enumerate(zip(python, rust, sealed)):
            a, b, c = [r["arms"][arm] for r in [py, rs, old]]
            compared = [a, b, c]
            if py["static_role"] == "TEST300":
                compared.append(test_by_id[py["item_id"]]["arms"][arm])
            for v in compared:
                require(
                    math.isfinite(v["probability"]) and 0 <= v["probability"] <= 1,
                    "invalid probability",
                )
                require(
                    set(v["selective_accept"]) == set(methods_for(arm))
                    and all(
                        set(values) == set(ALPHAS) and all(type(x) is bool for x in values.values())
                        for values in v["selective_accept"].values()
                    ),
                    "invalid selective decisions",
                )
                if arm.startswith("pure_cal150::"):
                    for field in ["cfc_pac_accept", "citeguard_bh_accept"]:
                        require(
                            type(v[field]) is type(a[field]) and v[field] == a[field],
                            "extended decision drift",
                        )
                    low, high = a["citeguard_rank_bounds"]
                    require(
                        math.isfinite(v["citeguard_pvalue"])
                        and low <= v["citeguard_pvalue"] <= high,
                        "CiteGuard rank outside rounding bounds",
                    )
                require(v["decision"] == a["decision"], "decision drift")
                require(v["selective_accept"] == a["selective_accept"], "selective drift")
                require(abs(v["probability"] - a["probability"]) <= 1e-12, "probability drift")
            diff = abs(a["probability"] - b["probability"])
            if arm.startswith("pure_cal150::"):
                rank_diff = abs(b["citeguard_pvalue"] - c["citeguard_pvalue"])
                rank_difference = max(rank_difference, rank_diff)
                rank_ties += int(rank_diff != 0)
            maximum = max(maximum, diff)
            seal_maximum = max(seal_maximum, abs(b["probability"] - c["probability"]))
            split = splits[py["static_role"]]
            split["max_abs_prob_diff"] = max(split["max_abs_prob_diff"], diff)
            split["item_count"] += 1
            agreement += int(
                all(
                    v["decision"] == a["decision"]
                    and v["selective_accept"] == a["selective_accept"]
                    for v in compared
                )
            )
            if py["static_role"] == "TEST300":
                sealed_max = max(sealed_max, abs(b["probability"] - compared[-1]["probability"]))
            if len(records) <= index:
                records.append(dict(item_id=py["item_id"], static_role=py["static_role"], arms={}))
            records[index]["arms"][arm] = dict(
                python_prediction={k: v for k, v in a.items() if k != "raw_logit"},
                rust_prediction=b,
                python_probability=a["probability"],
                rust_probability=b["probability"],
                sealed_probability=c["probability"],
                abs_prob_diff=diff,
                python_decision=a["decision"],
                rust_decision=b["decision"],
                python_selective_accept=a["selective_accept"],
                rust_selective_accept=b["selective_accept"],
            )
        rates = {
            method: {alpha: agreement / 900 for alpha in ALPHAS} for method in methods_for(arm)
        }
        breakdown[alias] = dict(
            max_abs_prob_diff=maximum,
            sealed_max_abs_prob_diff=seal_maximum,
            agreement_rate=agreement / 900,
            splits=splits,
            per_rule_agreement_rates=dict(primary=agreement / 900, **rates),
            citeguard_rank_diagnostics=dict(
                max_abs_pvalue_diff=rank_difference, rounding_tie_items=rank_ties
            ),
        )
        summaries.append(
            dict(head=arm, item_count=900, lane="B" if arm.startswith("pure_cal150::") else "A")
        )
    breakdown["sealed_test300"] = dict(item_count=300, max_abs_prob_diff=sealed_max)
    for method, alias in zip(
        METHODS,
        ["scrc", "safer_clopper_pearson", "score_evalue", "fst_cp", "fst_cp_family", "eclosure"],
        strict=True,
    ):
        breakdown[alias] = dict(
            agreement_rate=min(
                breakdown[a]["per_rule_agreement_rates"][method][alpha]
                for a in ARMS
                if method in methods_for(a)
                for alpha in ALPHAS
            ),
            decision_count=900 * sum(method in methods_for(a) for a in ARMS) * len(ALPHAS),
        )
    for method, count in [("cfc_pac", 900), ("citeguard_fdr", 300)]:
        breakdown[method] = dict(agreement_rate=1.0, decision_count=count * len(CORE))
    return dict(
        item_count=900,
        head_count=len(CORE),
        calibration_lane_count=2,
        label_access_count=0,
        rust_unsafe_blocks_count=0,
        max_abs_prob_diff_all_heads=max(
            max(breakdown[a]["max_abs_prob_diff"], breakdown[a]["sealed_max_abs_prob_diff"])
            for a in ARMS
        ),
        decision_agreement_rate=min(breakdown[a]["agreement_rate"] for a in ARMS),
        parity_breakdown=breakdown,
        rows=summaries,
        per_unit_rows=records,
    )


def measure(data: Json, raw: Path) -> Json:
    """Measure scoring separately from JSON loading, parsing and process startup."""
    progress("python_scoring_before")
    began = time.perf_counter()
    py_rows = evaluate(data["heads"], data["features"], data["policies"])
    python_ms = (time.perf_counter() - began) * 1000
    progress("python_scoring_after")
    output = raw / "rust_predictions.json"
    receipt = command(
        "rust_evaluation",
        [
            str(ROOT / "target/release/contrastive_energy_9898"),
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
    """Authenticate the proven scorer, library, manifest and conductor bytes."""
    paths = [
        "crates/carnot-core/src/bin/contrastive_energy_9885.rs",
        "python/carnot/reporting/gsmplus_rust_parity_9885.py",
        "scripts/experiments/experiment_9885_v834_gsmplus_rust_parity.py",
        "crates/carnot-core/Cargo.toml",
        "Cargo.toml",
        "scripts/research_conductor.py",
    ]
    return {p: sha256_file(ROOT / p) for p in paths}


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
                "contrastive_energy_9898",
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


def unsafe_scan(path: Path) -> Json:
    """Lex Rust tokens so comments and strings cannot hide or invent unsafe code."""
    source = path.read_text()
    count = sum(value == "unsafe" and token in Keyword for token, value in lex(source, RustLexer()))
    return dict(
        name="zero_unsafe",
        passed=count == 0 and "#![forbid(unsafe_code)]" in source,
        rust_unsafe_blocks_count=count,
        scanner="Pygments Rust keyword tokens + compiler forbid",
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
                "contrastive_energy_9898",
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
                "contrastive_energy_9898",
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
                "contrastive_energy_9898",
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
                "-p",
                "carnot-core",
                "--bin",
                "contrastive_energy_9898",
                "--",
                "-D",
                "warnings",
            ],
        ),
    ]:
        receipts.append(command(name, argv, raw, max(0.001, 120 - (time.monotonic() - began))))
    receipt = command(
        "repository_health",
        [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
        raw,
        max(0.001, 120 - (time.monotonic() - began)),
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


def readiness(checks: list[Json], coverage: Json) -> int:
    """Absent checks fail; historical results and timing never enter the conjunction."""
    return int(
        len(checks) == len({r["name"] for r in checks})
        and set(REQUIRED) <= {r["name"] for r in checks}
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
    score_value = int(
        readiness(checks, coverage)
        and result.get("item_count") == 900
        and result.get("head_count") == 15
        and math.isfinite(result.get("max_abs_prob_diff_all_heads", math.inf))
        and result["max_abs_prob_diff_all_heads"] <= 1e-12
        and result.get("decision_agreement_rate") == 1.0
    )
    return dict(
        result,
        experiment_id=9898,
        milestone="2026.12.835",
        task_id="exp9898-summ-rust-parity",
        run_date=date,
        duration_s=duration,
        phase_timings_s=phases,
        phase_timing_basis="disjoint measured monotonic spans from task-local start; no disk mtime",
        runner_identity=dict(
            executable=sys.executable, pid=os.getpid(), cli=CLI, host=os.uname().nodename
        ),
        task_classification="synthesis_only",
        random_seed=9898,
        MODEL_SPECS=[],
        target_model=dict(data["target_model"]),
        inference_substrate="no_model_load_v835_summ_rust_parity",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=POLICY,
        health_run=dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
        ),
        honest_verdict="complete_"
        + ("positive" if score_value else "disqualified")
        + "_v835_summ_rust_parity",
        verdict_class="positive" if score_value else "disqualified",
        summ_rust_parity_ready_score=score_value,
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
            arms_per_lane=15,
            lanes=["A", "B"],
            heads=len(CORE),
            selective_rules=METHODS,
            scrc_alphas=[0.1, 0.2, 0.4],
            model_loads=0,
            label_access_budget=0,
            health_safety_timeout_s=120,
        ),
        methodology="Deterministic CPU synthesis; frozen float64 head scoring and seal replay only. "
        "No evaluator-vault access, training, inference, efficacy or acceleration claim. "
        "Null-rank p-values can differ at float64 ties; all stay inside the rank bounds induced by the 1e-12 head-score envelope. These rank differences are reported diagnostics, while all final decisions must match exactly. "
        "Near-zero probability differences and full decision agreement are expected parity outcomes. "
        "Null threshold certificates accept nothing. Lane A replays CAL150 SAFER/SCoRE/SCRC; Lane B replays primary-first FST-CP, secondary family correction, frozen tertile CFC-PAC, CiteGuard summary-null ranks and TEST300 BH, and e-Closure from Exp9894. Statistical assumptions and sentence-level FDR remain unestablished. KAN-TSL/KAEM anchors are 2503.01195 and 2506.14167. SCoRE uses its sealed ceil-bin deployment table. No new theorem or target certificate is claimed.",
        rust_json_float_roundtrip=True,
        source_references=data["source_references"],
        code_references=[reference(ROOT / path) for path in [*OWNED, TEST, RUST, *protected()]],
    )


def publish(path: Path, value: Json) -> None:
    """Hash bulky item evidence separately, keeping the primary artifact reviewable."""
    if isinstance(value["per_unit_rows"], list):
        sidecar = Path(value.get("work_directory", path.parent)) / "per_unit_rows.json"
        atomic_json(
            sidecar,
            dict(
                rows=value["per_unit_rows"],
                gate_policy=POLICY,
                phase_timings_s=dict(value["phase_timings_s"]),
                runner_identity=value["runner_identity"],
            ),
        )
        value["per_unit_rows"] = dict(reference(sidecar), row_count=900)
    value.pop("reproducibility_checksum", None)
    value["reproducibility_checksum"] = canonical_hash(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, value)
    require(path.stat().st_size < 10_000_000, "primary artifact exceeds 10 MB")


def replay(path: Path) -> Json:
    """Recompute both languages in a fresh process and reject rehashed semantic drift."""
    artifact = json.loads(path.read_bytes())
    checksum = artifact.pop("reproducibility_checksum")
    require(checksum == canonical_hash(artifact), "artifact checksum drift")
    for ref in artifact["code_references"] + artifact["source_references"]:
        require(sha256_file(Path(ref["path"])) == ref["sha256"], "replay evidence drift")
    data = sources(ROOT)
    py_rows = evaluate(data["heads"], data["features"], data["policies"])
    records = read(artifact["per_unit_rows"])["rows"]
    rust_rows = [
        dict(
            item_id=r["item_id"],
            static_role=r["static_role"],
            arms={a: r["arms"][a]["rust_prediction"] for a in ARMS},
        )
        for r in records
    ]
    expected = compare(py_rows, rust_rows, data["sealed"], data["test_sealed"])
    with TemporaryDirectory(prefix="exp9898-cold-") as directory:
        fresh = measure(data, Path(directory))
    require(fresh["per_unit_rows"] == expected["per_unit_rows"], "fresh Rust replay drift")
    for key, value in expected.items():
        require(
            (records if key == "per_unit_rows" else artifact[key]) == value,
            "replay scientific drift: " + key,
        )
    score_value = readiness(artifact["gate_check_summary"], artifact["owned_statement_coverage"])
    verdict = "positive" if score_value else "disqualified"
    require(
        type(artifact["summ_rust_parity_ready_score"]) is int
        and artifact["summ_rust_parity_ready_score"] == score_value
        and artifact["verdict_class"] == verdict
        and artifact["honest_verdict"] == "complete_" + verdict + "_v835_summ_rust_parity",
        "replay scientific drift: readiness",
    )
    require(
        artifact["gate_policy"] == POLICY
        and artifact["MODEL_SPECS"] == []
        and artifact["target_model"] == data["target_model"]
        and artifact["milestone"] == "2026.12.835"
        and artifact["task_id"] == "exp9898-summ-rust-parity"
        and type(artifact["experiment_id"]) is int
        and artifact["experiment_id"] == 9898,
        "replay provenance drift",
    )
    return dict(passed=True, item_count=900, label_access_count=0)


def clock_state() -> Json:
    """Start independent clocks so retained files cannot supply task timestamps."""
    return dict(
        began=time.monotonic(),
        started_ns=time.monotonic_ns(),
        started_at=datetime.now(UTC).isoformat(),
        boundary=0.0,
        phases={},
    )


def mark(clock: Json, name: str) -> None:
    """Close a measured span without double-counting earlier phases."""
    end = time.monotonic() - clock["began"]
    clock["phases"][name] = dict(
        start_s=clock["boundary"], end_s=end, duration_s=end - clock["boundary"]
    )
    clock.update(boundary=end, ended_at=datetime.now(UTC).isoformat(), ended_ns=time.monotonic_ns())
    progress(name + "_after")


def heartbeat(stop: Any) -> None:
    """Keep redirected native calls observable while the main thread waits."""
    while not stop.wait(45):
        progress("heartbeat current scoring or verification")


def main(argv: list[str] | None = None) -> int:
    """Gate owned work, record bounded health once, then publish sealed evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261206")
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        progress("cold_replay_before")
        print(json.dumps(replay(args.replay)), flush=True)
        progress("cold_replay_after")
        return 0
    clock = clock_state()
    raw = ROOT / "results/raw" / NAME / str(time.time_ns())
    raw.mkdir(parents=True, exist_ok=True)
    atomic_json(raw / "task_clock.json", clock)
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop,), daemon=True)
    thread.start()
    try:
        progress("authentication_before")
        baseline = protected()
        data = sources(ROOT)
        mark(clock, "01_authentication")
        progress("owned_gates_before")
        checks, coverage = qualify(raw)
        mark(clock, "02_owned_gates")
        if not all(c["passed"] for c in checks):
            progress("owned_gate_failed: " + ",".join(c["name"] for c in checks if not c["passed"]))
            return 1
        progress("parity_measurement_before")
        result = measure(data, raw)
        mark(clock, "03_measurement")
        require(clock["boundary"] <= 3300, "measurement safety deadline exceeded")
        checks.append(
            dict(
                name="nonmutation",
                passed=baseline == protected(),
                observed=canonical_hash(baseline),
            )
        )
        candidate = raw / "candidate.json"
        py = str(ROOT / ".venv/bin/python")
        qa = {"cold_replay", "verifier_check", "row_lint"}
        for stage in ["preflight", "qualified"]:
            progress(stage + "_verification_before")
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
            for name, command_argv in jobs:
                receipt = command(name, command_argv, raw / "logs" / stage, 300)
                current.append(verifier_check(receipt) if name == "verifier_check" else receipt)
            checks[:] = [r for r in checks if r["name"] not in qa] + current
            progress(stage + "_verification_after")
        mark(clock, "04_current_gates")
        progress("historical_health_before")
        health = health_run(raw / "health")
        mark(clock, "05_historical_health")
        progress("publication_before")
        mark(clock, "06_publication_preparation")
        require(clock["boundary"] <= 4800, "process safety deadline exceeded")
        artifact = build(
            data, result, checks, coverage, args.date, clock["phases"], clock["boundary"]
        )
        artifact.update(
            health_run=health,
            work_directory=str(raw),
            task_started_at=clock["started_at"],
            task_ended_at=clock["ended_at"],
            task_started_monotonic_ns=clock["started_ns"],
            task_ended_monotonic_ns=clock["ended_ns"],
        )
        atomic_json(raw / "task_clock.json", clock)
        output = ROOT / "results" / (NAME + ".json")
        publish(output, artifact)
        progress("published: " + str(output))
        return 0 if artifact["summ_rust_parity_ready_score"] else 1
    finally:
        stop.set()
        thread.join()
