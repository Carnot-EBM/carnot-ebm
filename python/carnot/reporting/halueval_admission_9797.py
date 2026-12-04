"""REQ-REPORT-9797: admit retained features without reopening evaluator annotations.

The V827 arithmetic already reproduced archived logits exactly. Reusing it keeps
V828 focused on retained authority, independent cross-run parity and publication.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any

from coverage import Coverage

from carnot.reporting import halueval_admission_9788 as previous
from carnot.reporting.current_work_receipt import (
    build_current_work_receipt,
    canonical_hash,
    sha256_file,
)
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.v828_contract import verifier_check
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = previous.ROOT
NAME = "experiment_9797_v828_halueval_admission"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_halueval_admission_9797.py"
OWNED = ["python/carnot/reporting/halueval_admission_9797.py", CLI]
POLICY = "current_milestone_only_v1"
CONTRACT_PATH = "results/experiment_9796_v828_contract.json"
CONTRACT_PIN = "sha256:f170b580a3c5659f8e6d286363f652e7bd9d79000fd6fd884d951c5a97f2254a"
PARITY_PATH = "results/experiment_9788_v827_halueval_admission.json"
PARITY_PIN = "sha256:44868fdf6b91731c70830bab0bd678aeb948bcce3775747ef5ca1275a9f6593c"
SOURCE_IDS = [9774, 9763, 9786, 9777, 9778]
VIEW_FIELDS = dict(static="static_feature_view_reference", online="online_stream_view_reference")
VIEW_PINS = dict(
    static="sha256:297d00bd5f113c883f002e801421896519e98a0c3cd9b6ac54101c646acd5bbf",
    online="sha256:d52c2950adf93aa7c6bab99281664bd25241a0210fe05d27d13be8d537b86368",
)
QA_NAMES = ["cold_replay", "verifier_check", "row_lint"]
REQUIRED = [
    "owned_pytest",
    "zero_preexisting_importers",
    "ruff",
    "format",
    "mypy",
    "spec",
    "owned_statement_coverage",
    *QA_NAMES,
]


def progress(phase: str) -> None:
    """Flush boundaries so authentication and child checks remain observable."""
    print("[exp9797] " + phase, flush=True)


def authenticate(reference: Json) -> None:
    """Refuse annotation paths before hashing, since hashing itself opens a file."""
    path = Path(reference["path"])
    previous.require("label" not in str(path.resolve()).lower(), "label_file_access_forbidden")
    previous.require(sha256_file(path) == reference["sha256"], "evidence_hash_drift")


def source(root: Path) -> Json:
    """Check the retention chain and every direct public sidecar before reading features."""
    contract_ref = dict(path=str(root / CONTRACT_PATH), sha256=CONTRACT_PIN)
    parity_ref = dict(path=str(root / PARITY_PATH), sha256=PARITY_PIN)
    contract = previous.read(contract_ref)
    references = [contract_ref, parity_ref]
    artifacts = []
    previous.require(
        contract["contract_ready_score"] == contract["v827_all_general_shards_retained_score"] == 1,
        "retention_not_ready",
    )
    for number, (path, digest) in zip(SOURCE_IDS, previous.PINS.items(), strict=True):
        reference = dict(path=str(root / path), sha256=digest)
        previous.require(
            contract[f"retained_exp{number}_reference"] == reference, "retention_drift"
        )
        artifacts.append(previous.read(reference))
    references.extend([contract["work_reference"], *contract["compact_table_references"]])
    for artifact in artifacts:
        references.extend(
            artifact[field]
            for field in [
                "work_reference",
                "runtime_reference",
                "shard_feature_table_reference",
                "raw_pair_manifest_reference",
                "seal_reference",
                "public_roster_reference",
            ]
            if field in artifact
        )
    parity = previous.read(parity_ref)
    views = {key: parity[field] for key, field in VIEW_FIELDS.items()}
    previous.require(
        all(views[key]["sha256"] == VIEW_PINS[key] for key in views), "parity_pin_drift"
    )
    references.extend(views.values())
    for reference in references:
        authenticate(reference)
    work = previous.source(root)
    work["source_references"].extend(references)
    work["exp9788_views"] = views
    return work


def view_diff(actual: Any, expected: Any) -> float:
    """Compare feature numbers while keeping roster identities and table structure exact."""
    if isinstance(actual, dict):
        previous.require(
            isinstance(expected, dict) and actual.keys() == expected.keys(), "view_keys_drift"
        )
        return max((view_diff(v, expected[k]) for k, v in actual.items()), default=0.0)
    if isinstance(actual, list):
        previous.require(
            isinstance(expected, list) and len(actual) == len(expected), "view_length_drift"
        )
        return max((view_diff(a, b) for a, b in zip(actual, expected, strict=True)), default=0.0)
    if isinstance(actual, float):
        previous.require(
            isinstance(expected, int | float) and math.isfinite(actual) and math.isfinite(expected),
            "view_nonfinite",
        )
        return abs(actual - float(expected))
    previous.require(actual == expected, "view_identity_drift")
    return 0.0


def admit(work: Json) -> Json:
    """Cold-reduce all raw pairs before consulting prior views solely for parity."""
    data = previous.admit(work)
    differences = {
        key: view_diff(data[key], previous.read(work["exp9788_views"][key])) for key in VIEW_FIELDS
    }
    maximum = max(differences.values())
    previous.require(maximum <= 1e-12, "cross_run_feature_drift")
    data["cross_run_vs_exp9788_max_abs_diff"] = maximum
    return data


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Use actual AST consumers and zero-exclusion coverage for this milestone only."""
    raw.mkdir(parents=True, exist_ok=True)
    consumers = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in consumers if p.startswith("tests/"))})
    py = str(ROOT / ".venv/bin/python")
    commands = [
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
    checks = [command(name, argv, raw / "logs", 300) for name, argv in commands]
    checks.append(dict(name="zero_preexisting_importers", passed=not consumers, observed=consumers))
    cov = Coverage(data_file=str(raw / "coverage"), config_file=False)
    cov.load()
    files: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), missing=missing, excluded=excluded)
        )
    total = sum(row["statements"] for row in files)
    missing_total = sum(len(row["missing"]) for row in files)
    coverage = dict(
        percent_covered=100 * (total - missing_total) / total if total else 0.0,
        excluded=sum(len(row["excluded"]) for row in files),
        per_file=files,
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and missing_total == 0 and coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    return checks, coverage


def health_run(raw: Path) -> Json:
    """Retain the full historical suite outcome under a safety cap, without gating on it."""
    receipt = command(
        "repository_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], raw, 120
    )
    failures = [
        line
        for key in ["stdout_reference", "stderr_reference"]
        for line in Path(receipt[key]["path"]).read_text(errors="replace").splitlines()
        if re.search(r"FAILED|ERROR|^E ", line)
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


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    """Only executed current-code checks and authenticated evidence determine readiness."""
    return int(
        len(data.get("rows", [])) == 900
        and len(data.get("recompute_rows", [])) == 90
        and data.get("max_abs_recompute_diff", math.inf) <= 1e-12
        and data.get("cross_run_vs_exp9788_max_abs_diff", math.inf) <= 1e-12
        and set(REQUIRED) <= {row["name"] for row in checks}
        and all(row["passed"] for row in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("excluded") == 0
    )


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
    """Reuse proven feature publication, then explicitly bind every current-task claim."""
    value = previous.build(
        work, data, checks, coverage, health, raw, date, duration, phases, started
    )
    score = ready(data, checks, coverage)
    verdict = "positive" if score else "null"
    value.update(
        experiment_id=9797,
        milestone="2026.12.828",
        task_id="exp9797-halueval-admission",
        random_seed=828797,
        MODEL_SPECS=[],
        target_model="not_applicable_no_model_load",
        inference_substrate="cpu_halueval_admission_v828",
        gate_policy=POLICY,
        honest_verdict="complete_" + verdict + "_v828_halueval_admission",
        verdict_class=verdict,
        admission_ready_score=score,
        cross_run_vs_exp9788_max_abs_diff=data["cross_run_vs_exp9788_max_abs_diff"],
        code_references=[previous.ref(ROOT / p) for p in [*OWNED, TEST]],
        methodology="Deterministic synthesis of authenticated retained HaluEval/general evidence. "
        "All 90 archived float32 conditional/unconditional NPY pairs cold-reduced in float64; "
        "both feature-only views independently compared with Exp9788. No model load, training, "
        "generation, evaluator annotation access or predictive efficacy claim.",
    )
    value["runner_identity"]["cli"] = CLI
    value["preconditions_checked"].update(
        exp9796_retention_authenticated=True, exp9788_views_authenticated=True
    )
    value["current_work_receipts"] = [
        build_current_work_receipt(
            run_id=raw.name,
            owner_pid=os.getpid(),
            events=[],
            inference_substrate="cpu_halueval_admission_v828",
            inference_substrate_details=dict(
                operation="authenticated_archived_tensor_reduction", generated_tokens=0
            ),
            inference_substrate_class="no_model_load",
            execution_venue="host",
            started_monotonic_ns=started,
            ended_monotonic_ns=time.monotonic_ns(),
        )
    ]
    return value


def replay(path: Path) -> Json:
    """Reauthenticate and cold-reduce inputs instead of trusting attacker-rehashed claims."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        previous.require(checksum == canonical_hash(value), "artifact_checksum_drift")
        for reference in [*value["source_references"], *value["code_references"]]:
            authenticate(reference)
        work = previous.read(value["work_reference"])
        previous.require(work == source(Path(work["root"])), "work_source_drift")
        data = admit(work)
        for key, field in VIEW_FIELDS.items():
            previous.require(previous.read(value[field]) == data[key], "view_drift")
        score = ready(data, value["gate_check_summary"], value["owned_statement_coverage"])
        verdict = "positive" if score else "null"
        expected = dict(
            experiment_id=9797,
            milestone="2026.12.828",
            task_id="exp9797-halueval-admission",
            random_seed=828797,
            target_model="not_applicable_no_model_load",
            MODEL_SPECS=[],
            inference_substrate="cpu_halueval_admission_v828",
            inference_substrate_class="no_model_load",
            task_classification="synthesis_only",
            generated_tokens=0,
            verifier_is_oracle=False,
            gate_policy=POLICY,
            label_access_count=0,
            admission_ready_score=score,
            verdict_class=verdict,
            honest_verdict="complete_" + verdict + "_v828_halueval_admission",
            admitted_question_count=900,
            admitted_response_count=900,
            designated_raw_pair_count=90,
            max_abs_recompute_diff=data["max_abs_recompute_diff"],
            cross_run_vs_exp9788_max_abs_diff=data["cross_run_vs_exp9788_max_abs_diff"],
            rows=data["recompute_rows"],
            per_unit_rows=data["recompute_rows"],
        )
        previous.require(all(value.get(k) == v for k, v in expected.items()), "aggregate_drift")
        return dict(passed=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None) -> int:
    """Qualify current code, verify candidate bytes, then record historical health."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261204")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    began, started = time.monotonic(), time.monotonic_ns()
    stop = threading.Event()
    thread = threading.Thread(target=previous.heartbeat, args=(stop, began), daemon=True)
    thread.start()
    try:
        if args.verify:
            outcome = replay(args.verify)
            print(json.dumps(outcome), flush=True)
            return int(not outcome["passed"])
        if args.date != "20261204":
            parser.error("date must be 20261204")
        raw = args.raw or args.output.parent / "raw" / NAME / str(time.time_ns())
        progress("authentication_before")
        work = source(ROOT)
        phases = dict(authentication_complete=time.monotonic() - began)
        progress("authentication_after cold_admission_before")
        data = admit(work)
        phases["admission_complete"] = time.monotonic() - began
        progress("cold_admission_after owned_gates_before")
        checks, coverage = qualify(raw / "checks")
        phases["owned_gates_complete"] = time.monotonic() - began
        candidate = raw / "candidate.json"
        py = str(ROOT / ".venv/bin/python")
        for stage in ["preflight", "qualified"]:
            progress(stage + "_candidate_before")
            value = build(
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
            )
            previous.publish(candidate, value)
            for name, argv_ in [
                ("cold_replay", [str(ROOT / CLI), "--verify", str(candidate)]),
                ("verifier_check", ["scripts/adversarial_verify.py", str(candidate), "--json"]),
                (
                    "row_lint",
                    ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
                ),
            ]:
                receipt = command(name, [py, *argv_], raw / "qa" / stage, 600)
                if name == "verifier_check":
                    receipt = verifier_check(receipt)
                    receipt["max_severity"] = max(
                        [
                            0,
                            *[
                                row["max_severity"]
                                for row in receipt.get("verifier_report", {}).get("reports", [])
                            ],
                        ]
                    )
                checks[:] = [row for row in checks if row["name"] != name] + [receipt]
            progress(stage + "_candidate_after")
        phases["artifact_gates_complete"] = time.monotonic() - began
        progress("owned_gates_after health_run_before")
        health = health_run(raw / "health")
        phases["health_complete"] = time.monotonic() - began
        progress("health_run_after publication_before")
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
        previous.publish(args.output, value)
        progress("publication_after " + value["honest_verdict"])
        return int(not value["admission_ready_score"])
    finally:
        stop.set()
        thread.join()
