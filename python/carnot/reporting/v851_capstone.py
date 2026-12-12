"""Reconcile every V851 slot while preserving missing and rejected science."""

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
import time
from typing import Any

from coverage import Coverage

from carnot.reporting.v836_capstone import (
    atomic_json,
    checksum,
    guard,
    read,
    ref,
    resolve,
    table,
)
from carnot.reporting.v842_capstone import (
    PHASES as PHASES,
    phase_timings,
)
from carnot.reporting.v842_capstone_evidence import authenticate_tree, model_provenance
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
MILESTONE, POLICY = "2026.12.851", "current_milestone_only_v1"
NAME = "experiment_10116_v851_capstone"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v851_capstone_10116.py"
CONFIG = "openspec/change-proposals/v851-capstone-inputs.json"
OWNED = ["python/carnot/reporting/v851_capstone.py", CLI]
CONFIG_PIN: str | None = "sha256:8c57769e27259861b234d00006bece8702bda6c671220a9beefa45a128d72eff"
PINS = {
    "prior": "sha256:f9fb918ea24de4d081d1672ffe5d847a57e0f1d39bcdb69280ac854a45eaf931",
    "prior_manifest": "sha256:b76553657a6fff1f559d9f62679c31c8e940bb8ce0664315833c7c88028690e8",
}
TASK_IDS = [
    "exp10103-contract",
    "exp10104-ragtruth-qa-cohort-authority",
    "exp10105-victris-compcrc-rankgap-ragcov-kanhw",
    "exp10106-ragtruth-data2txt-c2-complete-cost",
    "exp10107-ragtruth-summary-rust-parity",
    "exp10108-ragtruth-qa-logits-a",
    "exp10109-ragtruth-qa-logits-b",
    "exp10110-ragtruth-qa-logits-c",
    "exp10111-ragtruth-qa-admission",
    "exp10112-ragtruth-qa-prospective-energy",
    "exp10113-ragtruth-qa-shifted-self-learning",
    "exp10114-ragtruth-qa-decision-audit",
    "exp10115-nineteen-benchmark-regime-synthesis",
    "exp10116-capstone",
]

REQUIRED = (
    "owned_tests",
    "ast_importer_check",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "owned_coverage",
    "cold_replay",
    "adversarial",
    "strict_rows",
)
SUMMARY_SOURCES = dict(
    c2_complete_cost_summary=10106,
    ragtruth_summary_rust_parity_summary=10107,
    ragtruth_qa_science_summary=10114,
    nineteen_benchmark_synthesis_summary=10115,
    victris_summary=10105,
)
CONTINUATION = dict(
    native_cost="Retain measured Data2txt C2 complete service cost. Include adaptation and service work in new cohort costs. Keep timing descriptive.",
    parity="Require RAGTruth/QA 29-head and 5-token-head pure-Rust parity with zero unsafe blocks. Retain the rejected Summary 28-head/4-token-head receipt.",
    authority="Seal the next unexposed non-RAGTruth reasoning authority, such as Qwen/ProcessBench. Keep pretraining exposure unknown. Never reuse exposed TEST180 labels.",
    science="Keep RAGTruth/QA TEST180 nulls, span and severity limits, and multiplicity controls. Infer no efficacy from qualification.",
    synthesis="Retain the 19-benchmark N=5120 synthesis null, dependent cohorts, missing cells, regime strata, and sensitivity limits.",
    learning="Separate pad configuration shift from cross-domain shift. Require blinded tests, delayed feedback, and PACE shadow recovery.",
    victris="Keep the Victris v52 offline null. Require external heldout matches within the external 1000 ms reply budget.",
    publication="Require stable G1-G4 and independent replication. Administrative readiness does not establish scientific efficacy.",
)


def progress(phase: str) -> None:
    """Flush boundaries so the supervisor can see progress during long child calls."""
    print(f"{datetime.now(UTC).isoformat()} [exp10116] phase={phase}", flush=True)


def run(name: str, argv: list[str], logs: Path, *, deadline: float = 600) -> Json:
    """Keep child output and stop its process group when its safety limit expires."""
    progress(name + "_before")
    logs.mkdir(parents=True, exist_ok=True)
    start, timed_out = time.monotonic(), False
    out, err = logs / (name + ".stdout"), logs / (name + ".stderr")
    with out.open("w") as stdout, err.open("w") as stderr:
        child = subprocess.Popen(
            argv, cwd=ROOT, stdout=stdout, stderr=stderr, start_new_session=True
        )
        while child.poll() is None:
            remaining = deadline - (time.monotonic() - start)
            if remaining <= 0:
                timed_out = True
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                break
            try:
                child.wait(timeout=min(30, remaining))
            except subprocess.TimeoutExpired:
                progress(name + "_heartbeat")
    result = dict(
        name=name,
        argv=argv,
        exit_code=child.returncode,
        passed=child.returncode == 0 and not timed_out,
        timed_out=timed_out,
        wall_time_s=time.monotonic() - start,
        stdout_reference=ref(out),
        stderr_reference=ref(err),
    )
    progress(name + "_after")
    return result


def outcome(task: Json) -> tuple[Json, Json]:
    """Authenticate producer bytes and identities without treating a diagnostic as science."""
    number, reference = task["experiment_id"], task["reference"]
    value: Json = {}
    identities: list[str] = []
    authentication: list[str] = []
    disposition = "missing"
    failed_checks: list[Json] = []
    try:
        if reference["sha256"] is None:
            if Path(reference["path"]).exists():
                raise ValueError("missing_input_appeared")
            if task.get("diagnostic_reference"):
                diagnostic = read(task["diagnostic_reference"])
                if (
                    type(diagnostic.get("experiment")) is not int
                    or diagnostic["experiment"] != number
                    or diagnostic.get("schema") != "blocked_gate_check_v1"
                    or diagnostic.get("status") != "blocked"
                ):
                    raise ValueError("blocker_identity")
                disposition = "blocked"
        else:
            loaded = read(reference)
            if not isinstance(loaded, dict):
                raise ValueError("non_object_outcome")
            value = loaded
            identities = [
                key
                for key, expected in dict(
                    experiment_id=number,
                    task_id=task["task_id"],
                    milestone=MILESTONE,
                    gate_policy=POLICY,
                ).items()
                if type(value.get(key)) is not type(expected) or value.get(key) != expected
            ]
            if type(value.get("random_seed")) is not int:
                identities.append("random_seed")
            if not re.fullmatch(
                r"sha256:[0-9a-f]{64}", str(value.get("reproducibility_checksum", ""))
            ):
                identities.append("reproducibility_checksum")
            authentication.extend(identities)
            disposition = {
                "positive": "passed",
                "circular_positive": "passed",
                "null": "null",
                "blocked": "blocked",
                "partial": "blocked",
            }.get(str(value.get("verdict_class")), "disqualified")
            if value.get("status") == "blocked" or str(value.get("honest_verdict", "")).startswith(
                "blocked_"
            ):
                disposition = "blocked"
            producer_checks = value.get("gate_check_summary", [])
            producer_checks = (
                producer_checks.get("checks", [])
                if isinstance(producer_checks, dict)
                else producer_checks
            )
            producer_checks = producer_checks if isinstance(producer_checks, list) else []
            failed_checks = [
                r for r in producer_checks if isinstance(r, dict) and r.get("passed") is False
            ]
            if number == 10105 and value.get("external_1000ms_budget_passed") is False:
                failed_checks.append(
                    dict(name="external_reply_budget", passed=False, limit_ms=1000)
                )
            if failed_checks:
                disposition = "blocked"
            if identities or value.get("flagged_adversarial") or value.get("corrigendum_pending"):
                disposition = "disqualified"
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        authentication.append(str(error))
        disposition = "disqualified"
    if not value:
        identities = [
            "milestone",
            "task_id",
            "experiment_id",
            "random_seed",
            "reproducibility_checksum",
            "gate_policy",
        ]
    row = dict(
        experiment_id=number,
        task_id=task["task_id"],
        milestone=MILESTONE,
        random_seed=value.get("random_seed") if type(value.get("random_seed")) is int else number,
        checksum_authentication_basis="producer_declared_sha256_bound_to_pinned_bytes",
        reported_random_seed=value.get("random_seed"),
        reported_experiment_id=value.get("experiment_id"),
        reported_task_id=value.get("task_id"),
        reported_milestone=value.get("milestone"),
        reported_gate_policy=value.get("gate_policy"),
        reproducibility_checksum=value.get("reproducibility_checksum"),
        reference=reference,
        diagnostic_reference=task.get("diagnostic_reference"),
        identity_basis="producer" if value else "contract_slot_only_no_producer_identity",
        producer_authenticated=bool(value) and not identities and not authentication,
        identity_issues=identities,
        authentication_issues=authentication,
        disposition=disposition,
        reported_verdict_class=value.get("verdict_class"),
        verdict_class=value.get("verdict_class")
        if disposition in ("passed", "null")
        else "blocked"
        if disposition in ("missing", "blocked")
        else "disqualified",
        honest_verdict=value.get("honest_verdict", "blocked_missing_producer"),
        gate_policy=POLICY,
        target_model=model_provenance(value),
        scientific_success_inferred=False,
        upstream_blocker=dict(
            reported_verdict_class=value.get("verdict_class"),
            honest_verdict=value.get("honest_verdict"),
            blocker=value.get("blocker"),
            failed_checks=failed_checks,
            execution_blocker=value.get("execution_blocker"),
            failed_upstream=value.get("failed_upstream"),
            blocked_diagnostic_contract=value.get("blocked_diagnostic_contract"),
            authentication_issues=authentication,
            diagnostic_reference=task.get("diagnostic_reference"),
        ),
        identity_check_count=6,
        identity_issue_count=len(identities),
        authentication_issue_count=len(authentication),
    )
    return row, value


def inspect(config_path: Path, raw: Path) -> Json:
    """Retain all slots and hash historical lineage without executing old producers."""
    progress("artifact_auth_before")
    config_ref = ref(config_path)
    if CONFIG_PIN is not None and config_ref["sha256"] != CONFIG_PIN:
        raise ValueError("manifest_drift")
    config = read(config_ref)
    tasks = config["tasks"]
    if (
        config["milestone"] != MILESTONE
        or config["gate_policy"] != POLICY
        or type(config["random_seed"]) is not int
        or config["random_seed"] != 10116
        or [t["experiment_id"] for t in tasks] != list(range(10103, 10117))
        or any(type(t["experiment_id"]) is not int for t in tasks)
        or [t["task_id"] for t in tasks] != TASK_IDS
        or type(config["historical_lineage_count"]) is not int
        or config["historical_lineage_count"] != 62
        or [h["generation"] for h in config["history"]] != list(range(789, 851))
    ):
        raise ValueError("contract_drift")
    for key, expected in PINS.items():
        if config["anchors"][key]["sha256"] != expected:
            raise ValueError("anchor_drift: " + key)
    issues, rows, values = [], [], {}
    sources = [
        config_ref,
        *config["anchors"].values(),
        *(
            [config["historical_contract_reference"]]
            if config.get("historical_contract_reference")
            else []
        ),
        *(r for h in config["history"] for r in h["sources"].values()),
        *(ref(ROOT / p) for p in [*OWNED, TEST]),
    ]
    for index, reference in enumerate(sources):
        try:
            resolve(reference)
        except (OSError, ValueError) as error:
            issues.append(dict(reference=reference, error=str(error)))
        if index % 20 == 0:
            progress(f"lineage_{index}_of_{len(sources)}")
    for task in tasks[:-1]:
        progress(f"outcome_{task['experiment_id']}_before")
        row, value = outcome(task)
        rows.append(row)
        values[task["experiment_id"]] = value
        issues.extend(
            dict(experiment_id=task["experiment_id"], error=x) for x in row["authentication_issues"]
        )
        progress(f"outcome_{task['experiment_id']}_after")
    summaries = science_summaries(values, rows, raw)
    self_identity = dict(
        experiment_id=10116,
        task_id="exp10116-capstone",
        milestone=MILESTONE,
        random_seed=10116,
        gate_policy=POLICY,
        verdict_class="null",
        honest_verdict="identity_only_pending_owned_checks",
        target_model="not_applicable_no_model_load",
    )
    self_identity["reproducibility_checksum"] = checksum(self_identity)
    self_reference = table(raw, "capstone_identity", self_identity)
    self_row, _ = outcome(dict(experiment_id=10116, task_id=TASK_IDS[-1], reference=self_reference))
    progress("all_14_outcomes_authenticated_identity_checks_complete")
    work = dict(
        config_reference=config_ref,
        raw=str(raw.absolute()),
        outcomes=rows,
        self_identity_row=self_row,
        summaries=summaries,
        identity_issues=[r for r in rows if r["identity_issues"]],
        authentication_issues=issues,
        historical_lineage_count=len(config["history"]),
        preserved_v850_anchors=config["anchors"],
        sidecars=dict(
            lineage=table(raw, "lineage", config["history"]), sources=table(raw, "sources", sources)
        ),
    )
    work["work_reference"] = table(raw, "work", work)
    progress("compact_sidecars_written")
    progress("artifact_auth_after")
    return work


def science_summaries(values: dict[int, Json], rows: list[Json], raw: Path) -> Json:
    """Keep full source details in sidecars so rejected science cannot become a measured win."""
    summaries: Json = {}
    for name, number in SUMMARY_SOURCES.items():
        row, reported = rows[number - 10103], values[number]
        admitted = row["producer_authenticated"] and row["disposition"] in ("passed", "null")
        measured = reported if admitted else {}
        scalars = {
            k: x
            for k, x in measured.items()
            if not isinstance(x, (dict, list)) and not k.endswith("_score")
        }
        summaries[name] = dict(
            scalars,
            source_experiment=number,
            disposition=row["disposition"],
            measurements=row["reference"],
            measured_summary_reference=table(raw, name, measured),
            reported_summary_reference=table(raw, name + "_reported", reported),
            measured_outcome_available=bool(measured),
            target_model=model_provenance(measured),
            scientific_success_inferred=False,
            current_measurement=False,
            gate_policy=POLICY,
            qualification_observed=bool(admitted and row["disposition"] == "passed"),
        )
    summaries["c2_complete_cost_summary"].update(native_L_pad=1024, timings_affect_gate=False)
    summaries["ragtruth_summary_rust_parity_summary"].update(
        intended_head_count=28, intended_token_head_count=4, required_unsafe_count=0
    )
    summaries["ragtruth_qa_science_summary"].update(
        dataset="RAGTruth/QA",
        intended_test_sample_size=180,
        intended_item_head_count=29,
        intended_token_head_count=5,
        source_experiments=[10104, *range(10108, 10115)],
        dependency_outcomes=rows[1:2] + rows[5:12],
        claim_scope="Retain the audit null, span and severity limits, and multiplicity controls. No efficacy follows from qualification.",
    )
    summaries["nineteen_benchmark_synthesis_summary"].update(
        intended_benchmark_count=19,
        intended_total_sealed_test_items=5120,
        aggregation_only=True,
        dependency_caveats=[
            "Retain dependent cohorts, missing cells, regime strata, and leave-one-out sensitivity. Infer no independent replication."
        ],
    )
    summaries["victris_summary"].update(generation=52, external_reply_budget_ms=1000)
    progress("measured_summary_compact_sidecars_written")
    return summaries


def verifier_check(result: Json) -> Json:
    """Admit clean and info-only reports only when both flags and severity counts agree."""
    try:
        report = read(result["stdout_reference"])
        reports = report["reports"]
        result["passed"] = bool(
            not result["timed_out"]
            and result["exit_code"] in (0, 1)
            and len(reports) >= 1
            and all(
                bool(row.get("loaded"))
                and int(row.get("max_severity", 99)) <= 0
                and row.get("warning_count", 0) == 0
                and row.get("critical_count", 0) == 0
                and all(flag.get("severity") == "info" for flag in row.get("flags", []))
                for row in reports
            )
            and report.get("warning_count", 0) == 0
            and report.get("critical_count", 0) == 0
        )
        result["verifier_report"] = report
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        result["passed"] = False
    result["verifier_validated"] = result["passed"]
    return result


def coverage_result(raw: Path) -> Json:
    """Measure all owned statements with no exclusion patterns or hidden missing lines."""
    tracer = Coverage(data_file=str(raw / ".coverage"), config_file=False)
    tracer.set_option("report:exclude_lines", [])
    tracer.load()
    files: list[Json] = []
    for name in OWNED:
        _, statements, excluded, missing, _ = tracer.analysis2(str(ROOT / name))
        files.append(
            dict(path=name, statements=len(statements), missing=missing, excluded=excluded)
        )
    count = sum(r["statements"] for r in files)
    return dict(
        percent=100 * (count - sum(len(r["missing"]) for r in files)) / max(1, count),
        complete=bool(
            count and all(r["statements"] and not r["missing"] and not r["excluded"] for r in files)
        ),
        files=files,
        data_reference=ref(raw / ".coverage"),
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Run only owned checks and AST-discovered importing tests as current milestone gates."""
    raw.mkdir(parents=True, exist_ok=True)
    progress("ast_importer_check_before")
    found = code_importers(ROOT, OWNED, TEST)
    progress("ast_importer_check_after")
    tests = [TEST, *[p for p in found if p.startswith("tests/")]]
    python = str(ROOT / ".venv/bin/python")
    config = raw / "coverage.ini"
    config.write_text(
        "[run]\ninclude =\n    "
        + "\n    ".join(str(ROOT / p) for p in OWNED)
        + "\n[report]\nexclude_lines =\n"
    )
    commands = [
        (
            "owned_tests",
            [
                "env",
                "-u",
                "COVERAGE_PROCESS_START",
                "-u",
                "COVERAGE_CORE",
                "-u",
                "PYTEST_ADDOPTS",
                "COVERAGE_FILE=" + str(raw / ".coverage"),
                python,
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
        ("ruff", [python, "-m", "ruff", "check", *OWNED, *tests]),
        ("format", [python, "-m", "ruff", "format", "--check", *OWNED, *tests]),
        (
            "mypy",
            [
                python,
                "-m",
                "mypy",
                "--config-file=/dev/null",
                "--strict",
                "--follow-imports=silent",
                "--ignore-missing-imports",
                *OWNED,
            ],
        ),
        ("spec_coverage", [python, "scripts/check_spec_coverage.py", *tests]),
    ]
    checks = [run(name, argv, raw) for name, argv in commands]
    checks.insert(
        1,
        dict(name="ast_importer_check", passed=True, exit_code=0, timed_out=False, importers=found),
    )
    progress("owned_coverage_before")
    coverage = coverage_result(raw)
    checks.append(
        dict(
            name="owned_coverage",
            passed=coverage["complete"] and coverage["percent"] == 100.0,
            exit_code=int(not coverage["complete"]),
            timed_out=False,
        )
    )
    progress("owned_coverage_after")
    return checks, coverage


def build(
    work: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    publication: Json,
    date: str,
    duration: float,
    timings: Json,
    identity: Json,
) -> Json:
    """Separate local code readiness, unconditional reconciliation and scientific evidence."""
    covered = (
        coverage.get("complete") is True
        and coverage.get("percent") == 100.0
        and [r["path"] for r in coverage.get("files", [])] == OWNED
        and all(
            r["statements"] > 0 and not r["missing"] and not r["excluded"]
            for r in coverage["files"]
        )
    )
    passed = bool(
        covered
        and [r["name"] for r in checks] == list(REQUIRED)
        and all(
            r.get("passed") is True
            and not r.get("timed_out")
            and not r.get("not_run")
            and (
                r.get("exit_code") == 0
                or (r["name"] == "adversarial" and r.get("verifier_validated") is True)
            )
            for r in checks
        )
    )
    defective = bool(work["identity_issues"] or work["authentication_issues"])
    blocked = defective or any(
        r["disposition"] in ("missing", "blocked", "disqualified") for r in work["outcomes"]
    )
    verdict = "blocked" if blocked else "disqualified" if not passed else "positive"
    honest = (
        "blocked_v851_upstream_reconciliation"
        if verdict == "blocked"
        else f"complete_{verdict}_v851_reconciliation"
    )
    rows = [
        *work["outcomes"],
        dict(
            work["self_identity_row"],
            experiment_id=10116,
            task_id="exp10116-capstone",
            milestone=MILESTONE,
            random_seed=10116,
            verdict_class=verdict,
            honest_verdict=honest,
            gate_policy=POLICY,
            target_model="not_applicable_no_model_load",
            scientific_success_inferred=False,
            disposition="passed" if verdict == "positive" else verdict,
        ),
    ]
    value = dict(
        experiment_id=10116,
        task_id="exp10116-capstone",
        milestone=MILESTONE,
        gate_policy=POLICY,
        random_seed=10116,
        run_date=date,
        duration_s=duration,
        target_model="not_applicable_no_model_load",
        MODEL_SPECS=[],
        inference_substrate_class="no_model_load",
        inference_substrate="no_model_load_v851_capstone",
        verifier_is_oracle=False,
        generated_tokens=0,
        task_classification="synthesis_only",
        verdict_class=verdict,
        honest_verdict=honest,
        methodology="Authenticate all fourteen outcomes. Measure no new science. Owned checks determine readiness. Missing outcomes stay unknown. External blocks stay blocked.",
        reconciliation_ready_score=int(passed),
        health_run=dict(health, affects_gate=False),
        gate_check_summary=dict(
            gate_policy=POLICY,
            checks=checks,
            upstream_blockers=[
                r
                for r in work["outcomes"]
                if r["disposition"] in ("missing", "blocked", "disqualified")
            ],
            authentication_issues=work["authentication_issues"],
            upstream_affects_owned_readiness=False,
        ),
        owned_statement_coverage=coverage,
        runner_identity=identity,
        phase_timing_basis="Append adjacent time.monotonic spans from runner entry through publication preparation. Serialization follows the final sample. Timing stays descriptive.",
        phase_timings_s=timings,
        phase_monotonic_spans=identity.get("phase_monotonic_spans", []),
        phase_log_reference=identity.get("phase_log_reference"),
        task_timestamps=identity.get("task_timestamps", {}),
        task_clock_reference=identity.get("task_clock_reference"),
        publication_gate_snapshot=publication,
        paper_ready=all(
            publication.get("gates", {}).get(f"G{i}", {}).get("pass") is True for i in range(1, 5)
        ),
        unmet_gates=[
            f"G{i}"
            for i in range(1, 5)
            if publication.get("gates", {}).get(f"G{i}", {}).get("pass") is not True
        ],
        **{
            f"g{i}": publication.get("gates", {}).get(f"G{i}", {}).get("pass", False)
            for i in range(1, 5)
        },
        identity_issues=work["identity_issues"],
        authentication_issues=work["authentication_issues"],
        historical_lineage_count=work["historical_lineage_count"],
        preserved_v850_anchors=work["preserved_v850_anchors"],
        outcome_rows=rows,
        rows=rows,
        per_unit_rows=rows,
        work_reference=work["work_reference"],
        compact_table_references=work["sidecars"],
        code_references={p: ref(ROOT / p) for p in [*OWNED, TEST]},
        continuation_decisions={
            k: dict(
                target_milestone="2026.12.852",
                reopen_conditions=[v],
                retry_honest_null_as_win=False,
                preserved_outcomes_reference=work["work_reference"],
                preserve_source_nulls_limitations_and_claim_boundaries=True,
                gate_policy=POLICY,
            )
            for k, v in CONTINUATION.items()
        },
        flagged_adversarial=False,
        claim_scope="Administrative reconciliation only; no scientific success inferred.",
        **work["summaries"],
    )
    assert value["milestone"] == "2026.12.851" and value["task_id"] == "exp10116-capstone"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 10116
    assert isinstance(value["random_seed"], int)
    value["reproducibility_checksum"] = checksum(value)
    guard(value)
    return value


def replay(path: Path) -> Json:
    """Rebuild claims from authenticated producers so rehashing an invented claim fails."""
    value = json.loads(path.read_bytes())
    if value.get("reproducibility_checksum") != checksum(value):
        raise ValueError("checksum_drift")
    authenticate_tree(value)
    saved = read(value["work_reference"])
    work = inspect(Path(saved["config_reference"]["path"]), Path(saved["raw"]))
    expected = build(
        work,
        value["gate_check_summary"]["checks"],
        value["owned_statement_coverage"],
        value["health_run"],
        value["publication_gate_snapshot"],
        value["run_date"],
        value["duration_s"],
        value["phase_timings_s"],
        value["runner_identity"],
    )
    if value != expected:
        raise ValueError("reduction_drift")
    progress("replay_passed")
    return dict(replay_passed=True, reproducibility_checksum=value["reproducibility_checksum"])


def finish_phase(name: str, boundaries: list[float], raw: Path) -> None:
    """Append each adjacent monotonic span once; timing never establishes readiness."""
    end = time.monotonic()
    span = dict(phase=name, start_monotonic=boundaries[-1], end_monotonic=end)
    with (raw / "phase_spans.jsonl").open("a") as stream:
        stream.write(json.dumps(span, sort_keys=True) + "\n")
        stream.flush()
    boundaries.append(end)
    progress(name + "_after")


def main(
    argv: list[str] | None = None,
    *,
    runner_start: float | None = None,
    runner_wall_start: float | None = None,
    runner_timings: Json | None = None,
) -> int:
    """Qualify current code, retain bounded health receipts and publish every outcome slot."""
    timings = dict.fromkeys(PHASES, 0.0) if runner_timings is None else runner_timings
    start = time.monotonic() if runner_start is None else runner_start
    wall_start = time.time() if runner_wall_start is None else runner_wall_start
    progress("launch_before")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261212")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        replay(args.replay)
        return 0
    if args.date != "20261212":
        raise ValueError("run_date")
    args.output = args.output.absolute()
    raw = args.output.parent / "raw" / NAME / str(time.time_ns())
    raw.mkdir(parents=True)
    boundaries = [start]
    finish_phase("launch", boundaries, raw)
    progress("input_load_before")
    work = inspect(ROOT / CONFIG, raw)
    finish_phase("input_load", boundaries, raw)
    progress("compute_before")
    python = str(ROOT / ".venv/bin/python")
    identity = dict(
        hostname=platform.node(),
        pid=os.getpid(),
        executable=sys.executable,
        python_version=platform.python_version(),
        platform=platform.platform(),
    )
    receipt = run("publication_gates", [python, "scripts/publication_gate.py", "--json"], raw)
    publication = read(receipt["stdout_reference"]) if receipt["passed"] else {}
    publication["measurement_receipt"] = receipt
    finish_phase("compute", boundaries, raw)
    assert time.monotonic() - start <= 3300, "measurement_safety_timeout"
    progress("owned_gates_before")
    checks, coverage = qualify(raw / "validation")
    finish_phase("owned_gates", boundaries, raw)
    candidate = raw / (NAME + ".candidate.json")
    atomic_json(
        candidate,
        build(
            work,
            checks,
            coverage,
            {},
            publication,
            args.date,
            time.monotonic() - start,
            phase_timings([*boundaries, *[boundaries[-1]] * (9 - len(boundaries))]),
            identity,
        ),
    )
    verification = [
        (
            "cold_replay",
            [
                "env",
                "-u",
                "PYTHONPATH",
                "-C",
                "/tmp",
                python,
                "-u",
                str(ROOT / CLI),
                "--replay",
                str(candidate),
            ],
        ),
        ("adversarial", [python, "scripts/adversarial_verify.py", str(candidate), "--json"]),
        (
            "strict_rows",
            [python, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
        ),
    ]
    progress("cold_replay_before")
    checks.append(run(*verification[0], raw))
    finish_phase("cold_replay", boundaries, raw)
    progress("artifact_gates_before")
    for name, command in verification[1:]:
        result = run(name, command, raw)
        checks.append(verifier_check(result) if name == "adversarial" else result)
    atomic_json(
        candidate,
        build(
            work,
            checks,
            coverage,
            {},
            publication,
            args.date,
            time.monotonic() - start,
            phase_timings([*boundaries, *[boundaries[-1]] * (9 - len(boundaries))]),
            identity,
        ),
    )
    final = []
    for name, command in verification:
        result = run("publication_" + name, command, raw)
        final.append(verifier_check(result) if name == "adversarial" else result)
    table(
        raw,
        "publication_receipts",
        dict(receipts=final, candidate_reference=ref(candidate), gate_policy=POLICY),
    )
    finish_phase("artifact_gates", boundaries, raw)
    checks[-3:] = [
        dict(result, name=name) for (name, _), result in zip(verification, final, strict=True)
    ]
    progress("health_run_before")
    health_start = time.monotonic()
    e2e = run(
        "historical_e2e",
        [
            python,
            "-m",
            "pytest",
            "-n0",
            "-o",
            "addopts=",
            "--no-cov",
            "-q",
            "tests/python/test_v850_capstone_10102.py",
            "tests/python/test_hard_exit_learning_qualification_8206.py",
            "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
            "tests/python/test_restricted_decision_audit_8210.py",
        ],
        raw / "health",
        deadline=60,
    )
    repository = run(
        "repository_health",
        [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
        raw / "health",
        deadline=120,
    )
    ran = [e2e, repository]
    health = dict(
        ran=ran,
        passed=[r["name"] for r in ran if r["passed"]],
        failed=[r for r in ran if not r["passed"]],
        timeouts=[r for r in ran if r["timed_out"]],
        failure_detail_references=[
            dict(stdout=r["stdout_reference"], stderr=r.get("stderr_reference"))
            for r in ran
            if not r["passed"]
        ],
        wall_time_s=time.monotonic() - health_start,
        hard_time_limit_s=180,
        affects_gate=False,
    )
    finish_phase("health_run", boundaries, raw)
    progress("publication_before")
    assert time.monotonic() - start <= 4500, "verification_safety_timeout"
    finish_phase("publication", boundaries, raw)
    clock = dict(
        started_at_utc=datetime.fromtimestamp(wall_start, UTC).isoformat(),
        ended_at_utc=datetime.now(UTC).isoformat(),
        wall_time_s=boundaries[-1] - start,
    )
    atomic_json(raw / "task_clock.json", clock)
    identity.update(
        task_timestamps=clock,
        task_clock_reference=ref(raw / "task_clock.json"),
        phase_log_reference=ref(raw / "phase_spans.jsonl"),
        phase_monotonic_spans=[
            dict(phase=n, start_monotonic=a, end_monotonic=b)
            for n, a, b in zip(PHASES, boundaries, boundaries[1:], strict=False)
        ],
    )
    timings.update(phase_timings(boundaries))
    value = build(
        work,
        checks,
        coverage,
        health,
        publication,
        args.date,
        boundaries[-1] - start,
        timings,
        identity,
    )
    assert time.monotonic() - start <= 4800, "publication_safety_timeout"
    atomic_json(args.output, value)
    progress(
        f"published verdict={value['verdict_class']} ready={value['reconciliation_ready_score']} outcomes={len(value['rows'])} coverage={coverage['percent']} bytes={args.output.stat().st_size}"
    )
    return int(value["reconciliation_ready_score"] != 1)
