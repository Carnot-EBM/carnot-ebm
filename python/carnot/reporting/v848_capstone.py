"""Reconcile every V848 slot while preserving missing and rejected science."""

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
    verifier_check as verifier_check,
)
from carnot.reporting.v842_capstone_evidence import authenticate_tree, model_provenance
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
MILESTONE, POLICY = "2026.12.848", "current_milestone_only_v1"
NAME = "experiment_10074_v848_capstone"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v848_capstone_10074.py"
CONFIG = "openspec/change-proposals/v848-capstone-inputs.json"
OWNED = ["python/carnot/reporting/v848_capstone.py", CLI]
CONFIG_PIN: str | None = "sha256:adebd4006395f8aeda58f087922dad5390ac6987028101181ceb330f419acd03"
PINS = {
    "prior": "sha256:c65cce10e396f44183fa4e0cb9994c8fb564ffb78e32a57157e164749a7c29e9",
    "prior_manifest": "sha256:838d459fbbc1cf9db1719604b96073b385333f3a7e9eb24958bbdb892273590f",
}
TASK_IDS = [
    "exp10061-contract",
    "exp10062-ai2science-cohort-authority",
    "exp10063-victris-scrc-ctrc-tbik",
    "exp10064-causal-factorial-pad-vs-batch",
    "exp10065-codeagent-native-service-cost",
    "exp10066-ai2science-logits-a",
    "exp10067-ai2science-logits-b",
    "exp10068-ai2science-admission",
    "exp10069-ai2science-prospective-energy",
    "exp10070-ai2science-shifted-self-learning",
    "exp10071-ai2science-decision-audit",
    "exp10072-ai2science-rust-parity",
    "exp10073-sixteen-benchmark-regime-synthesis",
    "exp10074-capstone",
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
    causal_factorial_4cell_summary=10064,
    codeagent_native_cost_summary=10065,
    ai2science_cohort_and_shards_summary=10062,
    ai2science_science_summary=10071,
    ai2science_rust_parity_summary=10072,
    sixteen_benchmark_synthesis_summary=10073,
    shifted_learning_summary=10070,
    victris_summary=10063,
)
CONTINUATION = dict(
    factorial="Keep all four pad and batch cells. Require paired contrasts before causal claims. Retain null results and interaction limits.",
    native_cost="Keep complete Code-Agent native service and adaptation costs. Timing stays descriptive. Require measured service gains before acceleration claims.",
    cohort="Keep sealed ARC-Challenge roles, both shards, and independent admission. Retain unknown pretraining exposure.",
    science="Keep the ARC-Challenge TEST300 null. Retain empty acceptance, paired contrasts, multiplicity controls, and sampling assumptions.",
    parity="Resolve flagged Rust diagnostics before qualified 26-head zero-unsafe parity claims. Parity does not establish efficacy or acceleration.",
    synthesis="Keep the authenticated 16-benchmark N=4580 null. Retain dependent cohorts, missing cells, regime strata, and leave-one-out sensitivity.",
    learning="Separate pad configuration shift from Code-Agent to ARC-Challenge domain shift. Require blinded tests, delayed feedback, PACE shadow, and recovery.",
    victris="Keep the Victris v49 offline null. Require external heldout matches within the external 1000 ms reply budget.",
    publication="Require stable G1-G4 and independent replication. Administrative readiness does not establish scientific efficacy.",
)


def progress(phase: str) -> None:
    """Flush boundaries so the supervisor can see progress during long child calls."""
    print(f"{datetime.now(UTC).isoformat()} [exp10074] phase={phase}", flush=True)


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
        identity_check_count=6,
        identity_issue_count=len(identities),
        authentication_issue_count=len(authentication),
    )
    return row, value


def inspect(config_path: Path, raw: Path) -> Json:
    """Retain all slots and hash historical lineage without executing old producers."""
    config_ref = ref(config_path)
    if CONFIG_PIN is not None and config_ref["sha256"] != CONFIG_PIN:
        raise ValueError("manifest_drift")
    config = read(config_ref)
    tasks = config["tasks"]
    if (
        config["milestone"] != MILESTONE
        or config["gate_policy"] != POLICY
        or type(config["random_seed"]) is not int
        or config["random_seed"] != 10074
        or [t["experiment_id"] for t in tasks] != list(range(10061, 10075))
        or any(type(t["experiment_id"]) is not int for t in tasks)
        or [t["task_id"] for t in tasks] != TASK_IDS
        or type(config["historical_lineage_count"]) is not int
        or config["historical_lineage_count"] != 59
        or [h["generation"] for h in config["history"]] != list(range(789, 848))
    ):
        raise ValueError("contract_drift")
    for key, expected in PINS.items():
        if config["anchors"][key]["sha256"] != expected:
            raise ValueError("anchor_drift: " + key)
    issues, rows, values = [], [], {}
    sources = [
        config_ref,
        *config["anchors"].values(),
        *([config["retained_cohort"]] if config.get("retained_cohort") else []),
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
    prior: Json = {}
    if not issues:
        prior = read(config["anchors"]["prior"])
    if config.get("retained_cohort"):
        values[10062] = read(config["retained_cohort"])
    summaries = science_summaries(values, rows, prior, raw)
    self_identity = dict(
        experiment_id=10074,
        task_id="exp10074-capstone",
        milestone=MILESTONE,
        random_seed=10074,
        gate_policy=POLICY,
        verdict_class="null",
        honest_verdict="identity_only_pending_owned_checks",
        target_model="not_applicable_no_model_load",
    )
    self_identity["reproducibility_checksum"] = checksum(self_identity)
    self_reference = table(raw, "capstone_identity", self_identity)
    self_row, _ = outcome(dict(experiment_id=10074, task_id=TASK_IDS[-1], reference=self_reference))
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
        preserved_v847_anchors=config["anchors"],
        sidecars=dict(
            lineage=table(raw, "lineage", config["history"]), sources=table(raw, "sources", sources)
        ),
    )
    work["work_reference"] = table(raw, "work", work)
    progress("compact_sidecars_written")
    return work


def science_summaries(values: dict[int, Json], rows: list[Json], prior: Json, raw: Path) -> Json:
    """Keep measured facts separate from rejected reports and intended study sizes."""
    summaries: Json = {}
    for name, number in SUMMARY_SOURCES.items():
        row, reported = rows[number - 10061], values[number]
        admitted = row["producer_authenticated"] and row["disposition"] in ("passed", "null")
        value = reported if admitted else {}
        measured = {
            k: x
            for k, x in value.items()
            if k.endswith(("_summary", "_metrics", "_contrasts")) or not isinstance(x, (dict, list))
        }
        retained = {
            k: x
            for k, x in reported.items()
            if k
            not in (
                "rows",
                "per_unit_rows",
                "health_run",
                "gate_check_summary",
                "heldout_rows",
                "tick_samples_ms",
            )
        }
        summaries[name] = dict(
            source_experiment=number,
            disposition=row["disposition"],
            measurements=row["reference"],
            measured_summary_reference=table(raw, name, measured),
            reported_summary_reference=table(raw, name + "_reported", retained),
            measured_outcome_available=bool(value),
            target_model=model_provenance(value),
            scientific_success_inferred=False,
            current_measurement=False,
            gate_policy=POLICY,
            qualification_observed=bool(admitted and row["disposition"] == "passed"),
            **{
                k: x
                for k, x in measured.items()
                if k
                not in (
                    "gate_policy",
                    "target_model",
                    "current_measurement",
                    "scientific_success_inferred",
                    "qualification_observed",
                )
                and not isinstance(x, (dict, list))
            },
        )
    cohort = values[10062] if rows[1]["producer_authenticated"] else {}
    audit = (
        values[10071]
        if rows[10]["producer_authenticated"] and rows[10]["disposition"] in ("passed", "null")
        else {}
    )
    summaries["pad1024_runtime_summary"] = prior.get("pad1024_runtime_summary", {})
    summaries["ai2science_cohort_and_shards_summary"].update(
        dataset="ARC-Challenge",
        cohort_source_experiment=10062,
        cohort_size=cohort.get(
            "selected_item_count", cohort.get("cohort_size", cohort.get("item_count"))
        ),
        split_counts=cohort.get("split_counts"),
        shards=rows[5:7],
        admission=rows[7],
        claim_scope="Cohort qualification does not establish detector efficacy.",
    )
    summaries["ai2science_science_summary"].update(
        test_sample_size=audit.get("test_sample_size", audit.get("test_item_count")),
        audit_source=rows[10],
        static_and_transfer_source=rows[8],
        claim_scope="Keep the source audit null. Missing or rejected evidence establishes no efficacy.",
    )
    summaries["sixteen_benchmark_synthesis_summary"].update(
        intended_benchmark_count=16,
        intended_total_sealed_test_items=4580,
        aggregation_only=True,
        dependency_caveats=[
            "Keep dependent cohorts, missing cells, regime strata, leave-one-out sensitivity, and independent replication explicit."
        ],
    )
    summaries["shifted_learning_summary"].update(
        contrasts=[
            "pad512 to pad1024 configuration shift",
            "Code-Agent to ARC-Challenge cross-domain",
        ],
        pace_shadow_required=True,
    )
    summaries["causal_factorial_4cell_summary"].update(
        measured_cell_count=len(values[10064].get("completed_cells", []))
        if rows[3]["producer_authenticated"] and rows[3]["disposition"] in ("passed", "null")
        else 0,
        causal_L_pad_contrast=[512, 1024],
        native_L_pad=1024,
        design="2x2 L_pad vs n_batch/n_ubatch",
        intended_cell_count=4,
        factorial_closure_inferred=False,
        timings_affect_gate=False,
    )
    summaries["codeagent_native_cost_summary"].update(native_L_pad=1024, timings_affect_gate=False)
    summaries["ai2science_rust_parity_summary"].update(
        intended_head_count=26, required_unsafe_count=0
    )
    summaries["victris_summary"].update(generation=49, external_reply_budget_ms=1000)
    progress("measured_summary_compact_sidecars_written")
    return summaries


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
        and all(
            type(publication.get("gates", {}).get(f"G{i}", {}).get("pass")) is bool
            for i in range(1, 5)
        )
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
        "blocked_v848_upstream_reconciliation"
        if verdict == "blocked"
        else f"complete_{verdict}_v848_reconciliation"
    )
    rows = [
        *work["outcomes"],
        dict(
            work["self_identity_row"],
            experiment_id=10074,
            task_id="exp10074-capstone",
            milestone=MILESTONE,
            random_seed=10074,
            verdict_class=verdict,
            honest_verdict=honest,
            gate_policy=POLICY,
            target_model="not_applicable_no_model_load",
            scientific_success_inferred=False,
            disposition="passed" if verdict == "positive" else verdict,
        ),
    ]
    value = dict(
        experiment_id=10074,
        task_id="exp10074-capstone",
        milestone=MILESTONE,
        gate_policy=POLICY,
        random_seed=10074,
        run_date=date,
        duration_s=duration,
        target_model="not_applicable_no_model_load",
        MODEL_SPECS=[],
        inference_substrate_class="no_model_load",
        inference_substrate="no_model_load_v848_capstone",
        verifier_is_oracle=False,
        generated_tokens=0,
        task_classification="synthesis_only",
        verdict_class=verdict,
        honest_verdict=honest,
        methodology="Authenticate all fourteen outcomes. Measure no new science. Owned checks determine readiness. Missing outcomes stay unknown. External blocks stay blocked.",
        reconciliation_ready_score=int(passed),
        health_run=dict(health, affects_gate=False),
        gate_check_summary=checks,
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
        preserved_v847_anchors=work["preserved_v847_anchors"],
        outcome_rows=rows,
        rows=rows,
        per_unit_rows=rows,
        work_reference=work["work_reference"],
        compact_table_references=work["sidecars"],
        code_references={p: ref(ROOT / p) for p in [*OWNED, TEST]},
        continuation_decisions={
            k: dict(
                target_milestone="2026.12.849",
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
    assert value["milestone"] == "2026.12.848" and value["task_id"] == "exp10074-capstone"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 10074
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
        value["gate_check_summary"],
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
    parser.add_argument("--date", default="20261210")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        replay(args.replay)
        return 0
    if args.date != "20261210":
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
    if not all(r["passed"] for r in [*checks, *final]):
        progress("publication_rejected_final_checks")
        return 1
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
            "tests/python/test_v847_capstone_10060.py",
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
