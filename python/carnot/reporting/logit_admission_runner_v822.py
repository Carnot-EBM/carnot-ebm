"""REQ-REPORT-9729-V822: qualify current admission code and publish replayable custody."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

from coverage import Coverage

from carnot.reporting import logit_admission_v822 as d
from carnot.reporting.current_work_receipt import (
    build_current_work_receipt,
    validate_current_work_receipt,
)
from carnot.reporting.primary_publication import publish_primary
from carnot.reporting.qwen35_single_pass_parity_9687 import run

REQUIRED = ["owned_tests", "ruff_check", "ruff_format", "mypy", "spec_coverage", "owned_coverage"]


def qualify(raw: Path) -> tuple[list[d.Json], d.Json]:
    """Run every test importing owned modules, including outside-checkout CLI children."""
    raw.mkdir(parents=True, exist_ok=True)
    tests = sorted(
        {
            d.TEST,
            *(
                str(p.relative_to(d.ROOT))
                for p in (d.ROOT / "tests/python").rglob("test_*.py")
                if "logit_admission_v822" in p.read_text()
                or "logit_admission_runner_v822" in p.read_text()
            ),
        }
    )
    cfg = raw / "coverage.ini"
    cfg.write_text(
        "[run]\nparallel = true\npatch = subprocess\ninclude =\n"
        + "".join("    " + str(d.ROOT / p) + "\n" for p in d.OWNED)
        + "[report]\nexclude_lines =\n"
    )
    py = str(d.ROOT / ".venv/bin/python")
    commands = [
        (
            "owned_tests",
            [
                "env",
                "--unset=PYTEST_ADDOPTS",
                "COVERAGE_FILE=" + str(raw / ".coverage"),
                py,
                "-m",
                "coverage",
                "run",
                "--rcfile=" + str(cfg),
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
        ("ruff_check", [py, "-m", "ruff", "check", *d.OWNED, *tests]),
        ("ruff_format", [py, "-m", "ruff", "format", "--check", *d.OWNED, *tests]),
        ("mypy", [py, "-m", "mypy", "--strict", "--follow-imports=silent", *d.OWNED]),
        ("spec_coverage", [py, "scripts/check_spec_coverage.py", *tests]),
    ]
    receipts = [run(name, argv, raw / "logs", deadline=240) for name, argv in commands]
    cov = Coverage(data_file=str(raw / ".coverage"), config_file=str(cfg))
    cov.combine(data_paths=[str(raw)], strict=False, keep=True)
    cov.save()
    report = raw / "coverage.json"
    percent = cov.json_report(outfile=str(report))
    files = []
    for path in d.OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(d.ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), missing=missing, excluded=excluded)
        )
    complete = all(r["statements"] and not r["missing"] and not r["excluded"] for r in files)
    coverage = dict(
        complete=complete,
        percent=percent,
        files=files,
        report_reference=d.ref(report),
        data_reference=d.ref(raw / ".coverage"),
    )
    receipts.append(
        dict(
            name="owned_coverage",
            exit_code=0 if complete else 1,
            argv=["coverage", "analysis2"],
            coverage_reference=d.ref(report),
        )
    )
    return receipts, coverage


def decision(work: d.Json, data: d.Json, validation: list[d.Json], coverage: d.Json) -> d.Json:
    """Only complete custody and current owned checks can authorize admission."""
    return dict(
        authority=bool(work["checks"]) and all(r["passed"] for r in work["checks"]),
        complete_custody=bool(data.get("population_checksum")),
        current_code_checks={r["name"] for r in validation} == set(REQUIRED)
        and all(r["exit_code"] == 0 for r in validation)
        and coverage.get("complete") is True,
    )


def build(
    work: d.Json,
    data: d.Json,
    validation: list[d.Json],
    coverage: d.Json,
    health: d.Json,
    raw: Path,
    started: int,
    timings: d.Json,
) -> d.Json:
    """Keep all intended slots even when external custody prevents admission."""
    gates = decision(work, data, validation, coverage)
    ready = int(all(gates.values()))
    verdict = "positive" if ready else "blocked"
    available = {r["unit_id"]: r for s in work["shards"] for r in s.get("rows", [])}
    rows = data.get(
        "rows",
        [
            available.get(
                r["unit_id"],
                dict(
                    r,
                    sibling=r["generator"],
                    status="censored",
                    arm="admission",
                    condition="upstream_unavailable",
                    seed=d.SEED,
                    absolute_metric=0,
                    numerator=0,
                    denominator=1,
                    exclusion_reason=None,
                    censor_reason="upstream_unavailable",
                ),
            )
            for r in work["authority"].get("rows", [])
        ],
    )
    references = {}
    for key in ["static", "online", "raw_reduction_rows"]:
        path = raw / (key + ".json")
        d.atomic_json(path, data.get(key, []))
        references[key] = d.ref(path)
    work_path = raw / "work.json"
    d.atomic_json(work_path, work)
    receipt = build_current_work_receipt(
        run_id=raw.name,
        owner_pid=os.getpid(),
        events=[],
        inference_substrate="aggregation_from_upstream_artifacts",
        inference_substrate_details=dict(
            operation="cached_cpu_raw_vector_reduction_and_role_bound_preprocessing",
            generated_tokens=0,
        ),
        inference_substrate_class="no_model_load"
        if gates["complete_custody"]
        else "blocked_no_run",
        execution_venue="host",
        started_monotonic_ns=started,
        ended_monotonic_ns=time.monotonic_ns(),
    )
    completed = sum(r["status"] == "completed" for r in rows)
    budget = dict(
        intended=900,
        attempted=sum(r["status"] != "censored" for r in rows),
        completed=completed,
        failed=sum(r["status"] == "failed" for r in rows),
        censored=sum(r["status"] == "censored" for r in rows),
        effective_independent_groups=len({r["qid"] for r in rows if r["status"] == "completed"}),
    )
    value = dict(
        experiment_id=9729,
        task_id=d.TASK,
        milestone="2026.12.822",
        run_date="20261202",
        gate_policy=d.POLICY,
        honest_verdict="complete_" + verdict + "_exact_logit_admission",
        verdict_class=verdict,
        admission_ready_score=ready,
        gate_check_summary=work["checks"],
        preconditions_checked=[
            dict(resource=r["path"], available=r["sha256"] is not None, receipt=r)
            for r in work["sources"]
        ],
        rows=rows,
        sample_size_budget=budget,
        verifier_is_oracle=False,
        claim_scope=dict(
            exposure_scope="exposed_development_human_panel",
            independent_generalization_score=0,
            allowed_claims=["exact cohort custody and retained-vector parity"]
            if ready
            else ["terminal blocked custody evidence"],
        ),
        independent_generalization_score=0,
        MODEL_SPECS=[],
        model_invocation_status="not_invoked",
        requested_inference_substrate_class="no_model_load",
        inference_substrate_class=receipt["inference_substrate_class"],
        inference_substrate=receipt["inference_substrate"],
        current_llm_invocations=0,
        generated_tokens=0,
        model_invocation_counts=dict(
            receipt["invocation_counts"],
            current_llm_invocations=0,
            generated_tokens=0,
            **{
                "forward_calls_" + state: 0
                for state in ["attempted", "completed", "failed", "cancelled", "in_flight"]
            },
        ),
        duration_s=(time.monotonic_ns() - started) / 1e9,
        random_seed=d.SEED,
        reproducibility_checksum=d.canonical_hash(
            dict(sources=work["sources"], code=work["code_config_hashes"], seed=d.SEED)
        ),
        source_references=work["sources"],
        code_config_hashes=work["code_config_hashes"],
        current_work_receipts=[receipt],
        validation_receipts=validation,
        required_checks_passed=gates["current_code_checks"],
        acceptance_gates=[
            dict(
                name=k,
                passed=v,
                principle="Complete current-code qualification and exact custody govern admission; scientific gain and health do not.",
            )
            for k, v in gates.items()
        ],
        static_features_reference=references["static"],
        online_features_reference=references["online"],
        evaluator_reference=work.get("evaluator_reference"),
        raw_reduction_rows=references["raw_reduction_rows"],
        raw_reduction_token_count=len(data.get("raw_reduction_rows", [])),
        raw_vector_recomputed_count=sum(
            r["raw_vector_recomputed"] for r in data.get("raw_reduction_rows", [])
        ),
        work_reference=d.ref(work_path),
        population_checksum=data.get("population_checksum"),
        owned_statement_coverage=coverage,
        health_run=health,
        phase_timings_s=timings,
        qualified_runtime_config=work.get("runtime", {}).get("qualified_runtime_config"),
        flagged_adversarial=False,
    )
    value["field_principles"] = {
        k: "Exact source authority, measured current work, and fixed current-code checks support this field."
        for k in value
    }
    value["field_principles"].update(
        gate_policy="Every readiness artifact declares its governing gate policy.",
        health_run="Repository health never changes gates, verdicts, or scores.",
        honest_verdict="Terminal prefixes agree with verdict classes.",
        verdict_class="External absence and gate failure are blocked; unfinished owned work is partial.",
        gate_check_summary="Every failed operand distinguishes missing evidence from observed zero.",
        preconditions_checked="Unavailable resources cannot produce invented measurements.",
        rows="Independent answer slots retain original qid and sibling membership.",
        sample_size_budget="Siblings and retention do not multiply independent groups.",
        verifier_is_oracle="Executable truth cannot establish an independent verifier win.",
        claim_scope="Exposed development cannot establish independent generalization.",
        MODEL_SPECS="Historical model references are not current model work.",
        inference_substrate_class="Refusal before loading differs from attempted inference.",
        inference_substrate="Cached CPU reductions are not model forward calls.",
        model_invocation_counts="Counters agree with operation-specific current receipts.",
        duration_s="Measured elapsed time has no readiness threshold or artificial padding.",
        random_seed="The seed is fixed before outcomes.",
        reproducibility_checksum="Inputs and configuration determine replay identity.",
        source_references="Original producers retain their byte authority.",
        code_config_hashes="Validation qualifies the executed revision.",
        current_work_receipts="Historical receipts cannot certify current inference.",
        validation_receipts="Exact commands, logs and coverage support qualification.",
        required_checks_passed="Every affected owned check must execute and pass.",
        acceptance_gates="Conditions are fixed before outcomes.",
        admission_ready_score="Complete custody does not establish scientific benefit.",
        static_features_reference="TRAIN150 alone fits static preprocessing.",
        online_features_reference="Only initial100 fits online preprocessing; stream50 cannot leak.",
        evaluator_reference="Private original labels stay outside scoring views.",
        raw_reduction_rows="Per-token parity retains exact raw and scalar support.",
    )
    return value


def replay(path: Path) -> d.Json:
    """Recompute views and raw reductions so rehashed aggregate edits still fail."""
    value = json.loads(path.read_bytes())
    work = d.read(value["work_reference"])
    for reference in [*value["source_references"], *value["code_config_hashes"]]:
        if d.ref(Path(reference["path"]))["sha256"] != reference["sha256"]:
            raise ValueError("source_drift")
    data = d.admit(work) if all(r["passed"] for r in work["checks"]) else {}
    for key, field in [
        ("static", "static_features_reference"),
        ("online", "online_features_reference"),
        ("raw_reduction_rows", "raw_reduction_rows"),
    ]:
        if d.read(value[field]) != data.get(key, []):
            raise ValueError("reduction_drift:" + key)
    if data and (
        value["rows"] != data["rows"] or value["population_checksum"] != data["population_checksum"]
    ):
        raise ValueError("population_drift")
    gates = decision(work, data, value["validation_receipts"], value["owned_statement_coverage"])
    ready = int(all(gates.values()))
    receipt = value["current_work_receipts"][0]
    if (
        value["experiment_id"] != 9729
        or value["task_id"] != d.TASK
        or value["gate_policy"] != d.POLICY
        or type(value["admission_ready_score"]) is not int
        or value["admission_ready_score"] != ready
        or {g["name"]: g["passed"] for g in value["acceptance_gates"]} != gates
        or value["verdict_class"] != ("positive" if ready else "blocked")
        or value["honest_verdict"]
        != "complete_" + value["verdict_class"] + "_exact_logit_admission"
        or value["required_checks_passed"] != gates["current_code_checks"]
        or validate_current_work_receipt(receipt)
        or any(receipt["invocation_counts"].values())
        or value["model_invocation_counts"]
        != dict(
            receipt["invocation_counts"],
            current_llm_invocations=0,
            generated_tokens=0,
            **{
                "forward_calls_" + state: 0
                for state in ["attempted", "completed", "failed", "cancelled", "in_flight"]
            },
        )
        or value["MODEL_SPECS"] != []
        or value["current_llm_invocations"] != 0
        or value["generated_tokens"] != 0
    ):
        raise ValueError("readiness_or_current_work_drift")
    rows = value["rows"]
    expected = dict(
        intended=900,
        attempted=sum(r["status"] != "censored" for r in rows),
        completed=sum(r["status"] == "completed" for r in rows),
        failed=sum(r["status"] == "failed" for r in rows),
        censored=sum(r["status"] == "censored" for r in rows),
        effective_independent_groups=len({r["qid"] for r in rows if r["status"] == "completed"}),
    )
    if value["sample_size_budget"] != expected or value["raw_reduction_token_count"] != len(
        data.get("raw_reduction_rows", [])
    ):
        raise ValueError("budget_drift")
    return dict(passed=True, replay_passed=True)


def main(argv: list[str] | None = None) -> int:
    """Separate owned qualification from bounded health and checked local publication."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261202")
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.date != "20261202":
        parser.error("this frozen experiment requires --date 20261202")
    if args.replay:
        try:
            print(json.dumps(replay(args.replay)), flush=True)
            return 0
        except (OSError, ValueError, KeyError, TypeError) as error:
            d.progress("replay_refused_" + str(error))
            return 1
    started = time.monotonic_ns()
    timings: d.Json = {}
    raw = d.ROOT / "results/raw" / d.NAME / "invocations" / str(started)
    raw.mkdir(parents=True)
    d.progress("authentication_before")
    work = d.inspect(d.ROOT)
    work["code_config_hashes"] = [d.ref(d.ROOT / p) for p in [*d.OWNED, d.TEST]]
    timings["01_authentication_elapsed_s"] = (time.monotonic_ns() - started) / 1e9
    d.progress("authentication_after")
    data: d.Json = {}
    if work["checks"] and all(r["passed"] for r in work["checks"]):
        d.progress("cold_admission_before")
        try:
            data = d.admit(work)
        except (OSError, ValueError, KeyError, TypeError) as error:
            work["checks"].append(d.operand(raw, "exact_admission", True, str(error)))
        d.progress("cold_admission_after")
    timings["02_admission_elapsed_s"] = (time.monotonic_ns() - started) / 1e9
    d.progress("owned_checks_before")
    validation, coverage = qualify(raw / "validation")
    timings["03_owned_checks_elapsed_s"] = (time.monotonic_ns() - started) / 1e9
    d.progress("owned_checks_after")
    d.progress("repository_health_before")
    health_receipt = run(
        "repository_health",
        [str(d.ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
        raw / "health",
        deadline=300,
    )
    health = dict(
        ran=[health_receipt],
        passed=["repository_health"] if health_receipt["exit_code"] == 0 else [],
        failed=[] if health_receipt["exit_code"] == 0 else [health_receipt],
        timeouts=[health_receipt]
        if health_receipt.get("timed_out") or health_receipt["exit_code"] == -9
        else [],
        wall_time_s=health_receipt.get("duration_s"),
        affects_gate=False,
    )
    timings["04_health_elapsed_s"] = (time.monotonic_ns() - started) / 1e9
    d.progress("repository_health_after")
    value = build(work, data, validation, coverage, health, raw, started, timings)
    py, cli = str(d.ROOT / ".venv/bin/python"), str(d.ROOT / d.CLI)

    def terminal(candidate: Path) -> d.Json:
        replay(candidate)
        commands = [
            ("adversarial", [py, "scripts/adversarial_verify.py", str(candidate)]),
            (
                "strict_rows",
                [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
            ),
            (
                "cold_replay",
                ["env", "--chdir=/tmp", "--unset=PYTHONPATH", py, cli, "--replay", str(candidate)],
            ),
        ]
        receipts = [
            run(name, command, raw / "terminal", deadline=180) for name, command in commands
        ]
        return dict(passed=all(r["exit_code"] == 0 for r in receipts), validation_receipts=receipts)

    d.progress("publication_before")
    publish_primary(d.ROOT / "results" / (d.NAME + ".json"), value, terminal)
    d.progress("publication_after_" + value["honest_verdict"])
    return 0
