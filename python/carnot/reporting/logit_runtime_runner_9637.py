"""REQ-REPORT-9637-BUDGET: publish only measured forwards and current-code checks."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

from carnot.reporting import logit_runtime_9637 as d
from carnot.reporting import v815_forward_qualification as previous
from carnot.reporting.current_work_receipt import build_current_work_receipt
from carnot.reporting.primary_publication import publish_primary

REQUIRED = ["owned_tests", "ruff_check", "ruff_format", "mypy", "spec_coverage", "owned_coverage"]
run = previous.run


def qualify(raw: Path) -> tuple[list[d.Json], d.Json]:
    """Trace owned code and actual subprocesses with no coverage exclusions."""
    config = raw / "coverage.ini"
    config.write_text(
        "[run]\nparallel = true\npatch = subprocess\ninclude =\n"
        + "".join("    " + str(d.ROOT / p) + "\n" for p in d.OWNED)
        + "[report]\nexclude_lines =\n"
    )
    py = str(d.ROOT / ".venv/bin/python")
    tests = sorted(
        {
            d.TEST,
            *(
                str(p.relative_to(d.ROOT))
                for p in (d.ROOT / "tests/python").glob("test_*.py")
                if "logit_runtime_9637" in p.read_text()
                or "logit_runtime_runner_9637" in p.read_text()
            ),
        }
    )
    paths = [*d.OWNED, *tests]
    prefix = [
        "env",
        "--unset=COVERAGE_PROCESS_START",
        "--unset=PYTEST_ADDOPTS",
        "COVERAGE_FILE=" + str(raw / ".coverage"),
    ]
    commands = [
        (
            "owned_tests",
            [
                *prefix,
                py,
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
        ("ruff_check", [py, "-m", "ruff", "check", *paths]),
        ("ruff_format", [py, "-m", "ruff", "format", "--check", *paths]),
        ("mypy", [py, "-m", "mypy", "--strict", "--follow-imports=silent", *d.OWNED]),
        ("spec_coverage", [py, "scripts/check_spec_coverage.py", *tests]),
    ]
    checks = [run(name, argv, raw / "validation") for name, argv in commands]
    run(
        "coverage_combine",
        [*prefix, py, "-m", "coverage", "combine", "--rcfile=" + str(config)],
        raw / "validation",
    )
    checks.append(
        run(
            "owned_coverage",
            [
                *prefix,
                py,
                "-m",
                "coverage",
                "json",
                "--rcfile=" + str(config),
                "--fail-under=100",
                "-o",
                str(raw / "coverage.json"),
            ],
            raw / "validation",
        )
    )
    with patch.object(previous, "OWNED", d.OWNED):
        coverage = previous.coverage_result(raw)
    return checks, coverage


def build(
    work: d.Json,
    runtime: d.Json,
    checks: list[d.Json],
    coverage: d.Json,
    health: d.Json,
    duration: float,
) -> d.Json:
    """Recompute gates from primitive rows; historical health never enters this decision."""
    covered = (
        coverage.get("complete") is True
        and [r["path"] for r in coverage.get("files", [])] == d.OWNED
        and all(
            r["statements"] and not r["missing"] and not r["excluded"] for r in coverage["files"]
        )
    )
    checked = bool(
        [r["name"] for r in checks] == REQUIRED
        and all(
            r.get("passed") is True and r.get("exit_code") == 0 and not r.get("timed_out")
            for r in checks
        )
        and covered
    )
    authority = bool(work["checks"] and all(r["passed"] for r in work["checks"]))
    receipt = runtime["current_work_receipt"]
    counts = dict(receipt["invocation_counts"], generated_tokens=0)
    counts["current_llm_invocations"] = counts["model_loads_attempted"] + counts.get(
        "forward_calls_attempted", 0
    )
    rows = runtime.get("rows", [])
    ready = bool(
        checked
        and authority
        and runtime.get("runtime_ok")
        and len(rows) == 6
        and all(r["passed"] for r in rows)
        and receipt["duration_s"] >= 2
    )
    budgets = runtime.get("shard_budget_rows", [])
    feasible = ready and len(budgets) == 3 and all(r["passed"] for r in budgets)
    if not rows:
        rows = [
            dict(
                unit_id=r["unit_id"],
                qid=r["qid"],
                group_id=r["qid"],
                sibling=r["sibling"],
                arm="frozen_forward",
                condition="serial_vs_chunk128",
                seed=d.SEED,
                absolute_metric=None,
                numerator=0,
                denominator=1,
                status="censored",
                exclusion_reason=None,
                censor_reason=runtime.get("blocker") or "upstream_gate",
            )
            for r in work["pilot"]
        ]
    return dict(
        experiment_id=9637,
        task_id=d.TASK,
        milestone="2026.12.815",
        run_date="20261201",
        gate_policy=d.POLICY,
        health_run=dict(health, affects_gate=False),
        duration_s=duration,
        random_seed=d.SEED,
        honest_verdict=(
            "complete_positive_frozen_logit_runtime"
            if feasible
            else "complete_measured_frozen_logit_runtime_blocked"
            if counts["model_loads_attempted"]
            else "complete_blocked_frozen_logit_runtime"
        ),
        verdict_class="positive" if feasible else "blocked",
        flagged_adversarial=False,
        verifier_is_oracle=False,
        claim_scope=dict(
            exposure_scope="original_human_panel_exposed_development",
            independent_generalization_score=0,
            allowed_claims=["runtime capability and resource measurements only"],
        ),
        independent_generalization_score=0,
        MODEL_SPECS=d.MODEL_SPECS,
        model_invocation_status="attempted" if counts["model_loads_attempted"] else "not_invoked",
        requested_inference_substrate_class="model_load_no_generation",
        inference_substrate_class=receipt["inference_substrate_class"],
        inference_substrate="frozen GGUF teacher-forced full-vocabulary forward scoring; no generation",
        model_invocation_counts=counts,
        current_llm_invocations=counts["current_llm_invocations"],
        generated_tokens=0,
        current_work_receipts=[receipt],
        preconditions_checked=runtime.get("preconditions_checked", []),
        gate_check_summary=[
            *work["checks"],
            *runtime.get("gate_check_summary", []),
            *[
                d.check(
                    Path(runtime.get("reference", {}).get("path", "runtime.json")),
                    f"rows.{r['unit_id']}.parity",
                    True,
                    r.get("parity", r["passed"]),
                )
                for r in runtime.get("rows", [])
            ],
        ],
        rows=rows,
        per_unit_rows=rows,
        sample_size_budget=dict(
            intended=6,
            attempted=sum(r["status"] == "completed" for r in rows),
            completed=sum(r["status"] == "completed" for r in rows),
            failed=sum(r["status"] == "failed" for r in rows),
            censored=sum(r["status"] == "censored" for r in rows),
            effective_independent_groups=len(
                {r["qid"] for r in rows if r["status"] == "completed"}
            ),
        ),
        source_references=work["sources"],
        code_config_hashes=work.get("code_references", []),
        reproducibility_checksum=d.canonical_hash(
            dict(
                sources=work["sources"], protocol=work["protocol"], pilot=work["pilot"], seed=d.SEED
            )
        ),
        validation_receipts=checks,
        owned_statement_coverage=coverage,
        required_checks_passed=checked,
        acceptance_gates=[
            dict(
                check="current_code_checks",
                passed=checked,
                principle="All current checks must run and pass.",
            ),
            dict(
                check="runtime",
                passed=ready,
                principle="Supported CUDA forwards need current numerical receipts.",
            ),
            dict(
                check="shard_resources",
                passed=bool(feasible),
                principle="Complete workloads need memory and disk; projected time is measurement only.",
            ),
        ],
        logit_runtime_ready_score=int(ready),
        shard_feasible_score=int(feasible),
        runtime_reference=runtime.get("runtime_reference", {}),
        shard_budget_rows=budgets,
        field_principles=dict(
            gate_policy="Every readiness score declares its governing policy.",
            health_run="Older failures never change readiness.",
            duration_s="Measured wall time; no padding.",
            rows="Independent units reproduce claims.",
        ),
        work=work,
        runtime_reference_sidecar=runtime.get("reference"),
    )


def replay(path: Path) -> d.Json:
    """Cold readers authenticate sources and reject changed pilot or aggregate bytes."""
    try:
        value = json.loads(path.read_bytes())
        work = value.get("work", value)
        inspected = d.inspect(d.ROOT)
        if any(work[k] != inspected[k] for k in inspected):
            raise ValueError("inspection_drift")
        for reference in work.get("code_references", []):
            if d.sha256_file(Path(reference["path"])) != reference["sha256"]:
                raise ValueError("code_drift")
        if "experiment_id" in value:
            runtime = previous.e.read(value["runtime_reference_sidecar"])
            runtime["reference"] = value["runtime_reference_sidecar"]
            for receipt in value["validation_receipts"]:
                for key in ("stdout_reference", "stderr_reference"):
                    previous.e.authenticated(receipt[key])
            rebuilt = build(
                work,
                runtime,
                value["validation_receipts"],
                value["owned_statement_coverage"],
                value["health_run"],
                value["duration_s"],
            )
            if rebuilt != value:
                raise ValueError("reduction_drift")
        return dict(passed=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None) -> int:
    """Bound measurement before checks, then publish through the existing atomic seam."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261201")
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--output", type=Path, default=d.ROOT / "results" / (d.NAME + ".json"))
    args = parser.parse_args(argv)
    if args.replay:
        result = replay(args.replay)
        print(json.dumps(result), flush=True)
        return 0 if result["passed"] else 1
    if args.date != "20261201":
        return 1
    if args.worker:
        from carnot.inference.logit_runtime_9637 import worker

        worker(json.loads((args.worker / "work.json").read_bytes()), args.worker)
        return 0
    started = time.monotonic_ns()
    raw = args.output.parent / "raw" / d.NAME / "invocations" / str(time.time_ns())
    raw.mkdir(parents=True, mode=0o700)
    work = d.inspect(d.ROOT)
    work["code_references"] = [d.methods.ref(d.ROOT / p) for p in [*d.OWNED, d.TEST]]
    d.atomic_json(raw / "work.json", work)
    py = str(d.ROOT / ".venv/bin/python")
    if all(r["passed"] for r in work["checks"]):
        run(
            "measurement",
            ["env", "CUDA_VISIBLE_DEVICES=0", py, "-u", str(d.ROOT / d.CLI), "--worker", str(raw)],
            raw / "measurement",
            deadline=3300,
        )
    if not (raw / "runtime.json").exists():
        receipt = build_current_work_receipt(
            run_id=raw.name,
            owner_pid=os.getpid(),
            events=[],
            inference_substrate="preflight refusal",
            inference_substrate_details={},
            inference_substrate_class="blocked_no_run",
            execution_venue="host_cpu",
            started_monotonic_ns=started,
            ended_monotonic_ns=time.monotonic_ns(),
        )
        d.atomic_json(
            raw / "runtime.json",
            dict(blocker="missing_runtime_receipt", current_work_receipt=receipt),
        )
    runtime = json.loads((raw / "runtime.json").read_bytes())
    runtime["reference"] = d.methods.ref(raw / "runtime.json")
    checks, coverage = qualify(raw)
    d.progress("gating_complete_health_before")
    health_started = time.monotonic()
    health_receipts = [
        run(
            "repository_health",
            [str(d.ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
            raw / "health",
            deadline=120,
        )
    ]
    health = dict(
        ran=[r["argv"] for r in health_receipts],
        passed=[r["name"] for r in health_receipts if r["passed"]],
        failed=[r["name"] for r in health_receipts if not r["passed"]],
        timeouts=[r["name"] for r in health_receipts if r["timed_out"]],
        receipts=health_receipts,
        wall_time_s=time.monotonic() - health_started,
        affects_gate=False,
    )
    value = build(work, runtime, checks, coverage, health, (time.monotonic_ns() - started) / 1e9)

    def validate(path: Path) -> d.Json:
        receipts = [
            run(
                "adversarial",
                [py, str(d.ROOT / "scripts/adversarial_verify.py"), str(path), "--json"],
                raw / "publication",
            ),
            run(
                "strict_rows",
                [
                    py,
                    str(d.ROOT / "scripts/verdict_row_consistency_lint.py"),
                    "--strict",
                    str(path),
                ],
                raw / "publication",
            ),
        ]
        return dict(
            passed=replay(path)["passed"] and all(r["passed"] for r in receipts), receipts=receipts
        )

    d.progress("publication_before")
    print(json.dumps(publish_primary(args.output, value, validate)), flush=True)
    d.progress("publication_after")
    return 0
