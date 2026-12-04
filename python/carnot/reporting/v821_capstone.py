"""REQ-REPORT-9722-V821: administrative completeness never implies scientific benefit."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any
from unittest.mock import patch

from carnot.reporting import v821_capstone_evidence as ev
from carnot.reporting import v815_contract as contract
from carnot.reporting import v815_union_remediation as validation
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash
from carnot.reporting.primary_publication import publish_primary

Json = dict[str, Any]
ROOT, NAME, CLI, TEST, OWNED = ev.ROOT, ev.NAME, ev.CLI, ev.TEST, ev.OWNED
POLICY, MAX_BYTES = "current_milestone_only_v1", 10_485_760
MODEL_SPECS: list[Json] = []
PHASES = (
    "inspection_s",
    "lineage_audit_s",
    "publication_gate_s",
    "gating_checks_s",
    "health_run_s",
    "publication_s",
)
REQUIRED = (*contract.REQUIRED[:-1], "cold_replay")
progress = ev.progress


def run(name: str, argv: list[str], logs: Path, *, deadline: float = 600) -> Json:
    """Share the safety deadline while preserving time for atomic publication."""
    end = float(os.environ.get("CARNOT_V821_CAPSTONE_DEADLINE", time.monotonic() + 4800))
    reserve = 0 if name in {"final_cold_replay", "adversarial", "strict_rows"} else 300
    remaining = end - time.monotonic() - reserve
    if remaining <= 0:
        raise ValueError("shared_deadline")
    return dict(contract.run(name, argv, logs, deadline=min(deadline, remaining)))


def digest(value: Json) -> str:
    """Exclude only the digest itself so all claims remain bound to the same revision."""
    return canonical_hash({k: v for k, v in value.items() if k != "reproducibility_checksum"})


def compact_guard(value: Json) -> None:
    """Check serialized bytes before publication, when a large primary can still be rejected."""
    if len((json.dumps(value, indent=2, sort_keys=True) + "\n").encode()) >= MAX_BYTES:
        raise ValueError("primary_size")


def importers(root: Path) -> list[str]:
    """Discover all direct test consumers instead of qualifying a hand-picked subset."""
    pattern = re.compile(
        r"\b(?:v821_capstone|v821_capstone_evidence|experiment_9722_v821_capstone)\b"
    )
    return sorted(
        {
            TEST,
            *(
                str(p.relative_to(root))
                for p in (root / "tests/python").rglob("test_*.py")
                if pattern.search(p.read_text())
            ),
        }
    )


def build(
    work: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    publication: Json,
    duration: float,
    phase_timings: Json | None = None,
) -> Json:
    """Only current owned checks qualify accounting; upstream blocks remain visible outcomes."""
    files = coverage.get("files", [])
    covered = (
        coverage.get("percent") == 100.0
        and coverage.get("complete") is True
        and [r["path"] for r in files] == OWNED
        and all(r["statements"] > 0 and not r["missing"] and not r["excluded"] for r in files)
    )
    passed = bool(
        [r["name"] for r in checks] == list(REQUIRED)
        and all(
            r.get("passed") is True
            and r.get("exit_code") == 0
            and not r.get("not_run")
            and not r.get("timed_out")
            for r in checks
        )
        and covered
        and work["checks"]
        and all(r["passed"] for r in work["checks"])
    )
    rows = deepcopy(work["outcomes"])
    rows.append(
        dict(
            task_id="exp9722-capstone",
            experiment_id=9722,
            primary_path=f"results/{NAME}.json",
            primary_status="self_slot",
            disposition="administrative_reconciliation",
            verdict_class="positive" if passed else "blocked",
            honest_verdict="complete_positive_v821_reconciliation"
            if passed
            else "complete_blocked_v821_checks",
            gate_operands=[],
            readiness=dict(reconciliation_ready_score=int(passed)),
        )
    )
    gates = [
        *work["checks"],
        *[
            ev.operand(
                "exp9722-capstone",
                r.get("stdout_reference", {}),
                r["name"],
                0,
                r.get("exit_code", "missing_field")
                if r.get("passed") and not r.get("not_run") and not r.get("timed_out")
                else "failed_or_unrun",
            )
            for r in checks
        ],
        ev.operand(
            "exp9722-capstone", coverage.get("data_reference", {}), "owned_coverage", True, covered
        ),
    ]
    templates = deepcopy(work["templates"])
    scientific_rows = [
        *templates["two_bound_rows"],
        *templates["seven_bound_rows"],
        *templates["ces_summary"]["ranking_bound_rows"],
    ]
    for row in scientific_rows:
        row.update(
            status="unmeasured",
            absolute_metric=None,
            value=None,
            numerator=None,
            denominator=0,
            passed=False,
            censor_reason="missing_qualified_v821_predictions",
        )
    health = (
        dict(
            ran=[],
            passed=[],
            failed=[],
            timeouts=[],
            wall_time_s=0,
            **{k: v for k, v in health.items() if k not in ("affects_gate",)},
        )
        if not health
        else dict(health)
    )
    health["affects_gate"] = False
    reference = work["producer_references"][work["tasks"][2]["id"]]
    victris = ev.e.read(reference)
    runtime_ref = work["producer_references"][work["tasks"][1]["id"]]
    runtime = ev.e.read(runtime_ref)
    value = dict(
        experiment_id=9722,
        task_id="exp9722-capstone",
        milestone="2026.12.821",
        run_date="20261202",
        task_classification="synthesis_only",
        phase_timings_s={key: (phase_timings or {}).get(key, 0.0) for key in PHASES},
        phase_timing_scope="monotonic phase durations; publication_s measures candidate preparation; final checks and atomic commit use the bound publication sidecar",
        gate_policy=POLICY,
        honest_verdict=rows[-1]["honest_verdict"],
        verdict_class=rows[-1]["verdict_class"],
        reconciliation_ready_score=int(passed),
        required_checks_passed=passed,
        gate_check_summary=gates,
        outcome_rows=rows,
        rows=scientific_rows,
        **templates,
        health_run=health,
        validation_receipts=checks,
        owned_statement_coverage=coverage,
        full_task_digest=canonical_hash(work["tasks"]),
        full_task_objects_reference=work["work_reference"],
        compact_table_references=work["compact_table_references"],
        historical_summary=work["historical_summary"],
        preserved_v820_reference=work["prior_reference"],
        current_milestone_accounting=dict(
            executed=sum(r["primary_status"] == "present" for r in rows) + 1,
            skipped=sum(r["primary_status"] == "missing_file" for r in rows),
            scientific_success_inferred=False,
        ),
        preconditions_checked=[
            dict(
                resource=r.get("original_path", r["path"]),
                available=True,
                check_receipt=dict(path=r["path"], sha256=r["sha256"], authenticated=True),
            )
            for r in work["sources"]
        ],
        source_references=[
            dict(
                r,
                producer_path=r.get("original_path", r["path"]),
                imported_fields=["authenticated_outcomes_and_original_authority"],
            )
            for r in work["sources"]
        ],
        sample_size_budget=dict(
            intended=12,
            attempted=12,
            completed=12,
            failed=0,
            censored=0,
            effective_independent_groups=0,
        ),
        verifier_is_oracle=False,
        claim_scope=dict(
            exposure_scope="exposed LPHB900/300 development panel",
            independent_generalization_score=0,
            allowed_claims=[
                "twelve authenticated administrative outcomes",
                "qualified offline Victris v22 universal monotone harmonic checks; no held-out match outcome",
                "no independent scientific benefit or generalization claim",
            ],
        ),
        MODEL_SPECS=MODEL_SPECS,
        model_invocation_status="not_invoked_empty_requested_list",
        inference_substrate_class="no_model_load",
        requested_inference_substrate_class="no_model_load",
        inference_substrate="CPU authentication, cached JSON reduction and supervised validation; no inference",
        model_invocation_counts=dict(
            current_llm_invocations=0,
            loads_attempted=0,
            loads_completed=0,
            loads_failed=0,
            forward_calls=0,
            generated_tokens=0,
        ),
        current_llm_invocations=0,
        generated_tokens=0,
        duration_s=duration,
        random_seed=work["seed"],
        code_config_hashes=work["code_references"],
        current_work_receipts=[
            dict(
                operation="cpu_authentication_and_reduction",
                work_reference=work["work_reference"],
                model_calls=0,
            )
        ],
        acceptance_gates={
            k: dict(condition=v, principle=p)
            for k, v, p in [
                (
                    "accounting",
                    "both full contracts and twelve exact ordered outcomes",
                    "Missing science remains missing; no positive upstream gate applies.",
                ),
                (
                    "validation",
                    "all current checks and 100 percent owned statements with zero exclusions",
                    "Health outcomes and wall-clock telemetry never alter readiness.",
                ),
                (
                    "compactness",
                    "primary strictly below 10485760 bytes with hashed historical sidecars",
                    "Auditability does not require embedding historical tables.",
                ),
                (
                    "independence",
                    "independent_generalization_score=0",
                    "An exposed panel cannot establish independent benefit.",
                ),
            ]
        },
        publication_gates=dict(
            publication, current_science_paper_ready=False, publication_scope="historical_FoVer"
        ),
        current_science_paper_ready=False,
        runtime_summary=dict(
            reference=runtime_ref,
            logit_runtime_ready_score=runtime["logit_runtime_ready_score"],
            shard_feasible_score=runtime["shard_feasible_score"],
            qualified_runtime_config=runtime["qualified_runtime_config"],
            cpu_only_verified=runtime["cpu_only_isolation_receipt"]["cpu_only_verified"],
            failed_cpu_parity_operands=[
                dict(
                    ev.operand(
                        "exp9712-logit-runtime",
                        runtime_ref,
                        "cpu_reference_rows." + row["unit_id"] + ".passed",
                        True,
                        row["passed"],
                    ),
                    max_abs_logit_error=row["max_abs_logit_error"],
                    mean_abs_delta_nll=row["mean_abs_delta_nll"],
                )
                for row in runtime["cpu_reference_rows"]
                if not row["passed"]
            ],
            current_measurement=False,
        ),
        victris_summary=dict(
            reference=reference,
            verdict_class=victris["verdict_class"],
            readiness=victris["victris_v22_ready_score"],
            arena_sim_installed=victris["arena_sim_installed"],
            heldout_matches_played=victris["heldout_matches_played"],
            algorithm_scope="actual UP-OCP, monotone nested and harmonic-weight online conformal calibration checks",
            requested_planning_scope="depth-limited CFR+ opponent mixture",
            evidence_scope="offline checks only; no new held-out scientific outcome",
        ),
        retirement_recommendations=dict(
            sidecar_reference=work["compact_table_references"][
                "retirement_recommendations_sidecar"
            ],
            disposition="historical_recommendations_only",
            exclusion_manifest_edited=False,
        ),
        continuation_decisions=[
            dict(branch=b, disposition=d, next_reopen_condition=c)
            for b, d, c in [
                (
                    "validation",
                    "current qualification complete; historical health separate",
                    "Retain Exp9633 contract, Exp9634 scheduling remediation and Exp9635 current checks; do not infer every old node passed.",
                ),
                (
                    "runtime",
                    "terminal_blocked",
                    "Retain Exp9687 diagnosis_ready_score=1. Resolve Exp9712 isolated CPU/GPU parity failures; logit_runtime_ready_score=0 and shard_feasible_score=0 remain authoritative. Qualify the complete frozen padded runtime before collection.",
                ),
                (
                    "collection",
                    "terminal_blocked",
                    "Qualify Exp9712 runtime after retained Exp9687 diagnosis, collect all three complete 100-qid shards, then admit exactly 900 answers / 300 qids.",
                ),
                (
                    "static",
                    "terminal_blocked_unmeasured",
                    "Admit exact cohort, fit all five arms and reduce both original static bounds and accepted risk from independent qids.",
                ),
                (
                    "learning",
                    "terminal_blocked_unmeasured",
                    "Admit exact cohort, run six continuous delayed arms, seven unchanged bounds and E2E-020 recovery; preserve Exp9225/Exp9244/SCoRE shadows.",
                ),
                (
                    "audit",
                    "terminal_blocked_unmeasured",
                    "Eligible predictions for three CES contrasts and ambiguity/deferral/spline/conformal/CRC/SCoRE/CA-OCRC/partial-verification/stability/rare-error branches.",
                ),
                (
                    "cost",
                    "terminal_blocked_unmeasured",
                    "Qualified runtime; measure complete nonoverlapping service costs before operation-matched hardware ceilings.",
                ),
                (
                    "victris",
                    "offline_qualified_heldout_blocked",
                    "Install authenticated simulator and run held-out matches; archive timing remains measurement except external 1000ms reply budget.",
                ),
            ]
        ],
        timing_budget=dict(
            measurement_limit_s=3300,
            validation_reserve_s=1200,
            publication_reserve_s=300,
            hard_cap_s=4800,
        ),
        work_reference=work["work_reference"],
        flagged_adversarial=False,
        methodology_note="Deterministic administrative accounting. Scientific branches remain terminal blocked where evidence is absent.",
        field_principles=dict(
            readiness="current_milestone_only_v1",
            timing="measurement_only",
            provenance="original byte authority",
            sample_size="siblings do not multiply independent qids",
        ),
    )
    value["reproducibility_checksum"] = digest(value)
    compact_guard(value)
    return value


def coverage_result(raw: Path) -> Json:
    """Read raw statement membership with no exclusions so rounded percentages cannot pass."""
    with patch.multiple(validation, ROOT=ROOT, OWNED=OWNED):
        return dict(validation.coverage_result(raw))


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Measure only owned files, including real CLI child statements, before health work."""
    progress("gating_before")
    raw.mkdir(parents=True, exist_ok=True)
    config = raw / "coverage.ini"
    config.write_text(
        "[run]\nparallel = true\ninclude =\n    "
        + "\n    ".join(str(ROOT / p) for p in OWNED)
        + "\n[report]\nexclude_lines =\n"
    )
    python = str(ROOT / ".venv/bin/python")
    tests = importers(ROOT)
    scope = [*OWNED, *tests]
    workspace = Path(tempfile.mkdtemp(prefix="carnot-9722-coverage-"))
    env = [
        *validation.clean_prefix(),
        "COVERAGE_FILE=" + str(workspace / ".coverage"),
        "COVERAGE_RCFILE=" + str(config),
    ]
    commands = [
        (
            "owned_tests",
            [
                *env,
                python,
                "-m",
                "coverage",
                "run",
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
        ("ruff_check", [python, "-m", "ruff", "check", *scope]),
        ("ruff_format", [python, "-m", "ruff", "format", "--check", *scope]),
        ("mypy", [python, "-m", "mypy", "--strict", "--follow-imports=silent", *OWNED]),
        ("spec_coverage", [python, "scripts/check_spec_coverage.py", *tests]),
    ]
    checks = [run(name, argv, raw / "validation") for name, argv in commands]
    run(
        "coverage_combine",
        [*env, python, "-m", "coverage", "combine", str(workspace)],
        raw / "validation",
    )
    shutil.copyfile(workspace / ".coverage", raw / ".coverage")
    checks.append(
        run(
            "owned_coverage",
            [
                *env,
                python,
                "-m",
                "coverage",
                "json",
                "--fail-under=100",
                "-o",
                str(raw / "coverage.json"),
            ],
            raw / "validation",
        )
    )
    result = coverage_result(raw)
    progress("gating_after")
    return checks, result


def health_run(raw: Path) -> Json:
    """Run old capstone tests and the repository suite once under process safety limits."""
    progress("health_before")
    receipts = []
    for name, tests, budget in [
        ("historical_capstone", ["tests/python/test_v820_capstone_9710.py"], 60),
        ("repository_suite", ["tests/python"], 120),
    ]:
        receipts.append(
            run(
                name,
                [*validation.clean_prefix(), str(ROOT / ".venv/bin/pytest"), *tests, "-q"],
                raw / "health",
                deadline=budget,
            )
        )
    progress("health_after")
    return dict(
        ran=[r["name"] for r in receipts],
        passed=[r["name"] for r in receipts if r["passed"]],
        failed=[r["name"] for r in receipts if not r["passed"]],
        timeouts=[r["name"] for r in receipts if r["timed_out"]],
        wall_time_s=sum(r["duration_s"] for r in receipts),
        receipts=receipts,
        affects_gate=False,
    )


def replay(path: Path) -> Json:
    """Re-authenticate inputs and raw coverage, then reject even rehashed claim changes."""
    progress("replay_before")
    try:
        value = json.loads(path.read_bytes())
        compact_guard(value)
        work = dict(ev.e.read(value["work_reference"]), work_reference=value["work_reference"])
        fresh = ev.inspect(ROOT, Path(work["raw"]))
        if fresh != work:
            raise ValueError("work_drift")
        for reference in [*work["code_references"], *work["compact_table_references"].values()]:
            ev.e.authenticated(reference)
        for receipt in [*value["validation_receipts"], *value["health_run"].get("receipts", [])]:
            for key in ("stdout_reference", "stderr_reference"):
                ev.e.authenticated(receipt[key])
        coverage = value["owned_statement_coverage"]
        if coverage:
            coverage = coverage_result(Path(coverage["raw"]))
        publication = {}
        receipt = value["publication_gates"].get("check_receipt")
        if receipt:
            ev.e.authenticated(receipt["stderr_reference"])
            publication = dict(ev.e.read(receipt["stdout_reference"]), check_receipt=receipt)
        rebuilt = build(
            work,
            value["validation_receipts"],
            coverage,
            value["health_run"],
            publication,
            value["duration_s"],
            value["phase_timings_s"],
        )
        if rebuilt != value:
            raise ValueError("reduction_drift")
        progress("replay_after")
        return dict(passed=True, replay_passed=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, replay_passed=False, error=str(error))


def main(argv: list[str] | None = None) -> int:
    """Publish only checked bytes; private fixture commands never overwrite canonical science."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261202")
    parser.add_argument("--replay", "--cold-replay", type=Path)
    parser.add_argument("--from-work", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        result = replay(args.replay)
        print(json.dumps(result), flush=True)
        return 0 if result["passed"] else 1
    if args.date != "20261202" or args.from_work and not args.output:
        return 2
    started = time.monotonic()
    os.environ.setdefault("CARNOT_V821_CAPSTONE_DEADLINE", str(started + 4800))
    progress("execution_before")
    try:
        if args.from_work:
            work = json.loads(args.from_work.read_bytes())
            value = build(work, [], {}, {}, {}, time.monotonic() - started)
            atomic_json(args.output, value)
            return 0
        results = args.output.parent if args.output else ROOT / "results"
        raw = results / "raw" / NAME / "invocations" / str(time.time_ns())
        timings: Json = {}
        phase = time.monotonic()
        work = ev.inspect(ROOT, raw)
        timings["inspection_s"] = time.monotonic() - phase
        phase = time.monotonic()
        for reference in work["sources"]:
            ev.e.authenticated(reference)
        timings["lineage_audit_s"] = time.monotonic() - phase
        phase = time.monotonic()
        checks, coverage = qualify(raw)
        python = str(ROOT / ".venv/bin/python")
        cold = [*validation.clean_prefix(), python, str(ROOT / CLI), "--replay"]
        candidate = raw / "cold_candidate.json"
        atomic_json(candidate, build(work, checks, coverage, {}, {}, time.monotonic() - started))
        checks.append(run("cold_replay", [*cold, str(candidate)], raw / "validation"))
        progress("gating_complete")
        timings["gating_checks_s"] = time.monotonic() - phase
        phase = time.monotonic()
        health = health_run(raw)
        timings["health_run_s"] = time.monotonic() - phase
        phase = time.monotonic()
        receipt = run(
            "publication_gate",
            [python, str(ROOT / "scripts/publication_gate.py"), "--json"],
            raw / "publication",
        )
        publication = json.loads(Path(receipt["stdout_reference"]["path"]).read_bytes())
        publication["check_receipt"] = receipt
        timings["publication_gate_s"] = time.monotonic() - phase
        phase = time.monotonic()
        value = build(
            work, checks, coverage, health, publication, time.monotonic() - started, timings
        )
        value["phase_timings_s"]["publication_s"] = time.monotonic() - phase
        value["duration_s"] = time.monotonic() - started
        value["reproducibility_checksum"] = digest(value)

        def validate(path: Path) -> Json:
            receipts = [
                run("final_cold_replay", [*cold, str(path)], raw / "publication"),
                run(
                    "adversarial",
                    [python, str(ROOT / "scripts/adversarial_verify.py"), str(path), "--json"],
                    raw / "publication",
                ),
                run(
                    "strict_rows",
                    [
                        python,
                        str(ROOT / "scripts/verdict_row_consistency_lint.py"),
                        "--strict",
                        str(path),
                    ],
                    raw / "publication",
                ),
            ]
            return dict(passed=all(r["passed"] for r in receipts), receipts=receipts)

        progress("publication_before")
        published = publish_primary(
            args.output or ROOT / "results" / (NAME + ".json"), value, validate
        )
        print(json.dumps(published), flush=True)
        progress("publication_after")
        return 0 if value["reconciliation_ready_score"] else 1
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(json.dumps(dict(error=str(error))), flush=True)
        return 1
