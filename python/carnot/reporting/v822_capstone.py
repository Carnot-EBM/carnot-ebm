"""REQ-REPORT-9734-V822: reconcile original outcomes without promoting exposed science."""

from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import time
from typing import Any
from unittest.mock import patch

from carnot.reporting import v821_capstone as driver
from carnot.reporting import v822_capstone_evidence as ev
from carnot.reporting.current_work_receipt import canonical_hash
from carnot.reporting.primary_publication import publish_primary

Json = dict[str, Any]
ROOT, NAME, CLI, TEST, OWNED = ev.ROOT, ev.NAME, ev.CLI, ev.TEST, ev.OWNED
POLICY, MAX_BYTES = ev.e.POLICY, 10_485_760
MODEL_SPECS: list[Json] = []
REQUIRED, PHASES = driver.REQUIRED, driver.PHASES
_qualify, _replay, _main = driver.qualify, driver.replay, driver.main
_coverage, _health = driver.coverage_result, driver.health_run
digest = driver.digest


def compact_guard(value: Json) -> None:
    """Reject large serialized primaries before publication exposes them to readers."""
    if len((json.dumps(value, indent=2, sort_keys=True) + "\n").encode()) >= MAX_BYTES:
        raise ValueError("primary_size")


def importers(root: Path) -> list[str]:
    """Every existing direct test consumer must qualify the changed revision."""
    pattern = re.compile(r"\b(?:" + "|".join(Path(p).stem for p in OWNED) + r")\b")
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


def run(name: str, argv: list[str], logs: Path, *, deadline: float = 600) -> Json:
    """Supervised children share one safety budget with publication time reserved."""
    end = float(os.environ.get("CARNOT_V822_CAPSTONE_DEADLINE", time.monotonic() + 4800))
    remaining = (
        end
        - time.monotonic()
        - (0 if name in {"final_cold_replay", "adversarial", "strict_rows"} else 300)
    )
    if remaining <= 0:
        raise ValueError("shared_deadline")
    return dict(driver.contract.run(name, argv, logs, deadline=min(deadline, remaining)))


def build(
    work: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    publication: Json,
    duration: float,
    phase_timings: Json | None = None,
) -> Json:
    """Administrative completeness depends only on current checks, never upstream benefit."""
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
    verdict = "complete_positive_v822_reconciliation" if passed else "complete_blocked_v822_checks"
    rows.append(
        dict(
            task_id="exp9734-capstone",
            experiment_id=9734,
            primary_path=f"results/{NAME}.json",
            primary_status="self_slot",
            disposition="administrative_reconciliation",
            verdict_class="positive" if passed else "blocked",
            honest_verdict=verdict,
            gate_operands=[],
            readiness=dict(reconciliation_ready_score=int(passed)),
        )
    )
    gates = [
        *work["checks"],
        *[
            ev.operand(
                "exp9734-capstone",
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
            "exp9734-capstone", coverage.get("data_reference", {}), "owned_coverage", True, covered
        ),
    ]
    refs = work["producer_references"]
    runtime_ref, victris_ref, cost_ref = [refs.get(work["tasks"][i]["id"], {}) for i in [1, 2, 10]]
    runtime, victris, cost = [
        ev.e.read(r) if r.get("primary") else {} for r in [runtime_ref, victris_ref, cost_ref]
    ]
    science = work["science"]
    health = (
        dict(ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0, **health)
        if not health
        else dict(health)
    )
    health["affects_gate"] = False
    value = dict(
        experiment_id=9734,
        task_id="exp9734-capstone",
        milestone="2026.12.822",
        run_date="20261202",
        task_classification="synthesis_only",
        gate_policy=POLICY,
        phase_timings_s={key: (phase_timings or {}).get(key, 0.0) for key in PHASES},
        phase_timing_scope="monotonic phase durations; publication_s measures candidate preparation; final checks use the bound publication sidecar",
        honest_verdict=verdict,
        verdict_class=rows[-1]["verdict_class"],
        reconciliation_ready_score=int(passed),
        required_checks_passed=passed,
        gate_check_summary=gates,
        outcome_rows=rows,
        rows=science["rows"],
        two_bound_rows=science["two_bound_rows"],
        seven_bound_rows=science["seven_bound_rows"],
        ces_summary=science["ces_summary"],
        science_summary=science["summary"],
        health_run=health,
        validation_receipts=checks,
        owned_statement_coverage=coverage,
        full_task_digest=canonical_hash(work["tasks"]),
        full_task_objects_reference=work["work_reference"],
        compact_table_references=work["compact_table_references"],
        historical_summary=work["historical_summary"],
        preserved_v821_reference=work["prior_reference"],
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
                imported_fields=r.get(
                    "imported_fields", ["authenticated_original_authority_and_outcomes"]
                ),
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
        scientific_sample_size_budget=science["summary"].get("effective_support", {}),
        verifier_is_oracle=False,
        claim_scope=dict(
            exposure_scope="exposed LPHB900/300 development panel",
            independent_generalization_score=0,
            allowed_claims=[
                "twelve authenticated administrative outcomes",
                "recomputed original static, learning and CES comparisons on exposed panel",
                "qualified offline Victris COMA/ATTS/GMOCP checks; held-out matches absent",
                "no independent generalization, verifier or hardware benefit",
            ],
        ),
        MODEL_SPECS=MODEL_SPECS,
        model_invocation_status="not_invoked_empty_requested_list",
        inference_substrate_class="no_model_load",
        requested_inference_substrate_class="no_model_load",
        inference_substrate="aggregation_from_upstream_artifacts",
        inference_substrate_operations="CPU authentication, cached row reconciliation and supervised validation; no inference",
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
            k: dict(condition=c, principle=p)
            for k, c, p in [
                (
                    "accounting",
                    "both full contracts and twelve ordered outcomes",
                    "Upstream benefit never gates unconditional accounting.",
                ),
                (
                    "validation",
                    "all current checks and 100 percent new statements without exclusions",
                    "Health and elapsed time never alter readiness.",
                ),
                (
                    "compactness",
                    "primary below 10485760 bytes with hashed sidecars",
                    "Keep full audit tables without embedding them.",
                ),
                (
                    "independence",
                    "independent_generalization_score=0",
                    "Exposed development cannot establish independent benefit.",
                ),
            ]
        },
        publication_gates=dict(
            publication, current_science_paper_ready=False, publication_scope="historical_FoVer"
        ),
        current_science_paper_ready=False,
        runtime_summary=dict(
            reference=runtime_ref,
            status="completed" if runtime else "blocked",
            logit_runtime_ready_score=runtime.get("logit_runtime_ready_score", "missing_file"),
            shard_feasible_score=runtime.get("shard_feasible_score", "missing_file"),
            qualified_runtime_config=runtime.get("qualified_runtime_config"),
            cpu_only_verified=runtime.get("cpu_only_isolation_receipt", {}).get(
                "cpu_only_verified"
            ),
            alignment=runtime.get("cpu_alignment_summary"),
            current_measurement=False,
        ),
        victris_summary=dict(
            reference=victris_ref,
            verdict_class=victris.get("verdict_class", "blocked"),
            readiness=victris.get("victris_v23_ready_score", "missing_file"),
            arena_sim_installed=victris.get("arena_sim_installed"),
            heldout_matches_played=victris.get("heldout_matches_played"),
            requested_planning_scope="depth-limited CFR+ opponent-mixture search",
            algorithm_scope="COMA, ATTS and GMOCP online conformal calibration",
            evidence_scope="offline checks only; no held-out scientific outcome",
        ),
        cost_summary=dict(
            reference=cost_ref,
            status="blocked",
            eligible_for_scientific_reduction=False,
            retained_observations_only=True,
            service_cost_ready_score=cost.get("service_cost_ready_score", "missing_file"),
            failed_operands=[
                g
                for g in cost.get(
                    "gate_check_summary",
                    [
                        ev.operand(
                            "exp9733-complete-cost",
                            cost_ref,
                            "service_cost_ready_score",
                            1,
                            "missing_file",
                        )
                    ],
                )
                if not g["passed"]
            ],
            flagged_adversarial=cost.get("flagged_adversarial"),
            corrigendum_pending=cost.get("corrigendum_pending", []),
            sample_size_budget=cost.get("sample_size_budget"),
        ),
        retirement_recommendations=dict(
            sidecar_reference=work["compact_table_references"][
                "retirement_recommendations_sidecar"
            ],
            disposition="authenticated_historical_repeated_failed_scope_only",
            exclusion_manifest_edited=False,
        ),
        continuation_decisions=[
            dict(branch=b, disposition=d, next_reopen_condition=c)
            for b, d, c in [
                (
                    "validation",
                    "current_complete_health_separate",
                    "Retain Exp9723 compact 17-shard parity, Exp9634 four-residual closure and Exp9635 complete union; historical health stays separate.",
                ),
                (
                    "runtime_and_admission",
                    "current_complete",
                    "Retain Exp9724 aligned padded runtime, Exp9726-9728 three shards and Exp9729 exactly 900 answers / 300 qids.",
                ),
                (
                    "static",
                    "complete_null_comparison",
                    "Both original static lower bounds and accepted risk must pass on eligible independent qids; exposed-panel administrative readiness does not prove benefit.",
                ),
                (
                    "learning",
                    "complete_null_comparison",
                    "Retain six continuous arms, seven unchanged bounds, exact E2E-020 recovery, Exp9225/Exp9244/SCoRE and coverage-collapse shadows; require a new eligible cohort for new benefit claims.",
                ),
                (
                    "audit",
                    "complete_null_comparison",
                    "Retain three CES bounds and descriptive ambiguity/deferral/spline/conformal/CRC/SCoRE/CA-OCRC/partial-verification/stability/rare-error tables; no primary gate rescue.",
                ),
                (
                    "cost",
                    "terminal_blocked",
                    "Resolve Exp9733's failed service operands and adversarial finding with operation-accurate receipts before any hardware benefit claim; retained costs remain observations only.",
                ),
                (
                    "victris",
                    "offline_qualified_heldout_blocked",
                    "Install authenticated simulator and measure held-out matches; offline COMA/ATTS/GMOCP does not establish the requested CFR+ search outcome.",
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
        methodology_note="Administrative reconciliation with independently eligible cached reductions. External absence is terminal blocked. Historical and current inference are separate.",
        field_principles=dict(
            readiness=POLICY,
            timing="measurement_only",
            provenance="original byte authority",
            sample_size="siblings and repeated retention do not multiply independent qids",
        ),
    )
    value["reproducibility_checksum"] = digest(value)
    compact_guard(value)
    return value


@contextmanager
def binding() -> Iterator[None]:
    """Use the tested driver with this producer's paths; historical source bytes stay unchanged."""
    with patch.multiple(
        driver,
        ROOT=ROOT,
        NAME=NAME,
        CLI=CLI,
        TEST=TEST,
        OWNED=OWNED,
        ev=ev,
        build=build,
        run=run,
        replay=replay,
        qualify=qualify,
        coverage_result=coverage_result,
        importers=importers,
        health_run=health_run,
        progress=ev.progress,
        publish_primary=publish_primary,
        compact_guard=compact_guard,
    ):
        yield


def coverage_result(raw: Path) -> Json:
    """Re-read SQLite membership for only newly owned statements and real CLI children."""
    with binding():
        return dict(_coverage(raw))


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Run all affected tests and scoped checks before any repository health work."""
    with binding():
        return _qualify(raw)


def health_run(raw: Path) -> Json:
    """Keep the single bounded full-suite run separate from the administrative gate."""
    with binding():
        return dict(_health(raw))


def replay(path: Path) -> Json:
    """Recompute from authenticated inputs so even rehashed claim edits fail."""
    with binding():
        return dict(_replay(path))


def main(argv: list[str] | None = None) -> int:
    """Publish one checked primary using the shared monotonic deadline and child supervision."""
    os.environ.setdefault("CARNOT_V822_CAPSTONE_DEADLINE", str(time.monotonic() + 4800))
    with binding():
        return int(_main(argv))
