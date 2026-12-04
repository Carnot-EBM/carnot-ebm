"""REQ-REPORT-9734-V822: freeze exact authority so missing science cannot become a win."""

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from carnot.reporting import v822_contract_evidence as e
from carnot.reporting import decision_audit_v822 as audit

Json = dict[str, Any]
ROOT = e.ROOT
CONFIG = "openspec/change-proposals/v822-capstone-inputs.json"
NAME = "experiment_9734_v822_capstone"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v822_capstone_9734.py"
OWNED = [
    "python/carnot/reporting/v822_capstone.py",
    "python/carnot/reporting/v822_capstone_evidence.py",
    CLI,
]


def progress(phase: str) -> None:
    """Flush real boundaries so source scans remain visible to the conductor."""
    print(f"[exp9734] phase={phase}", flush=True)


def operand(upstream: str, reference: Json, field: str, expected: Any, observed: Any) -> Json:
    """Exact types distinguish absence and false from a measured numeric zero."""
    return dict(
        check=field,
        upstream=upstream,
        path=reference.get("path"),
        sha256=reference.get("sha256"),
        artifact_field=field,
        op="==",
        expected=expected,
        observed=observed,
        passed=type(expected) is type(observed) and expected == observed,
    )


def outcomes(tasks: list[Json], references: Json, events: list[str], log: Json) -> list[Json]:
    """Only a primary or an explicit skip can account for a scheduled experiment."""
    values, rows = {}, []
    for number, task in enumerate(tasks[:-1], 9723):
        progress(f"outcome_{number}")
        identity = task["id"]
        reference = references.get(identity)
        value = e.read(reference) if reference else {}
        primary = bool(reference and reference["primary"])
        if reference:
            if primary and (
                value.get("experiment_id") != number or value.get("task_id") != identity
            ):
                raise ValueError("outcome_identity")
            if not primary and (
                value.get("experiment") != number
                or value.get("blocked_at_layer") != "conductor_pre_gate"
            ):
                raise ValueError("scheduler_identity")
        matching = [
            line
            for line in events
            if f"Exp{number}:" in line and ("| GATE_BLOCK |" in line or "| SKIP |" in line)
        ]
        if not reference and not matching:
            raise ValueError("unaccounted:" + identity)
        gates = []
        for gate in task.get("gated_on", []):
            upstream = gate["upstream"]
            saved = values.get(upstream)
            observed = (
                saved.get(gate["artifact_field"], "missing_field") if saved else "missing_file"
            )
            gates.append(
                operand(
                    upstream,
                    references.get(upstream, {}),
                    gate["artifact_field"],
                    gate["value"],
                    observed,
                )
            )
        values[identity] = value if primary else {}
        rows.append(
            dict(
                task_id=identity,
                experiment_id=number,
                primary_path=task["deliverable"],
                primary_status="present" if primary else "missing_file",
                reference=reference if primary else None,
                scheduler_alternative=reference if reference and not primary else None,
                disposition="producer_primary"
                if primary
                else "authenticated_scheduler_skip"
                if reference
                else "authenticated_scheduler_log_skip",
                accounting_evidence_reference=reference or log,
                scheduler_events=matching,
                honest_verdict=value["honest_verdict"]
                if primary
                else "complete_blocked_declared_gate",
                verdict_class=value["verdict_class"] if primary else "blocked",
                readiness={k: v for k, v in value.items() if k.endswith("_ready_score")}
                if primary
                else {},
                gate_operands=gates,
                gate_check_summary=gates,
                qualified=primary
                and (
                    value.get("required_checks_passed") is True
                    or number == 9723
                    and value.get("contract_ready_score") == 1
                ),
                scientific_effect_measured=value.get("scientific_effect_measured", False)
                if primary
                else False,
                flagged_adversarial=value.get("flagged_adversarial", False),
                eligible_for_scientific_reduction=primary
                and (
                    value.get("required_checks_passed") is True
                    or number == 9723
                    and value.get("contract_ready_score") == 1
                )
                and value.get("flagged_adversarial") is False
                and value.get("verdict_class") not in {"blocked", "disqualified"}
                and all(v == 1 for k, v in value.items() if k.endswith("_ready_score")),
            )
        )
    return rows


def science(root: Path, rows: list[Json], references: Json, raw: Path) -> Json:
    """Recompute comparisons from sealed units; eligibility belongs to each original producer."""
    progress("scientific_reduction_before")
    eligible = {r["experiment_id"]: r["eligible_for_scientific_reduction"] for r in rows}
    reference = references.get("exp9732-decision-audit", {})
    if not eligible.get(9732):
        return dict(
            summary=dict(status="blocked", censor_reason="ineligible_or_absent_audit"),
            rows=[],
            two_bound_rows=[],
            seven_bound_rows=[],
            ces_summary=dict(ranking_bound_rows=[]),
            sources=[],
            tables={},
        )
    retained = e.read(reference)
    work = audit.inspect(root)
    for branch, number in [("admission", 9729), ("static", 9730), ("learning", 9731)]:
        work["branches"][branch]["available"] &= eligible.get(number, False)
    reduced = audit.reduce(work)
    keys = ["static_bounds", "learning_bounds", "entropy_bounds"]
    matches = (
        all(reduced[k] == retained[k] for k in keys)
        if all(eligible.get(n) for n in [9729, 9730, 9731])
        else None
    )
    if matches is False:
        raise ValueError("scientific_reduction_drift")
    table = dict(
        e.table(raw, "scientific_tables", reduced),
        count=len(reduced),
        verdict_class="descriptive_exposed_panel_only",
    )
    normalized = [
        dict(
            unit_id=r["unit_id"],
            qid=r["qid"],
            group=r.get("group"),
            sibling=r["sibling"],
            arm=r["arm"],
            condition=r.get("condition", "delayed_learning"),
            seed=r["seed"],
            absolute_metrics=r["absolute_metrics"],
            numerator=r["numerator"],
            denominator=r.get("denominator", 1),
            status=r["status"],
            exclusion_reason=r.get("exclusion_reason"),
            censor_reason=r.get("censor_reason"),
        )
        for r in reduced["rows"]
    ]
    summary = {
        k: v
        for k, v in reduced.items()
        if k.endswith("_score") or k in ["effective_support", "recovery_exact"]
    }
    summary.update(
        status="completed",
        recomputed_matches_original=matches,
        source_reference=reference,
        descriptive_tables_reference=table,
        primary_gate_rescue=False,
    )
    progress("scientific_reduction_after")
    return dict(
        summary=summary,
        rows=normalized,
        two_bound_rows=reduced["static_bounds"],
        seven_bound_rows=reduced["learning_bounds"],
        ces_summary=dict(ranking_bound_rows=reduced["entropy_bounds"]),
        sources=work["sources"],
        tables=dict(scientific_tables=table),
    )


def inspect(root: Path, raw: Path) -> Json:
    """Authenticate original authority before any administrative or scientific reduction."""
    progress("authenticate_before")
    config_ref = e.ref(root / CONFIG)
    config = e.read(config_ref)
    sources = [
        config_ref,
        config["contract_config"],
        config["prior"],
        config["log_reference"],
        *config["contracts"].values(),
        *config["lineage"],
        *config["producers"].values(),
    ]
    for i, reference in enumerate(sources):
        e.authenticated(reference)
        if i % 20 == 0:
            progress(f"authenticated_{i}_of_{len(sources)}")
    queue = yaml.safe_load(e.authenticated(config["contracts"][e.ACTIVE]).read_bytes())
    design = e.authenticated(config["contracts"][e.DESIGN]).read_text()
    checks = [
        operand("v822_contracts", config_ref, r["name"], True, r["passed"])
        for r in e.authority(design, queue, e.read(config["contract_config"]))
    ]
    checks.append(
        operand("v822_config", config_ref, "gate_policy", e.POLICY, config["gate_policy"])
    )
    prior = e.read(config["prior"])
    sidecars = deepcopy(prior["compact_table_references"])
    for reference in sidecars.values():
        e.authenticated(reference)
    sidecars["preserved_v821_outcomes"] = dict(
        e.table(raw, "preserved_v821_outcomes", prior["outcome_rows"]),
        count=len(prior["outcome_rows"]),
        verdict_class=prior["verdict_class"],
    )
    historical = deepcopy(prior["historical_summary"])
    historical["preserved_v821_accounting"] = dict(
        executed=4,
        gate_blocked=8,
        fabricated_primaries=0,
        reference=config["prior"],
        verdict_class=prior["verdict_class"],
    )
    sidecars["preserved_v821_historical_tables"] = dict(
        e.table(raw, "preserved_historical_tables", historical), count=len(historical)
    )
    rows = outcomes(queue["tasks"], config["producers"], [], config["log_reference"])
    reduced = science(root, rows, config["producers"], raw)
    sidecars.update(reduced.pop("tables"))
    sources.extend(reduced.pop("sources"))
    work = dict(
        gate_policy=e.POLICY,
        raw=str(raw.absolute()),
        configuration_reference=config_ref,
        tasks=queue["tasks"],
        checks=checks,
        sources=sources,
        producer_references=config["producers"],
        log_reference=config["log_reference"],
        events=[],
        outcomes=rows,
        historical_summary=historical,
        science=reduced,
        compact_table_references=sidecars,
        prior_reference=config["prior"],
        code_references=[e.ref(root / p) for p in [*OWNED, TEST, CONFIG]],
        seed=config["seed"],
    )
    saved = e.table(raw, "work", work)
    progress("authenticate_after")
    return dict(work, work_reference=saved)
