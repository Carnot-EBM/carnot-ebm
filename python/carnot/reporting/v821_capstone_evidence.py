"""REQ-REPORT-9722-V821: freeze exact authority so missing science cannot become a win."""

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from carnot.reporting import v821_contract_evidence as e

Json = dict[str, Any]
ROOT = e.ROOT
CONFIG = "openspec/change-proposals/v821-capstone-inputs.json"
NAME = "experiment_9722_v821_capstone"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v821_capstone_9722.py"
OWNED = [
    "python/carnot/reporting/v821_capstone.py",
    "python/carnot/reporting/v821_capstone_evidence.py",
    CLI,
]


def progress(phase: str) -> None:
    """Flush real boundaries so source scans remain visible to the conductor."""
    print(f"[exp9722] phase={phase}", flush=True)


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
    for number, task in enumerate(tasks[:-1], 9711):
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
                qualified=primary and value.get("required_checks_passed") is True,
                scientific_effect_measured=value.get("scientific_effect_measured", False)
                if primary
                else False,
                flagged_adversarial=value.get("flagged_adversarial", False),
                eligible_for_scientific_reduction=primary
                and value.get("required_checks_passed") is True
                and value.get("flagged_adversarial") is False
                and value.get("verdict_class") not in {"blocked", "disqualified"}
                and all(v == 1 for k, v in value.items() if k.endswith("_ready_score")),
            )
        )
    return rows


def inspect(root: Path, raw: Path) -> Json:
    """Freeze full authority and original outcomes before reducing exposed-panel claims."""
    progress("authenticate_before")
    config_ref = e.ref(root / CONFIG)
    config = e.read(config_ref)
    sources = [config_ref, config["contract_config"], config["prior"], config["log_reference"]]
    sources.extend(config["contracts"].values())
    sources.extend(config["lineage"])
    sources.extend(config["producers"].values())
    for i, reference in enumerate(sources):
        e.authenticated(reference)
        if i % 20 == 0:
            progress(f"authenticated_{i}_of_{len(sources)}")
    queue = yaml.safe_load(e.authenticated(config["contracts"][e.ACTIVE]).read_bytes())
    design = e.authenticated(config["contracts"][e.DESIGN]).read_text()
    checks = e.authority(design, queue, e.read(config["contract_config"]))
    checks = [operand("v821_contracts", config_ref, r["name"], True, r["passed"]) for r in checks]
    checks.append(
        operand("v821_config", config_ref, "gate_policy", e.POLICY, config["gate_policy"])
    )
    prior = e.read(config["prior"])
    sidecars = deepcopy(prior["compact_table_references"])
    for reference in sidecars.values():
        e.authenticated(reference)
    sidecars["preserved_v820_outcomes"] = dict(
        e.table(raw, "preserved_v820_outcomes", prior["outcome_rows"]),
        count=len(prior["outcome_rows"]),
        verdict_class=prior["verdict_class"],
    )
    historical = deepcopy(prior["historical_summary"])
    highlights = {}
    for number in [9270, 9271, 9296, 9297, 9300, 9311, 9314, 9325, 9326, 9327]:
        reference = next(
            r for r in sources if Path(r["path"]).name.startswith(f"experiment_{number}_")
        )
        original = e.read(reference)
        highlights[str(number)] = dict(
            reference=reference,
            honest_verdict=original.get("honest_verdict"),
            verdict_class=original.get("verdict_class", "blocked"),
            readiness={k: v for k, v in original.items() if k.endswith("_ready_score")},
            imported_fields=["honest_verdict", "verdict_class", "*_ready_score"],
            current_measurement=False,
        )
    historical["authenticated_highlights"] = highlights
    historical["preserved_v820_accounting"] = dict(
        executed=4,
        gate_blocked=8,
        fabricated_primaries=0,
        reference=config["prior"],
        verdict_class=prior["verdict_class"],
    )
    sidecars["preserved_v820_historical_tables"] = dict(
        e.table(raw, "preserved_historical_tables", historical), count=len(historical)
    )
    templates = {
        k: deepcopy(v)
        for k, v in prior.items()
        if k in ["two_bound_rows", "seven_bound_rows", "ces_summary"]
        or k.endswith("_summary")
        and k.startswith(
            (
                "label_ambiguity",
                "selective_deferral",
                "spline_support",
                "conformal_risk",
                "crc_feasibility",
                "score_e_value",
                "ca_ocrc",
                "partial_verification",
                "stability_plasticity",
                "rare_error_thermodynamic",
            )
        )
    }
    for key, summary in list(templates.items()):
        if key not in {"two_bound_rows", "seven_bound_rows", "ces_summary"}:
            reference = dict(
                e.table(raw, key + "_historical_method", summary),
                count=len(summary),
                verdict_class="historical_method_authority_only",
            )
            sidecars[key + "_historical_method"] = reference
            templates[key] = dict(
                status="blocked",
                absolute_metric=None,
                numerator=None,
                denominator=0,
                effective_independent_groups=0,
                censor_reason="missing_qualified_v821_predictions",
                primary_gate_rescue=False,
                method_evidence_reference=reference,
                evidence_scope="descriptive_shadow_only",
            )
    for key in ["pace_summary", "recursive_selection_summary", "conformal_abstention_summary"]:
        templates[key] = dict(
            status="blocked",
            absolute_metric=None,
            numerator=None,
            denominator=0,
            censor_reason="missing_qualified_v821_predictions",
            primary_gate_rescue=False,
            evidence_scope="descriptive_shadow_only",
        )
    log_text = e.authenticated(config["log_reference"]).read_text()
    events = [
        line for line in log_text.splitlines() if any(f"Exp{n}:" in line for n in range(9711, 9722))
    ]
    rows = outcomes(queue["tasks"], config["producers"], events, config["log_reference"])
    # Absent producer predictions cannot be replaced with historical or fixture measurements.
    checks.append(
        operand(
            "v821_science",
            config_ref,
            "absent_science_primaries",
            True,
            all(r["primary_status"] == "missing_file" for r in rows[3:]),
        )
    )
    work = dict(
        gate_policy=e.POLICY,
        raw=str(raw.absolute()),
        configuration_reference=config_ref,
        tasks=queue["tasks"],
        checks=checks,
        sources=sources,
        producer_references=config["producers"],
        log_reference=config["log_reference"],
        events=events,
        outcomes=rows,
        historical_summary=historical,
        templates=templates,
        compact_table_references=sidecars,
        prior_reference=config["prior"],
        code_references=[e.ref(root / p) for p in [*OWNED, TEST, CONFIG]],
        seed=config["seed"],
    )
    saved = e.table(raw, "work", work)
    progress("authenticate_after")
    return dict(work, work_reference=saved)
