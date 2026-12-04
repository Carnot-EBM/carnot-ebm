"""REQ-REPORT-9746-AUTHORITY: reconcile original outcomes without changing history."""

from pathlib import Path
from typing import Any

import yaml

from carnot.reporting.current_work_receipt import (
    atomic_json as atomic_json,
    canonical_hash,
    sha256_file,
)
from carnot.reporting.v823_contract_evidence import read, ref, table

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
CONFIG = "openspec/change-proposals/v823-capstone-inputs.json"
NAME = "experiment_9746_v823_capstone"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v823_capstone_9746.py"
OWNED = [
    "python/carnot/reporting/v823_capstone_evidence.py",
    "python/carnot/reporting/v823_capstone.py",
    CLI,
]
POLICY, MAX_BYTES = "current_milestone_only_v1", 10_485_760


def progress(phase: str) -> None:
    """Show real phase boundaries and supervised child heartbeats immediately."""
    print(f"[exp9746] phase={phase}", flush=True)


def resolve(reference: Json, relocations: list[str]) -> Path:
    """Accept preserved authority only when its bytes match the original pin."""
    for name in [reference["path"], *relocations]:
        path = Path(name)
        if path.is_file() and sha256_file(path) == reference["sha256"]:
            return path
    raise ValueError("input_drift:" + reference["path"])


def outcomes(tasks: list[Json], producers: Json, events: list[str]) -> list[Json]:
    """Account for every scheduled slot while retaining failed gate operands."""
    rows, values = [], {}
    for number, task in enumerate(tasks[:-1], 9735):
        progress(f"outcome_{number}")
        identity = task["id"]
        item = producers.get(identity, {})
        reference = item.get("reference")
        value = read(reference) if reference else {}
        primary = item.get("primary", False)
        matching = [line for line in events if f"Exp{number}:" in line]
        skips = [line for line in matching if "| GATE_BLOCK |" in line or "| SKIP |" in line]
        if primary and (value.get("experiment_id") != number or value.get("task_id") != identity):
            raise ValueError("outcome_identity")
        if (
            reference
            and not primary
            and (
                value.get("experiment") != number
                or value.get("blocked_at_layer") != "conductor_pre_gate"
            )
        ):
            raise ValueError("scheduler_identity")
        if not reference and not skips:
            raise ValueError("unaccounted:" + identity)
        operands = []
        for gate in task.get("gated_on", []):
            observed = values.get(gate["upstream"], {}).get(
                gate["artifact_field"], "missing_file_or_field"
            )
            expected = gate["value"]
            operands.append(
                dict(
                    gate,
                    expected=expected,
                    observed=observed,
                    passed=type(expected) is type(observed) and expected == observed,
                )
            )
        scores = {k: v for k, v in value.items() if k.endswith("_ready_score")}
        clean = bool(
            primary
            and value.get("verdict_class") == "positive"
            and value.get("flagged_adversarial") is False
            and scores
            and all(type(v) is int and v == 1 for v in scores.values())
            and all(g["passed"] for g in operands)
        )
        rows.append(
            dict(
                experiment_id=number,
                task_id=identity,
                primary_path=task["deliverable"],
                primary_status="present" if primary else "gate_blocked",
                reference=reference,
                scheduler_events=matching,
                honest_verdict=value.get("honest_verdict", "complete_blocked_conductor_skip"),
                verdict_class=value.get("verdict_class", "blocked"),
                readiness=scores,
                gate_policy=POLICY,
                flagged_adversarial=value.get("flagged_adversarial", False),
                clean_success=clean,
                gate_operands=operands,
                scientific_success_inferred=False,
            )
        )
        values[identity] = value if primary else {}
    return rows


def summaries(values: dict[int, Json], rows: list[Json]) -> Json:
    """Retain exact measurements while distinguishing blocked scientific branches."""
    runtime, victris, cohort = [values.get(n, {}) for n in [9736, 9737, 9738]]
    stress = []
    for row in runtime.get("stress_canary_rows", []):
        stress.append(
            {
                k: row.get(k)
                for k in [
                    "rung_id",
                    "cuda_device_index",
                    "pad_length",
                    "glitch_count",
                    "glitch_indices",
                    "max_abs_logit_error",
                    "error",
                ]
            }
            | dict(
                repeats=len(row.get("records", [])),
                bit_exact_repeats=sum(r.get("bit_exact") is True for r in row.get("records", [])),
                cpu_reference_rows=row.get("cpu_reference_rows", []),
            )
        )
    return dict(
        runtime_determinism_summary=dict(
            status=runtime.get("verdict_class", "blocked"),
            current_measurement=False,
            runtime_determinism_ready_score=runtime.get("runtime_determinism_ready_score", 0),
            pad1024_ready_score=runtime.get("pad1024_ready_score", 0),
            gate_policy=POLICY,
            stress_canaries=stress,
            root_cause_classification=runtime.get("root_cause_classification"),
            qualified_runtime_config_pad256=runtime.get("qualified_runtime_config_pad256"),
            qualified_runtime_config_pad1024=runtime.get("qualified_runtime_config_pad1024"),
            pad1024_canary_count=len(runtime.get("pad1024_canary_rows", [])),
            cpu_alignment_summary=runtime.get("cpu_alignment_summary"),
            pad1024_cpu_alignment_summary=runtime.get("pad1024_cpu_alignment_summary"),
        ),
        independent_ragtruth_science_summary=dict(
            status="blocked",
            benefit_established=False,
            independent_generalization_established=False,
            oracle_distinct_generalization_established=False,
            independent_cohort_verified=cohort.get("independent_cohort_verified", False),
            question_count=cohort.get("question_count"),
            response_count=cohort.get("response_count"),
            intended_question_count=cohort.get("intended_question_count"),
            rejection_counts=cohort.get("rejection_counts"),
            reason="Cohort and deterministic runtime did not qualify; admission, static training and audit did not run.",
            blocked_experiments=[
                r["experiment_id"]
                for r in rows
                if 9739 <= r["experiment_id"] <= 9744 and r["primary_status"] != "present"
            ],
        ),
        lowdim_learning_summary=dict(
            status="blocked",
            experiment_id=9743,
            executed=False,
            continuous_self_learning_benefit_established=False,
            reason="Prospective admission was blocked; no measured low-dimensional adaptation or recovery outcome.",
        ),
        victris_summary={
            k: victris.get(k)
            for k in [
                "honest_verdict",
                "verdict_class",
                "victris_v24_ready_score",
                "arena_sim_installed",
                "heldout_matches_played",
                "within_1000ms_budget",
                "tick_latency_measurements",
                "claim_scope",
                "simulator_receipt",
            ]
        }
        | dict(gate_policy=POLICY, arena_strength_established=False),
        cost_summary=dict(
            status="blocked",
            repair_completed=False,
            experiment_id=9745,
            executed=False,
            reason="Runtime prerequisite failed before cost repair could run; no repaired complete-service cost or hardware benefit.",
            historical_flagged_cost_reference=values.get(9733, {}).get("reference"),
            historical_flagged_adversarial=values.get(9733, {}).get("flagged_adversarial"),
            historical_corrigendum_pending=values.get(9733, {}).get("corrigendum_pending"),
        ),
    )


def inspect(root: Path, raw: Path) -> Json:
    """Authenticate data-driven lineage and publish complete tables as hashed sidecars."""
    progress("authority_before")
    config_ref = ref(root / CONFIG)
    config = read(config_ref)
    sources = [config_ref]
    contract_paths = {}
    for name in config["roadmap_relocations"]:
        reference = config["contracts"][name]
        path = resolve(reference, config["roadmap_relocations"].get(name, []))
        contract_paths[name] = path
        sources.append(ref(path))
    queue = yaml.safe_load(contract_paths["research-roadmap.yaml"].read_bytes())
    design = contract_paths["openspec/change-proposals/research-roadmap-vNEXT.md"].read_text()
    machine = yaml.safe_load(
        design.split("## Full machine-readable contract", 1)[1]
        .split("```yaml", 1)[1]
        .split("```", 1)[0]
    )
    if (
        machine != queue
        or canonical_hash(queue["tasks"]) != config["task_hash"]
        or [t["id"] for t in queue["tasks"]] != config["task_ids"]
    ):
        raise ValueError("contract_drift")
    references = [
        config["prior"],
        config["contract_config"],
        config["v822_capstone_inputs"],
        config["conductor_reference"],
        config["historical_module"],
        *config["lineage"],
        *config["v822_lineage"],
        *config["historical_tables"].values(),
    ]
    for index, reference in enumerate(references):
        path = resolve(reference, config["historical_relocations"].get(reference["sha256"], []))
        sources.append(dict(reference, path=str(path), original_path=reference["path"]))
        if index % 20 == 0:
            progress(f"authenticated_{index}_of_{len(references)}")
    events = [
        line
        for line in resolve(config["conductor_reference"], []).read_text().splitlines()
        if any(f"Exp{n}:" in line for n in range(9735, 9746))
    ]
    if events != config["conductor_events"]:
        raise ValueError("conductor_event_drift")
    rows = outcomes(queue["tasks"], config["producers"], events)
    values = {}
    sidecars = dict(
        historical_summary=table(raw, "historical_summary", config["historical_summary"]),
        historical_tables=table(raw, "historical_tables", config["historical_tables"]),
        conductor_events=table(
            raw,
            "conductor_events",
            dict(origin=config["conductor_events_origin"], events=config["conductor_events"]),
        ),
    )
    for row in rows:
        reference = row["reference"]
        if reference:
            sources.append(reference)
            if row["primary_status"] == "present":
                value = read(reference)
                values[row["experiment_id"]] = value
                sidecars[str(row["experiment_id"])] = table(
                    raw, f"upstream_{row['experiment_id']}", value
                )
    prior = read(config["prior"])
    sidecars["preserved_v822_outcomes"] = table(
        raw, "preserved_v822_outcomes", prior["outcome_rows"]
    )
    cost_ref = config["v822_producers"]["exp9733-complete-cost"]
    values[9733] = dict(read(cost_ref), reference=cost_ref)
    for name in [*OWNED, TEST]:
        sources.append(ref(root / name))
    result = dict(
        raw=str(raw.absolute()),
        inspection_root=str(root.absolute()),
        gate_policy=POLICY,
        seed=config["seed"],
        tasks=queue["tasks"],
        outcomes=rows,
        sources=sources,
        summaries=summaries(values, rows),
        compact_table_references=sidecars,
        prior_reference=config["prior"],
        historical_lineage_count=len(config["lineage"]),
    )
    result["work_reference"] = table(raw, "work", result)
    progress("authority_after")
    return result
