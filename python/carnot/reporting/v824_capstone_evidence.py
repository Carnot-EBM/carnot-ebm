"""REQ-REPORT-9759-AUTHORITY: authenticate outcomes without rewriting history."""

import json
from pathlib import Path
from typing import Any

import yaml

from carnot.reporting import v824_contract_evidence as contract
from carnot.reporting.current_work_receipt import (
    atomic_json as atomic_json,
    canonical_hash as canonical_hash,
    sha256_file,
)
from carnot.reporting.v824_contract_evidence import read as read, ref as ref, table as table

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
CONFIG = "openspec/change-proposals/v824-capstone-inputs.json"
NAME = "experiment_9759_v824_capstone"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v824_capstone_9759.py"
OWNED = [
    "python/carnot/reporting/v824_capstone_evidence.py",
    "python/carnot/reporting/v824_capstone.py",
    CLI,
]
POLICY, MAX_BYTES = "current_milestone_only_v1", 10_000_000


def progress(phase: str) -> None:
    """Report phase boundaries immediately, including supervised child heartbeats."""
    print(f"[exp9759] phase={phase}", flush=True)


def resolve(reference: Json, relocations: list[str]) -> Path:
    """Only exact original bytes can replace an advanced active roadmap."""
    for name in [reference["path"], *relocations]:
        path = Path(name)
        if path.is_file() and sha256_file(path) == reference["sha256"]:
            return path
    return contract.authenticated(reference)


def outcomes(tasks: list[Json], references: list[Json]) -> tuple[list[Json], dict[int, Json]]:
    """Preserve upstream outcomes and failed operands without inheriting their gates."""
    rows, values, by_task = [], {}, {}
    for number, (task, reference) in enumerate(zip(tasks[:-1], references, strict=True), 9747):
        progress(f"outcome_{number}")
        value = read(reference)
        if value.get("experiment_id") != number or value.get("task_id") != reference.get(
            "reported_task_id", task["id"]
        ):
            raise ValueError("outcome_identity")
        operands = []
        for gate in task.get("gated_on", []):
            observed = by_task.get(gate["upstream"], {}).get(gate["artifact_field"])
            expected = gate["value"]
            operands.append(
                dict(
                    gate,
                    observed=observed,
                    expected=expected,
                    passed=type(expected) is type(observed) and expected == observed,
                )
            )
        scores = {k: v for k, v in value.items() if k.endswith("_ready_score")}
        rows.append(
            dict(
                experiment_id=number,
                task_id=task["id"],
                reported_task_id=value["task_id"],
                task_identity_matches=value["task_id"] == task["id"],
                reference=reference,
                honest_verdict=value.get("honest_verdict"),
                verdict_class=value.get("verdict_class"),
                readiness=scores,
                gate_policy=POLICY,
                gate_operands=operands,
                flagged_adversarial=value.get("flagged_adversarial", False),
                scientific_success_inferred=False,
            )
        )
        values[number], by_task[task["id"]] = value, value
    return rows, values


def summaries(values: dict[int, Json]) -> Json:
    """Copy exact scientific measurements; administrative success implies no benefit."""
    runtime, victris, cohort, learning, audit, cost = [
        values[n] for n in [9748, 9749, 9750, 9756, 9757, 9758]
    ]
    fields = {
        "runtime_determinism_summary": (
            runtime,
            [
                "execution_mode",
                "root_cause_classification",
                "cpu_alignment_summary",
                "pad1024_cpu_alignment_summary",
                "qualified_runtime_config_pad256",
                "qualified_runtime_config_pad1024",
                "consensus_telemetry",
            ],
        ),
        "independent_ragtruth_science_summary": (
            audit,
            [
                "independent_cohort_verified",
                "prospective_energy_increment_score",
                "independent_generalization_score",
                "static_metrics",
                "static_bounds",
                "task_type_slices",
                "claim_scope",
            ],
        ),
        "lowdim_learning_summary": (
            audit,
            [
                "lowdim_learning_signal_score",
                "legacy_learning_signal_score",
                "learning_bounds",
                "learning_scope",
                "learning_endpoint",
                "learning_snapshots",
                "cal50_update_acceptance",
            ],
        ),
        "victris_summary": (
            victris,
            [
                "archive_versions",
                "conformal_elo_rows",
                "arena_sim_installed",
                "heldout_matches_played",
                "within_1000ms_budget",
                "tick_latency_measurements",
                "claim_scope",
                "counterfactual_ipw_rows",
                "nonmonotonic_crc_rows",
                "conformal_bandit_rows",
            ],
        ),
        "cost_summary": (
            cost,
            [
                "max_cross_process_prob_diff",
                "execution_mode",
                "consensus_telemetry",
                "amdahl_target_requirements",
                "hardware_operation_rows",
                "v824_monitoring_cost_and_hardware_leads",
                "service_cost_ready_score",
                "adaptation_cost_ready_score",
                "cost_inventory_ready_score",
                "measurement_errors",
            ],
        ),
    }
    result = {
        name: dict(
            {k: source.get(k) for k in keys},
            gate_policy=POLICY,
            honest_verdict=source.get("honest_verdict"),
            verdict_class=source.get("verdict_class"),
            current_measurement=False,
        )
        for name, (source, keys) in fields.items()
    }
    result["runtime_determinism_summary"].update(
        execution_modes_considered=["single_pass", "consensus_3of7"],
        L_pad=1024,
        stress_canaries=[
            {
                k: row.get(k)
                for k in [
                    "rung_id",
                    "cuda_device_index",
                    "glitch_count",
                    "glitch_indices",
                    "passed",
                    "cpu_alignment_passed",
                    "max_abs_logit_error",
                    "repeat_count",
                ]
            }
            for row in runtime.get("stress_canary_rows", [])
        ],
    )
    result["independent_ragtruth_science_summary"].update(
        {k: cohort.get(k) for k in ["question_count", "response_count", "task_type_counts"]}
    )
    result["independent_ragtruth_science_summary"].update(
        {
            "GAP-ORACLE-DISTINCT": "closed"
            if audit.get("independent_generalization_score") == 1
            else "open",
            "benefit_established": audit.get("prospective_energy_increment_score") == 1,
        }
    )
    result["lowdim_learning_summary"].update(
        {
            k: learning.get(k)
            for k in ["recovery_exact", "recovery_evidence", "stream_logloss_by_arm"]
        }
    )
    result["victris_summary"].update(
        current_version="v25_exp9749", arena_strength_established=False
    )
    result["cost_summary"].update(
        exp9733_original_unchanged=True,
        local_hardware_speedup_established=False,
        repair_boundary="Cross-process equality is separate from original-head agreement; service_cost_ready_score remains authoritative.",
    )
    return result


def inspect(root: Path, raw: Path) -> Json:
    """Bind lineage, code and all upstream tables to immutable hashed sidecars."""
    progress("authority_before")
    config_ref = ref(root / CONFIG)
    config = read(config_ref)
    paths = {name: resolve(reference, []) for name, reference in config["contracts"].items()}
    queue = yaml.safe_load(paths["queue"].read_bytes())
    machine = yaml.safe_load(
        paths["design"]
        .read_text()
        .split("## Full machine-readable contract", 1)[1]
        .split("```yaml", 1)[1]
        .split("```", 1)[0]
    )
    tasks = queue["tasks"]
    if (
        machine != queue
        or canonical_hash(tasks) != config["task_hash"]
        or [t["id"] for t in tasks] != config["task_ids"]
        or len(tasks) != 13
        or len(config["upstream"]) != 12
    ):
        raise ValueError("contract_drift")
    prior, old = read(config["prior"]), read(config["v823_inputs"])
    references = [
        config_ref,
        config["prior"],
        config["v823_inputs"],
        config["contract_inputs"],
        config["historical_module"],
        *config["contracts"].values(),
        *old["lineage"],
        *old["v822_lineage"],
        *old["historical_tables"].values(),
    ]
    sources = []
    for index, reference in enumerate(references):
        path = resolve(reference, old["historical_relocations"].get(reference["sha256"], []))
        sources.append(dict(reference, path=str(path), original_path=reference["path"]))
        if index % 20 == 0:
            progress(f"authenticated_{index}_of_{len(references)}")
    for name, reference in old["contracts"].items():
        sources.append(ref(resolve(reference, old["roadmap_relocations"].get(name, []))))
    rows, values = outcomes(tasks, config["upstream"])
    sidecars = dict(
        historical_summary=table(raw, "historical_summary", old["historical_summary"]),
        historical_tables=table(raw, "historical_tables", old["historical_tables"]),
        preserved_v823_outcomes=table(raw, "preserved_v823_outcomes", prior["outcome_rows"]),
    )
    for row in rows:
        sources.append(row["reference"])
        sidecars[str(row["experiment_id"])] = table(
            raw, f"upstream_{row['experiment_id']}", values[row["experiment_id"]]
        )
    for name in [*OWNED, TEST]:
        sources.append(ref(root / name))
    sidecars["sources"] = table(raw, "sources", sources)
    result = dict(
        raw=str(raw.absolute()),
        inspection_root=str(root.absolute()),
        gate_policy=POLICY,
        seed=config["seed"],
        outcomes=rows,
        summaries=summaries(values),
        compact_table_references=sidecars,
        prior_reference=config["prior"],
        historical_lineage_count=len(old["lineage"]),
        source_reference_count=len(sources),
    )
    result["work_reference"] = table(raw, "work", result)
    progress("authority_after")
    return result
