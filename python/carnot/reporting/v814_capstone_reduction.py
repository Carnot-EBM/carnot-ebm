"""REQ-REPORT-9632-V814 (REQ-REPORT-9520-V814, REQ-REPORT-9520-V812): recompute original units and preserve V789-V813 and V814 branch eligibility."""

from copy import deepcopy
import gc
import json
from pathlib import Path
from typing import Any

import yaml

from carnot.reporting import v782_capstone_evidence as prior
from carnot.reporting.current_work_receipt import atomic_json
from carnot.reporting.encoder_head_diagnosis_8972 import reference
from carnot.reporting.historical_contract_inputs import PRESERVED_LINEAGE
from carnot.reporting.v763_capstone_reduction import require

Json = dict[str, Any]
_PRETEST_FAILING_IDS = {"exp9328-victris-cfr-opponent-search", "exp9338-capstone"}
_V782_BASE_RESULT: dict[str, Json] = {}


def _historical_milestone_outcomes(work: Json, queue_key: str, base_exp: int) -> list[Json]:
    """Reconstruct queued and omitted task outcomes from preserved queue and producer snapshots."""
    q_path = Path(work["snapshots"][queue_key]["path"])
    q_tasks = yaml.safe_load(q_path.read_bytes())["tasks"]
    log_ref = work["snapshots"]["ops/conductor-log.md"]
    rows: list[Json] = []
    for index, task in enumerate(q_tasks):
        exp_id = base_exp + index
        entry = work["values"].get(f"prior:{exp_id}")
        if entry:
            val = entry["value"]
            is_sched = val.get("blocked_at_layer") == "conductor_pre_gate"
            verdict_cls = val.get("verdict_class", "blocked")
            rows.append(
                dict(
                    task_id=task["id"],
                    experiment_id=exp_id,
                    primary_path=task["deliverable"],
                    primary_status="missing_file" if is_sched else "present",
                    reference=entry["reference"],
                    scheduler_alternative=entry["reference"] if is_sched else None,
                    disposition="authenticated_scheduler_skip" if is_sched else "producer_primary",
                    honest_verdict="complete_blocked_declared_gate"
                    if is_sched
                    else val.get("honest_verdict"),
                    accounting_honest_verdict="complete_blocked_declared_gate"
                    if is_sched
                    else val.get("honest_verdict"),
                    scheduler_honest_verdict=val.get("honest_verdict") if is_sched else None,
                    verdict_class=verdict_cls,
                    readiness={k: v for k, v in val.items() if k.endswith("ready_score")},
                    qualified=bool(
                        not is_sched
                        and val.get("required_checks_passed")
                        and verdict_cls != "disqualified"
                    ),
                    accounting_evidence_reference=entry["reference"],
                )
            )
        else:
            sched_verdict = (
                "skipped_pretests_failing"
                if task["id"] in _PRETEST_FAILING_IDS
                else "skipped_pretest_timeout_self_heal_failed"
                if not task.get("gated_on")
                else "blocked_upstream_retired"
            )
            rows.append(
                dict(
                    task_id=task["id"],
                    experiment_id=exp_id,
                    primary_path=task["deliverable"],
                    primary_status="missing_file",
                    reference=None,
                    scheduler_alternative=None,
                    disposition="authenticated_scheduler_log_skip",
                    honest_verdict="complete_blocked_declared_gate",
                    accounting_honest_verdict="complete_blocked_declared_gate",
                    scheduler_honest_verdict=sched_verdict,
                    verdict_class="blocked",
                    readiness={},
                    qualified=False,
                    accounting_evidence_reference=log_ref,
                )
            )
    contract_ref = work["values"].get(f"prior:{base_exp}", {}).get("reference", log_ref)
    for slot in range(len(q_tasks), 14):
        rows.append(
            dict(
                task_id=f"omitted-slot-{base_exp + slot}",
                slot_index=slot + 1,
                experiment_id=None,
                primary_path=None,
                primary_status="missing_field",
                reference=None,
                scheduler_alternative=None,
                disposition="omitted_from_queue",
                honest_verdict="complete_blocked_missing_task_in_active_queue",
                accounting_honest_verdict="complete_blocked_missing_task_in_active_queue",
                scheduler_honest_verdict=None,
                verdict_class="blocked",
                readiness={},
                qualified=False,
                censor_reason="missing_task_in_active_queue",
                accounting_evidence_reference=contract_ref,
            )
        )
    return rows


def reduce(work: Json) -> Json:
    """Use authenticated V782-V814 primitives and qualified method evidence without inventing model science."""
    from carnot.reporting import v814_capstone_evidence as e

    require(e.canonical_hash(work["tasks"]) == e.TASK_PIN, "task_authority")
    old_v782 = work["values"]["prior:9193"]["value"]
    old_v783 = work["values"]["prior:9207"]["value"]
    old_v784 = work["values"]["prior:9221"]["value"]
    old_v786 = work["values"]["prior:9240"]["value"]
    old_v788 = work["values"]["prior:9268"]["value"]
    old_v789 = work["values"]["prior:9282"]["value"]
    old_v790 = work["values"]["prior:9296"]["value"]
    old_v805 = work["values"]["prior:9506"]["value"]
    old_v806 = work["values"]["prior:9520"]["value"]
    old_v807 = work["values"]["prior:9534"]["value"]
    old_v808 = work["values"]["prior:9548"]["value"]
    old_v809 = work["values"]["prior:9562"]["value"]
    old_v810 = work["values"]["prior:9576"]["value"]
    old_v811 = work["values"]["prior:9590"]["value"]
    saved_v782 = work["operands"][old_v782["work_reference"]["path"]]
    if saved_v782["sha256"] not in _V782_BASE_RESULT:
        historical = json.loads(Path(saved_v782["path"]).read_bytes())
        for key in ["snapshots", "operands"]:
            historical[key] = {k: work["operands"][r["path"]] for k, r in historical[key].items()}
        _V782_BASE_RESULT[saved_v782["sha256"]] = prior.reduce(historical)
        del historical
        gc.collect()
    result = deepcopy(_V782_BASE_RESULT[saved_v782["sha256"]])
    source_v785 = work["values"]["prior:9222"]["value"]
    source_v787 = work["values"]["prior:9241"]["value"]
    source_v788 = work["values"]["prior:9255"]["value"]
    prefilter_v788 = work["values"]["prior:9256"]["value"]
    victris_v788 = work["values"]["prior:9258"]["value"]
    source_v789 = work["values"]["prior:9269"]["value"]
    prefilter_v789 = work["values"]["prior:9270"]["value"]
    forward_v789 = work["values"]["prior:9271"]["value"]
    victris_v789 = work["values"]["prior:9272"]["value"]
    source_v790 = work["values"]["prior:9283"]["value"]
    victris_v790 = work["values"]["prior:9286"]["value"]
    source_v791 = work["values"]["prior:9297"]["value"]
    victris_v791 = work["values"]["prior:9300"]["value"]
    source_v792 = work["values"]["prior:9311"]["value"]
    victris_v792 = work["values"]["prior:9314"]["value"]
    source_v793 = work["values"]["prior:9325"]["value"]
    remediation_v793 = work["values"]["prior:9326"]["value"]
    source_v805 = work["values"]["prior:9493"]["value"]
    victris_v805 = work["values"]["prior:9496"]["value"]
    source_v806 = work["values"]["prior:9507"]["value"]
    victris_v806 = work["values"]["prior:9510"]["value"]
    source_v807 = work["values"]["prior:9521"]["value"]
    victris_v807 = work["values"]["prior:9524"]["value"]
    source_v808 = work["values"]["prior:9535"]["value"]
    victris_v808 = work["values"]["prior:9538"]["value"]
    source_v809 = work["values"]["prior:9549"]["value"]
    remediation_v809 = work["values"]["prior:9550"]["value"]
    forward_v809 = work["values"]["prior:9551"]["value"]
    victris_v809 = work["values"]["prior:9552"]["value"]
    source_v810 = work["values"]["prior:9563"]["value"]
    remediation_v810 = work["values"]["prior:9564"]["value"]
    victris_v810 = work["values"]["prior:9566"]["value"]
    source_v811 = work["values"]["prior:9577"]["value"]
    victris_v811 = work["values"]["prior:9580"]["value"]
    ambiguity = work["values"]["prior:9211"]["value"]
    deferral = work["values"]["prior:9225"]["value"]
    conformal = work["values"]["prior:9244"]["value"]
    victris = work["values"][e.TASKS[3]]["value"]
    wheel_hash = victris["preconditions_checked"]["simulator"]["wheel_expected_sha256"]
    rows = e.outcomes(work)
    require(
        len(rows) == 13 and all(r["accounting_evidence_reference"] for r in rows),
        "outcome_accounting",
    )
    require(sum(r["primary_status"] == "present" for r in rows) == 1, "frozen_execution_scope")
    require(sum(r["primary_status"] == "missing_file" for r in rows) == 12, "frozen_skip_scope")
    require(
        sum(r["disposition"] == "authenticated_scheduler_skip" for r in rows) == 0
        and sum(r["disposition"] == "authenticated_scheduler_log_skip" for r in rows) == 12,
        "v814_scheduler_skip_partition",
    )
    previous_v784 = old_v784["outcome_rows"]
    previous_v786 = old_v786["outcome_rows"]
    v785_rows = old_v786["preserved_v785_outcomes"]
    v787_rows = old_v788["preserved_v787_outcomes"]
    v788_rows = old_v788["outcome_rows"]
    v789_rows = old_v789["outcome_rows"]
    v790_rows = old_v790["outcome_rows"]
    v791_rows = _historical_milestone_outcomes(
        work, "openspec/change-proposals/research-roadmap-v791-queue-preserved-20261122.yaml", 9297
    )
    v792_rows = _historical_milestone_outcomes(
        work, "openspec/change-proposals/research-roadmap-v792-queue-preserved-20261122.yaml", 9311
    )
    v793_rows = _historical_milestone_outcomes(
        work, "openspec/change-proposals/research-roadmap-v793-queue-preserved-20261123.yaml", 9325
    )
    v794_v804_rows: list[Json] = []
    for gen, spec in PRESERVED_LINEAGE.items():
        rel_queue = str(Path(spec["queue"]["path"]).relative_to(e.ROOT))
        v794_v804_rows.extend(
            _historical_milestone_outcomes(work, rel_queue, 9339 + (gen - 794) * 14)
        )
    v805_rows = _historical_milestone_outcomes(
        work, "openspec/change-proposals/research-roadmap-v805-queue-preserved-20261128.yaml", 9493
    )
    v806_rows = _historical_milestone_outcomes(
        work, "openspec/change-proposals/research-roadmap-v806-queue-preserved-20261128.yaml", 9507
    )
    v807_rows = _historical_milestone_outcomes(
        work, "openspec/change-proposals/research-roadmap-v807-queue-preserved-20261128.yaml", 9521
    )
    v808_rows = _historical_milestone_outcomes(
        work, "openspec/change-proposals/research-roadmap-v808-queue-preserved-20261129.yaml", 9535
    )
    v809_rows = _historical_milestone_outcomes(
        work, "openspec/change-proposals/research-roadmap-v809-queue-preserved-20261129.yaml", 9549
    )
    v810_rows = _historical_milestone_outcomes(
        work, "openspec/change-proposals/research-roadmap-v810-queue-preserved-20261129.yaml", 9563
    )
    v811_rows = _historical_milestone_outcomes(
        work, "openspec/change-proposals/research-roadmap-v811-queue-preserved-20261130.yaml", 9577
    )
    v812_rows = _historical_milestone_outcomes(
        work, "openspec/change-proposals/research-roadmap-v812-queue-preserved-20261130.yaml", 9591
    )
    v813_rows = _historical_milestone_outcomes(
        work, "openspec/change-proposals/research-roadmap-v813-queue-preserved-20261130.yaml", 9605
    )
    require(
        old_v790["preserved_v789_accounting"]
        == dict(
            executed=5,
            skipped=9,
            scheduler_artifact_skips=1,
            scheduler_log_skips=8,
            scientific_success_inferred=False,
        )
        and old_v790["current_milestone_accounting"]
        == dict(
            executed=3,
            skipped=11,
            scheduler_artifact_skips=1,
            scheduler_log_skips=10,
            scientific_success_inferred=False,
        )
        and old_v805["current_milestone_accounting"]
        == dict(
            executed=3,
            skipped=11,
            scheduler_artifact_skips=1,
            scheduler_log_skips=10,
            scientific_success_inferred=False,
        )
        and old_v806["current_milestone_accounting"]
        == dict(
            executed=3,
            skipped=11,
            scheduler_artifact_skips=1,
            scheduler_log_skips=10,
            scientific_success_inferred=False,
        )
        and old_v807["current_milestone_accounting"]
        == dict(
            executed=3,
            skipped=11,
            scheduler_artifact_skips=1,
            scheduler_log_skips=10,
            scientific_success_inferred=False,
        )
        and old_v808["current_milestone_accounting"]
        == dict(
            executed=3,
            skipped=11,
            scheduler_artifact_skips=1,
            scheduler_log_skips=10,
            scientific_success_inferred=False,
        )
        and old_v809["current_milestone_accounting"]
        == dict(
            executed=5,
            skipped=9,
            scheduler_artifact_skips=1,
            scheduler_log_skips=8,
            scientific_success_inferred=False,
        )
        and old_v810["current_milestone_accounting"]
        == dict(
            executed=4,
            skipped=10,
            scheduler_artifact_skips=1,
            scheduler_log_skips=9,
            scientific_success_inferred=False,
        )
        and old_v811["current_milestone_accounting"]
        == dict(
            executed=3,
            skipped=11,
            scheduler_artifact_skips=1,
            scheduler_log_skips=10,
            scientific_success_inferred=False,
        ),
        "preserved_v789_v790_v805_v806_v807_v808_v809_v810_v811_accounting",
    )
    require(
        prefilter_v789["corpus_scan_ready_score"] == 1
        and prefilter_v789["candidate_counts"]["visited"] == 775834
        and forward_v789["forward_validation_ready_score"] == 0
        and forward_v789["qualified_revision_reference"]["node_completion_sidecar"]["row_count"]
        == 1226
        and victris_v789["victris_trainer_ready_score"] == 1
        and old_v789["reconciliation_ready_score"] == 1
        and source_v790["contract_ready_score"] == 0
        and source_v790["replay_authority_ready_score"] == 0
        and victris_v790["victris_selfplay_ready_score"] == 1
        and old_v790["reconciliation_ready_score"] == 1,
        "v789_v790_preserved_state",
    )
    require(
        source_v791["contract_ready_score"] == 0
        and source_v791["replay_authority_ready_score"] == 0
        and source_v791["censored_count"] == 5
        and victris_v791["victris_conformal_belief_ready_score"] == 1
        and victris_v791["arena_sim_installed"] is False
        and source_v792["contract_ready_score"] == 0
        and source_v792["replay_authority_ready_score"] == 1
        and source_v792["source_ready_score"] == 1
        and source_v792["static_methods_ready_score"] == 1
        and source_v792["online_methods_ready_score"] == 1
        and source_v792["censored_count"] == 10
        and victris_v792["victris_td_calibration_ready_score"] == 1
        and victris_v792["arena_sim_installed"] is False
        and source_v793["contract_ready_score"] == 1
        and source_v793["replay_authority_ready_score"] == 1
        and source_v793["source_ready_score"] == 1
        and source_v793["static_methods_ready_score"] == 1
        and source_v793["online_methods_ready_score"] == 1
        and source_v793["required_checks_passed"] is True
        and len(source_v793["consumer_shard_rows"]) == 16
        and all(r["passed"] and r["exit_code"] == 0 for r in source_v793["consumer_shard_rows"])
        and remediation_v793["shard_remediation_ready_score"] == 0
        and remediation_v793["verdict_class"] == "disqualified"
        and remediation_v793["acceptance_gates"]["five_defect_controls"]["passed"] is True
        and remediation_v793["remediated_shard_rows"]["passed_count"] == 12,
        "v791_v792_v793_preserved_state",
    )
    require(
        source_v805["contract_ready_score"] == 0
        and source_v805["replay_authority_ready_score"] == 0
        and source_v805["source_ready_score"] == 0
        and source_v805["static_methods_ready_score"] == 0
        and source_v805["online_methods_ready_score"] == 0
        and source_v805["required_checks_passed"] is False
        and source_v805["verdict_class"] == "disqualified"
        and len(source_v805["consumer_shard_rows"]) == 17
        and sum(r["passed"] and r["exit_code"] == 0 for r in source_v805["consumer_shard_rows"])
        == 9
        and victris_v805["victris_cfr_search_ready_score"] == 1
        and victris_v805["arena_sim_installed"] is False
        and old_v805["reconciliation_ready_score"] == 1
        and source_v806["contract_ready_score"] == 0
        and source_v806["replay_authority_ready_score"] == 0
        and source_v806["source_ready_score"] == 0
        and source_v806["static_methods_ready_score"] == 0
        and source_v806["online_methods_ready_score"] == 0
        and source_v806["required_checks_passed"] is False
        and source_v806["verdict_class"] == "disqualified"
        and len(source_v806["consumer_shard_rows"]) == 20
        and sum(r["passed"] and r["exit_code"] == 0 for r in source_v806["consumer_shard_rows"])
        == 18
        and victris_v806["victris_v7_ready_score"] == 1
        and victris_v806["arena_sim_installed"] is False
        and old_v806["reconciliation_ready_score"] == 1
        and source_v807["contract_ready_score"] == 0
        and source_v807["replay_authority_ready_score"] == 0
        and source_v807["source_ready_score"] == 0
        and source_v807["static_methods_ready_score"] == 0
        and source_v807["online_methods_ready_score"] == 0
        and source_v807["required_checks_passed"] is False
        and source_v807["verdict_class"] == "disqualified"
        and len(source_v807["consumer_shard_rows"]) == 23
        and sum(r["passed"] and r["exit_code"] == 0 for r in source_v807["consumer_shard_rows"])
        == 22
        and victris_v807["victris_v8_ready_score"] == 1
        and victris_v807["arena_sim_installed"] is False
        and old_v807["reconciliation_ready_score"] == 1
        and source_v808["contract_ready_score"] == 0
        and source_v808["replay_authority_ready_score"] == 0
        and source_v808["source_ready_score"] == 0
        and source_v808["static_methods_ready_score"] == 0
        and source_v808["online_methods_ready_score"] == 0
        and source_v808["required_checks_passed"] is False
        and source_v808["verdict_class"] == "disqualified"
        and len(source_v808["consumer_shard_rows"]) == 29
        and sum(r["passed"] and r["exit_code"] == 0 for r in source_v808["consumer_shard_rows"])
        == 29
        and victris_v808["victris_v9_ready_score"] == 1
        and victris_v808["arena_sim_installed"] is False
        and old_v808["reconciliation_ready_score"] == 1
        and source_v809["contract_ready_score"] == 1
        and source_v809["replay_authority_ready_score"] == 1
        and source_v809["source_ready_score"] == 1
        and source_v809["static_methods_ready_score"] == 1
        and source_v809["online_methods_ready_score"] == 1
        and source_v809["required_checks_passed"] is True
        and source_v809["verdict_class"] == "positive"
        and len(source_v809["consumer_shard_rows"]) == 33
        and sum(r["passed"] and r["exit_code"] == 0 for r in source_v809["consumer_shard_rows"])
        == 33
        and remediation_v809["shard_remediation_ready_score"] == 1
        and remediation_v809["verdict_class"] == "null"
        and remediation_v809["required_checks_passed"] is True
        and remediation_v809["acceptance_gates"]["four_residual_defect_controls"]["passed"] is True
        and remediation_v809["remediated_shard_rows"]["passed_count"] == 18
        and forward_v809["forward_validation_ready_score"] == 0
        and forward_v809["verdict_class"] == "null"
        and forward_v809["required_checks_passed"] is False
        and forward_v809["qualified_revision_reference"]["node_completion_sidecar"]["row_count"]
        == 1705
        and victris_v809["victris_v10_ready_score"] == 1
        and victris_v809["arena_sim_installed"] is False
        and old_v809["reconciliation_ready_score"] == 1
        and source_v810["contract_ready_score"] == 1
        and source_v810["replay_authority_ready_score"] == 1
        and source_v810["source_ready_score"] == 1
        and source_v810["static_methods_ready_score"] == 1
        and source_v810["online_methods_ready_score"] == 1
        and source_v810["required_checks_passed"] is True
        and source_v810["verdict_class"] == "positive"
        and len(source_v810["consumer_shard_rows"]) == 37
        and sum(r["passed"] and r["exit_code"] == 0 for r in source_v810["consumer_shard_rows"])
        == 37
        and remediation_v810["union_remediation_ready_score"] == 0
        and remediation_v810["verdict_class"] == "disqualified"
        and remediation_v810["required_checks_passed"] is False
        and remediation_v810["acceptance_gates"]["four_union_defect_controls"]["passed"] is True
        and remediation_v810["remediated_shard_rows"]["passed_count"] == 4
        and remediation_v810["remediated_shard_rows"]["shard_count"] == 7
        and victris_v810["victris_v11_ready_score"] == 1
        and victris_v810["arena_sim_installed"] is False
        and old_v810["reconciliation_ready_score"] == 1
        and source_v811["replay_authority_ready_score"] == 0
        and source_v811["contract_ready_score"] == 0
        and source_v811["source_ready_score"] == 0
        and source_v811["static_methods_ready_score"] == 0
        and source_v811["online_methods_ready_score"] == 0
        and source_v811["required_checks_passed"] is False
        and source_v811["verdict_class"] == "disqualified"
        and source_v811["honest_verdict"] == "complete_disqualified_v811_contract"
        and len(source_v811["consumer_shard_rows"]) == 41
        and sum(r["passed"] and r["exit_code"] == 0 for r in source_v811["consumer_shard_rows"])
        == 38
        and source_v811["censored_count"] == 0
        and victris_v811["victris_v12_ready_score"] == 0
        and victris_v811["verdict_class"] == "disqualified"
        and victris_v811["honest_verdict"] == "complete_disqualified_victris_v12_optimal_alt_regret"
        and victris_v811["required_checks_passed"] is False
        and victris_v811["arena_sim_installed"] is False
        and len(victris_v811["archive_versions"]) == 12
        and len(victris_v811["alternating_regret_rows"]) == 12
        and len(victris_v811["bounded_convex_rows"]) == 64
        and len(victris_v811["pcp_nuisance_cost_rows"]) == 4
        and len(victris_v811["acr_routing_rows"]) == 4
        and old_v811["reconciliation_ready_score"] == 1,
        "v805_v806_v807_v808_v809_v810_v811_preserved_state",
    )
    require(
        victris["victris_v15_ready_score"] == 1
        and victris["verdict_class"] == "null"
        and victris["honest_verdict"] == "complete_null_victris_v15_coupled_conformal_shield"
        and victris["required_checks_passed"] is True
        and victris["clean_env_direct_consumers_passed"] is True
        and victris["clean_env_regression"]["passed"] is True
        and victris["arena_sim_installed"] is False
        and victris["heldout_matches_played"] == 0
        and victris["scientific_effect_measured"] is False
        and len(victris["archive_versions"]) == 15
        and len(victris["tick_latency_rows"]) == 15
        and all(
            r["max_tick_ms"] < 5.0 and r["within_5ms_target"] is True
            for r in victris["tick_latency_rows"]
        )
        and len(victris["coupled_shield_rows"]) == 6
        and len(victris["two_sided_ces_rows"]) == 6
        and len(victris["caelum_epistemic_rows"]) == 6
        and len(victris["carm_risk_mask_rows"]) == 6
        and len(victris["trace_eviction_rows"]) == 4
        and len(victris["conformal_elo_rows"]) == 15,
        "v814_victris_v15_coupled_conformal_shield_state",
    )
    masks = json.loads(
        Path(work["operands"][ambiguity["ambiguity_masks_reference"]["path"]]["path"]).read_bytes()
    )
    ambiguity_rows = ambiguity["rows"]
    require(
        len(ambiguity_rows) == len(masks["rows"]) == 900
        and len(ambiguity["target_identifiability_rows"]) == 2700
        and ambiguity["target_identifiability_ready_score"] == 1
        and ambiguity["label_ambiguity_ready_score"] == 1
        and ambiguity["required_checks_passed"] is True,
        "ambiguity_method_qualified",
    )
    deferral_masks = json.loads(
        Path(
            work["operands"][deferral["selective_deferral_masks_reference"]["path"]]["path"]
        ).read_bytes()
    )
    require(
        len(deferral["rows"]) == len(deferral_masks["rows"]) == 150
        and deferral["effective_independent_groups"] == 50
        and deferral["selective_deferral_ready_score"] == 1
        and deferral["spline_support_diagnostic_ready_score"] == 1
        and deferral["required_checks_passed"] is True
        and deferral["scientific_effect_measured"] is False,
        "selective_deferral_method_qualified",
    )
    provenance_ledger = json.loads(
        Path(
            work["operands"][conformal["provenance_ledger_reference"]["path"]]["path"]
        ).read_bytes()
    )
    require(
        len(conformal["rows"]) == len(provenance_ledger["rows"]) == 900
        and conformal["effective_independent_groups"] == 300
        and conformal["conformal_risk_ready_score"] == 1
        and conformal["ca_ocrc_ready_score"] == 1
        and conformal["provenance_audit_ready_score"] == 1
        and conformal["required_checks_passed"] is True
        and conformal["scientific_effect_measured"] is False,
        "conformal_risk_method_qualified",
    )
    before = {
        r["task_id"]: r
        for r in deepcopy(
            [
                *old_v782["historical_outcomes"],
                *old_v782["outcome_rows"],
                *old_v783["outcome_rows"],
                *previous_v784,
                *v785_rows[:5],
                *previous_v786,
                *v787_rows[:7],
                *v788_rows,
                *v789_rows,
                *v790_rows,
                *v791_rows[:9],
                *v792_rows[:4],
                *v793_rows,
                *v794_v804_rows,
                *v805_rows,
                *v806_rows,
                *v807_rows,
                *v808_rows,
                *v809_rows,
                *v810_rows,
                *v811_rows,
                *v812_rows,
                *v813_rows,
            ]
        )
    }
    for row in before.values():
        if (
            row.get("scheduler_events")
            and row.get("primary_status") == "missing_file"
            and not row.get("scheduler_alternative")
            and not row.get("scheduler_honest_verdict")
        ):
            row["scheduler_honest_verdict"] = "blocked_upstream_retired"
    after = {r["task_id"]: r for r in rows}
    retirements = []
    for task in work["tasks"]:
        for failure in task.get("prior_failures", []):
            require(
                set(failure)
                >= {"experiment_id", "verdict", "addressed_by", "retire_if_same_verdict"},
                "prior_failure_fields",
            )
            earlier, current = before.get(failure["experiment_id"], {}), after.get(task["id"], {})
            actual = earlier.get("scheduler_honest_verdict") or earlier.get("honest_verdict")
            verdict = current.get("scheduler_honest_verdict") or current.get("honest_verdict")
            same_scope = (
                task["id"].split("-", 1)[1] == failure["experiment_id"].split("-", 1)[1]
                and task["id"] != e.TASKS[-1]
            )
            same = (
                failure["retire_if_same_verdict"] is True
                and actual == failure["verdict"] == verdict
                and same_scope
            )
            retirements.append(
                dict(
                    task_id=task["id"],
                    prior_task_id=failure["experiment_id"],
                    prior_failure=deepcopy(failure),
                    declared_prior_verdict=failure["verdict"],
                    actual_prior_verdict=actual,
                    current_verdict=verdict,
                    prior_verdict_authenticated=actual == failure["verdict"],
                    scope_matches=same_scope,
                    condition_met=same,
                    recommendation="retire_unchanged_execution_scope"
                    if same
                    else "no_exact_authenticated_retirement",
                    next_reopen_condition=failure["addressed_by"],
                    hypothesis_retired=False,
                    manifest_mutated=False,
                    prior_reference=earlier.get(
                        "accounting_evidence_reference", earlier.get("reference")
                    )
                    or work["snapshots"]["ops/conductor-log.md"],
                    current_reference=current.get("accounting_evidence_reference"),
                )
            )
    decisions = deepcopy(result["continuation_decisions"])
    decisions[0].update(
        disposition="v814_contract_skipped_on_pretest_timeout_before_unblock_v811_exp9577_38_of_41_shards_and_v810_exp9563_37_shard_contract_preserved",
        evidence="Exp9619 skipped before launch across 3 attempts on the pre-unblock sequential pre-test timeout (skipped_pretest_timeout_self_heal_failed) before operator commit 0196e5b07a unblocked the conductor; V811 Exp9577 38/41 shard execution (30/30 parallel reporting shards + 8/11 serial no-trace Victris shards), V810 Exp9563 37/37 shard contract pass, V809 Exp9550 18/18 shard validation closure pass, and V789 Exp9270 lossless 775,834-file corpus prefilter remain preserved",
        next_reopen_condition="Execute thin-wrapper 50-shard contract qualification under current_milestone_only_v1 gate policy with <180s owned tests so contract_ready_score=1 and replay_authority_ready_score=1 qualify",
    )
    decisions[1].update(
        disposition="union_remediation_and_forward_qualification_upstream_retired_behind_exp9619_pretest_skip",
        evidence="Exp9620, Exp9621, and Exp9623-Exp9631 skipped on retired upstream after Exp9619 pre-test timeout skip; V810 Exp9564 four_union_defect_controls=True and 4/7 union shard pass, V809 Exp9550 shard_remediation_ready_score=1, and V809 Exp9551 1,705-node union baseline preserved",
        next_reopen_condition="Qualify contract_ready_score=1 and replay_authority_ready_score=1, then close the remaining 3 Exp9564 union shard residuals so union_remediation_ready_score=1 and forward_validation_ready_score=1 qualify before running frozen Qwen forwards",
    )
    decisions.extend(
        [
            dict(
                branch="label_ambiguity_method",
                disposition="qualified_independent_method",
                evidence="Exp9211 independently authenticated Exp9097 custody and Exp9126/9132 roles, proved factual_error present on 900 responses with zero identifiable SI/CF rows, and qualified exact affine Brier endpoints",
                next_reopen_condition="Retain immutable Exp9211 masks, rubric and reducer; apply only after genuine frozen static or online predictions exist on original supports",
            ),
            dict(
                branch="label_ambiguity_sensitivity",
                disposition="terminal_blocked_unmeasured",
                evidence="Exp9211 method is qualified, but model tasks skipped and no genuine frozen predictions exist for either sensitivity branch",
                next_reopen_condition="Qualified Exp9211 method plus independently eligible static or learning predictions on original supports; preserve A1 primary and separate observed disagreement from missing-A2 envelope",
            ),
            dict(
                branch="selective_deferral_and_spline_support_method",
                disposition="qualified_independent_method",
                evidence="Exp9225 independently qualified 10-stream selective-deferral feedback masks, Horvitz-Thompson IPW risk controls (alpha>0 unbiased, alpha=0 unidentifiable), and label-free 57-column cubic B-spline support-density strata",
                next_reopen_condition="Retain immutable Exp9225 masks, protocols and classifier; consume only after eligible frozen online or static predictions exist on original supports",
            ),
            dict(
                branch="conformal_risk_ca_ocrc_and_mycelium_protocol",
                disposition="qualified_independent_method",
                evidence="Exp9244 independently qualified qid-cluster conformal risk bounds (conformal_risk_ready_score=1), CA-OCRC capacity-constrained delayed-feedback IPW tracking (ca_ocrc_ready_score=1), and the 900-response Mycelium provenance ledger (provenance_audit_ready_score=1)",
                next_reopen_condition="Retain immutable Exp9244 protocols, ledger and reducer; consume only as non-interfering shadow and descriptive branches after eligible frozen predictions exist",
            ),
            dict(
                branch="crc_feasibility_score_cpc_e2_lora_and_hybrid_verified_branches",
                disposition="terminal_blocked_unmeasured",
                evidence="Exp9629 and Exp9630 skipped on retired upstream after Exp9619 pre-test timeout skip; CRC feasibility, SCoRE e-value bounds, CPC reference-policy likelihood-ratio shadows, E2-LoRA principal-energy drift, Hybrid Verified Decoding allocation slices, corrupted-feedback/SCRC/Verify-When-Uncertain slices, partial-verification, stability-plasticity, and rare-error thermodynamic floors remain unmeasured without frozen Qwen predictions",
                next_reopen_condition="Qualify contract_ready_score=1, union_remediation_ready_score=1, and forward_validation_ready_score=1, collect three frozen Qwen logit shards, and admit the 900-answer cohort before running non-interfering shadow and descriptive audits",
            ),
            dict(
                branch="victris_arena_cfr_opponent_mixture_search",
                disposition="qualified_victris_v15_coupled_conformal_shield_clean_env_direct_consumers_and_blocked_missing_simulator_wheel",
                evidence="Exp9622 permanently closed Exp9580's clean-env direct_consumers defect (clean_env_direct_consumers_passed=True) and qualified Victris v15 Online Conformal Shielding under Coupled Distribution Shifts (NeurIPS 2026), Two-Sided Conformal Evidence Sets (arXiv:2611.10335), CAELUM (arXiv:2611.10738), CARM (arXiv:2611.06151), TRACE (arXiv:2611.34954), and carried v13/v14 conformal controllers across fifteen sub-5ms archive generations (v1_exp9258..v15_exp9622, victris_v15_ready_score=1, verdict_class=null) while reporting arena_sim_installed=false and heldout_matches_played=0",
                next_reopen_condition=f"Supply authenticated arena_sim-0.83.0.whl ({wheel_hash}) in .venv before running live arena_sim DEV opponent-switch rounds and one-shot n=100 held-out Wilson-CI evaluation",
            ),
        ]
    )
    v790_accounting = deepcopy(old_v790["current_milestone_accounting"])
    v791_accounting = dict(
        executed=2,
        skipped=7,
        scheduler_artifact_skips=1,
        scheduler_log_skips=6,
        omitted_slots=5,
        scientific_success_inferred=False,
    )
    v792_accounting = dict(
        executed=2,
        skipped=2,
        scheduler_artifact_skips=1,
        scheduler_log_skips=1,
        omitted_slots=10,
        scientific_success_inferred=False,
    )
    v793_accounting = dict(
        executed=2,
        skipped=12,
        scheduler_artifact_skips=1,
        scheduler_log_skips=11,
        scheduler_pretest_log_skips=2,
        scheduler_upstream_retired_log_skips=9,
        scientific_success_inferred=False,
    )
    v805_accounting = deepcopy(old_v805["current_milestone_accounting"])
    v806_accounting = deepcopy(old_v806["current_milestone_accounting"])
    v807_accounting = deepcopy(old_v807["current_milestone_accounting"])
    v808_accounting = deepcopy(old_v808["current_milestone_accounting"])
    v809_accounting = deepcopy(old_v809["current_milestone_accounting"])
    v810_accounting = deepcopy(old_v810["current_milestone_accounting"])
    v811_accounting = deepcopy(old_v811["current_milestone_accounting"])
    v812_accounting = dict(
        executed=0,
        skipped=14,
        scheduler_artifact_skips=0,
        scheduler_log_skips=14,
        scheduler_pretest_log_skips=3,
        scheduler_upstream_retired_log_skips=11,
        scientific_success_inferred=False,
    )
    v813_accounting = dict(
        executed=0,
        skipped=14,
        scheduler_artifact_skips=0,
        scheduler_log_skips=14,
        scheduler_pretest_log_skips=3,
        scheduler_upstream_retired_log_skips=11,
        scientific_success_inferred=False,
    )
    v805_lineage = dict(
        generation=805,
        milestone="2026.11.805",
        experiments_completed=3,
        queue=deepcopy(
            work["snapshots"][
                "openspec/change-proposals/research-roadmap-v805-queue-preserved-20261128.yaml"
            ]
        ),
        design=deepcopy(
            work["snapshots"][
                "openspec/change-proposals/research-roadmap-v805-preserved-20261128.md"
            ]
        ),
        contract_inputs=deepcopy(
            work["snapshots"]["openspec/change-proposals/v805-contract-inputs.json"]
        ),
        capstone_inputs=deepcopy(
            work["snapshots"]["openspec/change-proposals/v805-capstone-inputs.json"]
        ),
        operational_retro=dict(
            deepcopy(work["snapshots"]["results/operational_retro_2026_11_805.json"]),
            experiments_completed=3,
        ),
        primaries=dict(
            exp9493=deepcopy(work["snapshots"]["results/experiment_9493_v805_contract.json"]),
            exp9494_pre_gate=deepcopy(
                work["snapshots"]["results/experiment_9494_validation_closure.json"]
            ),
            exp9496=deepcopy(
                work["snapshots"]["results/experiment_9496_v805_victris_cfr_opponent_search.json"]
            ),
            exp9506=deepcopy(work["snapshots"]["results/experiment_9506_v805_capstone.json"]),
        ),
    )
    v806_lineage = dict(
        generation=806,
        milestone="2026.11.806",
        experiments_completed=3,
        queue=deepcopy(
            work["snapshots"][
                "openspec/change-proposals/research-roadmap-v806-queue-preserved-20261128.yaml"
            ]
        ),
        design=deepcopy(
            work["snapshots"][
                "openspec/change-proposals/research-roadmap-v806-preserved-20261128.md"
            ]
        ),
        contract_inputs=deepcopy(
            work["snapshots"]["openspec/change-proposals/v806-contract-inputs.json"]
        ),
        capstone_inputs=deepcopy(
            work["snapshots"]["openspec/change-proposals/v806-capstone-inputs.json"]
        ),
        operational_retro=dict(
            deepcopy(work["snapshots"]["results/operational_retro_2026_11_806.json"]),
            experiments_completed=3,
        ),
        primaries=dict(
            exp9507=deepcopy(work["snapshots"]["results/experiment_9507_v806_contract.json"]),
            exp9508_pre_gate=deepcopy(
                work["snapshots"]["results/experiment_9508_validation_closure.json"]
            ),
            exp9510=deepcopy(
                work["snapshots"][
                    "results/experiment_9510_v806_victris_consistent_exploitation.json"
                ]
            ),
            exp9520=deepcopy(work["snapshots"]["results/experiment_9520_v806_capstone.json"]),
        ),
    )
    v807_lineage = dict(
        generation=807,
        milestone="2026.11.807",
        experiments_completed=3,
        queue=deepcopy(
            work["snapshots"][
                "openspec/change-proposals/research-roadmap-v807-queue-preserved-20261128.yaml"
            ]
        ),
        design=deepcopy(
            work["snapshots"][
                "openspec/change-proposals/research-roadmap-v807-preserved-20261128.md"
            ]
        ),
        contract_inputs=deepcopy(
            work["snapshots"]["openspec/change-proposals/v807-contract-inputs.json"]
        ),
        capstone_inputs=deepcopy(
            work["snapshots"]["openspec/change-proposals/v807-capstone-inputs.json"]
        ),
        operational_retro=dict(
            deepcopy(work["snapshots"]["results/operational_retro_2026_11_807.json"]),
            experiments_completed=3,
        ),
        primaries=dict(
            exp9521=deepcopy(work["snapshots"]["results/experiment_9521_v807_contract.json"]),
            exp9522_pre_gate=deepcopy(
                work["snapshots"]["results/experiment_9522_validation_closure.json"]
            ),
            exp9524=deepcopy(
                work["snapshots"]["results/experiment_9524_v807_victris_depth_limited_counter.json"]
            ),
            exp9534=deepcopy(work["snapshots"]["results/experiment_9534_v807_capstone.json"]),
        ),
    )
    v808_lineage = dict(
        generation=808,
        milestone="2026.11.808",
        experiments_completed=3,
        queue=deepcopy(
            work["snapshots"][
                "openspec/change-proposals/research-roadmap-v808-queue-preserved-20261129.yaml"
            ]
        ),
        design=deepcopy(
            work["snapshots"][
                "openspec/change-proposals/research-roadmap-v808-preserved-20261129.md"
            ]
        ),
        contract_inputs=deepcopy(
            work["snapshots"]["openspec/change-proposals/v808-contract-inputs.json"]
        ),
        capstone_inputs=deepcopy(
            work["snapshots"]["openspec/change-proposals/v808-capstone-inputs.json"]
        ),
        operational_retro=dict(
            deepcopy(work["snapshots"]["results/operational_retro_2026_11_808.json"]),
            experiments_completed=3,
        ),
        primaries=dict(
            exp9535=deepcopy(work["snapshots"]["results/experiment_9535_v808_contract.json"]),
            exp9536_pre_gate=deepcopy(
                work["snapshots"]["results/experiment_9536_validation_closure.json"]
            ),
            exp9538=deepcopy(
                work["snapshots"]["results/experiment_9538_v808_victris_imperfect_recall_rm.json"]
            ),
            exp9548=deepcopy(work["snapshots"]["results/experiment_9548_v808_capstone.json"]),
        ),
    )
    v809_lineage = dict(
        generation=809,
        milestone="2026.11.809",
        experiments_completed=5,
        queue=deepcopy(
            work["snapshots"][
                "openspec/change-proposals/research-roadmap-v809-queue-preserved-20261129.yaml"
            ]
        ),
        design=deepcopy(
            work["snapshots"][
                "openspec/change-proposals/research-roadmap-v809-preserved-20261129.md"
            ]
        ),
        contract_inputs=deepcopy(
            work["snapshots"]["openspec/change-proposals/v809-contract-inputs.json"]
        ),
        capstone_inputs=deepcopy(
            work["snapshots"]["openspec/change-proposals/v809-capstone-inputs.json"]
        ),
        operational_retro=dict(
            deepcopy(work["snapshots"]["results/operational_retro_2026_11_809.json"]),
            experiments_completed=5,
        ),
        primaries=dict(
            exp9549=deepcopy(work["snapshots"]["results/experiment_9549_v809_contract.json"]),
            exp9550=deepcopy(
                work["snapshots"]["results/experiment_9550_v809_validation_closure.json"]
            ),
            exp9551=deepcopy(
                work["snapshots"]["results/experiment_9551_v809_forward_qualification.json"]
            ),
            exp9552=deepcopy(
                work["snapshots"]["results/experiment_9552_v809_victris_alternating_prm.json"]
            ),
            exp9553_pre_gate=deepcopy(
                work["snapshots"]["results/experiment_9553_logit_runtime.json"]
            ),
            exp9562=deepcopy(work["snapshots"]["results/experiment_9562_v809_capstone.json"]),
        ),
    )
    v810_lineage = dict(
        generation=810,
        milestone="2026.11.810",
        experiments_completed=4,
        queue=deepcopy(
            work["snapshots"][
                "openspec/change-proposals/research-roadmap-v810-queue-preserved-20261129.yaml"
            ]
        ),
        design=deepcopy(
            work["snapshots"][
                "openspec/change-proposals/research-roadmap-v810-preserved-20261129.md"
            ]
        ),
        contract_inputs=deepcopy(
            work["snapshots"]["openspec/change-proposals/v810-contract-inputs.json"]
        ),
        capstone_inputs=deepcopy(
            work["snapshots"]["openspec/change-proposals/v810-capstone-inputs.json"]
        ),
        operational_retro=dict(
            deepcopy(work["snapshots"]["results/operational_retro_2026_11_810.json"]),
            experiments_completed=4,
        ),
        primaries=dict(
            exp9563=deepcopy(work["snapshots"]["results/experiment_9563_v810_contract.json"]),
            exp9564=deepcopy(
                work["snapshots"]["results/experiment_9564_v810_union_remediation.json"]
            ),
            exp9565_pre_gate=deepcopy(
                work["snapshots"]["results/experiment_9565_forward_qualification.json"]
            ),
            exp9566=deepcopy(
                work["snapshots"]["results/experiment_9566_v810_victris_constrained_rm.json"]
            ),
            exp9576=deepcopy(work["snapshots"]["results/experiment_9576_v810_capstone.json"]),
        ),
    )
    v811_lineage = dict(
        generation=811,
        milestone="2026.11.811",
        experiments_completed=3,
        queue=deepcopy(
            work["snapshots"][
                "openspec/change-proposals/research-roadmap-v811-queue-preserved-20261130.yaml"
            ]
        ),
        design=deepcopy(
            work["snapshots"][
                "openspec/change-proposals/research-roadmap-v811-preserved-20261130.md"
            ]
        ),
        contract_inputs=deepcopy(
            work["snapshots"]["openspec/change-proposals/v811-contract-inputs.json"]
        ),
        capstone_inputs=deepcopy(
            work["snapshots"]["openspec/change-proposals/v811-capstone-inputs.json"]
        ),
        operational_retro=dict(
            deepcopy(work["snapshots"]["results/operational_retro_2026_11_811.json"]),
            experiments_completed=3,
        ),
        primaries=dict(
            exp9577=deepcopy(work["snapshots"]["results/experiment_9577_v811_contract.json"]),
            exp9578_pre_gate=deepcopy(
                work["snapshots"]["results/experiment_9578_union_remediation.json"]
            ),
            exp9580=deepcopy(
                work["snapshots"]["results/experiment_9580_v811_victris_optimal_alt_regret.json"]
            ),
            exp9590=deepcopy(work["snapshots"]["results/experiment_9590_v811_capstone.json"]),
        ),
    )
    v812_lineage = dict(
        generation=812,
        milestone="2026.11.812",
        experiments_completed=0,
        queue=deepcopy(
            work["snapshots"][
                "openspec/change-proposals/research-roadmap-v812-queue-preserved-20261130.yaml"
            ]
        ),
        design=deepcopy(
            work["snapshots"][
                "openspec/change-proposals/research-roadmap-v812-preserved-20261130.md"
            ]
        ),
        contract_inputs=deepcopy(
            work["snapshots"]["openspec/change-proposals/v812-contract-inputs.json"]
        ),
        operational_retro=dict(
            deepcopy(work["snapshots"]["results/operational_retro_2026_11_812.json"]),
            experiments_completed=0,
        ),
        primaries={},
    )
    v813_lineage = dict(
        generation=813,
        milestone="2026.11.813",
        experiments_completed=0,
        queue=deepcopy(
            work["snapshots"][
                "openspec/change-proposals/research-roadmap-v813-queue-preserved-20261130.yaml"
            ]
        ),
        design=deepcopy(
            work["snapshots"][
                "openspec/change-proposals/research-roadmap-v813-preserved-20261130.md"
            ]
        ),
        operational_retro=dict(
            deepcopy(work["snapshots"]["results/operational_retro_2026_11_813.json"]),
            experiments_completed=0,
            timing_integrity_mismatch=True,
        ),
        primaries={},
    )
    v808_ret_op = work["operands"][old_v808["retirement_recommendations_sidecar_reference"]["path"]]
    preserved_v808_retirement = json.loads(Path(v808_ret_op["path"]).read_bytes())
    v809_ret_op = work["operands"][old_v809["retirement_recommendations_sidecar_reference"]["path"]]
    preserved_v809_retirement = json.loads(Path(v809_ret_op["path"]).read_bytes())
    v810_ret_op = work["operands"][old_v810["retirement_recommendations_sidecar_reference"]["path"]]
    preserved_v810_retirement = json.loads(Path(v810_ret_op["path"]).read_bytes())
    v811_ret_op = work["operands"][old_v811["retirement_recommendations_sidecar_reference"]["path"]]
    preserved_v811_retirement = json.loads(Path(v811_ret_op["path"]).read_bytes())
    result.update(
        historical_outcomes=deepcopy(v813_rows),
        preserved_v782_accounting=deepcopy(old_v790["preserved_v782_accounting"]),
        preserved_v783_accounting=deepcopy(old_v790["preserved_v783_accounting"]),
        preserved_v784_accounting=deepcopy(old_v790["preserved_v784_accounting"]),
        preserved_v785_accounting=deepcopy(old_v790["preserved_v785_accounting"]),
        preserved_v786_accounting=deepcopy(old_v790["preserved_v786_accounting"]),
        preserved_v787_accounting=deepcopy(old_v790["preserved_v787_accounting"]),
        preserved_v788_accounting=deepcopy(old_v790["preserved_v788_accounting"]),
        preserved_v789_accounting=deepcopy(old_v790["preserved_v789_accounting"]),
        preserved_v790_accounting=deepcopy(v790_accounting),
        preserved_v791_accounting=deepcopy(v791_accounting),
        preserved_v792_accounting=deepcopy(v792_accounting),
        preserved_v793_accounting=deepcopy(v793_accounting),
        preserved_v805_accounting=deepcopy(v805_accounting),
        preserved_v806_accounting=deepcopy(v806_accounting),
        preserved_v807_accounting=deepcopy(v807_accounting),
        preserved_v808_accounting=deepcopy(v808_accounting),
        preserved_v809_accounting=deepcopy(v809_accounting),
        preserved_v810_accounting=deepcopy(v810_accounting),
        preserved_v811_accounting=deepcopy(v811_accounting),
        preserved_v812_accounting=deepcopy(v812_accounting),
        preserved_v813_accounting=deepcopy(v813_accounting),
        preserved_v794_v804_lineage=deepcopy(source_v811["preserved_v794_v804"]),
        preserved_v805_lineage=v805_lineage,
        preserved_v806_lineage=v806_lineage,
        preserved_v807_lineage=v807_lineage,
        preserved_v808_lineage=v808_lineage,
        preserved_v809_lineage=v809_lineage,
        preserved_v810_lineage=v810_lineage,
        preserved_v811_lineage=v811_lineage,
        preserved_v812_lineage=v812_lineage,
        preserved_v813_lineage=v813_lineage,
        previous_milestone_accounting=deepcopy(v813_accounting),
        preserved_v785_outcomes=deepcopy(v785_rows),
        preserved_v786_outcomes=deepcopy(previous_v786),
        preserved_v787_outcomes=deepcopy(v787_rows),
        preserved_v788_outcomes=deepcopy(v788_rows),
        preserved_v789_outcomes=deepcopy(v789_rows),
        preserved_v790_outcomes=deepcopy(v790_rows),
        preserved_v791_outcomes=deepcopy(v791_rows),
        preserved_v792_outcomes=deepcopy(v792_rows),
        preserved_v793_outcomes=deepcopy(v793_rows),
        preserved_v805_outcomes=deepcopy(v805_rows),
        preserved_v806_outcomes=deepcopy(v806_rows),
        preserved_v807_outcomes=deepcopy(v807_rows),
        preserved_v808_outcomes=deepcopy(v808_rows),
        preserved_v809_outcomes=deepcopy(v809_rows),
        preserved_v810_outcomes=deepcopy(v810_rows),
        preserved_v811_outcomes=deepcopy(v811_rows),
        preserved_v812_outcomes=deepcopy(v812_rows),
        preserved_v813_outcomes=deepcopy(v813_rows),
        current_milestone_accounting=dict(
            executed=2,
            skipped=12,
            scheduler_artifact_skips=0,
            scheduler_log_skips=12,
            scheduler_pretest_log_skips=1,
            scheduler_upstream_retired_log_skips=11,
            scientific_success_inferred=False,
        ),
        retirement_recommendations=retirements,
        continuation_decisions=decisions,
        preserved_v782_retirement=deepcopy(old_v782["retirement_recommendations"]),
        preserved_v783_retirement=deepcopy(old_v783["retirement_recommendations"]),
        preserved_v784_retirement=deepcopy(old_v784["retirement_recommendations"]),
        preserved_v786_retirement=deepcopy(old_v786["retirement_recommendations"]),
        preserved_v788_retirement=deepcopy(old_v788["retirement_recommendations"]),
        preserved_v789_retirement=deepcopy(old_v789["retirement_recommendations"]),
        preserved_v790_retirement=deepcopy(old_v790["retirement_recommendations"]),
        preserved_v805_retirement=deepcopy(old_v805["retirement_recommendations"]),
        preserved_v806_retirement=deepcopy(old_v806["retirement_recommendations"]),
        preserved_v807_retirement=deepcopy(old_v807["retirement_recommendations"]),
        preserved_v808_retirement=preserved_v808_retirement,
        preserved_v809_retirement=preserved_v809_retirement,
        preserved_v810_retirement=preserved_v810_retirement,
        preserved_v811_retirement=preserved_v811_retirement,
        replay_authority_summary=dict(
            status="blocked",
            replay_authority_ready_score="missing_field",
            contract_ready_score="missing_field",
            source_ready_score="missing_field",
            static_methods_ready_score="missing_field",
            online_methods_ready_score="missing_field",
            consumer_shard_rows=[],
            protocol_owner_rows=deepcopy(source_v811["protocol_owner_rows"]),
            v811_replay_authority_ready_score=source_v811["replay_authority_ready_score"],
            v811_contract_ready_score=source_v811["contract_ready_score"],
            v811_source_ready_score=source_v811["source_ready_score"],
            v811_static_methods_ready_score=source_v811["static_methods_ready_score"],
            v811_online_methods_ready_score=source_v811["online_methods_ready_score"],
            v811_consumer_shard_rows=deepcopy(source_v811["consumer_shard_rows"]),
            v810_replay_authority_ready_score=source_v810["replay_authority_ready_score"],
            v810_contract_ready_score=source_v810["contract_ready_score"],
            v810_source_ready_score=source_v810["source_ready_score"],
            v810_static_methods_ready_score=source_v810["static_methods_ready_score"],
            v810_online_methods_ready_score=source_v810["online_methods_ready_score"],
            v810_consumer_shard_rows=deepcopy(source_v810["consumer_shard_rows"]),
            v809_replay_authority_ready_score=source_v809["replay_authority_ready_score"],
            v809_contract_ready_score=source_v809["contract_ready_score"],
            v809_source_ready_score=source_v809["source_ready_score"],
            v809_static_methods_ready_score=source_v809["static_methods_ready_score"],
            v809_online_methods_ready_score=source_v809["online_methods_ready_score"],
            v809_consumer_shard_rows=deepcopy(source_v809["consumer_shard_rows"]),
            v808_replay_authority_ready_score=source_v808["replay_authority_ready_score"],
            v808_contract_ready_score=source_v808["contract_ready_score"],
            v808_source_ready_score=source_v808["source_ready_score"],
            v808_static_methods_ready_score=source_v808["static_methods_ready_score"],
            v808_online_methods_ready_score=source_v808["online_methods_ready_score"],
            v808_consumer_shard_rows=deepcopy(source_v808["consumer_shard_rows"]),
            v807_replay_authority_ready_score=source_v807["replay_authority_ready_score"],
            v807_contract_ready_score=source_v807["contract_ready_score"],
            v807_source_ready_score=source_v807["source_ready_score"],
            v807_static_methods_ready_score=source_v807["static_methods_ready_score"],
            v807_online_methods_ready_score=source_v807["online_methods_ready_score"],
            v807_consumer_shard_rows=deepcopy(source_v807["consumer_shard_rows"]),
            v806_replay_authority_ready_score=source_v806["replay_authority_ready_score"],
            v806_contract_ready_score=source_v806["contract_ready_score"],
            v806_source_ready_score=source_v806["source_ready_score"],
            v806_static_methods_ready_score=source_v806["static_methods_ready_score"],
            v806_online_methods_ready_score=source_v806["online_methods_ready_score"],
            v806_consumer_shard_rows=deepcopy(source_v806["consumer_shard_rows"]),
            v805_replay_authority_ready_score=source_v805["replay_authority_ready_score"],
            v805_contract_ready_score=source_v805["contract_ready_score"],
            v805_source_ready_score=source_v805["source_ready_score"],
            v805_static_methods_ready_score=source_v805["static_methods_ready_score"],
            v805_online_methods_ready_score=source_v805["online_methods_ready_score"],
            v805_consumer_shard_rows=deepcopy(source_v805["consumer_shard_rows"]),
            v793_replay_authority_ready_score=source_v793["replay_authority_ready_score"],
            v793_contract_ready_score=source_v793["contract_ready_score"],
            v793_source_ready_score=source_v793["source_ready_score"],
            v793_static_methods_ready_score=source_v793["static_methods_ready_score"],
            v793_online_methods_ready_score=source_v793["online_methods_ready_score"],
            v793_consumer_shard_rows=deepcopy(source_v793["consumer_shard_rows"]),
            v792_replay_authority_ready_score=source_v792["replay_authority_ready_score"],
            v792_contract_ready_score=source_v792["contract_ready_score"],
            v792_source_ready_score=source_v792["source_ready_score"],
            v792_static_methods_ready_score=source_v792["static_methods_ready_score"],
            v792_online_methods_ready_score=source_v792["online_methods_ready_score"],
            v791_replay_authority_ready_score=source_v791["replay_authority_ready_score"],
            v791_contract_ready_score=source_v791["contract_ready_score"],
            v790_replay_authority_ready_score=source_v790["replay_authority_ready_score"],
            v790_contract_ready_score=source_v790["contract_ready_score"],
            v789_replay_authority_ready_score=source_v789["replay_authority_ready_score"],
            v789_contract_ready_score=source_v789["contract_ready_score"],
            v788_replay_authority_ready_score=source_v788["replay_authority_ready_score"],
            v788_contract_ready_score=source_v788["contract_ready_score"],
            v787_replay_authority_ready_score=source_v787["replay_authority_ready_score"],
            v787_contract_ready_score=source_v787["contract_ready_score"],
            v785_replay_authority_ready_score=source_v785["replay_authority_ready_score"],
            v785_contract_ready_score=source_v785["contract_ready_score"],
            evidence=after[e.TASKS[0]],
        ),
        validation_remediation_summary=dict(
            status="blocked",
            union_remediation_ready_score="missing_field",
            v810_union_remediation_ready_score=remediation_v810["union_remediation_ready_score"],
            v810_four_union_defect_controls=remediation_v810["acceptance_gates"][
                "four_union_defect_controls"
            ]["passed"],
            v810_remediated_shards_passed=remediation_v810["remediated_shard_rows"]["passed_count"],
            v810_remediated_shard_count=remediation_v810["remediated_shard_rows"]["shard_count"],
            v810_defect_remediation_rows=deepcopy(remediation_v810["defect_remediation_rows"]),
            v809_shard_remediation_ready_score=remediation_v809["shard_remediation_ready_score"],
            v809_four_residuals_remediated=remediation_v809["acceptance_gates"][
                "four_residual_defect_controls"
            ]["passed"],
            v809_remediated_shards_passed=remediation_v809["remediated_shard_rows"]["passed_count"],
            v809_remediated_shard_count=remediation_v809["remediated_shard_rows"]["shard_count"],
            v793_shard_remediation_ready_score=remediation_v793["shard_remediation_ready_score"],
            v793_five_defect_controls=remediation_v793["acceptance_gates"]["five_defect_controls"][
                "passed"
            ],
            v793_remediated_shards_passed=remediation_v793["remediated_shard_rows"]["passed_count"],
            evidence=after[e.TASKS[1]],
        ),
        corpus_scan_summary=dict(
            status="qualified",
            corpus_scan_ready_score=prefilter_v789["corpus_scan_ready_score"],
            v789_corpus_scan_ready_score=prefilter_v789["corpus_scan_ready_score"],
            v788_corpus_scan_ready_score=prefilter_v788["corpus_scan_ready_score"],
            qualified_checker_correction=True,
            lossless_input_parity_measured=True,
            checker_semantics_changed=False,
            full_corpus_traversal_complete=True,
            candidate_counts=deepcopy(prefilter_v789["candidate_counts"]),
            corpus_manifest_reference=deepcopy(prefilter_v789["corpus_manifest_reference"]),
            scan_rows_sidecar_reference=deepcopy(prefilter_v789["scan_rows_sidecar_reference"]),
            evidence=v789_rows[1],
        ),
        forward_qualification_summary=dict(
            status="blocked",
            forward_validation_ready_score="missing_field",
            v809_forward_validation_ready_score=forward_v809["forward_validation_ready_score"],
            v809_node_union_count=forward_v809["qualified_revision_reference"][
                "node_completion_sidecar"
            ]["row_count"],
            v809_shard_sample_size_budget=deepcopy(forward_v809["sample_size_budget"]),
            v809_qualified_revision_reference=deepcopy(
                forward_v809["qualified_revision_reference"]
            ),
            v793_forward_validation_ready_score="missing_field",
            v789_forward_validation_ready_score=forward_v789["forward_validation_ready_score"],
            complete_obligation_execution=False,
            current_qualification_credit=0,
            v789_node_union_count=1226,
            v789_shard_sample_size_budget=deepcopy(forward_v789["sample_size_budget"]),
            v789_qualified_revision_reference=deepcopy(
                forward_v789["qualified_revision_reference"]
            ),
            evidence=after[e.TASKS[2]],
        ),
        victris_arena_summary=dict(
            status="blocked",
            harness_status="qualified",
            trainer_status="qualified",
            selfplay_status="qualified",
            conformal_belief_status="qualified",
            td_calibration_status="qualified",
            cfr_search_status="qualified",
            consistent_exploitation_status="qualified",
            depth_limited_counter_status="qualified",
            imperfect_recall_rm_status="qualified",
            alternating_prm_status="qualified",
            constrained_rm_status="qualified",
            optimal_alt_regret_status="disqualified",
            coupled_conformal_shield_status="qualified",
            victris_harness_ready_score=victris_v788["victris_harness_ready_score"],
            victris_trainer_ready_score=victris_v789["victris_trainer_ready_score"],
            victris_selfplay_ready_score=victris_v790["victris_selfplay_ready_score"],
            victris_conformal_belief_ready_score=victris_v791[
                "victris_conformal_belief_ready_score"
            ],
            victris_td_calibration_ready_score=victris_v792["victris_td_calibration_ready_score"],
            victris_cfr_search_ready_score=victris_v805["victris_cfr_search_ready_score"],
            victris_v7_ready_score=victris_v806["victris_v7_ready_score"],
            victris_v8_ready_score=victris_v807["victris_v8_ready_score"],
            victris_v9_ready_score=victris_v808["victris_v9_ready_score"],
            victris_v10_ready_score=victris_v809["victris_v10_ready_score"],
            victris_v11_ready_score=victris_v810["victris_v11_ready_score"],
            victris_v12_ready_score=victris_v811["victris_v12_ready_score"],
            victris_v15_ready_score=victris["victris_v15_ready_score"],
            clean_env_direct_consumers_passed=victris["clean_env_direct_consumers_passed"],
            clean_env_regression=deepcopy(victris["clean_env_regression"]),
            arena_sim_installed=victris["arena_sim_installed"],
            heldout_matches_played=victris["heldout_matches_played"],
            scientific_effect_measured=victris["scientific_effect_measured"],
            archive_versions=deepcopy(victris["archive_versions"]),
            coupled_shield_rows=deepcopy(victris["coupled_shield_rows"]),
            two_sided_ces_rows=deepcopy(victris["two_sided_ces_rows"]),
            caelum_epistemic_rows=deepcopy(victris["caelum_epistemic_rows"]),
            carm_risk_mask_rows=deepcopy(victris["carm_risk_mask_rows"]),
            trace_eviction_rows=deepcopy(victris["trace_eviction_rows"]),
            stability_threshold_rows=deepcopy(victris["stability_threshold_rows"]),
            smoothed_small_set_rows=deepcopy(victris["smoothed_small_set_rows"]),
            false_abstention_rows=deepcopy(victris["false_abstention_rows"]),
            ca_ocrc_delayed_rows=deepcopy(victris["ca_ocrc_delayed_rows"]),
            universal_delayed_oco_rows=deepcopy(victris["universal_delayed_oco_rows"]),
            blackwell_aci_rows=deepcopy(victris["blackwell_aci_rows"]),
            semi_bandit_ocp_rows=deepcopy(victris["semi_bandit_ocp_rows"]),
            conformal_regret_rows=deepcopy(victris["conformal_regret_rows"]),
            alternating_regret_rows=deepcopy(victris_v811["alternating_regret_rows"]),
            bounded_convex_rows=deepcopy(victris_v811["bounded_convex_rows"]),
            pcp_nuisance_cost_rows=deepcopy(victris_v811["pcp_nuisance_cost_rows"]),
            acr_routing_rows=deepcopy(victris_v811["acr_routing_rows"]),
            conformal_elo_rows=deepcopy(victris["conformal_elo_rows"]),
            tick_latency_rows=deepcopy(victris["tick_latency_rows"]),
            heldout_rows=deepcopy(victris["heldout_rows"]),
            cfr_convergence_rows=deepcopy(victris_v810["cfr_convergence_rows"]),
            opponent_shift_rows=deepcopy(victris_v810["opponent_shift_rows"]),
            regime_comparison_rows=deepcopy(victris_v810["regime_comparison_rows"]),
            replay_audit_rows=deepcopy(victris_v810["replay_audit_rows"]),
            conformal_shadow_summary=deepcopy(victris_v810["conformal_shadow_summary"]),
            ensemble_calibration_rows=deepcopy(victris_v810["ensemble_calibration_rows"]),
            adaptation_round_rows=deepcopy(victris_v810["adaptation_round_rows"]),
            site_rules_checks=deepcopy(victris_v810["site_rules_checks"]),
            heldout_summary=deepcopy(victris_v810["heldout_summary"]),
            censor_reason="arena_sim_wheel_missing",
            evidence=after[e.TASKS[3]],
        ),
    )

    def _blocked_branches(names: list[str]) -> dict[str, Json]:
        return {
            b: dict(
                status="blocked",
                absolute_metric=None,
                numerator=None,
                denominator=0,
                censor_reason="missing_frozen_scientific_predictions",
            )
            for b in names
        }

    result.update(
        label_ambiguity_summary=dict(
            method_status="qualified",
            label_ambiguity_ready_score=ambiguity["label_ambiguity_ready_score"],
            target_identifiability_ready_score=ambiguity["target_identifiability_ready_score"],
            target_identifiability_summary=deepcopy(ambiguity["target_identifiability_summary"]),
            ambiguity_masks_reference=deepcopy(ambiguity["ambiguity_masks_reference"]),
            target_rubric_reference=deepcopy(ambiguity["target_rubric_reference"]),
            reducer_reference=deepcopy(ambiguity["reducer_reference"]),
            method_evidence=previous_v784[3],
            method_requires_model_readiness=False,
            protocol=source_v811["label_ambiguity_protocol"],
            primary_gate_rescue=False,
            branches=_blocked_branches(["observed_disagreement", "missing_A2_envelope"]),
        ),
        selective_deferral_summary=dict(
            method_status="qualified",
            selective_deferral_ready_score=deferral["selective_deferral_ready_score"],
            selective_deferral_masks_reference=deepcopy(
                deferral["selective_deferral_masks_reference"]
            ),
            selective_deferral_protocol_reference=deepcopy(
                deferral["selective_deferral_protocol_reference"]
            ),
            classifier_reference=deepcopy(deferral["classifier_reference"]),
            method_evidence=v785_rows[3],
            method_requires_model_readiness=False,
            primary_gate_rescue=False,
            branches=_blocked_branches(
                [
                    "full_release",
                    "escalation_only",
                    "audited_deferral_alpha_0.10",
                    "audited_deferral_alpha_0.25",
                ]
            ),
        ),
        spline_support_summary=dict(
            method_status="qualified",
            spline_support_diagnostic_ready_score=deferral["spline_support_diagnostic_ready_score"],
            spline_support_protocol_reference=deepcopy(
                deferral["spline_support_protocol_reference"]
            ),
            method_evidence=v785_rows[3],
            method_requires_model_readiness=False,
            primary_gate_rescue=False,
            branches=_blocked_branches(["interior_dense", "boundary_sparse_or_clipped"]),
        ),
        conformal_risk_summary=dict(
            method_status="qualified",
            conformal_risk_ready_score=conformal["conformal_risk_ready_score"],
            ca_ocrc_ready_score=conformal["ca_ocrc_ready_score"],
            provenance_audit_ready_score=conformal["provenance_audit_ready_score"],
            mycelium_provenance_ready_score=conformal["provenance_audit_ready_score"],
            conformal_risk_protocol_reference=deepcopy(
                conformal["conformal_risk_protocol_reference"]
            ),
            ca_ocrc_protocol_reference=deepcopy(conformal["ca_ocrc_protocol_reference"]),
            provenance_ledger_reference=deepcopy(conformal["provenance_ledger_reference"]),
            reducer_reference=deepcopy(conformal["reducer_reference"]),
            provenance_summary=deepcopy(conformal["provenance_summary"]),
            method_evidence=v787_rows[3],
            method_requires_model_readiness=False,
            primary_gate_rescue=False,
            branches=_blocked_branches(
                [
                    "clopper_pearson_cluster_risk",
                    "betting_e_process_cluster_risk",
                    "ca_ocrc_ipw_shadow_tracking",
                    "mycelium_provenance_slices",
                ]
            ),
        ),
        crc_feasibility_summary=dict(
            status="blocked",
            primary_gate_rescue=False,
            reference_papers=["arXiv:2611.31065", "arXiv:2603.02196", "arXiv:2611.11114"],
            branches=_blocked_branches(
                [
                    "tail_crc_upper_tail_surprise",
                    "comp_crc_cascade_budget",
                    "cpc_reference_policy_likelihood_ratio",
                ]
            ),
        ),
        score_e_value_summary=dict(
            status="blocked",
            primary_gate_rescue=False,
            reference_papers=["arXiv:2603.24704", "arXiv:2606.03600", "arXiv:2605.27482"],
            branches=_blocked_branches(
                [
                    "score_e_value_Risk_bound",
                    "conformal_p_to_e_calibration",
                    "e2_lora_principal_energy_drift",
                ]
            ),
        ),
        ca_ocrc_summary=dict(
            method_status="qualified",
            ca_ocrc_ready_score=conformal["ca_ocrc_ready_score"],
            ca_ocrc_protocol_reference=deepcopy(conformal["ca_ocrc_protocol_reference"]),
            method_evidence=v787_rows[3],
            method_requires_model_readiness=False,
            primary_gate_rescue=False,
            branches=_blocked_branches(["capacity_1", "capacity_2", "capacity_5"]),
        ),
        partial_verification_summary=dict(
            status="blocked",
            primary_gate_rescue=False,
            reference_paper="arXiv:2610.10829",
            branches=_blocked_branches(
                ["adaptive_spline_shadow", "temperature_only_spline_shadow"]
            ),
        ),
        stability_plasticity_summary=dict(
            status="blocked",
            primary_gate_rescue=False,
            reference_paper="arXiv:2611.23427",
            branches=_blocked_branches(
                ["spline_block_shift_shadow", "bias_temperature_block_shift_shadow"]
            ),
        ),
        rare_error_thermodynamic_summary=dict(
            status="blocked",
            primary_gate_rescue=False,
            reference_paper="arXiv:2611.20248",
            branches=_blocked_branches(
                ["static_rare_error_info_floor_nats", "online_rare_error_info_floor_nats"]
            ),
        ),
        original_method_protocols=deepcopy(source_v811["protocol_references"]),
    )
    result["science_decisions"]["validation"].update(
        qualified_checker_correction=True,
        v785_replay_authority_status="qualified",
        v785_contract_status="blocked",
        v787_replay_authority_status="blocked",
        v787_contract_status="blocked",
        v788_replay_authority_status="qualified",
        v788_contract_status="qualified",
        v788_corpus_scan_status="disqualified",
        v788_full_qualification_status="blocked",
        v789_replay_authority_status="qualified",
        v789_contract_status="qualified",
        v789_corpus_scan_status="qualified",
        v789_full_qualification_status="null",
        v790_replay_authority_status="disqualified",
        v790_contract_status="disqualified",
        v791_replay_authority_status="blocked",
        v791_contract_status="blocked",
        v792_replay_authority_status="qualified",
        v792_contract_status="blocked",
        v793_replay_authority_status="qualified",
        v793_contract_status="qualified",
        v793_shard_remediation_status="disqualified",
        v805_replay_authority_status="disqualified",
        v805_contract_status="disqualified",
        v805_shard_remediation_status="blocked",
        v806_replay_authority_status="disqualified",
        v806_contract_status="disqualified",
        v806_shard_remediation_status="blocked",
        v807_replay_authority_status="disqualified",
        v807_contract_status="disqualified",
        v807_shard_remediation_status="blocked",
        v808_replay_authority_status="disqualified",
        v808_contract_status="disqualified",
        v808_shard_remediation_status="blocked",
        v809_replay_authority_status="qualified",
        v809_contract_status="qualified",
        v809_shard_remediation_status="qualified",
        v809_full_qualification_status="null",
        v810_replay_authority_status="qualified",
        v810_contract_status="qualified",
        v810_shard_remediation_status="disqualified",
        v810_full_qualification_status="blocked",
        v811_replay_authority_status="disqualified",
        v811_contract_status="disqualified",
        v811_shard_remediation_status="blocked",
        v811_full_qualification_status="blocked",
        current_replay_authority_status="blocked",
        current_contract_status="blocked",
        current_shard_remediation_status="blocked",
        current_corpus_scan_status="qualified",
        current_full_qualification_status="blocked",
    )
    result["validation_obligations"].update(
        v789_union_count=1226,
        v789_affected_obligations_sidecar=deepcopy(source_v789["validation_obligations"]),
        v789_node_completion_sidecar=deepcopy(
            forward_v789["qualified_revision_reference"]["node_completion_sidecar"]
        ),
        v793_affected_obligations_sidecar=deepcopy(source_v793["validation_obligations"]),
        v805_affected_obligations_sidecar=deepcopy(source_v805["validation_obligations"]),
        v806_affected_obligations_sidecar=deepcopy(source_v806["validation_obligations"]),
        v807_affected_obligations_sidecar=deepcopy(source_v807["validation_obligations"]),
        v808_affected_obligations_sidecar=deepcopy(source_v808["validation_obligations"]),
        v809_union_count=forward_v809["qualified_revision_reference"]["node_completion_sidecar"][
            "row_count"
        ],
        v809_affected_obligations_sidecar=deepcopy(source_v809["validation_obligations"]),
        v809_node_completion_sidecar=deepcopy(
            forward_v809["qualified_revision_reference"]["node_completion_sidecar"]
        ),
        v810_affected_obligations_sidecar=deepcopy(source_v810["validation_obligations"]),
        v811_affected_obligations_sidecar=deepcopy(source_v811["validation_obligations"]),
    )
    result["arc_summary"].update(
        current_ARC_experiment_scheduled=False, historical_experiment_id=9192
    )
    if "compact_table_references" not in work:
        sidecar_dir = Path(work["raw"]) / "sidecars"
        sidecar_dir.mkdir(parents=True, exist_ok=True)
        sidecars: dict[str, Json] = {}
        hist_retirements = {
            k: result[k]
            for k in [
                "preserved_v782_retirement",
                "preserved_v783_retirement",
                "preserved_v784_retirement",
                "preserved_v786_retirement",
                "preserved_v788_retirement",
                "preserved_v789_retirement",
                "preserved_v790_retirement",
            ]
        }
        hist_outcomes = {
            k: result[k]
            for k in [
                "preserved_v785_outcomes",
                "preserved_v786_outcomes",
                "preserved_v787_outcomes",
                "preserved_v788_outcomes",
                "preserved_v789_outcomes",
                "preserved_v790_outcomes",
                "preserved_v791_outcomes",
                "preserved_v792_outcomes",
                "preserved_v793_outcomes",
                "preserved_v805_outcomes",
                "preserved_v806_outcomes",
                "preserved_v807_outcomes",
                "preserved_v808_outcomes",
                "preserved_v809_outcomes",
                "preserved_v810_outcomes",
                "preserved_v811_outcomes",
                "preserved_v812_outcomes",
                "preserved_v813_outcomes",
            ]
        }
        for name, payload in [
            ("validation_obligations_sidecar", result["validation_obligations"]),
            ("cost_rows_sidecar", result["cost_summary"]["rows"]),
            ("validation_unit_rows_sidecar", result["validation_unit_rows"]),
            ("retired_schedule_sidecar", result["retired_schedule"]),
            ("human_label_rows_sidecar", result["human_label_rows"]),
            ("preserved_v805_retirement_sidecar", result["preserved_v805_retirement"]),
            ("preserved_v806_retirement_sidecar", result["preserved_v806_retirement"]),
            ("preserved_v807_retirement_sidecar", result["preserved_v807_retirement"]),
            ("preserved_v808_retirement_sidecar", result["preserved_v808_retirement"]),
            ("preserved_v809_retirement_sidecar", result["preserved_v809_retirement"]),
            ("preserved_v810_retirement_sidecar", result["preserved_v810_retirement"]),
            ("preserved_v811_retirement_sidecar", result["preserved_v811_retirement"]),
            ("retirement_recommendations_sidecar", result["retirement_recommendations"]),
            ("preserved_historical_retirement_sidecar", hist_retirements),
            ("preserved_historical_outcomes_sidecar", hist_outcomes),
        ]:
            path = sidecar_dir / (name + ".json")
            atomic_json(path, payload)
            sidecars[name] = dict(reference(path), count=len(payload))
        work["compact_table_references"] = sidecars
    return dict(result)
