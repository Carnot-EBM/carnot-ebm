"""REQ-REPORT-9632-V814 (REQ-REPORT-9520-V814, REQ-REPORT-9520-V812): administrative closure cannot invent scientific evidence."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from carnot.reporting import v814_capstone as m
from carnot.reporting import v814_capstone_evidence as e
from carnot.reporting.current_work_receipt import atomic_json, validate_current_work_receipt
from carnot.reporting.historical_contract_inputs import CAPSTONES, PRESERVED_LINEAGE, original_root


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    """Authenticate real retained producers once without loading a model."""
    return m.collect(
        tmp_path_factory.mktemp("capstone9632"),
        "20261130",
        (
            original_root(tmp_path_factory.mktemp("inputs9632"), 814, suite="capstone")
            if 814 in CAPSTONES
            else m.ROOT
        ),
    )


def test_compactness_guard():
    """SCENARIO-REPORT-9632-V814-CONTROLS (SCENARIO-REPORT-9520-V814-CONTROLS, SCENARIO-REPORT-9520-V812-CONTROLS): oversized primaries fail before publication."""
    m.compact_guard({})
    with pytest.raises(ValueError, match="primary_size"):
        m.compact_guard(dict(bloat="x" * m.MAX_PRIMARY_BYTES))


def test_nested_metadata_serialization_is_bounded(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9632-V814-FROZEN-INPUTS: nested work emits identical bounded bytes."""
    from carnot.reporting import historical_contract_inputs as historical
    from carnot import reporting

    value = dict(values={"producer": dict(value=dict(rows=[dict(label="\u03bb")]))}, empty={})
    expected = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"))
    assert "".join(historical._table_chunks(value)) == canonical
    dumps = json.dumps

    def bounded(item, *args, **kwargs):
        assert item is not value and item is not value["values"], "dictionaries must be streamed"
        return dumps(item, *args, **kwargs)

    monkeypatch.setattr(json, "dumps", bounded)
    assert "".join(historical._table_chunks(value)) == canonical
    target = tmp_path / "work.json"
    historical.atomic_json(target, value)
    assert target.read_bytes() == expected
    captured = reporting._fast_atomic_json
    captured(tmp_path / "captured.json", value)
    assert (tmp_path / "captured.json").read_bytes() == expected


def test_frozen_inputs_preserve_log_and_reject_private_drift(work):
    """SCENARIO-REPORT-9632-V814-FROZEN-INPUTS: live log growth cannot alter replay."""
    from carnot.reporting import historical_contract_inputs as historical

    primary = json.loads((m.ROOT / "results" / CAPSTONES[814][0]).read_bytes())
    assert primary["work_reference"]["sha256"] not in historical._JSON_CACHE
    saved = work["snapshots"]["ops/conductor-log.md"]
    private_log = Path(saved["original_path"])
    assert not private_log.is_relative_to(m.ROOT)
    assert m.reference(private_log)["sha256"] == e.PINS["ops/conductor-log.md"]
    retained_log = Path(saved["path"])
    assert private_log.stat().st_ino != retained_log.stat().st_ino
    before = private_log.read_bytes()
    changed = before + b"\nprivate replay mutation\n"
    try:
        private_log.write_bytes(changed)
        with pytest.raises(ValueError, match="historical_input_drift"):
            original_root(private_log.parents[1], 814, suite="capstone")
        assert private_log.read_bytes() == changed
        assert retained_log.read_bytes() == before
    finally:
        private_log.write_bytes(before)


def test_fourteen_terminal_outcomes(work, monkeypatch):
    """SCENARIO-REPORT-9632-V814 (SCENARIO-REPORT-9520-V814, SCENARIO-REPORT-9520-V812): fourteen V814 outcomes, compact sidecars (<7MB), and preserved V789-V813 history stay distinct."""
    monkeypatch.setattr(m.runner, "receipts_pass", lambda _: True)
    monkeypatch.setattr(m.legacy, "verify_measured", lambda *_: True)
    value = m.build(work)
    assert all(r["passed"] for r in work["checks"]), [r for r in work["checks"] if not r["passed"]]
    encoded_len = len((json.dumps(value, indent=2, sort_keys=True) + "\n").encode())
    assert encoded_len < 7_000_000 < m.MAX_PRIMARY_BYTES
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["health_run"]["policy"] == "current_milestone_only_v1"
    assert value["reconciliation_ready_score"] == 1
    assert value["verdict_class"] == "blocked"
    assert value["honest_verdict"] == "complete_blocked_declared_gate"
    assert value["full_task_objects"] == work["tasks"]
    assert value["full_task_digest"] == e.TASK_PIN
    slots = {r["experiment_id"]: r for r in value["outcome_rows"]}
    assert list(slots) == list(range(9619, 9633))
    assert slots[9619]["primary_status"] == "missing_file"
    assert slots[9619]["disposition"] == "authenticated_scheduler_log_skip"
    assert slots[9619]["scheduler_honest_verdict"] == "skipped_pretest_timeout_self_heal_failed"
    assert slots[9620]["primary_status"] == "missing_file"
    assert slots[9620]["disposition"] == "authenticated_scheduler_log_skip"
    assert slots[9620]["scheduler_honest_verdict"] == "blocked_upstream_retired"
    assert slots[9620]["gate_operands"][0]["observed"] == "missing_file"
    assert slots[9620]["gate_operands"][1]["observed"] == "missing_file"
    assert slots[9621]["primary_status"] == "missing_file"
    assert slots[9621]["disposition"] == "authenticated_scheduler_log_skip"
    assert slots[9621]["scheduler_honest_verdict"] == "blocked_upstream_retired"
    assert slots[9621]["gate_operands"][0]["observed"] == "missing_file"
    assert slots[9622]["primary_status"] == "present"
    assert slots[9622]["verdict_class"] == "null" and slots[9622]["qualified"] is True
    assert slots[9622]["honest_verdict"] == "complete_null_victris_v15_coupled_conformal_shield"
    assert slots[9622]["readiness"]["victris_v15_ready_score"] == 1
    assert slots[9623]["primary_status"] == "missing_file"
    assert slots[9623]["disposition"] == "authenticated_scheduler_log_skip"
    assert slots[9623]["scheduler_honest_verdict"] == "blocked_upstream_retired"
    assert slots[9623]["gate_operands"][0]["observed"] == "missing_file"
    assert slots[9623]["gate_operands"][1]["observed"] == "missing_file"
    assert slots[9624]["gate_operands"][0]["observed"] == "missing_file"
    assert slots[9624]["gate_operands"][1]["observed"] == "missing_file"
    assert slots[9624]["gate_operands"][2]["observed"] == "missing_file"
    assert slots[9627]["gate_operands"][0]["observed"] == "missing_file"
    assert all(slots[i]["primary_status"] == "missing_file" for i in range(9623, 9632))
    assert all(
        slots[i]["scheduler_honest_verdict"] == "blocked_upstream_retired"
        for i in range(9623, 9632)
    )
    assert slots[9632]["primary_status"] == "self_slot"
    assert value["preserved_v782_accounting"] == dict(
        executed=4, skipped=10, scientific_success_inferred=False
    )
    assert value["preserved_v789_accounting"] == dict(
        executed=5,
        skipped=9,
        scheduler_artifact_skips=1,
        scheduler_log_skips=8,
        scientific_success_inferred=False,
    )
    assert value["preserved_v790_accounting"] == dict(
        executed=3,
        skipped=11,
        scheduler_artifact_skips=1,
        scheduler_log_skips=10,
        scientific_success_inferred=False,
    )
    assert value["preserved_v791_accounting"] == dict(
        executed=2,
        skipped=7,
        scheduler_artifact_skips=1,
        scheduler_log_skips=6,
        omitted_slots=5,
        scientific_success_inferred=False,
    )
    assert value["preserved_v792_accounting"] == dict(
        executed=2,
        skipped=2,
        scheduler_artifact_skips=1,
        scheduler_log_skips=1,
        omitted_slots=10,
        scientific_success_inferred=False,
    )
    assert value["preserved_v793_accounting"] == dict(
        executed=2,
        skipped=12,
        scheduler_artifact_skips=1,
        scheduler_log_skips=11,
        scheduler_pretest_log_skips=2,
        scheduler_upstream_retired_log_skips=9,
        scientific_success_inferred=False,
    )
    for gen in (805, 806, 807, 808, 811):
        assert value[f"preserved_v{gen}_accounting"] == dict(
            executed=3,
            skipped=11,
            scheduler_artifact_skips=1,
            scheduler_log_skips=10,
            scientific_success_inferred=False,
        )
    assert value["preserved_v809_accounting"] == dict(
        executed=5,
        skipped=9,
        scheduler_artifact_skips=1,
        scheduler_log_skips=8,
        scientific_success_inferred=False,
    )
    assert value["preserved_v810_accounting"] == dict(
        executed=4,
        skipped=10,
        scheduler_artifact_skips=1,
        scheduler_log_skips=9,
        scientific_success_inferred=False,
    )
    for gen in (812, 813):
        assert value[f"preserved_v{gen}_accounting"] == dict(
            executed=0,
            skipped=14,
            scheduler_artifact_skips=0,
            scheduler_log_skips=14,
            scheduler_pretest_log_skips=3,
            scheduler_upstream_retired_log_skips=11,
            scientific_success_inferred=False,
        )
    assert value["current_milestone_accounting"] == dict(
        executed=2,
        skipped=12,
        scheduler_artifact_skips=0,
        scheduler_log_skips=12,
        scheduler_pretest_log_skips=1,
        scheduler_upstream_retired_log_skips=11,
        scientific_success_inferred=False,
    )
    for gen, spec in PRESERVED_LINEAGE.items():
        lineage_row = value["preserved_v794_v804_lineage"][str(gen)]
        assert lineage_row["experiments_completed"] == 0
        assert lineage_row["queue"]["sha256"] == spec["queue"]["sha256"]
        assert lineage_row["design"]["sha256"] == spec["design"]["sha256"]
        assert lineage_row["operational_retro"]["sha256"] == spec["operational_retro"]["sha256"]
    v805_lineage = value["preserved_v805_lineage"]
    assert v805_lineage["operational_retro"]["experiments_completed"] == 3
    assert (
        v805_lineage["operational_retro"]["sha256"]
        == "sha256:9a3ba5f0550e805ce007e0f5237c0c56850693444a283142963f9e9b5531a144"
    )
    assert (
        v805_lineage["queue"]["sha256"]
        == "sha256:c179b01c3ec2de7d439ad290cfb2799e9068770398cc869b016fe9444940d3a0"
    )
    assert (
        v805_lineage["design"]["sha256"]
        == "sha256:77441db3ccf25f8942b26b3165b140489389d8b12a83ff7a82810dfa8bbfbca1"
    )
    v806_lineage = value["preserved_v806_lineage"]
    assert v806_lineage["operational_retro"]["experiments_completed"] == 3
    assert (
        v806_lineage["operational_retro"]["sha256"]
        == "sha256:c57bae7c64e57ef1b1f138b6444a83d90bdf96f8781db4c8c3797e4baa41f5c4"
    )
    v807_lineage = value["preserved_v807_lineage"]
    assert v807_lineage["operational_retro"]["experiments_completed"] == 3
    assert (
        v807_lineage["operational_retro"]["sha256"]
        == "sha256:fa421b7c8d1c82bf5b95d67621f12f4327d9157a75a2e2ef7940d4667c3bb5bb"
    )
    v808_lineage = value["preserved_v808_lineage"]
    assert v808_lineage["operational_retro"]["experiments_completed"] == 3
    assert (
        v808_lineage["operational_retro"]["sha256"]
        == "sha256:de80a7e2af1bc842a5833db2c45b8696196c0fafdbd330383ce379dad90bf6eb"
    )
    v809_lineage = value["preserved_v809_lineage"]
    assert v809_lineage["operational_retro"]["experiments_completed"] == 5
    assert (
        v809_lineage["operational_retro"]["sha256"]
        == "sha256:654a3fc2b3cfd1bbbadd8a98655ce7365a587c881cb362c53c593b41d7f49592"
    )
    v810_lineage = value["preserved_v810_lineage"]
    assert v810_lineage["operational_retro"]["experiments_completed"] == 4
    assert (
        v810_lineage["operational_retro"]["sha256"]
        == "sha256:2bb9ec820898df699b5c192ae33ff5640c15e7d09353da17fb1fbb650632d3e4"
    )
    v811_lineage = value["preserved_v811_lineage"]
    assert v811_lineage["operational_retro"]["experiments_completed"] == 3
    assert (
        v811_lineage["operational_retro"]["sha256"]
        == "sha256:7539456ae4e9325260d3340d51157d18b880124deb87b9a852cda394cb6393a3"
    )
    assert (
        v811_lineage["queue"]["sha256"]
        == "sha256:3a6919d641c7543352cd0c746511d9c31145010873db4bd7b4b8e61c776449ef"
    )
    assert (
        v811_lineage["design"]["sha256"]
        == "sha256:d3862a0dff8fedfd360786345249bf9e53656d61baa59ef4d10ac97f67cb012c"
    )
    assert (
        v811_lineage["contract_inputs"]["sha256"]
        == "sha256:8f90f3e54b69d4470a4893af37e124862e93c7d3f71a2b590f0354dca26d0c4f"
    )
    assert (
        v811_lineage["capstone_inputs"]["sha256"]
        == "sha256:d113ced66bb81f0947e8ddf121d4ea47c0748d29b963ab38de384565fc6cce81"
    )
    v812_lineage = value["preserved_v812_lineage"]
    assert v812_lineage["experiments_completed"] == 0
    assert v812_lineage["operational_retro"]["experiments_completed"] == 0
    assert (
        v812_lineage["operational_retro"]["sha256"]
        == "sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53"
    )
    assert (
        v812_lineage["queue"]["sha256"]
        == "sha256:e1cb6dec134aef2916d71d51e7bc927efd946d3a50311e417ff78afe6d65c11c"
    )
    assert (
        v812_lineage["design"]["sha256"]
        == "sha256:69ac2669d25c4702480542b6993acd488fc4fe4fb774f560ad21701ff4ba9aa7"
    )
    assert (
        v812_lineage["contract_inputs"]["sha256"]
        == "sha256:7cc9d612c97d33971feef4a5e622c708b8e435f05cc846003cd20f9656cd6a7b"
    )
    v813_lineage = value["preserved_v813_lineage"]
    assert v813_lineage["experiments_completed"] == 0
    assert v813_lineage["operational_retro"]["experiments_completed"] == 0
    assert v813_lineage["operational_retro"]["timing_integrity_mismatch"] is True
    assert (
        v813_lineage["operational_retro"]["sha256"]
        == "sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb"
    )
    assert (
        v813_lineage["queue"]["sha256"]
        == "sha256:008d1b9ee8816440ad44d27eb1786a13ef725e2b0b7822e07b9a1a76802562ed"
    )
    assert (
        v813_lineage["design"]["sha256"]
        == "sha256:a8e78f546cbc29ade74e4eda516ea7b758148a75a17ccf8bfc47f6ef6ee6859e"
    )
    v813_rows = value["preserved_v813_outcomes"]
    assert len(v813_rows) == 14
    assert all(r["primary_status"] == "missing_file" for r in v813_rows)
    assert (
        v813_rows[0]["scheduler_honest_verdict"] == "skipped_pretest_timeout_self_heal_failed"
        and v813_rows[3]["scheduler_honest_verdict"] == "skipped_pretest_timeout_self_heal_failed"
        and v813_rows[13]["scheduler_honest_verdict"] == "skipped_pretest_timeout_self_heal_failed"
    )
    v812_rows = value["preserved_v812_outcomes"]
    assert len(v812_rows) == 14
    assert all(r["primary_status"] == "missing_file" for r in v812_rows)
    v811_rows = value["preserved_v811_outcomes"]
    assert len(v811_rows) == 14
    assert (
        v811_rows[0]["experiment_id"] == 9577
        and v811_rows[0]["verdict_class"] == "disqualified"
        and v811_rows[0]["readiness"]["contract_ready_score"] == 0
    )
    assert v811_rows[1]["experiment_id"] == 9578 and v811_rows[1]["scheduler_alternative"]["sha256"]
    assert (
        v811_rows[3]["experiment_id"] == 9580
        and v811_rows[3]["readiness"]["victris_v12_ready_score"] == 0
    )
    assert (
        v811_rows[13]["experiment_id"] == 9590
        and v811_rows[13]["readiness"]["reconciliation_ready_score"] == 1
    )
    v810_rows = value["preserved_v810_outcomes"]
    assert len(v810_rows) == 14
    assert v810_rows[0]["experiment_id"] == 9563 and v810_rows[0]["verdict_class"] == "positive"
    assert (
        v810_rows[3]["experiment_id"] == 9566
        and v810_rows[3]["readiness"]["victris_v11_ready_score"] == 1
    )
    v809_rows = value["preserved_v809_outcomes"]
    assert len(v809_rows) == 14
    assert v809_rows[0]["experiment_id"] == 9549 and v809_rows[0]["verdict_class"] == "positive"
    assert (
        v809_rows[1]["experiment_id"] == 9550
        and v809_rows[1]["readiness"]["shard_remediation_ready_score"] == 1
    )
    assert (
        v809_rows[2]["experiment_id"] == 9551
        and v809_rows[2]["readiness"]["forward_validation_ready_score"] == 0
    )
    v791_rows = value["preserved_v791_outcomes"]
    assert (
        len(v791_rows) == 14 and sum(r["primary_status"] == "missing_field" for r in v791_rows) == 5
    )
    v792_rows = value["preserved_v792_outcomes"]
    assert (
        len(v792_rows) == 14
        and sum(r["primary_status"] == "missing_field" for r in v792_rows) == 10
    )
    v793_rows = value["preserved_v793_outcomes"]
    assert len(v793_rows) == 14 and v793_rows[0]["readiness"]["contract_ready_score"] == 1
    assert value["validation_obligations"]["union_count"] == 1040
    assert value["validation_obligations"]["v789_union_count"] == 1226
    assert value["validation_obligations"]["v809_union_count"] == 1705
    assert value["validation_obligations"]["current_qualification_credit"] == 0
    assert value["collection_partition"]["answer_count"] == 900
    assert value["collection_partition"]["qid_counts"] == [100] * 3
    assert len(value["two_bound_rows"]) == 2 and len(value["seven_bound_rows"]) == 7
    assert len(value["ces_summary"]["ranking_bound_rows"]) == 3
    for r in (
        value["two_bound_rows"]
        + value["seven_bound_rows"]
        + value["ces_summary"]["ranking_bound_rows"]
    ):
        assert r["absolute_metric"] is None and r["denominator"] == 0
    assert not value["ces_summary"]["primary_gate_rescue"]
    for req_sidecar in [
        "preserved_v805_retirement_sidecar",
        "preserved_v806_retirement_sidecar",
        "preserved_v807_retirement_sidecar",
        "preserved_v808_retirement_sidecar",
        "preserved_v809_retirement_sidecar",
        "preserved_v810_retirement_sidecar",
        "preserved_v811_retirement_sidecar",
        "retirement_recommendations_sidecar",
        "preserved_historical_retirement_sidecar",
        "preserved_historical_outcomes_sidecar",
    ]:
        assert req_sidecar in value["compact_table_references"], req_sidecar
    for name, ref in value["compact_table_references"].items():
        assert Path(ref["path"]).is_file(), name
        assert m.reference(Path(ref["path"]))["sha256"] == ref["sha256"]
        assert ref["count"] > 0
    for summary_key in [
        "label_ambiguity_summary",
        "selective_deferral_summary",
        "spline_support_summary",
        "conformal_risk_summary",
        "crc_feasibility_summary",
        "score_e_value_summary",
        "ca_ocrc_summary",
        "partial_verification_summary",
        "stability_plasticity_summary",
        "rare_error_thermodynamic_summary",
    ]:
        summary = value[summary_key]
        assert all(
            b["status"] == "blocked" and b["denominator"] == 0 for b in summary["branches"].values()
        ), summary_key
    victris = value["victris_arena_summary"]
    assert victris["status"] == "blocked"
    assert victris["harness_status"] == "qualified"
    assert victris["trainer_status"] == "qualified"
    assert victris["selfplay_status"] == "qualified"
    assert victris["conformal_belief_status"] == "qualified"
    assert victris["td_calibration_status"] == "qualified"
    assert victris["cfr_search_status"] == "qualified"
    assert victris["consistent_exploitation_status"] == "qualified"
    assert victris["depth_limited_counter_status"] == "qualified"
    assert victris["imperfect_recall_rm_status"] == "qualified"
    assert victris["alternating_prm_status"] == "qualified"
    assert victris["constrained_rm_status"] == "qualified"
    assert victris["optimal_alt_regret_status"] == "disqualified"
    assert victris["coupled_conformal_shield_status"] == "qualified"
    assert victris["victris_harness_ready_score"] == 1
    assert victris["victris_trainer_ready_score"] == 1
    assert victris["victris_selfplay_ready_score"] == 1
    assert victris["victris_conformal_belief_ready_score"] == 1
    assert victris["victris_td_calibration_ready_score"] == 1
    assert victris["victris_cfr_search_ready_score"] == 1
    assert victris["victris_v7_ready_score"] == 1
    assert victris["victris_v8_ready_score"] == 1
    assert victris["victris_v9_ready_score"] == 1
    assert victris["victris_v10_ready_score"] == 1
    assert victris["victris_v11_ready_score"] == 1
    assert victris["victris_v12_ready_score"] == 0
    assert victris["victris_v15_ready_score"] == 1
    assert victris["clean_env_direct_consumers_passed"] is True
    assert victris["arena_sim_installed"] is False and victris["heldout_matches_played"] == 0
    assert len(victris["archive_versions"]) == 15
    assert len(victris["coupled_shield_rows"]) == 6
    assert len(victris["two_sided_ces_rows"]) == 6
    assert len(victris["caelum_epistemic_rows"]) == 6
    assert len(victris["carm_risk_mask_rows"]) == 6
    assert len(victris["trace_eviction_rows"]) == 4
    assert len(victris["conformal_elo_rows"]) == 15
    assert len(victris["tick_latency_rows"]) == 15
    assert len(victris["cfr_convergence_rows"]) == 6
    assert len(victris["opponent_shift_rows"]) >= 3
    assert len(victris["replay_audit_rows"]) == 11
    assert len(victris["regime_comparison_rows"]) == 9
    assert value["replay_authority_summary"]["status"] == "blocked"
    assert value["replay_authority_summary"]["replay_authority_ready_score"] == "missing_field"
    assert value["replay_authority_summary"]["contract_ready_score"] == "missing_field"
    assert value["replay_authority_summary"]["v811_replay_authority_ready_score"] == 0
    assert value["replay_authority_summary"]["v811_contract_ready_score"] == 0
    assert len(value["replay_authority_summary"]["v811_consumer_shard_rows"]) == 41
    assert value["replay_authority_summary"]["v810_replay_authority_ready_score"] == 1
    assert value["replay_authority_summary"]["v810_contract_ready_score"] == 1
    assert value["replay_authority_summary"]["v809_replay_authority_ready_score"] == 1
    assert value["replay_authority_summary"]["v809_contract_ready_score"] == 1
    assert value["replay_authority_summary"]["v793_replay_authority_ready_score"] == 1
    assert value["replay_authority_summary"]["v793_contract_ready_score"] == 1
    assert value["replay_authority_summary"]["v792_replay_authority_ready_score"] == 1
    assert value["replay_authority_summary"]["v792_contract_ready_score"] == 0
    assert value["validation_remediation_summary"]["status"] == "blocked"
    assert (
        value["validation_remediation_summary"]["union_remediation_ready_score"] == "missing_field"
    )
    assert value["validation_remediation_summary"]["v810_union_remediation_ready_score"] == 0
    assert value["validation_remediation_summary"]["v810_four_union_defect_controls"] is True
    assert value["validation_remediation_summary"]["v809_shard_remediation_ready_score"] == 1
    assert value["validation_remediation_summary"]["v793_shard_remediation_ready_score"] == 0
    assert value["corpus_scan_summary"]["corpus_scan_ready_score"] == 1
    assert value["forward_qualification_summary"]["status"] == "blocked"
    assert (
        value["forward_qualification_summary"]["forward_validation_ready_score"] == "missing_field"
    )
    assert value["forward_qualification_summary"]["v809_forward_validation_ready_score"] == 0
    assert value["forward_qualification_summary"]["v809_node_union_count"] == 1705
    assert value["forward_qualification_summary"]["v789_forward_validation_ready_score"] == 0
    assert value["arc_summary"]["verdict_class"] == "disqualified"
    assert not value["arc_summary"]["current_ARC_experiment_scheduled"]
    assert not value["independent_human_confirmation"]["warranted_now"]
    assert value["MODEL_SPECS"] == [] and value["random_seed"] == 814632
    assert value["current_llm_invocations"] == value["generated_tokens"] == 0
    assert all(v == 0 for v in value["model_invocation_counts"].values())
    assert value["claim_scope"]["independent_generalization_score"] == 0
    assert not value["publication_gates"]["current_science_paper_ready"]
    assert all(r["next_reopen_condition"] for r in value["continuation_decisions"])
    producer = json.loads(Path(work["values"][e.TASKS[3]]["reference"]["path"]).read_bytes())
    wheel_hash = producer["preconditions_checked"]["simulator"]["wheel_expected_sha256"]
    arena_boundary = next(
        r
        for r in value["continuation_decisions"]
        if r["branch"] == "victris_arena_cfr_opponent_mixture_search"
    )
    assert wheel_hash in arena_boundary["next_reopen_condition"]
    assert (
        validate_current_work_receipt(
            json.loads(Path(work["current_work_reference"]["path"]).read_bytes())
        )
        == []
    )
    retired = [r for r in value["retirement_recommendations"] if r["condition_met"]]
    assert any(
        r["task_id"] == "exp9619-contract" and r["prior_task_id"] == "exp9605-contract"
        for r in retired
    )
    assert any(
        r["task_id"] == "exp9621-forward-qualification"
        and r["prior_task_id"] == "exp9607-forward-qualification"
        for r in retired
    )
    assert any(
        r["task_id"] == "exp9627-logit-admission"
        and r["prior_task_id"] == "exp9613-logit-admission"
        for r in retired
    )
    assert not any(
        r["task_id"] in {"exp9622-victris-coupled-conformal-shield", "exp9632-capstone"}
        for r in retired
    )
    assert all(not r["hypothesis_retired"] and not r["manifest_mutated"] for r in retired)
    assert all(r["prior_reference"]["sha256"] for r in retired)


def test_missing_and_owned_failure(work, tmp_path):
    """REQ-REPORT-9632-V814 (REQ-REPORT-9520-V814, REQ-REPORT-9520-V812): external absence blocks; affected failures disqualify."""
    assert m.build(work)["verdict_class"] == "disqualified"
    blocked = m.collect(tmp_path / "raw", "20261130", tmp_path / "absent")
    value = m.build(blocked)
    assert value["verdict_class"] == "blocked"
    assert value["inference_substrate_class"] == "blocked_no_run"
    assert len(value["outcome_rows"]) == 14
    assert any(r["observed"] == "missing_file" for r in value["gate_check_summary"])
    changed = deepcopy(work)
    changed["tasks"][0]["prompt"] += " changed"
    with pytest.raises(ValueError, match="task_authority"):
        m.build(changed)


def test_exact_operands(tmp_path):
    """REQ-REPORT-9632-V814 (REQ-REPORT-9520-V814, REQ-REPORT-9520-V812): boolean, zero and the two missing states differ."""
    gate = dict(upstream=e.TASKS[0], artifact_field="ready", op="==", value=1)
    assert e.edge(gate, {})["observed"] == "missing_file"
    entry = dict(value={}, reference={})
    assert e.edge(gate, {e.TASKS[0]: entry})["observed"] == "missing_field"
    entry["value"]["ready"] = 0
    assert e.edge(gate, {e.TASKS[0]: entry})["observed"] == 0
    assert not e.check(tmp_path, "ready", 1, True, "strict")["passed"]


@pytest.mark.parametrize("generation", [811, 814])
def test_projection_cache_keeps_consumer_schema(tmp_path, monkeypatch, generation):
    """SCENARIO-REPORT-9632-V814-FROZEN-INPUTS: warm and cold projections agree."""
    from carnot.reporting import v810_capstone_evidence as older
    from carnot.reporting import v811_capstone_evidence as predecessor

    cache = {}
    for module in (older, predecessor, e):
        monkeypatch.setattr(module, "_PROJECTED_CACHE", cache)
    value = dict(experiment_id=9577, preconditions_checked=[dict(available=True)])
    sample = tmp_path / "producer.json"
    atomic_json(sample, value)
    assert "preconditions_checked" not in older.load_projected(sample)
    consumer = predecessor if generation == 811 else e
    assert consumer.load_projected(sample) == consumer.project(value)


@pytest.mark.parametrize("generation", [811, 814])
@pytest.mark.parametrize("producer", [9241, 9255, 9256])
def test_corpus_projection_uses_bounded_reader(tmp_path, monkeypatch, generation, producer):
    """SCENARIO-REPORT-9632-V814-FROZEN-INPUTS: retain metadata without whole-table reads."""
    from carnot.reporting import historical_contract_inputs as historical
    from carnot.reporting import v811_capstone_evidence as predecessor

    consumer = predecessor if generation == 811 else e
    monkeypatch.setattr(consumer, "_PROJECTED_CACHE", {})
    monkeypatch.setattr(historical, "_COMPACT_CACHE", {})
    compact = historical.load_compact_primary
    calls = []

    def stream(path, **kwargs):
        calls.append((path, kwargs))
        return compact(path, **kwargs)

    monkeypatch.setattr(historical, "load_compact_primary", stream)
    value = dict(
        experiment_id=producer,
        preconditions_checked=[dict(available=True)],
        corpus_manifest_reference=dict(total_files=1, ordered_paths=[dict(path="unused")]),
        historical_input_roots=[dict(root="retained authority")],
        validation_obligations=dict(unused="inline validation table"),
        scan_rows=[dict(unused="inline table")],
    )
    sample = (
        tmp_path
        / {
            9241: "experiment_9241_v787_contract.json",
            9255: "experiment_9255_v788_contract.json",
            9256: "experiment_9256_v788_corpus_prefilter.json",
        }[producer]
    )
    atomic_json(sample, value)
    read_bytes = Path.read_bytes

    def bounded(path):
        assert path != sample, "the corpus table must be streamed"
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", bounded)
    assert consumer.load_projected(sample) == consumer.project(value)
    assert calls == [(sample, dict(preserve_historical_roots=True))]
    assert compact(sample)["historical_input_roots"] == []
    assert (
        compact(sample, preserve_historical_roots=True)["historical_input_roots"]
        == value["historical_input_roots"]
    )


def test_import_projection(tmp_path):
    """SCENARIO-REPORT-9632-V814-CONTROLS (SCENARIO-REPORT-9520-V814-CONTROLS, SCENARIO-REPORT-9520-V812-CONTROLS): full bytes retain authority without duplicate metadata."""
    value = dict(
        experiment_id=9577,
        contract_ready_score=0,
        replay_authority_ready_score=0,
        consumer_shard_rows=[dict(passed=True)],
        validation_obligations=dict(union_count=1040),
        gate_check_summary=[dict(passed=True), dict(passed=False, observed=0)],
        work_reference=dict(path="producer", sha256="original"),
        corpus_manifest_reference=dict(total_files=10, ordered_paths=[dict(path="a.json")]),
        validation_scope_manifest=dict(unused="duplicate"),
        historical_model_provenance=[dict(unused="not current work")],
    )
    projected = e.project(value)
    assert "validation_scope_manifest" not in projected
    assert "historical_model_provenance" not in projected
    assert "ordered_paths" not in projected["corpus_manifest_reference"]
    assert projected["corpus_manifest_reference"]["total_files"] == 10
    assert projected["gate_check_summary"] == [dict(passed=False, observed=0)]
    assert projected["validation_obligations"] == value["validation_obligations"]
    assert projected["consumer_shard_rows"] == value["consumer_shard_rows"]
    assert projected["contract_ready_score"] == 0
    assert projected["replay_authority_ready_score"] == 0
    assert projected["work_reference"] == value["work_reference"]
    assert len(value["gate_check_summary"]) == 2
    legacy = dict(experiment_id=9270, gate_check_summary=dict(failed_observed=0))
    assert e.project(legacy)["gate_check_summary"] == legacy["gate_check_summary"]
    legacy = dict(experiment_id=9270, gate_check_summary=["missing_inputs"])
    assert e.project(legacy)["gate_check_summary"] == legacy["gate_check_summary"]
    older = dict(value, experiment_id=9221)
    assert "validation_obligations" not in e.project(older)
    assert e.project(older)["gate_check_summary"] == []
    older["full_task_objects"] = [dict(id="historical")]
    assert "full_task_objects" not in e.project(older)
    sample = tmp_path / "sample.json"
    atomic_json(sample, value)
    assert e.load_projected(sample) == projected
    assert e.load_projected(sample) == projected


def test_replay_controls(work, tmp_path):
    """SCENARIO-REPORT-9632-V814-CONTROLS (SCENARIO-REPORT-9520-V814-CONTROLS, SCENARIO-REPORT-9520-V812-CONTROLS): rehashing cannot bless invented outcomes."""
    path = tmp_path / "candidate.json"
    value = m.build(work)
    atomic_json(path, value)
    report = m.replay(path)
    assert report["passed"], report
    oversize = tmp_path / "oversize.json"
    oversize.write_bytes(b" " * m.MAX_PRIMARY_BYTES)
    assert not m.replay(oversize)["passed"]
    retained = Path(
        work["snapshots"]["results/experiment_9622_v814_victris_coupled_conformal_shield.json"][
            "path"
        ]
    )
    original = retained.read_bytes()
    try:
        retained.write_bytes(original + b" ")
        assert not m.replay(path)["passed"]
    finally:
        retained.write_bytes(original)
    for sidecar_name in ["cost_rows_sidecar", "preserved_v811_retirement_sidecar"]:
        sidecar = Path(value["compact_table_references"][sidecar_name]["path"])
        sidecar_orig = sidecar.read_bytes()
        try:
            sidecar.write_bytes(sidecar_orig + b" ")
            assert not m.replay(path)["passed"]
        finally:
            sidecar.write_bytes(sidecar_orig)
    for key in ["outcome_rows", "conformal_risk_summary", "current_llm_invocations"]:
        changed = dict(value, **{key: 1})
        changed["reproducibility_checksum"] = m.checksum(changed)
        atomic_json(path, changed)
        assert not m.replay(path)["passed"]
    changed = deepcopy(work)
    changed["values"]["prior:9241"]["value"]["contract_ready_score"] = 1
    atomic_json(tmp_path / "work.json", changed)
    value["work_reference"] = m.reference(tmp_path / "work.json")
    value["reproducibility_checksum"] = m.checksum(value)
    atomic_json(path, value)
    assert not m.replay(path)["passed"]


def test_private_real_cli(work, tmp_path):
    """REQ-REPORT-9632-V814 (REQ-REPORT-9520-V814, REQ-REPORT-9520-V812): E2E-018/021 run outside checkout without PYTHONPATH."""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    argv = [sys.executable, "-u", str(m.ROOT / m.CLI)]
    if env.get("COVERAGE_RCFILE"):
        argv[1:2] = ["-m", "coverage", "run"]

    def call(*args):
        print("[test9632] child_before", args, flush=True)
        result = subprocess.run(
            [*argv, *args], cwd=tmp_path, env=env, capture_output=True, timeout=180
        )
        print("[test9632] child_after", result.returncode, flush=True)
        return result

    source = tmp_path / "work.json"
    atomic_json(source, work)
    output = tmp_path / (m.NAME + ".json")
    result = call("--from-work", str(source), "--output", str(output))
    assert result.returncode == 0, result.stdout + result.stderr
    assert call("--cold-replay", str(output)).returncode == 0
    assert call("--date", "20261119").returncode == 2
    assert call("--from-work", str(source)).returncode == 2
    changed = json.loads(output.read_bytes())
    changed["two_bound_rows"][0]["absolute_metric"] = 1
    changed["reproducibility_checksum"] = m.checksum(changed)
    atomic_json(output, changed)
    assert call("--cold-replay", str(output)).returncode == 1


def test_orchestration(tmp_path, monkeypatch):
    """REQ-REPORT-9632-V814 (REQ-REPORT-9520-V814, REQ-REPORT-9520-V812): orchestration retains validation and shared deadlines."""
    work = dict(started_ns=time.monotonic_ns(), checks=[], validation_scope_manifest={})
    monkeypatch.setattr(m, "collect", lambda raw, *_: dict(work, raw=str(raw)))
    monkeypatch.setattr(
        m,
        "build",
        lambda current: dict(
            experiment_id=9632,
            task_id=m.TASK,
            honest_verdict="complete_blocked_orchestration_fixture",
            verdict_class="blocked",
            required_checks_passed=m.runner.receipts_pass(current),
        ),
    )
    monkeypatch.setattr(m.legacy, "validate", lambda _: dict(receipts=[], coverage={}))
    monkeypatch.setattr(m.runner, "terminal", lambda *_: dict(passed=True, receipts=[]))
    monkeypatch.setattr(m.runner, "receipts_pass", lambda _: True)
    monkeypatch.setattr(m.legacy, "verify_measured", lambda *_: True)
    output = tmp_path / (m.NAME + ".json")
    assert m.main(["--date", "20261130", "--output", str(output)]) == 0
    monkeypatch.setattr(m.runner, "receipts_pass", lambda _: False)
    assert m.main(["--output", str(output)]) == 1
    assert m.main(["--from-work", str(tmp_path / "missing"), "--output", str(output)]) == 1
    monkeypatch.setenv("CARNOT_V814_CAPSTONE_DEADLINE", "0")
    monkeypatch.setattr(m, "_main", lambda _: m.runner.child("expired", [], tmp_path))
    with pytest.raises(ValueError, match="shared_deadline"):
        m.main([])
