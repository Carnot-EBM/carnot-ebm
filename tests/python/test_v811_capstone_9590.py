"""REQ-REPORT-9590-V811 (REQ-REPORT-9520-V811): administrative closure cannot invent scientific evidence."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from carnot.reporting import v811_capstone as m
from carnot.reporting import v811_capstone_evidence as e
from carnot.reporting.current_work_receipt import atomic_json, validate_current_work_receipt
from carnot.reporting.historical_contract_inputs import CAPSTONES, PRESERVED_LINEAGE, original_root


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    """Authenticate real retained producers once without loading a model."""
    return m.collect(
        tmp_path_factory.mktemp("capstone9590"),
        "20261130",
        (
            original_root(tmp_path_factory.mktemp("inputs9590"), 811, suite="capstone")
            if 811 in CAPSTONES
            else m.ROOT
        ),
    )


def test_compactness_guard():
    """SCENARIO-REPORT-9590-V811-CONTROLS (SCENARIO-REPORT-9520-V811-CONTROLS): oversized primaries fail before publication."""
    m.compact_guard({})
    with pytest.raises(ValueError, match="primary_size"):
        m.compact_guard(dict(bloat="x" * m.MAX_PRIMARY_BYTES))


def test_fourteen_terminal_outcomes(work, monkeypatch):
    """SCENARIO-REPORT-9590-V811 (SCENARIO-REPORT-9520-V811): fourteen V811 outcomes, compact sidecars (<7MB), and preserved V789-V810 history stay distinct."""
    monkeypatch.setattr(m.runner, "receipts_pass", lambda _: True)
    monkeypatch.setattr(m.legacy, "verify_measured", lambda *_: True)
    value = m.build(work)
    assert all(r["passed"] for r in work["checks"]), [r for r in work["checks"] if not r["passed"]]
    encoded_len = len((json.dumps(value, indent=2, sort_keys=True) + "\n").encode())
    assert encoded_len < 7_000_000 < m.MAX_PRIMARY_BYTES
    assert value["reconciliation_ready_score"] == 1
    assert value["verdict_class"] == "blocked"
    assert value["honest_verdict"] == "complete_blocked_declared_gate"
    assert value["full_task_objects"] == work["tasks"]
    assert value["full_task_digest"] == e.TASK_PIN
    slots = {r["experiment_id"]: r for r in value["outcome_rows"]}
    assert list(slots) == list(range(9577, 9591))
    assert slots[9577]["primary_status"] == "present"
    assert slots[9577]["verdict_class"] == "disqualified" and slots[9577]["qualified"] is False
    assert slots[9577]["honest_verdict"] == "complete_disqualified_v811_contract"
    assert slots[9577]["readiness"]["contract_ready_score"] == 0
    assert slots[9577]["readiness"]["replay_authority_ready_score"] == 0
    assert slots[9577]["readiness"]["source_ready_score"] == 0
    assert slots[9577]["readiness"]["static_methods_ready_score"] == 0
    assert slots[9577]["readiness"]["online_methods_ready_score"] == 0
    assert slots[9578]["primary_status"] == "missing_file"
    assert slots[9578]["scheduler_alternative"]["sha256"]
    assert slots[9578]["disposition"] == "authenticated_scheduler_skip"
    assert slots[9578]["scheduler_honest_verdict"] == "blocked_gate_check_failed"
    assert slots[9578]["gate_operands"][0]["observed"] == 0
    assert slots[9578]["gate_operands"][1]["observed"] == 0
    assert slots[9579]["primary_status"] == "missing_file"
    assert slots[9579]["disposition"] == "authenticated_scheduler_log_skip"
    assert slots[9579]["scheduler_honest_verdict"] == "blocked_upstream_retired"
    assert slots[9579]["gate_operands"][0]["observed"] == "missing_field"
    assert slots[9580]["primary_status"] == "present"
    assert slots[9580]["verdict_class"] == "disqualified" and slots[9580]["qualified"] is False
    assert slots[9580]["honest_verdict"] == "complete_disqualified_victris_v12_optimal_alt_regret"
    assert slots[9580]["readiness"]["victris_v12_ready_score"] == 0
    assert slots[9581]["primary_status"] == "missing_file"
    assert slots[9581]["disposition"] == "authenticated_scheduler_log_skip"
    assert slots[9581]["scheduler_honest_verdict"] == "blocked_upstream_retired"
    assert slots[9581]["gate_operands"][0]["observed"] == "missing_file"
    assert slots[9581]["gate_operands"][1]["observed"] == 0
    assert slots[9582]["gate_operands"][0]["observed"] == 0
    assert slots[9582]["gate_operands"][1]["observed"] == "missing_file"
    assert slots[9582]["gate_operands"][2]["observed"] == "missing_file"
    assert slots[9585]["gate_operands"][0]["observed"] == "missing_file"
    assert all(slots[i]["primary_status"] == "missing_file" for i in range(9581, 9590))
    assert all(
        slots[i]["scheduler_honest_verdict"] == "blocked_upstream_retired"
        for i in range(9581, 9590)
    )
    assert slots[9590]["primary_status"] == "self_slot"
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
    assert value["preserved_v805_accounting"] == dict(
        executed=3,
        skipped=11,
        scheduler_artifact_skips=1,
        scheduler_log_skips=10,
        scientific_success_inferred=False,
    )
    assert value["preserved_v806_accounting"] == dict(
        executed=3,
        skipped=11,
        scheduler_artifact_skips=1,
        scheduler_log_skips=10,
        scientific_success_inferred=False,
    )
    assert value["preserved_v807_accounting"] == dict(
        executed=3,
        skipped=11,
        scheduler_artifact_skips=1,
        scheduler_log_skips=10,
        scientific_success_inferred=False,
    )
    assert value["preserved_v808_accounting"] == dict(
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
    assert value["current_milestone_accounting"] == dict(
        executed=3,
        skipped=11,
        scheduler_artifact_skips=1,
        scheduler_log_skips=10,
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
    assert (
        v805_lineage["contract_inputs"]["sha256"]
        == "sha256:ee9114435440a78cff584623dfe20ddafa4986b9ed4827abacfb2118ddcf06d9"
    )
    assert (
        v805_lineage["capstone_inputs"]["sha256"]
        == "sha256:c73e779012265293645480110aff3f0993e5342c93b17d3d4603ad41a3d40528"
    )
    v806_lineage = value["preserved_v806_lineage"]
    assert v806_lineage["operational_retro"]["experiments_completed"] == 3
    assert (
        v806_lineage["operational_retro"]["sha256"]
        == "sha256:c57bae7c64e57ef1b1f138b6444a83d90bdf96f8781db4c8c3797e4baa41f5c4"
    )
    assert (
        v806_lineage["queue"]["sha256"]
        == "sha256:f9ee0158d2aabda7edcd312662290cfc4c5194c271259077d87fbd3587b5a1ac"
    )
    assert (
        v806_lineage["design"]["sha256"]
        == "sha256:555943f4feb5eee62ae435a99772f6516190964b45f77202f5826aa34c461b69"
    )
    assert (
        v806_lineage["contract_inputs"]["sha256"]
        == "sha256:b18fa76b1340deca6457e4d37873682590563f52b785a969807aa4bfc6dec736"
    )
    assert (
        v806_lineage["capstone_inputs"]["sha256"]
        == "sha256:1edf1a6b78545a1dc4f9816fc6eaa16ee3c46fe111f07cdd41eadbfabfbc5df7"
    )
    v807_lineage = value["preserved_v807_lineage"]
    assert v807_lineage["operational_retro"]["experiments_completed"] == 3
    assert (
        v807_lineage["operational_retro"]["sha256"]
        == "sha256:fa421b7c8d1c82bf5b95d67621f12f4327d9157a75a2e2ef7940d4667c3bb5bb"
    )
    assert (
        v807_lineage["queue"]["sha256"]
        == "sha256:6dbce6f97477e7b66470aa8c753b690b39bc8e7727046d52a3c0c8205fc15b5d"
    )
    assert (
        v807_lineage["design"]["sha256"]
        == "sha256:42c54d7f274d3128a380635d3c44247628267845f33c6d7a89b3656b5bb605c9"
    )
    assert (
        v807_lineage["contract_inputs"]["sha256"]
        == "sha256:c4680bac9e86cb61fd5321ff87ecb4b8e52fe72962a2ce539a24d3799a1ef923"
    )
    assert (
        v807_lineage["capstone_inputs"]["sha256"]
        == "sha256:cc24afeaf85509818d8303aa59873de9daa0edd12e547a4c88855327fde7cb8d"
    )
    v808_lineage = value["preserved_v808_lineage"]
    assert v808_lineage["operational_retro"]["experiments_completed"] == 3
    assert (
        v808_lineage["operational_retro"]["sha256"]
        == "sha256:de80a7e2af1bc842a5833db2c45b8696196c0fafdbd330383ce379dad90bf6eb"
    )
    assert (
        v808_lineage["queue"]["sha256"]
        == "sha256:69697164402553b57cc2e346539411855139450f2fd90b5d0872adcc651652c8"
    )
    assert (
        v808_lineage["design"]["sha256"]
        == "sha256:6d008777752dce0233542b6e46ec1a2e87c05e964aa207cb9aaa91a9e99270f4"
    )
    assert (
        v808_lineage["contract_inputs"]["sha256"]
        == "sha256:cf6e082dcfe2cb09244d88543f47dec9b1757c3f60f4ae92f2e52567ab7c2451"
    )
    assert (
        v808_lineage["capstone_inputs"]["sha256"]
        == "sha256:4d35a03f91adf75fd01f00f344cfe3fbbcaef69eee9bc480ea0909a3c993cd0e"
    )
    v809_lineage = value["preserved_v809_lineage"]
    assert v809_lineage["operational_retro"]["experiments_completed"] == 5
    assert (
        v809_lineage["operational_retro"]["sha256"]
        == "sha256:654a3fc2b3cfd1bbbadd8a98655ce7365a587c881cb362c53c593b41d7f49592"
    )
    assert (
        v809_lineage["queue"]["sha256"]
        == "sha256:117fbae08c664c9eafeac7102aa4821a2dd119ad5a7e207f44c191102ca01af7"
    )
    assert (
        v809_lineage["design"]["sha256"]
        == "sha256:3e465c21320495432b8109571fc9d80ed810d2b38feb2465a7bf0a5748bc0726"
    )
    assert (
        v809_lineage["contract_inputs"]["sha256"]
        == "sha256:4659aa7d479f2b9cb68e7e6063826e0bf1f4cddc9632e9986223890d9568d783"
    )
    assert (
        v809_lineage["capstone_inputs"]["sha256"]
        == "sha256:191bafb620f92d8b53c9705e078bd1132c697d8a0c7d315e4666bfc60bfcfe27"
    )
    v810_lineage = value["preserved_v810_lineage"]
    assert v810_lineage["operational_retro"]["experiments_completed"] == 4
    assert (
        v810_lineage["operational_retro"]["sha256"]
        == "sha256:2bb9ec820898df699b5c192ae33ff5640c15e7d09353da17fb1fbb650632d3e4"
    )
    assert (
        v810_lineage["queue"]["sha256"]
        == "sha256:708a4a32723ddbf3931805a66c35478f6480efc5ed01a1c5cc6cb3be2c1c6e71"
    )
    assert (
        v810_lineage["design"]["sha256"]
        == "sha256:2d1cfe7d2d9e39c39625234a87467e78fa68e031acbf8de1e28a43625f084f6e"
    )
    assert (
        v810_lineage["contract_inputs"]["sha256"]
        == "sha256:c6a7bb3d91850d47a920da19654fd1b979bb34931618eebeffc750b6410dfd1d"
    )
    assert (
        v810_lineage["capstone_inputs"]["sha256"]
        == "sha256:40858c2c93bc3e5142464bd863ebcd036f5dfc0709c8df6c3cf8610588e68042"
    )
    v810_rows = value["preserved_v810_outcomes"]
    assert len(v810_rows) == 14
    assert v810_rows[0]["experiment_id"] == 9563 and v810_rows[0]["verdict_class"] == "positive"
    assert (
        v810_rows[1]["experiment_id"] == 9564
        and v810_rows[1]["readiness"]["union_remediation_ready_score"] == 0
    )
    assert v810_rows[2]["experiment_id"] == 9565 and v810_rows[2]["scheduler_alternative"]["sha256"]
    assert (
        v810_rows[3]["experiment_id"] == 9566
        and v810_rows[3]["readiness"]["victris_v11_ready_score"] == 1
    )
    assert (
        v810_rows[13]["experiment_id"] == 9576
        and v810_rows[13]["readiness"]["reconciliation_ready_score"] == 1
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
    assert (
        v809_rows[3]["experiment_id"] == 9552
        and v809_rows[3]["readiness"]["victris_v10_ready_score"] == 1
    )
    assert v809_rows[4]["experiment_id"] == 9553 and v809_rows[4]["scheduler_alternative"]["sha256"]
    assert (
        v809_rows[13]["experiment_id"] == 9562
        and v809_rows[13]["readiness"]["reconciliation_ready_score"] == 1
    )
    v808_rows = value["preserved_v808_outcomes"]
    assert len(v808_rows) == 14
    assert v808_rows[0]["experiment_id"] == 9535 and v808_rows[0]["verdict_class"] == "disqualified"
    assert v808_rows[1]["experiment_id"] == 9536 and v808_rows[1]["scheduler_alternative"]["sha256"]
    assert (
        v808_rows[3]["experiment_id"] == 9538
        and v808_rows[3]["readiness"]["victris_v9_ready_score"] == 1
    )
    assert (
        v808_rows[13]["experiment_id"] == 9548
        and v808_rows[13]["readiness"]["reconciliation_ready_score"] == 1
    )
    v807_rows = value["preserved_v807_outcomes"]
    assert len(v807_rows) == 14
    assert v807_rows[0]["experiment_id"] == 9521 and v807_rows[0]["verdict_class"] == "disqualified"
    assert v807_rows[1]["experiment_id"] == 9522 and v807_rows[1]["scheduler_alternative"]["sha256"]
    assert (
        v807_rows[3]["experiment_id"] == 9524
        and v807_rows[3]["readiness"]["victris_v8_ready_score"] == 1
    )
    assert (
        v807_rows[13]["experiment_id"] == 9534
        and v807_rows[13]["readiness"]["reconciliation_ready_score"] == 1
    )
    v806_rows = value["preserved_v806_outcomes"]
    assert len(v806_rows) == 14
    assert v806_rows[0]["experiment_id"] == 9507 and v806_rows[0]["verdict_class"] == "disqualified"
    assert v806_rows[1]["experiment_id"] == 9508 and v806_rows[1]["scheduler_alternative"]["sha256"]
    assert (
        v806_rows[3]["experiment_id"] == 9510
        and v806_rows[3]["readiness"]["victris_v7_ready_score"] == 1
    )
    assert (
        v806_rows[13]["experiment_id"] == 9520
        and v806_rows[13]["readiness"]["reconciliation_ready_score"] == 1
    )
    v805_rows = value["preserved_v805_outcomes"]
    assert len(v805_rows) == 14
    assert v805_rows[0]["experiment_id"] == 9493 and v805_rows[0]["verdict_class"] == "disqualified"
    assert v805_rows[1]["experiment_id"] == 9494 and v805_rows[1]["scheduler_alternative"]["sha256"]
    assert (
        v805_rows[3]["experiment_id"] == 9496
        and v805_rows[3]["readiness"]["victris_cfr_search_ready_score"] == 1
    )
    assert (
        v805_rows[13]["experiment_id"] == 9506
        and v805_rows[13]["readiness"]["reconciliation_ready_score"] == 1
    )
    v790_rows = value["preserved_v790_outcomes"]
    assert len(v790_rows) == 14
    assert v790_rows[0]["experiment_id"] == 9283 and v790_rows[0]["verdict_class"] == "disqualified"
    assert (
        v790_rows[3]["experiment_id"] == 9286
        and v790_rows[3]["readiness"]["victris_selfplay_ready_score"] == 1
    )
    assert (
        v790_rows[13]["experiment_id"] == 9296
        and v790_rows[13]["readiness"]["reconciliation_ready_score"] == 1
    )
    v791_rows = value["preserved_v791_outcomes"]
    assert len(v791_rows) == 14
    assert (
        v791_rows[0]["experiment_id"] == 9297
        and v791_rows[0]["readiness"]["contract_ready_score"] == 0
    )
    assert v791_rows[1]["experiment_id"] == 9298 and v791_rows[1]["scheduler_alternative"]["sha256"]
    assert (
        v791_rows[3]["experiment_id"] == 9300
        and v791_rows[3]["readiness"]["victris_conformal_belief_ready_score"] == 1
    )
    assert sum(r["primary_status"] == "missing_field" for r in v791_rows) == 5
    v792_rows = value["preserved_v792_outcomes"]
    assert len(v792_rows) == 14
    assert (
        v792_rows[0]["experiment_id"] == 9311
        and v792_rows[0]["readiness"]["replay_authority_ready_score"] == 1
    )
    assert v792_rows[0]["readiness"]["contract_ready_score"] == 0
    assert v792_rows[1]["experiment_id"] == 9312 and v792_rows[1]["scheduler_alternative"]["sha256"]
    assert (
        v792_rows[3]["experiment_id"] == 9314
        and v792_rows[3]["readiness"]["victris_td_calibration_ready_score"] == 1
    )
    assert sum(r["primary_status"] == "missing_field" for r in v792_rows) == 10
    v793_rows = value["preserved_v793_outcomes"]
    assert len(v793_rows) == 14
    assert (
        v793_rows[0]["experiment_id"] == 9325
        and v793_rows[0]["readiness"]["contract_ready_score"] == 1
    )
    assert v793_rows[0]["readiness"]["replay_authority_ready_score"] == 1
    assert (
        v793_rows[1]["experiment_id"] == 9326
        and v793_rows[1]["readiness"]["shard_remediation_ready_score"] == 0
    )
    assert v793_rows[2]["experiment_id"] == 9327 and v793_rows[2]["scheduler_alternative"]["sha256"]
    assert (
        v793_rows[3]["experiment_id"] == 9328
        and v793_rows[3]["scheduler_honest_verdict"] == "skipped_pretests_failing"
    )
    assert (
        v793_rows[13]["experiment_id"] == 9338
        and v793_rows[13]["scheduler_honest_verdict"] == "skipped_pretests_failing"
    )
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
    assert victris["arena_sim_installed"] is False and victris["heldout_matches_played"] == 0
    assert len(victris["archive_versions"]) == 12
    assert len(victris["alternating_regret_rows"]) == 12
    assert len(victris["bounded_convex_rows"]) == 64
    assert len(victris["pcp_nuisance_cost_rows"]) == 4
    assert len(victris["acr_routing_rows"]) == 4
    assert len(victris["conformal_elo_rows"]) == 12
    assert len(victris["tick_latency_rows"]) == 12
    assert len(victris["cfr_convergence_rows"]) == 6
    assert len(victris["opponent_shift_rows"]) >= 3
    assert len(victris["replay_audit_rows"]) == 11
    assert len(victris["regime_comparison_rows"]) == 9
    assert value["replay_authority_summary"]["status"] == "disqualified"
    assert value["replay_authority_summary"]["replay_authority_ready_score"] == 0
    assert value["replay_authority_summary"]["contract_ready_score"] == 0
    assert value["replay_authority_summary"]["source_ready_score"] == 0
    assert value["replay_authority_summary"]["static_methods_ready_score"] == 0
    assert value["replay_authority_summary"]["online_methods_ready_score"] == 0
    assert len(value["replay_authority_summary"]["consumer_shard_rows"]) == 41
    assert value["replay_authority_summary"]["v810_replay_authority_ready_score"] == 1
    assert value["replay_authority_summary"]["v810_contract_ready_score"] == 1
    assert value["replay_authority_summary"]["v809_replay_authority_ready_score"] == 1
    assert value["replay_authority_summary"]["v809_contract_ready_score"] == 1
    assert value["replay_authority_summary"]["v808_replay_authority_ready_score"] == 0
    assert value["replay_authority_summary"]["v808_contract_ready_score"] == 0
    assert value["replay_authority_summary"]["v807_replay_authority_ready_score"] == 0
    assert value["replay_authority_summary"]["v807_contract_ready_score"] == 0
    assert value["replay_authority_summary"]["v806_replay_authority_ready_score"] == 0
    assert value["replay_authority_summary"]["v806_contract_ready_score"] == 0
    assert value["replay_authority_summary"]["v805_replay_authority_ready_score"] == 0
    assert value["replay_authority_summary"]["v805_contract_ready_score"] == 0
    assert value["replay_authority_summary"]["v793_replay_authority_ready_score"] == 1
    assert value["replay_authority_summary"]["v793_contract_ready_score"] == 1
    assert value["replay_authority_summary"]["v792_replay_authority_ready_score"] == 1
    assert value["replay_authority_summary"]["v792_contract_ready_score"] == 0
    assert value["replay_authority_summary"]["v791_replay_authority_ready_score"] == 0
    assert value["replay_authority_summary"]["v791_contract_ready_score"] == 0
    assert value["replay_authority_summary"]["v790_replay_authority_ready_score"] == 0
    assert value["replay_authority_summary"]["v790_contract_ready_score"] == 0
    assert value["replay_authority_summary"]["v789_replay_authority_ready_score"] == 1
    assert value["replay_authority_summary"]["v789_contract_ready_score"] == 1
    assert value["validation_remediation_summary"]["status"] == "blocked"
    assert (
        value["validation_remediation_summary"]["union_remediation_ready_score"] == "missing_field"
    )
    assert value["validation_remediation_summary"]["v810_union_remediation_ready_score"] == 0
    assert value["validation_remediation_summary"]["v810_four_union_defect_controls"] is True
    assert value["validation_remediation_summary"]["v810_remediated_shards_passed"] == 4
    assert value["validation_remediation_summary"]["v810_remediated_shard_count"] == 7
    assert value["validation_remediation_summary"]["v809_shard_remediation_ready_score"] == 1
    assert value["validation_remediation_summary"]["v809_four_residuals_remediated"] is True
    assert value["validation_remediation_summary"]["v809_remediated_shards_passed"] == 18
    assert value["validation_remediation_summary"]["v793_shard_remediation_ready_score"] == 0
    assert value["validation_remediation_summary"]["v793_five_defect_controls"] is True
    assert value["validation_remediation_summary"]["v793_remediated_shards_passed"] == 12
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
    assert value["MODEL_SPECS"] == [] and value["random_seed"] == 811590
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
        r["task_id"] == "exp9579-forward-qualification"
        and r["prior_task_id"] == "exp9537-forward-qualification"
        for r in retired
    )
    assert any(
        r["task_id"] == "exp9582-logits-a" and r["prior_task_id"] == "exp9568-logits-a"
        for r in retired
    )
    assert any(
        r["task_id"] == "exp9585-logit-admission"
        and r["prior_task_id"] == "exp9571-logit-admission"
        for r in retired
    )
    assert not any(
        r["task_id"]
        in {
            "exp9577-contract",
            "exp9578-union-remediation",
            "exp9580-victris-optimal-alt-regret",
            "exp9590-capstone",
        }
        for r in retired
    )
    assert all(not r["hypothesis_retired"] and not r["manifest_mutated"] for r in retired)
    assert all(r["prior_reference"]["sha256"] for r in retired)


def test_missing_and_owned_failure(work, tmp_path):
    """REQ-REPORT-9590-V811 (REQ-REPORT-9520-V811): external absence blocks; affected failures disqualify."""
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
    """REQ-REPORT-9590-V811 (REQ-REPORT-9520-V811): boolean, zero and the two missing states differ."""
    gate = dict(upstream=e.TASKS[0], artifact_field="ready", op="==", value=1)
    assert e.edge(gate, {})["observed"] == "missing_file"
    entry = dict(value={}, reference={})
    assert e.edge(gate, {e.TASKS[0]: entry})["observed"] == "missing_field"
    entry["value"]["ready"] = 0
    assert e.edge(gate, {e.TASKS[0]: entry})["observed"] == 0
    assert not e.check(tmp_path, "ready", 1, True, "strict")["passed"]


def test_import_projection(tmp_path):
    """SCENARIO-REPORT-9590-V811-CONTROLS (SCENARIO-REPORT-9520-V811-CONTROLS): full bytes retain authority without duplicate metadata."""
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
    """SCENARIO-REPORT-9590-V811-CONTROLS (SCENARIO-REPORT-9520-V811-CONTROLS): rehashing cannot bless invented outcomes."""
    path = tmp_path / "candidate.json"
    value = m.build(work)
    atomic_json(path, value)
    report = m.replay(path)
    assert report["passed"], report
    oversize = tmp_path / "oversize.json"
    oversize.write_bytes(b" " * m.MAX_PRIMARY_BYTES)
    assert not m.replay(oversize)["passed"]
    retained = Path(work["snapshots"]["results/experiment_9578_union_remediation.json"]["path"])
    original = retained.read_bytes()
    try:
        retained.write_bytes(original + b" ")
        assert not m.replay(path)["passed"]
    finally:
        retained.write_bytes(original)
    for sidecar_name in ["cost_rows_sidecar", "preserved_v810_retirement_sidecar"]:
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
    """REQ-REPORT-9590-V811 (REQ-REPORT-9520-V811): E2E-018/021 run outside checkout without PYTHONPATH."""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    argv = [sys.executable, "-u", str(m.ROOT / m.CLI)]
    if env.get("COVERAGE_RCFILE"):
        argv[1:2] = ["-m", "coverage", "run"]

    def call(*args):
        print("[test9590] child_before", args, flush=True)
        result = subprocess.run(
            [*argv, *args], cwd=tmp_path, env=env, capture_output=True, timeout=180
        )
        print("[test9590] child_after", result.returncode, flush=True)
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
    """REQ-REPORT-9590-V811 (REQ-REPORT-9520-V811): orchestration retains validation and shared deadlines."""
    work = dict(started_ns=time.monotonic_ns(), checks=[], validation_scope_manifest={})
    monkeypatch.setattr(m, "collect", lambda raw, *_: dict(work, raw=str(raw)))
    monkeypatch.setattr(
        m,
        "build",
        lambda current: dict(
            experiment_id=9590,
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
    monkeypatch.setenv("CARNOT_V811_CAPSTONE_DEADLINE", "0")
    monkeypatch.setattr(m, "_main", lambda _: m.runner.child("expired", [], tmp_path))
    with pytest.raises(ValueError, match="shared_deadline"):
        m.main([])
