# Artifact convention audit

Can a stranger CHECK each artifact's claim, or must they trust it? Two conventions:
a comparative claim records PER-UNIT ROWS; a blocked verdict records WHY.

This audit never edits an artifact and never blocks anything. It surfaces; the operator
decides. Verdicts downgraded to CANNOT_DETERMINE by the audit-integrity guard rest on
evidence the reviewer could not have read -- do NOT act on them.

| verdict | count |
|---|---|
| CHECKABLE | 3 |
| CANNOT_DETERMINE | 5 |

## experiment_9801_v828_prospective_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact claims a completed prospective decision audit (`audit_complete_score: 1`) with an honest null result and no independent generalization (`honest_verdict: "complete_null_v828_decision_audit"`, `independent_generalization_score: 0`) based on an authenticated independent-query paired bootstrap (`bootstrap_draws: 10000`, `current_work_receipts.inference_substrate_details.operation: "authenticated_independent_query_paired_bootstrap"`).

## WHAT IS MISSING
The artifact JSON is truncated mid-object inside `length_tertile_slices.medium.online_arm_metrics.frozen_ragtruth_prior` (cutting off right after `"accepted_error": "undefined_no_accepted_items",`), omitting the rest of `length_tertile_slices` (the remainder of `medium` and all of `short`) as well as every top-level key alphabetically after `length_tertile_slices`. What is visible covers only metadata, `gate_check_summary` (all `passed: true`, including `cold_replay`, `verifier_check`, and `row_lint`), `health_run` (`affects_gate: false`), `current_work_receipts`, `deferred_reference_leads`, and two `descriptive_only: true` sections (`crc_feasibility_phase_2606_29054` and part of `length_tertile_slices`). Missing from the provided excerpt are: (1) the primary overall arm metrics and paired-bootstrap comparison results that determine `honest_verdict` and `independent_generalization_score`, and (2) any per-item/per-query rows (scores, ground-truth labels, and accept/abstain/reject decisions for each item in `item_ids`), so a reader cannot even determine whether the un-truncated file contains per-unit rows or only aggregates.

## THE CHECK A READER CANNOT DO
Does the full artifact record per-item predictions, labels, and decisions for the 300 `halueval/general` items—and do those per-unit rows and the primary paired-bootstrap comparisons actually support `honest_verdict: "complete_null_v828_decision_audit"` and `independent_generalization_score: 0`?

## experiment_9802_v828_complete_cost.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact is truncated mid-JSON before any headline verdict or parity result appears, though `claim_scope` declares its scope as "native probability parity and measured service cost only; no TEST efficacy or local external-hardware acceleration claim" alongside `adaptation_cost_ready_score: 1`, `cost_inventory_ready_score: 1`, and two component fractions in `amdahl_ceiling_summary`.

## WHAT IS MISSING
The entire remainder of the alphabetically sorted JSON after `current_work_receipts[0].current_invocation_events` (cut off mid-object at `"call_id": "100"`, `"owner_pid": 876013`), including any headline `verdict`/`status`, `gate_check_summary`, native probability parity metrics and per-item parity rows, and the per-request service-cost rows underlying `amdahl_ceiling_summary` (`measured_fraction` for `frozen_LLM` and `statistics_and_heads`); only `MODEL_SPECS`, `adaptation_cost_ready_score`, `adaptation_guard_overhead` (which does contain per-block `rows` for blocks 0–14), `amdahl_ceiling_summary`, `claim_scope`, `code_references`, `cold_model_load_timings_s`, `concurrent_model_count`, `cost_inventory_ready_score`, and an incomplete `current_work_receipts` array are present.

## THE CHECK A READER CANNOT DO
Did the experiment actually pass or get blocked on its native probability parity and service-cost gates, and are per-unit parity and latency rows recorded to verify those outcomes and the `amdahl_ceiling_summary` component fractions?

## experiment_9803_v828_rust_energy_head_parity.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
The Rust scoring binary achieves float64 parity with Python across `item_count` = 900 items (`honest_verdict` = `"complete_positive_v828_rust_energy_head_parity"`), with `decision_agreement_rate` = 1.0, `max_abs_prob_diff_kan_tsl` = 7.216449660063518e-16, and `max_abs_prob_diff_linear` = 2.7755575615628914e-16 (with `methodology` explicitly disclaiming any efficacy or acceleration claim despite reporting `observed_speedup_ratio`).

## WHAT IS MISSING
nothing (all required fields are present: `honest_verdict`, `methodology`, `item_count`, `decision_agreement_rate`, `max_abs_prob_diff_kan_tsl`, `max_abs_prob_diff_linear`, `gate_check_summary`, and `per_unit_rows`, where each row records `item_id`, `static_role`, and per-arm `kan_tsl_energy` and `localized_contrastive_energy` values for `python_probability`, `rust_probability`, `sealed_probability`, `abs_prob_diff`, `python_decision`, and `rust_decision`; the artifact text in this prompt is truncated partway through `per_unit_rows`, but the artifact schema records the per-unit rows rather than aggregates only).

## THE CHECK A READER CANNOT DO
none (from the schema and recorded fields, a reader can verify per-item Rust vs. Python probability differences and decision agreement across both arms, subject only to viewing the untruncated remainder of `per_unit_rows` beyond the excerpt cutoff).

## experiment_9804_v828_halueval_dialogue_cohort_authority.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This is a non-comparative cohort-authority receipt (`honest_verdict`: `"complete_positive_v828_halueval_dialogue_cohort_authority"`, `dialogue_cohort_authority_ready_score`: `1`, `inference_substrate_class`: `"no_model_load"`, `generated_tokens`: `0`, `evaluator_labels_unopened`: `true`) claiming that a 900-item HaluEval/dialogue cohort was filtered (`eligible_candidate_count`, `excluded_counts`), tokenized without model inference or detector efficacy measurement (`methodology`), recorded in `per_unit_rows`, and passed all 11 checks in `gate_check_summary`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9805_v828_dialogue_logits_a.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Cannot be determined because the JSON artifact is truncated mid-object before any verdict, status, summary, or result fields appear.

## WHAT IS MISSING
The remainder of the JSON document after `"call_id": "206",` is missing due to truncation. The artifact is sorted alphabetically at the top level and only shows `MODEL_SPECS`, `concurrent_model_count`, and an incomplete `current_work_receipts` array containing nested `MODEL_SPECS` and a truncated `current_invocation_events` list (with event fields `call_id`, `monotonic_ns`, `operation`, `owner_pid`, `run_id`, `scope`, `state`, and `transport`). Every top-level field after `current_work_receipts`—where any headline claim, verdict, status, comparative metrics, per-unit rows, or blocker diagnostics (such as `gate_check_summary`) would appear—is cut off.

## THE CHECK A READER CANNOT DO
Does the truncated remainder of this JSON artifact make a comparative claim or report a blocked status, and if so, does it include the per-unit rows or failing-check diagnostics needed to audit it?

## experiment_9806_v828_dialogue_logits_b.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Cannot be determined because the JSON artifact is truncated mid-entry inside `current_work_receipts` before any verdict, claim, or results fields appear.

## WHAT IS MISSING
The entire remainder of the JSON document after `"call_id": "206",` inside `current_work_receipts[0].current_invocation_events` is missing (the file cuts off without closing the event object, array, or root object). The only top-level fields visible are `MODEL_SPECS`, `concurrent_model_count`, and the truncated `current_work_receipts` (containing nested `MODEL_SPECS` and `current_invocation_events` with `call_id`, `monotonic_ns`, `operation`, `owner_pid`, `run_id`, `scope`, `state`, and `transport`). Any subsequent fields—such as a verdict/status field, comparative metrics, per-unit result rows, or a blocker diagnostic like `gate_check_summary`—are absent due to truncation.

## THE CHECK A READER CANNOT DO
Does the untruncated remainder of this artifact assert a comparative claim or blocked verdict, and if so, does it include per-unit rows or a failing gate diagnostic to substantiate it?

## experiment_9807_v828_dialogue_logits_c.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact is truncated mid-JSON inside `current_work_receipts` before any results, verdict, or summary fields appear, so its headline claim cannot be determined.

## WHAT IS MISSING
Only the top-level fields `MODEL_SPECS`, `concurrent_model_count`, and the beginning of `current_work_receipts` (containing `MODEL_SPECS` and `current_invocation_events` entries with `call_id`, `monotonic_ns`, `operation`, `owner_pid`, `run_id`, `scope`, `state`, and `transport`) are present before the file cuts off abruptly inside the `"call_id": "206"` object. The remainder of `current_work_receipts` and every subsequent top-level field (any verdict/status, headline claim, `gate_check_summary` or blocker diagnostic, aggregate metrics, and per-unit result rows) are missing due to truncation.

## THE CHECK A READER CANNOT DO
Does the missing portion of this truncated artifact make a comparative claim or report a blocked verdict, and if so, does it include per-unit metric rows or a blocker diagnostic (`gate_check_summary` / failed check and observed value) needed to verify it?

## experiment_9808_v828_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This synthesis-only capstone artifact claims administrative reconciliation of all 13 v828 milestone slots (`honest_verdict: "complete_positive_v828_reconciliation"`, `reconciliation_ready_score: 1`) while explicitly making no comparative or scientific efficacy claim (`claim_scope`, `current_science_paper_ready: false`, `scientific_success_inferred: false`).

## WHAT IS MISSING
nothing — checked `claim_scope`, `task_classification`, `honest_verdict`, `verdict_class`, `current_science_paper_ready`, `reconciliation_ready_score`, `sample_size_budget`, `preconditions_checked`, `unmet_gates`, `gate_check_summary`, `continuation_decisions`, and the 13 per-slot entries in `per_unit_rows` / `outcome_rows` / `rows` (which record every upstream slot's `experiment_id`, `disposition`, `honest_verdict`, `readiness`, `verdict_class`, and SHA-256 `reference`, preserving upstream nulls in `exp9798` and `exp9801` and marking all upstream summary blocks `current_measurement: false`).

## THE CHECK A READER CANNOT DO
none
