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

## experiment_9985_v842_acl_logits_c.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be determined because the JSON is truncated mid-object before any verdict, outcome, or summary fields appear (only setup metadata, `acl_logits_c_ready_score`, and partial execution receipts are present).

## WHAT IS MISSING
The remainder of the JSON artifact after the truncation inside `"current_work_receipts"` -> `"current_invocation_events"` (cut off at `"call_id": "206"` right after `"monotonic_ns":`). Only the top-level fields `"MODEL_SPECS"`, `"acl_logits_c_ready_score"`, `"concurrent_model_count"`, and the beginning of `"current_work_receipts"` (containing nested `"MODEL_SPECS"` and `"current_invocation_events"` entries with `"call_id"`, `"monotonic_ns"`, `"operation"`, `"owner_pid"`, `"run_id"`, `"scope"`, `"state"`, and `"transport"`) are present. All subsequent top-level fields—including any verdict/headline claim, comparative metrics, per-unit result rows, or blocker diagnostics such as `gate_check_summary`—are missing due to truncation.

## THE CHECK A READER CANNOT DO
Whether this artifact reports a comparative claim backed by per-unit rows, reports a blocked run with a diagnostic reason, or makes no claim at all, because the outcome and evaluation sections of the JSON were truncated before appearing.

## experiment_9986_v842_acl_admission.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This is a non-comparative dataset-admission receipt claiming (`honest_verdict`: `"complete_positive_v842_acl_admission"`, `acl_admission_ready_score`: `1`) that 840 label-free frozen-logit items passed all admission, code, coverage, replay, and recomputation checks with zero NaNs, Infs, label accesses, or recomputation error.

## WHAT IS MISSING
nothing (checked `honest_verdict`, `acl_admission_ready_score`, `admitted_item_count`, `admitted_dataset_reference`, `evaluator_vault_unopened`, `label_access_count`, `generated_tokens`, `inference_substrate_class`, `methodology`, `nan_count`, `inf_count`, `max_abs_recompute_diff`, `gate_check_summary`, `owned_statement_coverage`, `health_run`, and `per_unit_rows`; no comparative claim is made and the task is not blocked, though the pasted JSON excerpt is truncated mid-`per_unit_rows` after `selection_order: 440`)

## THE CHECK A READER CANNOT DO
none

## experiment_9987_v842_acl_prospective_energy.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The visible portion claims `honest_verdict` `"complete_positive_v842_acl_prospective_static"` and `acl_static_predictions_ready_score` `1` across 22 arms and the calibration lanes in `calibration_lane_inventory`, while the rest of the artifact—including any comparative metrics, results tables, or summary claims—is truncated mid-JSON.

## WHAT IS MISSING
The artifact is truncated mid-array inside `multialpha_monotonicity_summary.arms.cgm_semantic_energy.accepted_counts`, leaving only 1 of the 22 arms (`cgm_prob_control`) complete and cutting off the other 21 arms as well as every top-level key alphabetically after `multialpha_monotonicity_summary`. Present fields (`MODEL_SPECS`, `access_audit`, `acl_static_predictions_ready_score`, `arm_count`, `cal240_touched_before_pure_cert`, `calibration_lane_inventory`, `code_references`, `fitted_heads_reference`, `full_prediction_reference`, `gate_check_summary`, `health_run`, `honest_verdict`, `localization_audit_reference`, `methodology`, and the start of `multialpha_monotonicity_summary`) show passing engineering/lint gates and item ID lists, but omit all actual evaluation outputs for the lanes listed in `calibration_lane_inventory` (`lane_a`, `lane_b1`, `lane_b2`, `lane_b3`) and any per-arm, per-lane, or per-item metric rows that would appear later in the key-sorted JSON (as well as the contents of external files referenced by `full_prediction_reference`, `localization_audit_reference`, and `fitted_heads_reference`).

## THE CHECK A READER CANNOT DO
Did the complete artifact make comparative claims across the 22 arms and calibration lanes in `calibration_lane_inventory`—and if so, did the truncated second half of the JSON record per-unit/per-arm rows backing `honest_verdict` `"complete_positive_v842_acl_prospective_static"` or only aggregate numbers?

## experiment_9988_v842_acl_shifted_self_learning.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact claims a complete null outcome for experiment 9988's six-arm shifted self-learning evaluation (`honest_verdict: "complete_null_v842_acl_shifted_learning"`), alongside passing crash-recovery and gate checks.

## WHAT IS MISSING
The artifact JSON is truncated mid-array inside `kan_cl_summary.readme.history[0].importance`, cutting off every alphabetically subsequent top-level key where the primary six-arm evaluation metrics, arm-by-arm comparisons, and per-block or per-unit rows supporting `honest_verdict` would live. The fields that ARE present—`MODEL_SPECS`, `acl_online_predictions_ready_score`, `corrupted_feedback_ocp_shadow_summary` (`non_interfering: true`), `counterfactual_ipw_ocp_shadow_summary` (`non_interfering: true`), `e2e020_exit73_resume_max_abs_diff`, `exit73_recovery_summary` (whose `subphase_timings_s` show `block_0_six_arm_fit` through `block_9_six_arm_fit`), `gate_check_summary` (including `verifier_check` and `row_lint`), `health_run`, `honest_verdict`, `inference_substrate`, `inference_substrate_class`, and the partial `kan_cl_summary`—contain only shadow diagnostics, recovery/lint receipts, and the verdict label, not the primary six-arm results or their per-unit rows.

## THE CHECK A READER CANNOT DO
A reader cannot check whether the six arms evaluated across blocks 0–9 actually produced a null result on each block/unit—or even determine whether the full artifact records per-unit rows (`CHECKABLE`) versus only aggregate summaries (`AGGREGATE_ONLY`)—because the results section is truncated.

## experiment_9989_v842_acl_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Experiment 9989 reports a headline verdict of `complete_null_v842_acl_decision_audit` (`independent_generalization_score: 0`) on a one-shot TEST300 confirmatory joint AUROC/Brier audit, while also reporting a secondary `"win"` in `cgm_secondary_contrast` (`cgm_semantic_energy` over `cgm_prob_control`) and diagnostic losses/nulls in `length_tertile_breakdown`, `official_split_diagnostic`, and `online_bootstrap_contrasts`.

## WHAT IS MISSING
The alphabetically sorted JSON artifact is truncated mid-value inside `online_bootstrap_contrasts` (`"sampling_unit": "independent TE`), cutting off every top-level key after `online_bootstrap_contrasts`. Looking at the fields that ARE present (`honest_verdict`, `acl_audit_complete_score`, `independent_generalization_score`, `methodology`, `cgm_secondary_contrast`, `length_tertile_breakdown`, `official_split_diagnostic`, `multialpha_monotonicity_test300`, `online_arm_metrics`, `online_bootstrap_contrasts`, `gate_check_summary`, and `final_artifact_checks`), only aggregate arm metrics and auxiliary/diagnostic contrasts are visible; both the confirmatory primary TEST300 contrast/arm metrics (which would appear under keys after `o`, such as `primary_*` or `static_*`) and any per-unit rows giving per-context scores, predictions, decisions, and error labels for the 300 `independent TEST300 context` items (or 840 `sealed_all840` items) under keys such as `per_item_*`, `predictions`, `records`, `rows`, or `samples` are absent from the provided text. Because the remainder of the file is truncated, it is impossible to tell whether the artifact omits per-unit rows (`AGGREGATE_ONLY`) or includes them after the truncation cutoff (`CHECKABLE`).

## THE CHECK A READER CANNOT DO
Does the full artifact record the confirmatory primary TEST300 contrast and per-context scores/labels for all 300 TEST300 units so a reader can recompute AUROC, Brier, and bootstrap CIs for `honest_verdict` and `cgm_secondary_contrast` (and check for outliers or degenerate controls), or does the artifact stop at aggregate summaries?

## experiment_9990_v842_acl_complete_cost.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Cannot be determined because the JSON artifact is truncated mid-string inside `adaptation_guard_overhead.guard_tracks.v836_shadows_summary.methodology`, cutting off all remaining keys before any headline claim, verdict, or experiment results appear.

## WHAT IS MISSING
The remainder of the truncated JSON object after `adaptation_guard_overhead.guard_tracks.v836_shadows_summary.methodology` (which ends abruptly at `"Descr`). Only the alphabetically earliest top-level fields are present: `MODEL_SPECS`, `adaptation_cost_ready_score`, and the partial `adaptation_guard_overhead` object (containing `complete_clock_s`, `completed_blocks`, `component_clocks_s` with `HG_CRC_CSA_ConfigShift`, `corrupted_feedback_OCP`, `durable_learning_KAN_CL`, and `preparation`, plus `guard_tracks` entries `corrupted_feedback_ocp` and `v825_shadows_summary` through the truncated `v836_shadows_summary`). All subsequent top-level fields—such as any headline verdict/status, `gate_check_summary`, comparative results for `durable_learning_KAN_CL` or `HG_CRC_CSA_ConfigShift`, and any per-unit rows—are missing due to truncation.

## THE CHECK A READER CANNOT DO
Whether the omitted portion of this artifact makes a comparative claim (and backs it with per-unit rows rather than aggregates only) or reports a blocked/gated verdict (and records the failing check and observed value).

## experiment_9991_v842_acl_rust_parity.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
The artifact claims positive deployment parity (`honest_verdict: "complete_positive_v842_acl_rust_parity"`, `acl_rust_parity_ready_score: 1`) between independent Python and pure-Rust float64 replays across 840 ACL items, 22 frozen item heads, and 3 token heads (`decision_agreement_rate: 1.0`, `max_abs_prob_diff_all_heads: 7.771561172376096e-16`), alongside a descriptive 3.004x batch speedup (`descriptive_batch_speedup_x`), while explicitly disclaiming efficacy or target-domain certification.

## WHAT IS MISSING
nothing (checked `parity_breakdown`, which reports worst-case `max_abs_prob_diff`, `max_abs_dscp_pvalue_diff`, `item_count`, and `decision_agreement_rate: 1.0` for every one of the 22 `item_heads` across all 3 `splits`—`CAL240`, `TEST300`, `TRAIN300`—and `max_abs_diff` and `decision_agreement_rate: 1.0` for all 3 `token_heads`, along with `python_batch_ms`, `rust_batch_ms`, `rows`, `per_unit_rows`, and `gate_check_summary`)

## THE CHECK A READER CANNOT DO
none

## experiment_9992_v842_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This is an administrative reconciliation receipt artifact (`honest_verdict`: `"complete_positive_v842_reconciliation"`, `claim_scope`: `"Administrative reconciliation only; no scientific success inferred."`) making no comparative scientific claim and reporting only that 13 upstream V842 slots were authenticated, all 14 milestone slots were reconciled with nulls and disqualifications preserved, and its own code/validation checks passed.

## WHAT IS MISSING
nothing (inspected `claim_scope`, `honest_verdict`, `methodology`, `current_science_paper_ready`, `current_work_receipts`, `outcome_rows` covering all 14 individual slots 9979–9992, `per_unit_rows`, `gate_check_summary`, `owned_statement_coverage`, `health_run`, and the upstream `*_summary` blocks marked `current_measurement: false`).

## THE CHECK A READER CANNOT DO
none
