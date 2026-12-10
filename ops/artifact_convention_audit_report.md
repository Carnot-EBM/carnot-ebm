# Artifact convention audit

Can a stranger CHECK each artifact's claim, or must they trust it? Two conventions:
a comparative claim records PER-UNIT ROWS; a blocked verdict records WHY.

This audit never edits an artifact and never blocks anything. It surfaces; the operator
decides. Verdicts downgraded to CANNOT_DETERMINE by the audit-integrity guard rest on
evidence the reviewer could not have read -- do NOT act on them.

| verdict | count |
|---|---|
| CHECKABLE | 3 |
| AGGREGATE_ONLY | 1 |
| CANNOT_DETERMINE | 4 |

## experiment_10039_v846_codeagent_admission.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This is a label-free data-admission receipt claiming that 510 code-agent items (`item_count: 510`) were cleanly admitted (`honest_verdict: "complete_positive_v846_codeagent_admission"`, `codeagent_admission_ready_score: 1`) with zero NaNs/Infs, zero recompute drift, unopened labels, and all engineering/verification gates passing, while explicitly making no comparative efficacy or perturbation claim.

## WHAT IS MISSING
nothing (verified `honest_verdict`, `codeagent_admission_ready_score`, `methodology`, `MODEL_SPECS`, `inference_substrate_class`, `generated_tokens`, `label_access_count`, `evaluator_vault_opened`, `evaluator_vault_unopened`, `item_count`, `nan_count`, `inf_count`, `max_abs_recompute_diff`, `cold_recompute_max_abs_diff`, `gate_check_summary`, `health_run`, `config_shift_feature_summary`, `admitted_features_reference`, `admitted_token_traces_reference`, and `per_unit_rows`; although the input JSON is truncated near the end of `per_unit_rows`, the artifact is a non-blocked admission receipt with no comparative claim).

## THE CHECK A READER CANNOT DO
none

## experiment_10040_v846_codeagent_prospective_energy.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be determined because the JSON is truncated mid-value inside `ecrc_calibration_summary.acl_touckan_transfer.grid[0]` before any verdict, gate result, or evaluation summary fields appear.

## WHAT IS MISSING
The visible prefix contains only the alphabetically ordered top-level fields `MODEL_SPECS`, `access_audit`, `cal150_touched_before_pure_cert`, `code_references`, `codeagent_static_predictions_ready_score`, `duration_s`, and an incomplete `ecrc_calibration_summary` (showing `acl_localized_transfer` and cutting off inside `acl_touckan_transfer.grid[0]` at `"hoeffding_upper": 0`). Everything after that point is missing: the rest of `ecrc_calibration_summary`, the headline verdict or claim field, any `gate_check_summary` or blocker diagnostics, any comparative results across models/arms/transfers, and any per-item/per-unit prediction or outcome rows for the `label_item_ids` / `span_item_ids` listed in `access_audit`.

## THE CHECK A READER CANNOT DO
A reader cannot determine what headline claim or verdict the experiment actually reached (comparative pass, null result, or blocked gate), nor whether the truncated remainder of the artifact includes per-unit evaluation rows or a `gate_check_summary` sufficient to audit that verdict.

## experiment_10041_v846_codeagent_shifted_self_learning.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be read because the JSON is truncated mid-object inside `ecrc_shadow_summary` before any top-level verdict, gate, or primary experiment result fields appear.

## WHAT IS MISSING
The entire remainder of the JSON after the truncated `"beta": 0.5,` line inside `ecrc_shadow_summary.trace[0].cells` (which references arms `"adaptive_localized_energy_from_readme"` and `"adaptive_localized_energy_from_acl"`). Because the top-level keys are alphabetically ordered, only `"MODEL_SPECS"`, `"block_count"`, `"block_size"`, `"care_dual_bound_shadow_summary"`, `"codeagent_online_predictions_ready_score"`, `"config_shift_shadow_summary"`, `"diagnostic_shadows_summary"`, `"duration_s"`, `"e2e_020_exit73_recovery_max_abs_diff"`, `"e2e_020_exit_code_observed"`, `"e_gai_shadow_summary"`, and the incomplete `"ecrc_shadow_summary"` are visible—all of which are metadata, exit-recovery counters, or explicitly `"non_interfering": true` / `"formal_guarantee_claimed": false` diagnostic shadows—while all top-level keys after `e*` (such as any `gate_check_summary`, `results`, `status`, `verdict`, comparative arm summaries, or per-unit rows) are missing due to truncation.

## THE CHECK A READER CANNOT DO
Whether this artifact makes a comparative claim (and backs it with per-unit rows) or reports a blocked/gated outcome (and records which check failed), since the sections containing the primary outcome and verdict were cut off.

## experiment_10042_v846_codeagent_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The visible portion reports aggregate comparative contrasts—a Brier loss for `combined_rich` vs `probability_length_rich` (`combined_rich_fusion_contrast`), a null contrast for `cgm_semantic_energy` vs `cgm_prob_control` (`cgm_secondary_contrast`), `codeagent_audit_complete_score: 1`, and `ecrc_certified_alpha01_score: 0`—but the overall headline claim or verdict cannot be confirmed because the artifact JSON is truncated mid-string.

## WHAT IS MISSING
The artifact is cut off mid-value inside `ecrc_vs_fst_cp_phase_diagram_test180.arms.cgm_prob_control.hoeffding["0.1"].accepted_error_ci95_nonempty_draws` (`"undefined_no_accepted`). Because the top-level keys present (`MODEL_SPECS`, `authentication_monotonic_timestamp_ns`, `bootstrap_draws`, `cgm_secondary_contrast`, `code_references`, `codeagent_audit_complete_score`, `combined_rich_fusion_contrast`, `duration_s`, `ecrc_certified_alpha01_score`, `ecrc_vs_fst_cp_phase_diagram_test180`) are alphabetically sorted, every key after `e` is absent from the snippet:
- The overall headline verdict, primary contrast, and any blocking/gating diagnostics (e.g., `gate_check_summary`, `primary_*`, `status`, `summary`, `verdict`).
- The rest of `ecrc_vs_fst_cp_phase_diagram_test180.arms` beyond `acl_localized_transfer`, `acl_touckan_transfer`, and part of `cgm_prob_control` (missing the contrasted arms `cgm_semantic_energy`, `combined_rich`, and `probability_length_rich`).
- Per-unit rows for the 180 `independent TEST180 context` units (per-context predictions, outcomes, Brier/AUROC inputs, and acceptance decisions), which are absent from the visible prefix and may or may not exist in the truncated tail (e.g., under keys like `per_context_*`, `predictions`, `rows`, or `test180_*`).

## THE CHECK A READER CANNOT DO
Whether the full artifact actually includes per-unit TEST180 context rows (and what its primary verdict or gate status is), or whether the visible aggregate comparisons—such as the `-0.0091` Brier loss in `combined_rich_fusion_contrast` and the `sample_size: 180` summaries in `ecrc_vs_fst_cp_phase_diagram_test180`—have no underlying per-unit rows to check for outliers, ties, or degenerate arms.

## experiment_10043_v846_codeagent_cost_and_factorial_shift.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be read because the JSON is truncated mid-key inside `current_work_receipts` before any top-level verdict, status, or summary claim fields appear; the visible fields only report zero readiness scores and unmeasured partial summaries (`"measured": false`).

## WHAT IS MISSING
The JSON payload is alphabetically ordered and cuts off mid-field at `"owner_pid` inside `current_work_receipts[0].current_invocation_events`, leaving only `MODEL_SPECS`, `adaptation_cost_ready_score`, `adaptation_guard_overhead`, `amdahl_ceiling_summary`, `causal_factorial_pad_vs_batch_summary`, `causal_factorial_shift_ready_score`, `code_references`, `complete_service_latency_summary`, `completed_cell_live_forwards`, `concurrent_model_count`, `cost_inventory_ready_score`, `cross_process_max_abs_drift`, and a partial `current_work_receipts`. Every top-level field alphabetically after `current_work_receipts` is missing—most critically the artifact's `verdict` / `status` / headline claim, `gate_check_summary` (and any numeric thresholds or observed values behind the visible `"measurement_deadline"`, `"C2 did not complete; no factorial closure claimed"`, and `"reduction_not_completed"` reasons), and any per-unit measurement rows corresponding to `completed_cell_live_forwards: 1000`.

## THE CHECK A READER CANNOT DO
Does the truncated remainder of the artifact report a blocked/gated verdict with diagnostic check values or make a comparative claim backed by per-unit rows for the 1,000 `completed_cell_live_forwards`?

## experiment_10044_v846_codeagent_rust_parity.json

**AGGREGATE_ONLY**

## VERDICT
AGGREGATE_ONLY

## WHAT THE CLAIM IS
An independent zero-unsafe Rust float64 replay achieved complete deployment parity (`honest_verdict`: `"complete_positive_v846_codeagent_rust_parity"`, `codeagent_rust_parity_ready_score`: `1`, `decision_agreement_rate`: `1.0`, and `max_abs_*_diff` at `1e-16` to `1e-15`) with the Python reference across 510 code-agent items, 25 frozen heads, and 3 token/span heads.

## WHAT IS MISSING
Inline per-unit rows with actual Python and Rust output values and decisions are missing: `per_unit_rows` records only an external file pointer (`path`, `row_count: 510`, `sha256`), and `numerical_diagnostics` is likewise only a `path`/`sha256` pointer. While `parity_breakdown` lists all 25 heads (matching `head_count`) across `CAL150`, `TEST180`, and `TRAIN180` (summing to `item_count: 510`), each cell contains only aggregate worst-case differences (`max_abs_prob_diff`, `max_abs_dscp_pvalue_diff`, `max_abs_ecrc_bound_diff`, `max_abs_slice_evalue_diff`, `max_rel_csa_wealth_diff`) with no underlying Python or Rust predictions, value ranges, or distributions. In addition, `decision_agreement_rate` (`1.0`) has no per-unit, per-head, per-split, or per-bank breakdown, denominator, or class/abstention balance, and `max_abs_ebh_span_diff` (`8.881784197001252e-15`) has no breakdown in `parity_breakdown` (note that the JSON is truncated mid-object inside `phase_timings_s`, so any alphabetically later keys cannot be inspected, though `per_unit_rows` and `parity_breakdown` are already fully visible).

## THE CHECK A READER CANNOT DO
Were the Python and Rust probabilities, bounds, and decisions across the 510 items and 25 heads non-degenerate (as opposed to trivial constant predictions or all-identical abstentions/rejections producing `decision_agreement_rate: 1.0`, `max_abs_prob_diff: 0.0` on `qa_localized_transfer`, and `max_rel_csa_wealth_diff: 0.0` on 13 of 25 heads)?

## experiment_10045_fifteen_benchmark_regime_synthesis.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Exp10045 was blocked at `conductor_pre_gate` (`honest_verdict`: `blocked_gate_check_failed`) because 1 of 3 upstream gate checks failed (`exp10043-codeagent-cost-and-factorial-shift.causal_factorial_shift_ready_score` observed `0` when `== 1` was expected).

## WHAT IS MISSING
nothing — all diagnostic fields needed to check the block are present (`status`, `honest_verdict`, `blocked_at_layer`, `blocked_reason`, `gate_check_summary`, `failed_upstream`, `failed_field`, `failed_operator`, `failed_expected`, `failed_observed`, `failed_evidence_path`, `failed_evidence_sha256`, `blocked_diagnostic_contract`, and per-gate rows in `gates_evaluated`).

## THE CHECK A READER CANNOT DO
none

## experiment_10046_v846_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This capstone administrative-reconciliation artifact (experiment 10046) claims no scientific efficacy (`claim_scope`: "Administrative reconciliation only; no scientific success inferred.") and reports a verdict of `blocked_v846_upstream_reconciliation` because required upstream experiment slots are blocked or disqualified.

## WHAT IS MISSING
nothing — the artifact records no comparative efficacy claim, and the blocked verdict is explicitly diagnosed in `identity_issues` and `fifteen_benchmark_synthesis_summary` (experiment 10045: `honest_verdict` = `blocked_missing_producer`, `producer_authenticated` = `false`, `reference.sha256` = `null`, missing identity fields `milestone`, `task_id`, `experiment_id`, `random_seed`, `reproducibility_checksum`, `gate_policy`), in `causal_factorial_and_cost_summary` and `outcome_rows` (experiment 10043: `disposition` = `disqualified`, `honest_verdict` = `blocked_measurement_safety_deadline_incomplete_C2`, `measured_outcome_available` = `false`), and in `gate_check_summary` (all 10 local validation checks passed with `exit_code` = `0`).

## THE CHECK A READER CANNOT DO
none
