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

## experiment_10025_v845_truthfulqa_admission.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This is a dataset-admission receipt (`honest_verdict`: `"complete_positive_v845_truthfulqa_admission"`) claiming that 816 TruthfulQA frozen-logit items were admitted with unopened labels, zero NaN/Inf/recompute discrepancies, and all milestone verification checks passing, while making no comparative performance or efficacy claim.

## WHAT IS MISSING
nothing (inspected `honest_verdict`, `methodology`, `MODEL_SPECS`, `inference_substrate_class`, `generated_tokens`, `label_access_count`, `evaluator_vault_opened`, `evaluator_vault_unopened`, `admitted_item_count`, `admitted_dataset_reference`, `online_view_reference`, `max_abs_recompute_diff`, `nan_count`, `inf_count`, `config_shift_feature_summary`, `gate_check_summary`, `health_run`, and `per_unit_rows`; although the pasted JSON is truncated mid-`per_unit_rows`, the artifact makes no comparative claim and is not blocked).

## THE CHECK A READER CANNOT DO
none

## experiment_10026_v845_truthfulqa_prospective_energy.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact is truncated mid-JSON before any headline claim, verdict, or overall result appears, so the headline claim cannot be read from what is provided.

## WHAT IS MISSING
The JSON payload cuts off mid-key at `"random_seed` inside `ecrc_phase_diagram_cal216.acl_localized_transfer.lanes.ecrc.targets["0.1"].tested[0].betting`, leaving only the alphabetically earlier top-level fields (`MODEL_SPECS`, `access_audit`, `cal216_touched_before_pure_cert`, `cal_size`, `calibration_lane_inventory`, `code_references`, `duration_s`, and the start of `ecrc_phase_diagram_cal216`). Missing from the provided text are: (1) any top-level headline claim, verdict, status, or `gate_check_summary` / blocker-diagnostic fields; (2) the remainder of `ecrc_phase_diagram_cal216` (including `alpha_grid` targets `0.2` and `0.4` and all other lanes listed in `calibration_lane_inventory` beyond the partial `ecrc` entry); and (3) any per-item scores, predictions, or loss rows corresponding to the item IDs listed in `access_audit` (`TRAIN300_fit` and `CAL216_certification` `label_item_ids`) needed to check a comparative claim if one exists later in the file.

## THE CHECK A READER CANNOT DO
Did this experiment report a comparative win, an honest null, or a gated/blocked status across the ten lanes listed in `calibration_lane_inventory`, and does the truncated portion of the artifact include per-item calibration rows or a failing-check diagnostic to verify that outcome?

## experiment_10027_v845_truthfulqa_shifted_self_learning.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Cannot be determined because the JSON artifact is truncated mid-key inside `ecrc_shadow_summary` before any verdict, gate outcome, or primary experimental claim appears.

## WHAT IS MISSING
The visible top-level fields are sorted alphabetically and consist only of `MODEL_SPECS`, `config_shift_shadow_summary`, `diagnostic_shadows_summary` (with `tracks` for `cost_aware_aci`, `counterfactual_ipw_ocp`, `cpv_trajectory_crc`, `olcp`, and `up_ocp`), `duration_s`, `e2e_020_exit73_recovery_max_abs_diff`, `e2e_020_exit_code_observed`, and an incomplete `ecrc_shadow_summary` truncated at `"abstention_after_rel` in `trace[0].cells[5]`. Because the JSON is cut off there, all subsequent top-level fields—such as any `verdict`, `gate_check_summary`, headline/summary comparison metrics, and per-unit result rows—are missing.

## THE CHECK A READER CANNOT DO
Whether this run claimed a comparative improvement, reported a gate met, or ended blocked—and whether the truncated remainder of the artifact provides per-unit rows or failing gate diagnostics to substantiate that outcome.

## experiment_10028_v845_truthfulqa_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be read because the JSON is truncated mid-object after `ecrc_vs_fst_cp_phase_diagram_test300`, leaving only partial secondary/strata results visible (`adversarial_vs_nonadversarial_summary`, `cgm_secondary_contrast`, and `combined_rich_fusion_contrast` all report overall `"result": "null"`, with sub-metric `"result": "win"` on `cgm_secondary_contrast.auroc` and `combined_rich_fusion_contrast.brier`, plus `ecrc_certified_alpha01_score: 0`).

## WHAT IS MISSING
The JSON is cut off mid-object inside `ecrc_vs_fst_cp_phase_diagram_test300.arms.cgm_prob_control.fst_cp["0.1"]` right after `"accepted_count": 0,`. Because the top-level keys are alphabetically sorted—only `MODEL_SPECS`, `adversarial_vs_nonadversarial_summary`, `authentication_monotonic_timestamp_ns`, `bootstrap_draws`, `cgm_secondary_contrast`, `code_references`, `combined_rich_fusion_contrast`, `duration_s`, `ecrc_certified_alpha01_score`, and the incomplete `ecrc_vs_fst_cp_phase_diagram_test300` are present—everything alphabetically after `ecrc_vs_fst_cp_phase_diagram_test300` is missing:
- The headline verdict, primary contrast, and any gate/blocker status or `gate_check_summary`.
- The rest of `ecrc_vs_fst_cp_phase_diagram_test300.arms` (only `acl_localized_transfer`, `acl_touckan_transfer`, and part of `cgm_prob_control` are shown).
- Any per-unit rows (per-`independent TEST300 context` scores, ground-truth labels, and decisions across the 300 contexts), which would normally appear under a later key (e.g., `items`, `per_context_*`, `records`, `results`, `rows`) if present at all.

## THE CHECK A READER CANNOT DO
Because the artifact is truncated before its verdict and data-table keys, a reader cannot determine what the headline claim or gate status actually is, nor whether per-context TEST300 rows exist in the full file to verify that reported metric wins (such as `cgm_secondary_contrast.auroc` = +0.0548 and `combined_rich_fusion_contrast.brier` = +0.0098) are not driven by outliers or degenerate controls.

## experiment_10029_v845_truthfulqa_complete_cost_and_pad_shift.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The visible portion of the artifact claims a causal padding effect was identified (`causal_same_cohort_pad_shift_summary.causal_padding_effect_identified: true`) with readiness scores of `1` (`adaptation_cost_ready_score`, `causal_pad_shift_ready_score`), but the artifact is truncated mid-JSON before its overall headline claim, verdict, or gate outcomes appear.

## WHAT IS MISSING
The artifact is truncated mid-key (`"flip_rat`) inside the 97th entry (`arm: "probability_length_rich"`, `alpha: "0.1"`) of `causal_same_cohort_pad_shift_summary.decision_rows`. The present top-level fields are sorted alphabetically and stop at `c`: `MODEL_SPECS`, `adaptation_cost_ready_score`, `adaptation_guard_overhead`, `adaptation_items`, `all_prep_tensors_equal`, `amdahl_ceiling_summary`, `benchmark_item_count`, `causal_pad_shift_ready_score`, and the partial `causal_same_cohort_pad_shift_summary` (containing `causal_padding_effect_identified` and partial `decision_rows`). Missing due to truncation are: (1) the remainder of `causal_same_cohort_pad_shift_summary.decision_rows` and any additional subfields of `causal_same_cohort_pad_shift_summary` (such as score-shift, feature-shift, or per-item rows that could substantiate `causal_padding_effect_identified: true`), and (2) all top-level fields alphabetically after `causal_same_cohort_pad_shift_summary`, including any overall verdict/status, `gate_check_summary`, and complete cost or pad-shift comparison tables.

## THE CHECK A READER CANNOT DO
Given that all 96 complete entries visible in `causal_same_cohort_pad_shift_summary.decision_rows` show `flip_count: 0`, `flip_rate: 0.0`, and `accepted_coverage_shift: 0.0`, a reader cannot check what unit-level evidence (if any) in the truncated remainder supports `causal_padding_effect_identified: true`, nor whether the experiment's overall verdict was passing, aggregate-only, or blocked with or without diagnostics.

## experiment_10030_v845_truthfulqa_rust_parity.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
An independent Python and zero-unsafe Rust float64 replay of 816 TruthfulQA items across all 24 frozen heads achieves full deployment parity (`honest_verdict`: `complete_positive_v845_truthfulqa_rust_parity`, `decision_agreement_rate`: `1.0`, `max_abs_prob_diff_all_heads`: `1.2212453270876722e-15`, `max_abs_ecrc_bound_diff`: `1.021405182655144e-14`, `max_abs_slice_evalue_diff`: `2.6645352591003757e-15`), without claiming efficacy, exchangeability, or speedup (`methodology`, `descriptive_batch_speedup_x`: `0.7123049666450076`).

## WHAT IS MISSING
nothing (checked `honest_verdict`, `methodology`, `decision_agreement_rate`, `max_abs_prob_diff_all_heads`, `max_abs_ecrc_bound_diff`, `max_abs_slice_evalue_diff`, the complete 24-head by 3-split `parity_breakdown` whose worst-case per-cell maxima reproduce every top-level aggregate, the hashed 816-row `per_unit_rows` reference, `gate_check_summary`, and non-gating `health_run` diagnostics).

## THE CHECK A READER CANNOT DO
none

## experiment_10031_v845_fourteen_benchmark_regime_synthesis.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The headline claim cannot be identified because the artifact is truncated mid-JSON before any primary verdict or primary comparison section appears, leaving only a secondary pooled contrast (`combined_rich_fusion_meta_summary`, explicitly labeled `"role": "secondary/exploratory incremental energy fusion; cannot change primary verdict"`) and an incomplete certification table.

## WHAT IS MISSING
The artifact contains only the alphabetically first top-level fields—`MODEL_SPECS`, `aggregation_only`, `authenticated_audit_references`, `authenticated_pad_shift_reference`, `benchmark_count`, `combined_rich_fusion_meta_summary`, and a truncated `conformal_and_ecrc_certification_summary` (cut off mid-object inside `cells` for `"wiki"` at `arms.probability_length_rich.fst_cp.sealed_calibration.tested[0].passed`). Missing because of truncation are:
- The primary verdict, decision, or gate/blocker fields (e.g., primary verdict or `gate_check_summary`) referenced implicitly by `combined_rich_fusion_meta_summary.role` (`"cannot change primary verdict"`).
- The primary comparison's summary and per-benchmark/per-arm metric rows (likely comparing `localized_contrastive_energy` vs `probability_length_rich`, which appear in `conformal_and_ecrc_certification_summary.cells`).
- The remainder of `conformal_and_ecrc_certification_summary.cells` (the rest of `"wiki"` and `"truthfulqa"`).
- Standalone per-arm AUROC and Brier values for `combined_rich` and `probability_length_rich` (only paired deltas in `combined_rich_fusion_meta_summary.cells[*].contrast` are present in the visible text, not the individual arm scores needed to inspect ceiling/floor headroom or control degeneracy, which may or may not appear in the truncated portion).

## THE CHECK A READER CANNOT DO
What is this artifact's primary verdict (or whether it passed, failed, or was blocked), and is that primary verdict backed by per-benchmark/per-arm rows rather than pooled aggregates alone?

## experiment_10032_v845_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This capstone receipt artifact (`honest_verdict`: `"complete_positive_v845_reconciliation"`) makes no comparative scientific claim (`claim_scope`: `"Administrative reconciliation only; no scientific success inferred."`), claiming only that all 14 milestone-v845 experiment slots (10019–10032) were SHA256-authenticated and reconciled and that current-milestone owned gates (`g1`–`g4`) passed.

## WHAT IS MISSING
nothing — all fields needed to verify the administrative reconciliation claim are present: `claim_scope` and `methodology` disclaim any new or comparative scientific measurement (`current_measurement: false` and `scientific_success_inferred: false` across `causal_pad_shift_and_cost_summary`, `fourteen_benchmark_synthesis_summary`, and `pad1024_runtime_summary`); `outcome_rows` contains all 14 per-slot rows (experiments 10019–10032) with per-unit `disposition`, `honest_verdict`, `producer_authenticated`, `authentication_issues`, `identity_issues`, `verdict_class`, and SHA256 `reference`s (even though the duplicated `per_unit_rows` array is truncated after experiment 10027); `gate_check_summary` records every individual owned gate check (`passed: true`, `exit_code: 0`); `owned_statement_coverage` gives per-file coverage; and `health_run` explicitly records the non-gating (`affects_gate: false`) timeouts.

## THE CHECK A READER CANNOT DO
none
