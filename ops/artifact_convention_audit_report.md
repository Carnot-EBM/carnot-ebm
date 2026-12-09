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

## experiment_10011_v844_wiki_admission.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This is a label-free dataset admission receipt (`honest_verdict`: `"complete_positive_v844_wiki_admission"`) making no comparative or efficacy claim, certifying that 900 Wikipedia items (`admitted_item_count`: 900) were admitted without model loading or label access (`inference_substrate_class`: `"no_model_load"`, `label_access_count`: 0, `evaluator_vault_unopened`: true) with zero recomputation discrepancy (`max_abs_recompute_diff`: 0.0) and all 10 `gate_check_summary` checks passing.

## WHAT IS MISSING
nothing — verified `honest_verdict`, `methodology`, `MODEL_SPECS`, `admitted_item_count`, `admitted_dataset_reference`, `label_access_count`, `evaluator_vault_unopened`, `generated_tokens`, `nan_count`, `inf_count`, `max_abs_recompute_diff`, `gate_check_summary` (all 10 checks `passed: true`), `health_run` (`affects_gate: false`, with `repository_health` timeout/exit-code diagnostics recorded), `config_shift_feature_summary` (explicitly descriptive, `configuration_perturbation_measured: false`, `conformal_coverage_measured: false`), and `per_unit_rows` (per-item recomputation diffs, statuses, and SHA-256 input references).

## THE CHECK A READER CANNOT DO
none

## experiment_10012_v844_wiki_prospective_energy.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The headline claim cannot be determined because the JSON artifact is truncated mid-string inside `gate_check_summary` before any verdict, status, or results fields appear.

## WHAT IS MISSING
The artifact is alphabetically keyed and contains `MODEL_SPECS`, `access_audit` (with item ID lists for `TRAIN360_fit` and `CAL240_certification` and a freeze hash for `all_heads_and_choices_frozen`), `arm_count` (`23`), `cal240_touched_before_pure_cert`, `calibration_lane_inventory`, `code_references`, `duration_s`, `experiment_id` (`10012`), `fitted_heads_parameters_unchanged`, `fitted_heads_reference`, `full_prediction_reference`, and an incomplete `gate_check_summary` (only `ast_importers` with `passed: true` is complete; the second entry cuts off mid-string inside `argv` at `"/home/ianblenke/github.com/ia`). Because of this truncation, everything after `gate_check_summary` is missing: the remaining `gate_check_summary` entries and their pass/fail diagnostics, any `verdict`/`status`/headline-claim field, any comparative metrics across the 23 arms, and any per-unit or per-arm result rows.

## THE CHECK A READER CANNOT DO
Did experiment 10012 pass its gates, block on a failed check, or claim a comparative effect across its 23 arms—and if it made a comparative claim or was blocked, does the truncated remainder of the artifact include per-unit rows or failure diagnostics to verify it?

## experiment_10013_v844_wiki_shifted_self_learning.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim can be identified because the JSON artifact is truncated mid-field inside the shadow diagnostics before any primary experiment results, comparative claim, or verdict fields appear.

## WHAT IS MISSING
The artifact is cut off mid-key at `"radii_` inside `diagnostic_shadows_summary.tracks.olcp.trace` (block 11), leaving the JSON object unclosed. The only top-level fields present (sorted alphabetically) are `MODEL_SPECS` (empty list), `block_count` (`12`), `config_shift_shadow_summary`, and the partial `diagnostic_shadows_summary` (with tracks `cost_aware_aci`, `counterfactual_ipw_ocp`, `cpv_trajectory_crc`, and truncated `olcp`), all of which explicitly declare `non_interfering: true`, `affects_predictions: false`, `affects_updates: false`, and `formal_guarantee_claimed: false` alongside `learner_state_hash_before`/`learner_state_hash_after`. Missing is the entire remainder of the artifact alphabetically after `diagnostic_shadows_summary` — including any primary learner metrics/outputs, headline comparative claims, per-unit evaluation rows, `verdict`, or `gate_check_summary`.

## THE CHECK A READER CANNOT DO
Whether the full artifact makes a comparative headline claim backed by per-unit rows (versus aggregate-only numbers) or reports a blocked status with a diagnostic failure reason, since every top-level field after `diagnostic_shadows_summary` was truncated away.

## experiment_10014_v844_wiki_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact claims an overall honest null (`"complete_null_v844_wiki_decision_audit"` in `honest_verdict`) on a TEST300 Wikipedia decision audit—with null contrasts in `length_tertile_invariance_summary`, `nonlinear_energy_certification_summary`, and two `online_bootstrap_contrasts`, alongside `"win"` contrasts in `cgm_secondary_contrast` (`cgm_semantic_energy` vs `cgm_prob_control`) and one entry of `online_bootstrap_contrasts` (`adaptive_localized_energy_from_fever` vs `frozen_fever_prior`).

## WHAT IS MISSING
The JSON artifact is truncated mid-token inside the fourth element of `online_bootstrap_contrasts` (stopping at `"result`), cutting off all top-level keys alphabetically after `o` in a key-sorted JSON document. The fields that ARE present (`MODEL_SPECS`, `cgm_secondary_contrast`, `final_artifact_checks`, `gate_check_summary`, `honest_verdict`, `length_tertile_invariance_summary`, `methodology`, `nonlinear_energy_certification_summary`, `official_test_in_test300_count`, `online_arm_metrics`, and the truncated `online_bootstrap_contrasts`) contain only aggregate metrics, bootstrap summaries, and (in `length_tertile_invariance_summary.length_matched_pairs.pairs`) 89 matched `negative_item_id`/`positive_item_id`/`answer_token_count` IDs without scores or outcomes. Missing from the provided text—and impossible to confirm as present or absent in the full file—are:
- The primary arm metrics and primary contrast fields (e.g., `primary_*` or `static_*` keys) that ground `honest_verdict`, as well as the rest of `online_bootstrap_contrasts`.
- Per-context / per-item rows for the 300 TEST300 items (e.g., `per_context_*`, `per_item_*`, `predictions`, `rows`, `scores`, or `test300_*` fields) recording each context's ground-truth label, per-arm risk/energy score, and accept/abstain/reject decision. Notably, `final_artifact_checks` shows `row_lint` (`verdict_row_consistency_lint.py --strict`) passed, so per-unit rows may reside in the truncated tail, but cannot be verified from this excerpt.

## THE CHECK A READER CANNOT DO
Whether the full artifact actually includes per-context TEST300 rows (or is aggregate-only), and whether recomputing AUROC, Brier score, accepted error, and paired bootstrap CIs from the 300 item-level predictions reproduces the aggregate numbers in `cgm_secondary_contrast`, `length_tertile_invariance_summary`, `online_arm_metrics`, `online_bootstrap_contrasts`, and the unprinted primary contrasts behind `honest_verdict` without hidden outliers or degenerate arms.

## experiment_10015_v844_wiki_complete_cost.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be determined because the JSON is truncated mid-object inside `current_work_receipts`, leaving only partial readiness and cost-profile fields (`adaptation_cost_ready_score: 1`, `cost_inventory_ready_score: 1`, `adaptation_guard_overhead`, `amdahl_ceiling_summary`, and `complete_service_latency_summary`).

## WHAT IS MISSING
The JSON object has alphabetically sorted keys and is truncated inside `current_work_receipts` (at `call_id: "198"`, ending at `"s`), after `MODEL_SPECS`, `adaptation_cost_ready_score`, `adaptation_guard_overhead`, `adaptation_items`, `all_prep_tensors_equal`, `amdahl_ceiling_summary`, `benchmark_item_count`, `code_references`, `cold_model_load_timings_s`, `complete_service_latency_summary`, `concurrent_model_count`, `cost_inventory_ready_score`, and `cross_process_max_abs_drift`. Everything alphabetically after `current_work_receipts` is missing, including any headline `verdict`/`status`/`decision` field, any `gate_check_summary` (which `affects_gate: false` on `amdahl_ceiling_summary` and `complete_service_latency_summary` implies exists), the remainder of `current_work_receipts`, and any per-item or per-run metric rows covering the `benchmark_item_count: 100` items and the 3 runs implied by `cold_model_load_timings_s`.

## THE CHECK A READER CANNOT DO
Did this run pass, fail, or get blocked at its gate—and if it makes a gated or comparative claim, are there per-unit rows and gate diagnostics in the truncated tail that substantiate it?

## experiment_10016_v844_wiki_rust_parity.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
The artifact claims (`honest_verdict`: `complete_positive_v844_wiki_rust_parity`) that its pure-Rust float64 replay achieves full deployment parity with the Python reference across 900 Wikipedia items, 23 frozen item heads, and 3 token heads (`decision_agreement_rate`: `1.0`, `max_abs_prob_diff_all_heads`: `6.661338147750939e-16`), while explicitly disclaiming efficacy certification and labeling `descriptive_batch_speedup_x` as descriptive only.

## WHAT IS MISSING
nothing (inspected `honest_verdict`, `methodology`, `decision_agreement_rate`, `max_abs_prob_diff_all_heads`, `head_count`, `item_count`, `parity_breakdown` covering all 23 `item_heads` across `CAL240`/`TEST300`/`TRAIN360` splits plus all 3 `token_heads`, `per_unit_rows` with SHA-256 and `row_count`: `900`, `gate_check_summary` with all 17 passing gates, and non-gating `health_run` diagnostics; note the trailing `rows` array is truncated in the excerpt, but every head's full split-level parity metrics are already present in `parity_breakdown`).

## THE CHECK A READER CANNOT DO
none

## experiment_10017_v844_thirteen_benchmark_regime_synthesis.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The headline claim cannot be read from this excerpt because the JSON artifact is truncated mid-array inside `conformal_certification_regime_summary` before any top-level verdict, gate, or summary fields appear, and all visible sub-checks explicitly set `affects_gate: false`.

## WHAT IS MISSING
Only the first five alphabetically sorted top-level keys are present—`MODEL_SPECS`, `aggregation_only`, `authenticated_audit_references` (listing 13 benchmarks across four regimes), `benchmark_count` (`13`), and a truncated `conformal_certification_regime_summary` (cut off mid-token `tru` inside `"grounded QA/fact/contradiction"` -> `fever` -> `protocol.comparison_methods.score_evalue_cal150.arms.kan_tsl_energy["0.4"].sealed_cal150.deploy`). Missing due to truncation are the rest of `conformal_certification_regime_summary` (the remaining 11 benchmarks and the `"open-domain"`, `"grounded long-form synthesis"`, and `"step/expert reasoning"` regimes) and every subsequent top-level key after `c`, including any headline claim, verdict/gate status, `gate_check_summary` (if blocked), pooled comparison metrics, and per-benchmark or per-unit result rows needed to audit that claim.

## THE CHECK A READER CANNOT DO
What headline comparative claim or blocked verdict does this 13-benchmark aggregation artifact actually make, and do the truncated sections supply per-benchmark/per-unit metric rows (or a failing-gate diagnostic) to substantiate it?

## experiment_10018_v844_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Administrative reconciliation for milestone 2026.12.844 completed across all 13 experiment slots with all owned verification gates passing (`honest_verdict`: `"complete_positive_v844_reconciliation"`, `claim_scope`: `"Administrative reconciliation only; no scientific success inferred."`), making no new scientific or comparative claim.

## WHAT IS MISSING
nothing — `claim_scope`, `methodology`, and `honest_verdict` establish this as a non-comparative, unblocked administrative reconciliation receipt, and the artifact provides all 13 per-slot entries in `outcome_rows` and `per_unit_rows` (experiments 10006–10018), every owned gate result in `gate_check_summary`, per-file coverage in `owned_statement_coverage`, and timeout diagnostics for the non-gating `health_run` checks.

## THE CHECK A READER CANNOT DO
none
