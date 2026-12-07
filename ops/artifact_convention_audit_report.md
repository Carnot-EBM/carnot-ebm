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

## experiment_9905_v836_readme_logits_c.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The headline claim cannot be determined because the JSON artifact is truncated mid-object before any verdict, summary, or result fields appear.

## WHAT IS MISSING
The artifact is cut off abruptly inside `"current_work_receipts"` -> `"current_invocation_events"` at `"call_id": "206"` right after `"run_id": "worker",`, leaving unclosed braces and brackets. Only the top-level fields `"MODEL_SPECS"`, `"concurrent_model_count"`, and the beginning of `"current_work_receipts"` (containing `"MODEL_SPECS"` and `"current_invocation_events"` entries with `"call_id"`, `"monotonic_ns"`, `"operation"`, `"owner_pid"`, `"run_id"`, `"scope"`, `"state"`, and `"transport"`) are present; because keys are alphabetically ordered, the rest of `"current_work_receipts"` and every subsequent top-level field (such as any verdict, status, `"gate_check_summary"`, aggregate metrics, or per-unit result rows) are missing due to truncation.

## THE CHECK A READER CANNOT DO
Does the truncated portion of this artifact contain a comparative claim or a blocked verdict, and if so, does it provide per-unit rows or a `"gate_check_summary"` diagnostic to substantiate it?

## experiment_9906_v836_readme_admission.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This is a dataset-admission and integrity receipt artifact (`honest_verdict: "complete_positive_v836_readme_admission"`) making no comparative or efficacy claim (`methodology` states "Integrity only; no efficacy claim", `model_invoked: false`, `label_access_count: 0`), only reporting that all 10 `gate_check_summary` checks passed and that float64 recomputation across the archived NPY pairs matched within 1e-12 (`max_abs_recompute_diff: 0.0`, `max_abs_token_trace_recompute_diff: 0.0`, supported by `per_unit_rows`).

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9907_v836_readme_prospective_energy.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Undetermined because the JSON artifact is truncated mid-array inside `citeguard_fdr_cal240_summary.arms.combined_rich.pvalues` before any headline claim, comparative evaluation, or verdict section appears.

## WHAT IS MISSING
The remainder of the truncated JSON document is missing. The only top-level fields present (which appear in alphabetical order) are `MODEL_SPECS`, `access_audit`, `arm_count`, `cal240_touched_before_pure_cert`, `cfc_pac_cal240_summary` (where all 16 arms are explicitly marked `"diagnostic_only": true` and `"target_certificate_claimed": false`), and the start of `citeguard_fdr_cal240_summary` (cut off mid-list after a trailing comma inside `arms.combined_rich.pvalues`). Everything alphabetically after `citeguard_fdr_cal240_summary`—including the remaining 15 arms of `citeguard_fdr_cal240_summary.arms`, any headline claim, comparative metrics, `verdict`, `gate_check_summary`, or per-unit result rows—is absent due to truncation.

## THE CHECK A READER CANNOT DO
Whether this 16-arm run made a comparative claim or was blocked/gated, and if so, whether the truncated remainder of the artifact provides per-unit evaluation rows or a `gate_check_summary` diagnostic to verify that outcome.

## experiment_9908_v836_readme_shifted_self_learning.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim or verdict is visible because the JSON artifact is truncated mid-array inside `carried_shadow_summaries` before any results, gate, or verdict fields appear.

## WHAT IS MISSING
The artifact is cut off alphabetically at the letter `c`, showing only `MODEL_SPECS` (empty), `block_acceptance_summary` (60 per-block/per-arm optimizer acceptance records across blocks 0–11), `block_count`, `block_size`, and an incomplete `carried_shadow_summaries` (`v825_shadows`, `v826_shadows`, `v827_shadows`, `v828_shadows`, and `v829_shadows`, which truncates abruptly inside `tracks[1].trace[3].query_item_ids`). Missing from the truncated remainder are the headline claim or verdict field, any `gate_check_summary` (or blocker diagnostic if blocked), and any held-out/evaluation metrics or per-unit rows corresponding to the arms (`adaptive_localized_energy`, `adaptive_scale_bias`, `adaptive_kan_tsl_refit`, `legacy_1d_adaptive_kan_tsl`, `adaptive_probability_length_rich`).

## THE CHECK A READER CANNOT DO
Does this experiment make a comparative claim or report a blocked gate in the truncated remainder of the JSON, and if so, does it supply the per-unit evaluation rows or failing-check diagnostic needed to verify that outcome?

## experiment_9909_v836_readme_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact is truncated mid-JSON before its top-level verdict or primary results appear, though nested metadata in `final_artifact_checks` (`verifier_report.reports[0].honest_verdict`) points to a null outcome (`complete_null_v836_readme_decision_audit`) for an `authenticated_document_paired_bootstrap` comparison against `fair_comparator` `"probability_length_rich"` on `"README grounded answer faithfulness"`.

## WHAT IS MISSING
The alphabetically sorted JSON artifact cuts off mid-string inside `gate_check_summary` (specifically at the `stderr_reference.path` of the `row_lint` entry), omitting every top-level field after `gate_check_summary`. Only `MODEL_SPECS`, `authentication_monotonic_timestamp_ns`, `bootstrap_draws`, `bootstrap_tail`, `category_slices` (`descriptive_only: true`), `code_references`, `concor_grounding_margin_diagnostic` (`diagnostic_only: true`), `crc_feasibility_2606_29054` (`descriptive_only: true`, `affects_gate: false`), `current_work_receipts`, `duration_s`, `experiment_id`, `final_artifact_checks`, `gap_oracle_distinct`, and a truncated `gate_check_summary` are present. Missing from the provided text are: (1) the top-level verdict/claim fields (e.g., `honest_verdict` or `verdict`, seen only indirectly as `"complete_null_v836_readme_decision_audit"` in `final_artifact_checks` vs. `"complete_disqualified_v836_readme_decision_audit"` in `gate_check_summary`), (2) the primary `authenticated_document_paired_bootstrap` comparative metrics and gate evaluation against `gap_oracle_distinct.fair_comparator` (`"probability_length_rich"`), and (3) the primary per-unit rows containing both arms' scores and ground-truth labels (even in the visible `concor_grounding_margin_diagnostic.per_unit`, each entry has only `item_id` and `margin` with no ground-truth error label or probability, so `auroc`, `brier`, `probability_cut_accepted_error`, and `crc_feasibility_2606_29054.cells` `empirical_risk` cannot be recomputed from the visible text).

## THE CHECK A READER CANNOT DO
Did the primary `authenticated_document_paired_bootstrap` comparison against `probability_length_rich` record per-unit scores and ground-truth error labels across all 300 items (and actually produce a null effect consistent with `complete_null_v836_readme_decision_audit`), or did the omitted remainder of the artifact report only aggregate numbers or an unresolved disqualification?

## experiment_9910_v836_readme_complete_cost.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim or verdict can be determined because the JSON artifact is truncated mid-object before any verdict, gate result, or arm-level evaluation fields appear.

## WHAT IS MISSING
The artifact is cut off mid-key (`"diag`) inside `adaptation_guard_overhead.guard_tracks.causal_shadows.v830_shadows_summary.tracks[0].trace[1]`, leaving only the top-level fields `MODEL_SPECS`, `adaptation_cost_ready_score`, and a partial `adaptation_guard_overhead` (containing `complete_clock_s`, `completed_blocks`, `component_clocks_s` referencing `v834`/`v835`/`v836`, and non-interfering diagnostic traces `v825_shadows` through the truncated `v830_shadows_summary`). Missing from the truncated remainder are: any top-level verdict/status or `gate_check_summary` field, any comparative arm/baseline outcome metrics (e.g., adaptive vs. frozen Brier scores referenced by `v827_shadows`/`v828_shadows`), any per-unit/per-item evaluation rows, the rest of `v830_shadows_summary` and the `v834`/`v835`/`v836` guard outputs, and any criteria or breakdown backing `adaptation_cost_ready_score`.

## THE CHECK A READER CANNOT DO
Did this run claim a comparative win (e.g., adaptive beating frozen), a gate pass, or a blocked status—and if so, do the missing per-unit rows or gate diagnostics actually substantiate that outcome?

## experiment_9911_v836_readme_rust_parity.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
The artifact claims that the Rust binary (`contrastive_energy_9911`) achieves complete float64 score and decision parity with the Python implementation across 900 items, 16 static/seven-source item heads, and 3 token heads (`honest_verdict`: `complete_positive_v836_readme_rust_parity`, `decision_agreement_rate`: `1.0`, `max_abs_prob_diff_all_heads`: `1.1657341758564144e-15`, `max_abs_token_score_diff`: `2.220446049250313e-16`), verified by worst-case maxima and unanimous agreement across all 19 heads and all 3 splits (`CAL240`, `TEST300`, `TRAIN360`) in `parity_breakdown` plus a descriptive 1.80x batch speedup (`python_batch_ms` vs `rust_batch_ms`), while explicitly disclaiming any efficacy, exchangeability, target certificate, or theorem claim.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9912_v836_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
The artifact makes an administrative reconciliation receipt claim (`honest_verdict`: `"complete_positive_v836_reconciliation"`) that twelve upstream V836 slots and this capstone slot (experiments 9900–9912) were authenticated and reconciled while preserving all upstream scientific nulls and making no comparative empirical or speed claim (`claim_scope`: `"Administrative reconciliation only; upstream nulls, blocks and missing measurements remain unchanged."`).

## WHAT IS MISSING
nothing (inspected `honest_verdict`, `claim_scope`, `methodology`, `outcome_rows`, `per_unit_rows`, `continuation_decisions`, `gate_check_summary`, `cached_manifest_profile`, `owned_statement_coverage`, and `health_run`; the artifact is not blocked, makes no comparative claim, and supplies per-slot rows with individual dispositions, readiness scores, verdicts, and content-hash references for all 13 slots 9900–9912 alongside all 10 passing gate checks in `gate_check_summary`).

## THE CHECK A READER CANNOT DO
none
