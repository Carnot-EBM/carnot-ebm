# Artifact convention audit

Can a stranger CHECK each artifact's claim, or must they trust it? Two conventions:
a comparative claim records PER-UNIT ROWS; a blocked verdict records WHY.

This audit never edits an artifact and never blocks anything. It surfaces; the operator
decides. Verdicts downgraded to CANNOT_DETERMINE by the audit-integrity guard rest on
evidence the reviewer could not have read -- do NOT act on them.

| verdict | count |
|---|---|
| CHECKABLE | 4 |
| CANNOT_DETERMINE | 4 |

## experiment_10095_v850_ragtruth_summary_logits_b.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Cannot be determined because the JSON artifact is truncated mid-stream inside `current_work_receipt.current_invocation_events` before any verdict, summary, or headline claim appears.

## WHAT IS MISSING
The artifact is cut off at `"call_id": "210"` (`"run_id": "1796`), leaving only the alphabetically early top-level fields `MODEL_SPECS`, `atomic_resume_max_abs_diff` (`0.0`), `blocker` (`null`), `concurrent_model_count` (`1`), and an incomplete `current_work_receipt` (with `MODEL_SPECS` and a truncated `current_invocation_events` array). The entire remainder of the JSON object after `current_work_receipt` is missing, including any verdict/status field, headline comparative claim or gate summary, aggregate metrics, and per-unit rows (per game, seed, cell, or condition).

## THE CHECK A READER CANNOT DO
A reader cannot determine what headline claim or verdict this run actually reported—or, if it made a comparative claim, whether per-unit rows exist later in the truncated JSON to verify that the result was not driven by outliers or degenerate conditions.

## experiment_10096_v850_ragtruth_summary_logits_c.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be determined because the JSON is truncated mid-log before any verdict, gate result, or evaluation payload appears.

## WHAT IS MISSING
The remainder of the JSON document after `current_work_receipt.current_invocation_events` (which cuts off mid-value at `"call_id": "210"`, `"run_id": "1796"`). Only the top-level fields `MODEL_SPECS`, `atomic_resume_max_abs_diff`, `blocker`, `concurrent_model_count`, and the beginning of `current_work_receipt` (`MODEL_SPECS` and a partial `current_invocation_events` array) are present; all subsequent top-level fields (such as any `verdict`, `gate_check_summary`, `summary`, `metrics`, `results`, or per-unit rows) are missing due to truncation.

## THE CHECK A READER CANNOT DO
Whether this artifact makes a comparative claim or gate verdict in the truncated portion after `current_work_receipt`, and if so, whether per-unit rows or diagnostics are present to verify it.

## experiment_10097_v850_ragtruth_summary_admission.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
No comparative claim; this is a dataset-admission and frozen-logit verification receipt (`honest_verdict: "complete_positive_v850_ragtruth_summary_admission"`) recording that 510 RAGTruth summary items were admitted cleanly with zero recompute error, zero label accesses, no model evaluation, and all QA checks passing.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_10098_v850_ragtruth_summary_prospective_energy.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact declares `honest_verdict` = `"complete_positive_v850_ragtruth_summary_prospective_static"` for `experiment_id` 10098—describing in `methodology` a prospective static pipeline on `TRAIN180` and `CAL150` (with 10 in-domain heads, 18 transfers, 4 token heads, risk-cut calibration, and a Span-FDR comparison of Betting e-BH, Smoothed-CT, and CiteGuard while leaving `TEST180` unopened)—but is truncated mid-JSON before any results, thresholds, or comparative outputs appear.

## WHAT IS MISSING
The artifact JSON is truncated mid-object at `per_unit_rows[168]` (`"prediction_row": 168,`), cutting off the rest of the alphabetically sorted document. Looking at what IS present—`MODEL_SPECS`, `access_audit`, `code_references`, `conformal_policy_manifest_reference`, `duration_s`, `evaluator_vault_opened`, `evaluator_vault_unopened`, `experiment_id`, `fitted_heads_reference`, `full_prediction_reference`, `gate_check_summary`, `gate_policy`, `generated_tokens`, `health_run`, `honest_verdict`, `in_domain_head_count`, `inference_substrate`, `inference_substrate_class`, `item_arm_count`, `label_access_count`, `label_access_roles`, `methodology`, `milestone`, `owned_statement_coverage`, and the first 168 complete entries of `per_unit_rows` (each containing only `item_id`, `prediction_row`, `primary_action`, `primary_probability`, and `static_role` for `TRAIN180`)—the following are missing:
- All remaining entries of `per_unit_rows` after row 167 (the rest of `TRAIN180` plus any `CAL150` or `TEST180` rows).
- Every top-level field alphabetically following `per_unit_rows` (where any quantitative results, summary tables, `CAL150` risk cuts, Span-FDR comparison metrics, or criteria justifying `"complete_positive_v850_ragtruth_summary_prospective_static"` would appear).
- Any per-unit labels, losses, or per-arm metrics for the 28 item arms (`item_arm_count: 28`) and the Span-FDR methods named in `methodology` (the sidecars `conformal_policy_manifest_reference`, `fitted_heads_reference`, and `full_prediction_reference` are only external file paths and SHA-256 hashes).

## THE CHECK A READER CANNOT DO
Does the omitted tail of the artifact make comparative quantitative claims (such as `CAL150` risk-cut performance, comparisons across the 28 item arms, or Span-FDR comparisons of Betting e-BH, Smoothed-CT, and CiteGuard) without corresponding per-unit rows across splits and arms, or does it contain only non-comparative static receipts and complete per-unit records?

## experiment_10099_v850_ragtruth_summary_shifted_self_learning.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
The artifact reports an honest null prospective-sealing run (`honest_verdict: "null_prospective_online_predictions_sealed_test180_unopened"`) in which all milestone gates in `gate_check_summary` passed, online predictions were sealed before feedback with per-unit `STREAM180` rows recorded in `per_unit_rows`, and `TEST180` remained unopened and unmeasured (`evaluator_vault_unopened: true`).

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_10100_v850_ragtruth_summary_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact reports an `honest_verdict` of `"null"` on the sealed TEST180 RAGTruth summary decision audit, concluding that neither `combined_rich` nor the other tested treatments beat the `probability_length_rich` control under the primary Holm-Bonferroni gate (with several contrasts reported as `"loss"` on AUROC or Brier).

## WHAT IS MISSING
First, the artifact is truncated mid-object inside `paired_bootstrap_contrasts` (ending after `"result": "null",` on the 15th contrast), cutting off the rest of `paired_bootstrap_contrasts` (in a `holm_family_size` of 104) and every top-level key sorted alphabetically after `paired_bootstrap_contrasts`—where inline per-unit rows (e.g., `per_*`, `rows`, `units`) or final verdict/primary-gate fields could appear. Second, no per-question rows (ground-truth labels, per-arm scores/probabilities, or accept/reject/abstain decisions for the 180 `TEST180` items) appear in the visible text: `combined_rich_fusion_summary`, `online_arm_metrics`, and `paired_bootstrap_contrasts` contain only aggregate statistics, while `conformal_certification_summary` and `critical_token_attribution_summary` defer to `detail_reference` sidecars and unit-level data is pointed to via unincluded external paths in `compact_sidecar_references` (`units`, `bootstrap`, `conformal`, `span`) and `opened_labels_reference`.

## THE CHECK A READER CANNOT DO
Whether the full artifact actually includes per-question rows after the truncation point or relies solely on the unincluded `compact_sidecar_references.units` file—and consequently whether the reported `"null"`/`"loss"` AUROC and Brier contrasts and zero-acceptance counts across the 180 TEST180 questions reflect true item-level performance rather than degenerate, identical, or outlier-driven arm predictions.

## experiment_10101_eighteen_benchmark_regime_synthesis.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 10101 was blocked at `conductor_pre_gate` (`status: "blocked"`, `honest_verdict: "blocked_gate_check_failed"`) because 1 of 3 upstream gates in `gates_evaluated` failed—specifically `exp10092-ragtruth-data2txt-c2-complete-cost.c2_complete_cost_ready_score` had `actual=0` instead of `expected=1` (`op: "=="`), with full diagnostics and artifact SHA256 hashes recorded in `gate_check_summary`, `blocked_diagnostic_contract`, and the top-level `failed_*` fields.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_10102_v850_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This administrative reconciliation capstone (`experiment_id` 10102) claims no scientific efficacy (`claim_scope`: "Administrative reconciliation only; no scientific success inferred.") and reports `honest_verdict` = `blocked_v850_upstream_reconciliation` because owned checks (`g1`–`g4`, `gate_check_summary.checks`) passed while two upstream experiments (`10092` and `10101`) failed/blocked with full diagnostics recorded in `gate_check_summary.upstream_blockers` and `gate_check_summary.authentication_issues`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none
