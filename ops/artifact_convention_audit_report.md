# Artifact convention audit

Can a stranger CHECK each artifact's claim, or must they trust it? Two conventions:
a comparative claim records PER-UNIT ROWS; a blocked verdict records WHY.

This audit never edits an artifact and never blocks anything. It surfaces; the operator
decides. Verdicts downgraded to CANNOT_DETERMINE by the audit-integrity guard rest on
evidence the reviewer could not have read -- do NOT act on them.

| verdict | count |
|---|---|
| CHECKABLE | 6 |
| CANNOT_DETERMINE | 2 |

## experiment_10146_v854_musr_admission.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This is a non-comparative numerical-custody admission receipt (`honest_verdict`: `"complete_positive_v854_musr_admission"`, `musr_admission_ready_score`: `1`, `admitted_item_count`: `300`) certifying that 300 MuSR items and their frozen-logit proxy features passed all admission gates without fitting a detector or measuring detection performance (`methodology`, `label_access_count`: `0`, `evaluator_vault_unopened`: `true`).

## WHAT IS MISSING
nothing (inspected `honest_verdict`, `methodology`, `gate_check_summary`, `health_run`, `admitted_item_count`, `musr_admission_ready_score`, `admitted_features_reference`, `label_access_count`, `evaluator_vault_unopened`, `MODEL_SPECS`, and `per_unit_rows`; the artifact is not blocked, makes no comparative claim, records all 10 passing checks in `gate_check_summary`, and includes `per_unit_rows`, though the provided excerpt is truncated mid-array at `selection_order` 153).

## THE CHECK A READER CANNOT DO
none

## experiment_10147_v854_musr_prospective_energy.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's top-level headline claim cannot be read because the JSON is truncated mid-key inside `geoca_calibration_summary` (`"threshold_sou`), though the visible prefix reports `evaluator_vault_opened: false`, `conformal_policy_summary.test_efficacy_measured: false`, `conformal_policy_summary.target_certificate_claimed: false`, and a `gate_check_summary` `verifier_check` entry showing `candidate.json` had `honest_verdict: "complete_disqualified_v854_musr_prospective_static"`.

## WHAT IS MISSING
The provided text contains only top-level keys alphabetically through `g` (`MODEL_SPECS`, `access_audit`, `arm_count`, `code_references`, `conformal_policy_summary`, `cpr_calibration_summary`, `evaluator_vault_opened`, `evaluator_vault_unopened`, `experiment_id`, `fitted_heads_reference`, `gate_check_summary`, `gate_policy`, `generated_tokens`, and a truncated `geoca_calibration_summary`), cutting off everything alphabetically after `geoca_calibration_summary`. Missing are the artifact's own top-level `verdict` / `honest_verdict` / `status` field, any comparative `summary` / `metrics` / `results` fields, any per-unit or per-arm evaluation `rows`, the remaining 11 conformal policy summaries listed in `conformal_policy_summary.policy_names`, the external `fitted_heads.json` file referenced by `fitted_heads_reference` and `conformal_policy_summary.details_reference`, and `duration_s` (which `gate_check_summary`'s `verifier_check` already flags as missing on `candidate.json`).

## THE CHECK A READER CANNOT DO
Does the truncated remainder of this artifact (keys alphabetically after `geoca_calibration_summary`) state a comparative claim across the 31 arms or a final verdict, and if it makes a comparative claim, is that claim supported by per-unit rows rather than aggregate numbers alone?

## experiment_10148_v854_musr_shifted_self_learning.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
From the visible fields (`honest_verdict`, `musr_online_predictions_ready_score`, and `methodology`), the artifact claims an honest-null prospective sealing milestone (`null_prospective_online_predictions_sealed_test90_unopened`) in which spline residuals comparing localized energy priors and matched probability controls were fit on TRAIN120 and prospective online predictions were sealed with TEST90 unopened, but the JSON is truncated before the rest of the artifact is shown.

## WHAT IS MISSING
The artifact is truncated mid-entry at `online_predictions_reference`, cutting off its value and every alphabetically subsequent top-level field (keys `p`–`z`, where `rows`, `results`, `per_*`, `summary`, `seal*`, `train120_*`, and `verdict` would appear). Present fields reviewed are `MODEL_SPECS`, `block_count`, `calibration_label_access_count`, `cop_shadow_summary`, `crash_recovery_receipts`, `delayed_block_count`, `duration_s`, `e2e_020_recovery_exit_code`, `e2e_020_recovery_max_abs_diff`, `evaluator_vault_opened`, `evaluator_vault_unopened`, `exaul_shadow_summary`, `experiment_id`, `gate_check_summary`, `gate_policy`, `generated_tokens`, `geoca_shadow_summary`, `health_run`, `honest_verdict`, `inference_substrate`, `inference_substrate_class`, `kan_cl_citation`, `methodology`, `milestone`, `musr_online_predictions_ready_score`, `ocira_shadow_summary`, and `online_heads_reference`—none of which contain the TRAIN120 prior-versus-matched-control arm metrics/per-unit rows or the completed `online_predictions_reference` and sealing receipt fields.

## THE CHECK A READER CANNOT DO
Does the truncated remainder of the artifact (from `online_predictions_reference` onward) make any comparative claims between localized energy priors and matched probability controls on TRAIN120 without per-unit rows, or actually supply the sealed prediction reference/receipt required to verify `null_prospective_online_predictions_sealed_test90_unopened` and `musr_online_predictions_ready_score: 1`?

## experiment_10149_musr_decision_audit.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 10149 was blocked at the `conductor_pre_gate` layer because 1 of 3 upstream gate checks (`exp10147-musr-prospective-energy.musr_static_predictions_ready_score == 1`) failed with observed value `0`, as documented with full per-gate diagnostics in `gate_check_summary`, `blocked_diagnostic_contract`, and `gates_evaluated`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_10150_musr_c2_complete_cost.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 10150 was blocked at `conductor_pre_gate` (`honest_verdict: "blocked_gate_check_failed"`) because 1 of 4 upstream gates failed: `exp10147-musr-prospective-energy.musr_static_predictions_ready_score` had observed value `0` against expected `== 1`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_10151_musr_rust_parity.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 10151 was blocked at `conductor_pre_gate` (`status: "blocked"`, `honest_verdict: "blocked_gate_check_failed"`) because 1 of 2 upstream gates failed, specifically `exp10147-musr-prospective-energy.musr_static_predictions_ready_score` observing `actual=0` against `expected=1` as recorded in `gate_check_summary`, `blocked_diagnostic_contract`, and `gates_evaluated`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_10153_v854_summ_long_cohort_authority.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This cohort-scaffolding artifact claims (`honest_verdict`: `complete_positive_v854_summ_long_cohort_authority`) that it authenticated, filtered, admitted, and sealed a 600-document HaluEval summarization long-context cohort with zero model inference and no comparative scientific efficacy claim.

## WHAT IS MISSING
nothing — the artifact makes no comparative claim (`forward_passes`: 0, `generated_tokens`: 0, `MODEL_SPECS`: `[]`, `methodology` explicitly states "Measure no scientific efficacy"), is not blocked (all checks in `gate_check_summary` have `passed`: true, and `health_run` has `affects_gate`: false), and includes both cohort summary counts (`eligible_count`, `excluded_counts`, `gt512_fraction`, `max_token_length`, `answer_len_auroc`, `evaluator_vault_unopened`) and `per_unit_rows` (recording `unit_id`, `static_role`, `shard`, `total_tokens_cond`, `total_tokens_uncond`, and `answer_token_count`; the excerpt cuts off mid-array only due to message truncation).

## THE CHECK A READER CANNOT DO
none

## experiment_10154_v854_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This administrative reconciliation artifact (`claim_scope`: "Administrative reconciliation only. No scientific success is inferred.") makes no scientific or comparative claim and reports `honest_verdict`: `"blocked_v854_upstream_reconciliation"` while passing its own validation checks (`g1`–`g4`).

## WHAT IS MISSING
nothing (checked `claim_scope`, `honest_verdict`, `g1`–`g4`, `gate_check_summary.checks`, `gate_check_summary.upstream_blockers`, `health_run`, and `identity_issues`: all 10 owned checks have per-check `exit_code`/`passed` records, and all 5 upstream blockers record concrete diagnostics — `exp10147` via `upstream_blocker.failed_checks` / `verifier_report` flagging `METHODOLOGY_MISSING` for missing `duration_s`, `exp10149`/`exp10150`/`exp10151` via `upstream_blocker.diagnostic` with `gate_check_summary`, `gates_evaluated`, `failed_field`=`"musr_static_predictions_ready_score"`, `failed_observed`=`0`, `failed_expected`=`1`, and `exp10152` via `disposition`=`"missing"` / `honest_verdict`=`"blocked_missing_producer"`).

## THE CHECK A READER CANNOT DO
none
