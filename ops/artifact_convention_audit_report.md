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

## experiment_10082_v849_ragtruth_data2txt_logits_c.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Cannot determine the artifact's headline claim because the JSON is truncated mid-object before any verdict, summary, or evaluation fields appear.

## WHAT IS MISSING
The artifact is cut off mid-string inside `current_work_receipt.current_invocation_events` (at `"call_id": "210"`, `"run_id": "`), omitting every top-level key alphabetically after `current_work_receipt`. The only top-level fields present are `MODEL_SPECS`, `blocker` (`null`), `checkpoint_resume_max_abs_diff` (`0.0`), `concurrent_model_count` (`1`), and the incomplete `current_work_receipt` (containing its nested `MODEL_SPECS` and truncated `current_invocation_events`). Missing are all outcome and evidence fields needed to audit the run: any verdict/status or headline claim fields, gate or comparison results (such as `gate_check_summary` or arm metrics), and any per-unit/per-seed/per-condition result rows.

## THE CHECK A READER CANNOT DO
Did this run make a comparative or gate-met claim in the truncated remainder of the artifact, and if so, are per-unit metric rows recorded to verify that the result was not driven by an outlier or a degenerate control?

## experiment_10083_v849_ragtruth_data2txt_admission.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
No comparative claim; this is a label-free dataset-admission and QA receipt artifact (`honest_verdict`: `complete_positive_v849_ragtruth_data2txt_admission`) recording that 600 RAGTruth data2txt items were admitted with zero label accesses (`label_access_count`: 0, `evaluator_vault_unopened`: true, `missing_item_count`: 0, `max_abs_recompute_diff`: 0.0) and passed all 10 checks in `gate_check_summary`.

## WHAT IS MISSING
nothing (inspected `honest_verdict`, `methodology`, `label_access_count`, `admitted_item_count`, `max_abs_recompute_diff`, `config_shift_feature_summary`, `gate_check_summary`, `health_run`, `owned_statement_coverage`, and `per_unit_rows`; although the excerpt is truncated mid-JSON inside `per_unit_rows` after `selection_order` 470, the artifact makes no comparative claim and is not blocked).

## THE CHECK A READER CANNOT DO
none

## experiment_10084_v849_ragtruth_data2txt_prospective_energy.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact declares `honest_verdict` = `"complete_positive_v849_ragtruth_data2txt_prospective_static"` while noting in `methodology` that `TEST180` efficacy is unmeasured and referencing `TRAIN240` fitting, `CAL180` risk cuts, and Span-FDR comparisons across Betting e-BH, Smoothed-CT, and discrete CiteGuard, but the JSON is truncated before any results or summary claims appear.

## WHAT IS MISSING
The artifact cuts off mid-field inside `per_unit_rows` at `prediction_row` 157 (`"item_id": "ragtruth:8042"`, `"primary_probability":`), leaving the JSON incomplete. While top-level fields up through `per_unit_rows` are present (`access_audit`, `code_references`, `evaluator_vault_opened`, `evaluator_vault_unopened`, `fitted_heads_reference`, `full_prediction_reference`, `gate_check_summary`, `head_count`, `health_run`, `honest_verdict`, `in_domain_head_count`, `label_access_count`, `label_access_roles`, `methodology`, `owned_statement_coverage`), the following are missing:
- The rest of `per_unit_rows` (rows 157 onward, covering the remainder of `TRAIN240` plus any `CAL180` or `TEST180` rows).
- All top-level fields alphabetically after `per_unit_rows` (e.g., any `results`, `summary`, `span_fdr`, `tables`, `thresholds`, or verdict-criteria fields) that state what quantitative or comparative checks justified `"complete_positive_v849_ragtruth_data2txt_prospective_static"`.
- Within the visible `per_unit_rows` objects (which contain only `item_id`, `prediction_row`, `primary_action`, `primary_probability`, and `static_role`), there are no ground-truth labels, per-head scores for the 27 heads, or per-unit outputs for the Span-FDR comparators (which may be in the truncated tail or only in the external `full_prediction_reference` / `fitted_heads_reference` sidecars).

## THE CHECK A READER CANNOT DO
Does the truncated remainder of the artifact make a comparative or gate-met claim (for example, comparing the 27 heads or comparing Betting e-BH, Smoothed-CT, and discrete CiteGuard on `TRAIN240`/`CAL180`) to justify `honest_verdict: "complete_positive_v849_ragtruth_data2txt_prospective_static"`, and if so, are per-unit comparator metrics recorded or only aggregate numbers?

## experiment_10085_v849_ragtruth_data2txt_shifted_self_learning.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This is an honest null prospective-sealing artifact (`honest_verdict`: `"null_prospective_online_predictions_sealed_test180_unopened"`) claiming that online STREAM240 predictions were generated, scored, and sealed while `TEST180` remained unopened and unmeasured (`evaluator_vault_unopened`: `true`), with all current-milestone gate checks passing and no comparative efficacy claim made.

## WHAT IS MISSING
nothing — inspected `honest_verdict`, `methodology`, `evaluator_vault_opened`, `evaluator_vault_unopened`, `gate_check_summary` (all 12 checks `passed: true`, including `verifier_check` and `row_lint`), `health_run` (`affects_gate: false`, with `repository_health` timeout documented), `crash_recovery_receipts`, `e2e_020_recovery_max_abs_diff`, `csa_eprocess_shadow_summary`, and `per_unit_rows` (which records per-item `arm`, `block`, `brier`, `decision`, `item_id`, `p_error`, `released_label`, and `role`; the pasted text is truncated mid-array inside `per_unit_rows`, but both the honest null verdict and granular per-unit rows are already present).

## THE CHECK A READER CANNOT DO
none

## experiment_10086_v849_ragtruth_data2txt_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact reports an overall `"null"` headline verdict (`honest_verdict`) on the sealed TEST180 audit—where `localized_contrastive_energy` fails to beat `probability_length_rich`—while also reporting a secondary `"win"` for `combined_rich` over `probability_length_rich` on AUROC (+0.0220) and Brier (+0.0165) in `combined_rich_fusion_summary` (`holm_reject: false`).

## WHAT IS MISSING
First, the artifact JSON is truncated mid-object inside `paired_bootstrap_contrasts` (stopping right after `"holm_family_size": 94,` on the 16th entry), cutting off the remainder of `paired_bootstrap_contrasts` and every top-level key alphabetically after it—since all keys are sorted alphabetically (`MODEL_SPECS` through `paired_bootstrap_contrasts`), any `per_unit_*`, `primary_*`, `rows`, `sealed_arm_metrics`, `unit_rows`, or `units` fields are unseen. Second, the visible portion contains only aggregate summaries (`online_arm_metrics`, `combined_rich_fusion_summary`, and the first 15+ entries of `paired_bootstrap_contrasts`, with no individual arm metrics for `probability_length_rich`, `localized_contrastive_energy`, or `combined_rich` in `online_arm_metrics`) and no per-question rows for the 180 TEST180 items; `compact_sidecar_references.units` (along with `compact_sidecar_references.bootstrap`, `conformal`, `span`, and `opened_labels_reference`) gives only external file paths and SHA-256 hashes, not the underlying data. Because the file is truncated before keys `p`–`z` (and `compact_sidecar_references.bootstrap` coexists with inline `paired_bootstrap_contrasts`), a reader cannot determine whether per-unit rows exist in the truncated remainder of the artifact or were omitted entirely in favor of the unincluded `units` sidecar.

## THE CHECK A READER CANNOT DO
Whether the primary null (`localized_contrastive_energy` vs `probability_length_rich`) and the secondary `combined_rich` win (+0.0220 AUROC, +0.0165 Brier) reflect broad per-question behavior across the 180 TEST180 questions rather than a few outlier items or degenerate/identical predictions on most questions—and whether per-question rows are even recorded in the truncated remainder of the artifact.

## experiment_10087_v849_seventeen_benchmark_regime_synthesis.evidence.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be read because the JSON is truncated mid-object inside its first top-level key (`certification`), and all visible panels explicitly declare `"affects_gate": false` and `"descriptive_only": true`.

## WHAT IS MISSING
The artifact contains only the opening `"certification"` array (`"benchmark": "general"`, `"dialogue"`, and part of `"qa"`), with `"methods"` and `"panels"` (`"crc_feasibility_phase_2606_29054"` and `"scrc_test300_summary_2512_12844"`, marked `"affects_gate": false`, `"descriptive_only": true`, `"certification_claimed": false` / `"target_certificate_claimed": false`), and cuts off mid-object inside `certification[2].panels.scrc_test300_summary_2512_12844.arms.kan_tsl_energy["0.4"]` immediately after `"risk_violation": false,`. Missing due to truncation are the rest of `"arms"` and panel metadata for `"qa"`, any remaining benchmarks, and every top-level field sorted after `"certification"`—specifically the headline verdict/status, the gate decision and any `gate_check_summary` (which `"affects_gate": false` implies exists elsewhere in the artifact), the primary comparative metrics, and any per-unit rows needed to audit them.

## THE CHECK A READER CANNOT DO
Whether this run made a comparative claim or was blocked at a gate—and whether that omitted verdict is supported by per-unit rows or failure diagnostics—cannot be determined because the artifact cuts off before any top-level verdict, gate, or primary-results fields appear.

## experiment_10087_v849_seventeen_benchmark_regime_synthesis.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's overall headline claim and verdict are cut off by truncation, while the visible prefix claims a pooled AUROC (+0.0138) and Brier (+0.00746) improvement for `combined_rich` over `probability_length_rich` across 15 of 17 benchmarks (`combined_rich_fusion_meta_summary.pooled`), zero-diff C2 runtime parity (`c2_parity_summary.passed: true`), and a same-cohort causal padding effect (`causal_same_cohort_exp10029.causal_padding_effect_identified: true`, alongside top-level `causal_padding_effect_identified: false`).

## WHAT IS MISSING
The JSON is truncated mid-object inside `cross_runtime_c0_c2_c3_summary.causal_same_cohort_exp10029.decision_rows` (stopping after `"arm": "fever_localized_transfer"`, `"flip_count": 0`, `"flip_rate": 0.0,`). Because top-level keys are alphabetically sorted—only `MODEL_SPECS`, `aggregation_only`, `authenticated_audit_references`, `authenticated_causal_and_cost_references`, `authenticated_summary_sidecar_references`, `authenticated_v848_reference`, `benchmark_count`, `combined_rich_fusion_meta_summary`, and part of `cross_runtime_c0_c2_c3_summary` are present—everything alphabetically after `cross_runtime_c0_c2_c3_summary` is missing: the overall verdict/status, any `gate_check_summary` or headline synthesis claims, the remaining `decision_rows` and any score-shift rows supporting `causal_same_cohort_exp10029.causal_padding_effect_identified: true`, and any per-arm absolute AUROC/Brier metrics (since `combined_rich_fusion_meta_summary.cells` records per-benchmark paired `contrast` deltas and CIs, not separate control and treatment scores).

## THE CHECK A READER CANNOT DO
Because the artifact is truncated before its top-level verdict, gate checks, remaining `decision_rows`, and post-`c*` summary sections appear, a reader cannot check what the artifact's actual headline verdict is—or verify whether that verdict is blocked without a diagnostic, relies on aggregate-only claims elsewhere in the file, or has non-degenerate evidence supporting `causal_same_cohort_exp10029.causal_padding_effect_identified: true` (where every visible row in `decision_rows` has `flip_count: 0` and `0.0` coverage).

## experiment_10088_v849_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This capstone receipt claims administrative reconciliation and readiness for milestone 2026.12.849 (`honest_verdict: "complete_positive_v849_reconciliation"`, `g1`–`g4: true`, `paper_ready: true`) while explicitly making no comparative scientific claim (`claim_scope: "Administrative reconciliation only; no scientific success inferred."`).

## WHAT IS MISSING
nothing — all fourteen reconciled experiment rows (10075–10088) with authentication, identity, disposition, and checksum fields are present in `outcome_rows`; all ten owned validation checks are recorded with exit codes and status in `gate_check_summary.checks`; per-file statement coverage is in `owned_statement_coverage.files`; non-gating suite timeouts are documented in `health_run`; and although the pasted artifact truncates partway through `per_unit_rows`, those rows duplicate `outcome_rows` and nothing required to check the headline claim is absent.

## THE CHECK A READER CANNOT DO
none
