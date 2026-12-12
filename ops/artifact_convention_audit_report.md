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

## experiment_10110_v851_ragtruth_qa_logits_c.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Cannot be determined because the JSON artifact is truncated inside `current_work_receipt.current_invocation_events` before any verdict, summary, or experimental results appear.

## WHAT IS MISSING
The remainder of the JSON document following the cut-off entry `"call_id": "210"` (`"run_id": "`) inside `"current_work_receipt"."current_invocation_events"`, including whatever verdict, gate status, headline metrics, or per-unit result rows follow alphabetically after `"current_work_receipt"`. Only `"MODEL_SPECS"`, `"blocker"` (`null`), `"checkpoint_resume_max_abs_diff"` (`0.0`), `"concurrent_model_count"` (`1`), and the partial `"current_work_receipt"` (`"MODEL_SPECS"` and `"current_invocation_events"`) are present.

## THE CHECK A READER CANNOT DO
What headline claim or verdict does this artifact make, and if it is comparative, do per-unit rows exist in the truncated portion of the JSON to verify it?

## experiment_10111_v851_ragtruth_qa_admission.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This is a dataset-admission and frozen-logit verification receipt (`honest_verdict`: `complete_positive_v851_ragtruth_qa_admission`) recording that 600 RAGTruth QA items were admitted with zero missing/duplicate/NaN/Inf entries, zero label access, 0.0 cold-recomputation error across 60 sampled pairs, and all milestone checks passing, while making no comparative claim.

## WHAT IS MISSING
nothing (checked present fields: `honest_verdict`, `methodology`, `admitted_item_count`, `missing_item_count`, `duplicate_item_id_count`, `duplicate_source_id_count`, `nan_count`, `inf_count`, `label_access_count`, `evaluator_vault_opened`, `evaluator_vault_unopened`, `cold_recompute_pair_count`, `cold_recompute_max_abs_diff`, `cold_recompute_max_abs_error`, `gate_check_summary`, `health_run`, `config_shift_feature_summary`, `critical_token_feature_summary`, `admitted_dataset_reference`, `online_view_reference`, and `per_unit_rows`; although the pasted JSON excerpt is truncated mid-`per_unit_rows`, the visible fields already establish that this is a non-blocked admission receipt making no comparative claim).

## THE CHECK A READER CANNOT DO
none

## experiment_10112_v851_ragtruth_qa_prospective_energy.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The headline claim cannot be read because the JSON artifact is truncated mid-array inside `compcrc_calibration_summary.acl_localized_transfer.targets["0.2"].accepts` before any verdict, gate summary, or evaluation results appear.

## WHAT IS MISSING
The entire remainder of the JSON after the truncation point is missing. Only four alphabetically ordered top-level keys appear in the excerpt: `MODEL_SPECS`, `access_audit` (recording `TRAIN240`, `parameters_frozen`, and `CAL180`), `code_references`, and an incomplete `compcrc_calibration_summary` (whose `acl_localized_transfer` block finishes `targets["0.1"]`—with `certified: false`, `candidate_grid`, `stages`, `accepts`, `item_accepts`, `span_accepts`—and then cuts off mid-list in `targets["0.2"].accepts`). Because of the truncation, all top-level fields alphabetically after `compcrc_calibration_summary` are absent, including any headline `verdict` or status field, `gate_check_summary`, evaluation or comparative metric summaries, and per-item scores, labels, or outcome rows.

## THE CHECK A READER CANNOT DO
From this truncated excerpt, a reader cannot determine what headline verdict or comparative claim the experiment made—or whether the omitted remainder of the artifact provides per-unit evaluation rows or a blocking gate diagnostic to verify it.

## experiment_10113_v851_ragtruth_qa_shifted_self_learning.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This artifact records an honest null (`honest_verdict: "null_prospective_online_predictions_sealed_test180_unopened"`): prospective online residual-head predictions on the delayed-feedback `STREAM240` blocks were sealed prior to feedback while `TEST180` efficacy remained unopened and unmeasured, and all milestone gates passed.

## WHAT IS MISSING
nothing — checked `honest_verdict`, `methodology`, `evaluator_vault_opened`, `evaluator_vault_unopened`, `gate_check_summary`, `health_run`, `crash_recovery_receipts`, `ca_ocrc_shadow_summary`, `compcrc_shadow_summary`, `online_seal_reference`, `online_predictions_reference`, `online_heads_reference`, and `per_unit_rows` (which records per-item, per-arm, per-block `brier`, `p_error`, `decision`, and `released_label` values, though the provided excerpt is truncated mid-array).

## THE CHECK A READER CANNOT DO
none

## experiment_10114_v851_ragtruth_qa_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline verdict (`honest_verdict: "null"`) claims that on the sealed TEST180 audit no primary treatment arm beat the `probability_length_rich` control with positive joint intervals and Holm rejection, while a secondary comparison in `eighteen_source_transfer_summary.runtime_group_contrasts` claims runtime group `C2` beat `C0` on AUROC and Brier (`result: "win"`, `holm_reject: true`).

## WHAT IS MISSING
1. The rest of the JSON file after the mid-key truncation `"brie` inside the 6th element of `paired_bootstrap_contrasts`, which cuts off the remaining contrasts (out of `multiplicity.family_size: 108`) and every top-level key alphabetically after `paired_bootstrap_contrasts`—including any primary contrast table, static/primary arm metrics (metrics for `probability_length_rich`, `combined_rich`, `localized_contrastive_energy`, `cgm_semantic_energy`, `cgm_prob_control`, `touckan_energy`, and `kan_tsl_energy` do not appear in the visible slice), or inline `rows` fields (despite `final_artifact_checks` reporting `row_lint` passed).
2. Inline per-question TEST180 unit rows and ground-truth labels (`sampling_unit: "independent TEST180 question"`, N=180): while `eighteen_source_transfer_summary.zero_shot_heads` provides the 19 per-source summaries behind `runtime_group_metrics` and `online_arm_metrics` provides 8 aggregate arm summaries, the per-question unit records and opened labels are only referenced externally via `compact_sidecar_references` (`units`, `bootstrap`, `conformal`, `span`) and `opened_labels_reference`, which are not present in this artifact text.

## THE CHECK A READER CANNOT DO
Because the artifact is truncated mid-array inside `paired_bootstrap_contrasts` and offloads per-question records to the unread `compact_sidecar_references.units` sidecar, a reader cannot verify whether the missing tail contains the full primary-gate contrasts and per-unit/per-arm rows backing `honest_verdict: "null"`, nor inspect the 180 per-question scores to check whether the visible null/loss contrasts against `probability_length_rich` (all of which show `control_accepted_count: 0` and `treatment_accepted_count: 0`) reflect genuine paired differences rather than degenerate or uninformative predictions.

## experiment_10115_v851_nineteen_benchmark_regime_synthesis.evidence.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be read because the JSON is truncated mid-object inside the first top-level key (`certification`), where every visible panel explicitly sets `"affects_gate": false` and `"descriptive_only": true`.

## WHAT IS MISSING
The provided text contains only an incomplete `"certification"` array with `"benchmark": "general"`, `"benchmark": "dialogue"`, and a partial `"benchmark": "qa"`. Inside those entries, `"methods"` (`bb_crc`, `bcea`, `caelum`, `cfc_pac`, `ctrc`, `ecrc`, `fst_cp`, `scrc_i`) and `"panels"` (`"crc_feasibility_phase_2606_29054"` with `"cells"`, `"certification_claimed": false`, and `"methodology"`, plus `"scrc_test300_summary_2512_12844"` with `"arms"` and `"target_certificate_claimed": false`) are all marked `"affects_gate": false` and `"descriptive_only": true`. The JSON cuts off abruptly inside `certification[2].panels.scrc_test300_summary_2512_12844.arms.kan_tsl_energy["0.4"]` right after `"risk_violation": false,`. Missing because of truncation are: the remainder of the `"qa"` `arms` (including `sealed_cal150`, `sealed_threshold`, and remaining arms after `kan_tsl_energy`), any further benchmarks, and every top-level key following `"certification"` (the JSON keys are alphabetically sorted)—specifically the headline claim/verdict, gate status and `gate_check_summary` (or equivalent diagnostic fields implied by `"affects_gate": false`), and the primary comparison metrics or per-unit rows backing any gate decision.

## THE CHECK A READER CANNOT DO
Did the experiment's actual gate or headline claim pass, fail, or block—and is that verdict backed by per-unit rows or explicit blocker diagnostics rather than aggregates alone?

## experiment_10115_v851_nineteen_benchmark_regime_synthesis.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be determined because the JSON is truncated mid-object inside `combined_rich_meta_summary` before any top-level verdict, gate result, or synthesis conclusion appears (the visible portion only shows descriptive cost/parity summaries in `c2_vs_c3_cost_integration_summary`, a positive DerSimonian-Laird pooled contrast for `cgm_semantic_energy` vs `cgm_prob_control` across 8 of 19 benchmarks in `cgm_meta_summary`, and an incomplete list of benchmark contrasts in `combined_rich_meta_summary`).

## WHAT IS MISSING
The artifact is cut off mid-entry at `combined_rich_meta_summary.cells` (`"benchmark": "ragtruth"`, `"brier"`, `"holm_family_size": 94,`), leaving only alphabetically early top-level keys (`MODEL_SPECS`, `aggregation_only`, `authenticated_audit_references`, `authenticated_causal_and_cost_references`, `authenticated_summary_sidecar_references`, `authenticated_synthesis_references`, `benchmark_count`, `c2_vs_c3_cost_integration_summary`, `cgm_meta_summary`, and the truncated `combined_rich_meta_summary`). Missing fields needed to audit the artifact are:
- All top-level fields alphabetically after `combined_rich_meta_summary`, including any headline claim, `verdict` / `verdict_class`, `gate_check_summary` (needed to tell whether the run was blocked and, if so, whether a diagnostic reason was recorded), and any regime-level or per-benchmark summary tables.
- The remainder of `combined_rich_meta_summary`, including the rest of `ragtruth`, the `ragtruth_summary` and `ragtruth_qa` cells, `missing_benchmarks`, and `pooled`.
- Per-arm raw metric values (separate treatment and control AUROC/Brier scores) in the visible `cgm_meta_summary.cells` and `combined_rich_meta_summary.cells`, which record only paired contrast differences (`point`, `ci95`, `result`) and cannot by themselves show whether a control arm was degenerate or at a floor/ceiling (it is unknown whether raw per-arm rows appear later in the truncated portion).

## THE CHECK A READER CANNOT DO
What is the artifact's actual headline verdict or gate status (positive, null, or blocked—and if blocked, which check and value caused it), and does the unseen remainder of the JSON back any headline comparative claim with per-unit/per-arm rows rather than aggregate-only numbers?

## experiment_10116_v851_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This administrative capstone reconciliation artifact (experiment 10116) makes no comparative scientific claim (`claim_scope`: "Administrative reconciliation only; no scientific success inferred.") and reports a blocked verdict (`honest_verdict`: `blocked_v851_upstream_reconciliation`) because upstream experiment 10107 was disqualified despite all owned capstone gates (`g1`–`g4`) passing.

## WHAT IS MISSING
nothing — the artifact makes no comparative efficacy claim (`claim_scope`, `methodology`, `c2_complete_cost_summary.scientific_success_inferred`, and `nineteen_benchmark_synthesis_summary.verdict_class: "null"`), itemizes every owned check in `gate_check_summary.checks` and per-experiment records in `outcome_rows`, and explicitly records the blocking diagnostic in `gate_check_summary.upstream_blockers` (experiment `10107`, `honest_verdict`: `complete_disqualified_v851_ragtruth_summary_rust_parity`, failing `upstream_blocker.failed_checks[0]` with `name: "row_lint"`, `passed: false`, and `exit_code: 1` on `scripts/verdict_row_consistency_lint.py --strict`).

## THE CHECK A READER CANNOT DO
none
