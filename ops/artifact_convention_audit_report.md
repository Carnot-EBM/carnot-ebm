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

## experiment_10068_v848_ai2science_admission.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This is a dataset-admission receipt claiming that 900 AI2 Science items passed label-free frozen-logit admission and verification checks (`honest_verdict`: `"complete_positive_v848_ai2science_admission"`, `ai2science_admission_ready_score`: `1`), with no comparative efficacy or model-comparison claim.

## WHAT IS MISSING
nothing — inspected `honest_verdict`, `ai2science_admission_ready_score`, `admitted_item_count`, `duplicate_item_id_count`, `inf_count`, `nan_count`, `max_abs_recompute_diff`, `label_access_count`, `evaluator_vault_unopened`, `MODEL_SPECS`, `methodology`, `config_shift_feature_summary`, `gate_check_summary` (all 10 checks `passed: true`), `health_run` (`affects_gate: false`, with timeout diagnostic recorded), and `per_unit_rows` (which records per-item `item_id`, `selection_order`, `shard`, `status`, `max_abs_recompute_diff`, and SHA-256 input references; although the snippet truncates inside `per_unit_rows` at `selection_order` 450, the artifact is neither blocked nor making a comparative claim).

## THE CHECK A READER CANNOT DO
none

## experiment_10069_v848_ai2science_prospective_energy.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be read because the JSON is truncated partway through `bbcrc_calibration_summary.acl_localized_transfer.batch_indices` before any results, comparisons, or verdict fields appear.

## WHAT IS MISSING
The artifact contains only `MODEL_SPECS` (empty list), `access_audit` (entries for `phase` `"TRAIN360"`, `"parameters_frozen"` with `cal240_accessed` and `parameter_sha256`, and `"CAL240"`, with `label_item_ids`), `ai2science_static_predictions_ready_score` (`1`), and the truncated start of `bbcrc_calibration_summary` (`acl_localized_transfer` with `batch_count`: `24` and only the first 4 entries of `batch_indices`). Because the JSON is cut off mid-array (and keys are sorted alphabetically), the remainder of `bbcrc_calibration_summary` and all subsequent top-level fields—such as any verdict/status, headline claim, `gate_check_summary` (or blocker diagnostic), arm-level aggregate metrics, and per-unit/per-item/per-batch outcome rows—are completely absent.

## THE CHECK A READER CANNOT DO
A reader cannot determine what headline claim or blocked/gated verdict this run produced, nor whether the truncated portion of the artifact records per-unit metric rows to back a comparative claim or a concrete failing check and observed value to explain a blocker.

## experiment_10070_v848_ai2science_shifted_self_learning.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
The artifact reports an honest null (`honest_verdict`: `null_prospective_online_predictions_sealed_test300_unopened`) in which prospective online predictions for six arms across 12 TRAIN360 blocks were scored and sealed while TEST300 remained unopened (`evaluator_vault_opened`: `false`) and its efficacy unmeasured.

## WHAT IS MISSING
nothing (the artifact includes `honest_verdict`, `methodology`, `evaluator_vault_opened`, `prior_comparison_summary`, all 72 block-by-arm rows covering `block` 0–11 across all 6 arms in both `per_unit_rows` and `rows`, `gate_check_summary` with all 12 checks `passed: true`, `crash_recovery_receipts`, `online_predictions_reference`, `online_seal_reference`, and `health_run` with `affects_gate: false`; while the text truncates inside `scrc_ctrc_shadow_summary.scrc_i.trace`, that shadow diagnostic explicitly records `affects_predictions: false`, `affects_updates: false`, and `formal_guarantee_claimed: false`).

## THE CHECK A READER CANNOT DO
none

## experiment_10071_v848_ai2science_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be determined because the JSON is truncated mid-object inside `conformal_and_tail_risk_audit_summary` before any overall verdict, gate status, or remaining comparisons appear (the only complete comparative block visible, `combined_rich_fusion_summary`, reports `"result": "null"` for `combined_rich` vs `probability_length_rich`).

## WHAT IS MISSING
The remainder of the alphabetically sorted JSON artifact after `"accepted_error_ci9` inside `conformal_and_tail_risk_audit_summary.arms.acl_touckan_transfer.lanes.rbwa_crc["0.4"]` is cut off. Only the top-level keys `MODEL_SPECS`, `ai2science_audit_complete_score`, `authentication_monotonic_timestamp_ns`, `bcea_three_way_summary`, `bootstrap_draws`, `bootstrap_seed`, `code_references`, `combined_rich_fusion_summary`, and a truncated `conformal_and_tail_risk_audit_summary` are present. Missing because of truncation are: (1) any top-level headline, verdict, status, or blocker diagnostic fields (such as `gate_check_summary`, `status`, `summary`, or `verdict`), (2) the rest of the 66-comparison family referenced by `combined_rich_fusion_summary.auroc.holm_family_size` (`66`), and (3) any per-unit rows for the 300 `TEST300` questions (referenced in `sampling_unit: "independent TEST300 question"` and `sample_size: 300`) or `CAL240` items that may or may not appear later in the file.

## THE CHECK A READER CANNOT DO
Because the artifact is truncated partway through the `c` keys, a reader cannot determine what headline comparative claim or gate/block verdict the full artifact actually asserts, nor whether per-question `TEST300` rows exist later in the JSON to verify the aggregate counts and bootstrap CIs reported in `bcea_three_way_summary`, `combined_rich_fusion_summary`, and `conformal_and_tail_risk_audit_summary`.

## experiment_10072_v848_ai2science_rust_parity.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 10072 reports a disqualified Rust-versus-Python numerical parity replay over 900 ARC items and 26 frozen heads (`honest_verdict: "complete_disqualified_v848_ai2science_rust_parity"`, `ai2science_rust_parity_ready_score: 0`), making no efficacy or speedup claim (`methodology`), providing per-item `per_unit_rows`, and recording the exact disqualifying failure in `gate_check_summary` (`verifier_check` critical `TAUTOLOGY` flag on `max_abs_bbcrc_bcea_diff` and `max_abs_prob_diff_all_heads` both equaling `1.3322676295501878e-15`).

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_10073_v848_sixteen_benchmark_regime_synthesis.evidence.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim or verdict is visible because the JSON artifact is truncated mid-object inside the non-gating `certification` section before any summary, gate, or claim fields appear.

## WHAT IS MISSING
The artifact contains only the start of a single alphabetically sorted top-level key, `"certification"`, covering `"benchmark": "general"`, `"dialogue"`, and part of `"qa"` (with `"methods"` and `"panels"` containing `"crc_feasibility_phase_2606_29054"` and `"scrc_test300_summary_2512_12844"`, all marked `"affects_gate": false`, plus `"descriptive_only": true` and `"certification_claimed": false` / `"target_certificate_claimed": false` where complete), and terminates abruptly inside `"qa"` -> `"panels"` -> `"scrc_test300_summary_2512_12844"` -> `"arms"` -> `"kan_tsl_energy"` -> `"0.4"` -> `"sealed_cal150"` right after `"certified": true,`. Missing due to truncation are the rest of `"qa"`'s `"arms"`, any subsequent entries in `"certification"`, and every top-level field alphabetically after `"certification"` (such as any verdict, gate decision, `gate_check_summary`, comparative claim, or per-unit result rows).

## THE CHECK A READER CANNOT DO
Does the truncated remainder of this artifact assert a comparative win or a blocked gate, and if so, does it include the per-unit rows or failure diagnostics needed to verify that outcome?

## experiment_10073_v848_sixteen_benchmark_regime_synthesis.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim and final top-level verdict are cut off by truncation, leaving only a secondary (`fair_primary: false`) 14-benchmark pooled fusion contrast in `combined_rich_fusion_meta_summary` and an intermediate `verifier_check` report showing `"honest_verdict": "disqualified_v848_owned_checks"`.

## WHAT IS MISSING
The JSON is truncated mid-string inside `gate_check_summary` at `"stderr_path": "/home/ia` in the `final_checks` `verifier_check` entry, cutting off the rest of `gate_check_summary` and every top-level key alphabetically after `g`. The top-level keys that ARE present are `MODEL_SPECS`, `aggregation_only`, `authenticated_audit_references`, `authenticated_causal_and_cost_references`, `benchmark_count`, `combined_rich_fusion_meta_summary` (which includes per-benchmark `cells` and `pooled` DerSimonian-Laird estimates), `conformal_scrc_ctrc_bbcrc_ecrc_bcea_certification_summary`, `duration_s`, `evaluator_vault_opened`, `experiment_id`, and a partial `gate_check_summary`. A reader is missing:
- The `stdout` and `verifier_report` of the `final_checks` `verifier_check`, any subsequent entries in `gate_check_summary`, and the top-level `honest_verdict` / headline verdict and disqualification diagnostic fields (every visible check in `gate_check_summary`—`ast_importer_check`, `owned_pytest`, `ruff_check`, `ruff_format`, `mypy`, `spec_coverage`, `owned_statement_coverage`, `cold_replay`, `verifier_check`, and `row_lint`—reports `"passed": true`, even though the earlier `artifact_checks` `verifier_check` reports `"honest_verdict": "disqualified_v848_owned_checks"`).
- The primary comparative synthesis sections and any per-unit rows or per-arm raw metrics for them: `combined_rich_fusion_meta_summary.cells` only contains contrasts marked `"fair_primary": false`, while `cold_replay` `stdout` references missing sections (`L_pad=512 versus L_pad=1024 configuration-shift stratification`, `causal same-cohort pad-shift integration`, `transfer matrix`, and `strata_frontiers_sensitivity_transfer`) and `conformal_scrc_ctrc_bbcrc_ecrc_bcea_certification_summary.kotte_feasibility` references `localized_contrastive_energy` vs `probability_length_rich`, none of whose primary results appear before truncation.

## THE CHECK A READER CANNOT DO
Did this artifact finish with `"honest_verdict": "disqualified_v848_owned_checks"` without recording which check and observed value triggered the disqualification, or do the truncated post-`gate_check_summary` fields supply that diagnostic (or a different final headline claim along with its per-unit rows)?

## experiment_10074_v848_capstone.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
This capstone administrative reconciliation artifact claims that milestone `2026.12.848` reconciliation across fourteen upstream outcomes is blocked (`honest_verdict: "blocked_v848_upstream_reconciliation"`) while all owned local checks pass and no scientific success is inferred (`claim_scope: "Administrative reconciliation only; no scientific success inferred."`).

## WHAT IS MISSING
The artifact is truncated mid-JSON inside `outcome_rows` at the ninth entry (`experiment_id: 10069`, cutting off at `"producer_authenticated":`), so it is missing the remaining five or more entries of `outcome_rows` promised by `methodology` ("Authenticate all fourteen outcomes")—including the rows and per-experiment `disposition`, `authentication_issues`, `identity_issues`, and `diagnostic_reference` fields for experiments 10070, 10071, 10072, and 10073—as well as every top-level key alphabetically after `outcome_rows` (such as any top-level blocker/reconciliation summary, `verdict_class`, and the stream summaries for `learning`, `publication`, `synthesis`, and `victris` referenced in `continuation_decisions`). In the visible fields, `g1`–`g4` are all `true`, all ten checks in `gate_check_summary` have `passed: true`, top-level `authentication_issues` and `identity_issues` are empty (`[]`), and `health_run` has `affects_gate: false`; meanwhile `ai2science_rust_parity_summary` flags `source_experiment: 10072` with `disposition: "disqualified"`, `measured_outcome_available: false`, and `target_model: "unknown_missing_producer"` (and `continuation_decisions.parity.reopen_conditions` mentions "flagged Rust diagnostics"), but without the truncated rows and post-`outcome_rows` keys it is impossible to tell whether the full artifact records the exact failed check(s) and observed values for `10072` (or other truncated upstream experiments) or omits them.

## THE CHECK A READER CANNOT DO
Which exact upstream outcomes among the truncated remainder of `outcome_rows` (including `experiment_id` 10070, 10072, and 10073) caused `blocked_v848_upstream_reconciliation`, and what specific check(s) and observed values triggered their disqualification or block in the truncated portion of the artifact?
