# Artifact convention audit

Can a stranger CHECK each artifact's claim, or must they trust it? Two conventions:
a comparative claim records PER-UNIT ROWS; a blocked verdict records WHY.

This audit never edits an artifact and never blocks anything. It surfaces; the operator
decides. Verdicts downgraded to CANNOT_DETERMINE by the audit-integrity guard rest on
evidence the reviewer could not have read -- do NOT act on them.

| verdict | count |
|---|---|
| CHECKABLE | 2 |
| CANNOT_DETERMINE | 6 |

## experiment_9892_v835_summ_logits_c.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Cannot be determined because the JSON artifact is truncated mid-entry inside `current_work_receipts` before any claim, verdict, status, or result fields—or the end of the root object—appear.

## WHAT IS MISSING
The remainder of the truncated JSON file. The only top-level fields visible are `"MODEL_SPECS"`, `"concurrent_model_count"`, and the start of `"current_work_receipts"` (whose first entry contains `"MODEL_SPECS"` and `"current_invocation_events"` with event fields `"call_id"`, `"monotonic_ns"`, `"operation"`, `"owner_pid"`, `"run_id"`, `"scope"`, `"state"`, and `"transport"`). The text cuts off abruptly inside `"current_invocation_events"` at `"call_id": "206"` after `"run_id": "worker",`, leaving the event, arrays, and root object unclosed. Because keys are alphabetically sorted, every top-level field after `"current_work_receipts"` (e.g., any verdict, status, `gate_check_summary`, aggregate metrics, or per-unit result rows—or the closing brace proving none exist) is missing.

## THE CHECK A READER CANNOT DO
Does the truncated remainder of this artifact contain a comparative claim (with or without per-unit rows) or an undiagnosed blocker after `"current_work_receipts"`, or is it solely a runtime invocation receipt making no claim?

## experiment_9893_v835_summ_admission.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This is an integrity and data-admission receipt making no comparative efficacy claim (`methodology`: "Integrity only; no efficacy claim"), claiming (`honest_verdict`: `complete_positive_v835_summ_admission`) that 900 documents and 90 archived dual-pass NPY pairs were authenticated and reduced with zero recompute discrepancy and all milestone checks passing.

## WHAT IS MISSING
nothing (checked `honest_verdict`, `methodology`, `gate_check_summary`, `current_work_receipts`, `item_count`, `duplicate_document_count`, `label_access_count`, `nonfinite_feature_count`, `max_abs_recompute_diff`, `admitted_views_reference`, and `per_unit_rows` with per-item `feature_diffs` and `max_abs_recompute_diff`; note that the pasted artifact excerpt is truncated mid-array inside `per_unit_rows` at `selection_order: 400`, but the artifact clearly records per-unit rows and makes no comparative claim).

## THE CHECK A READER CANNOT DO
none

## experiment_9894_v835_summ_prospective_energy.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Cannot be determined because the JSON artifact is truncated mid-field before any headline claim, verdict, or primary results section appears.

## WHAT IS MISSING
The entire remainder of the JSON artifact after it is cut off at `"er` inside `cfc_pac_cal150_summary.arms.svgp_kan_energy.groups.short`. Only the alphabetically early top-level fields (`MODEL_SPECS`, `access_audit`, `arm_count`, `cal150_touched_before_pure_cert`, and a partial `cfc_pac_cal150_summary` whose arms are all marked `"diagnostic_only": true` and `"target_certificate_claimed": false`) are present; any top-level verdict, headline claim, `gate_check_summary`, comparative metrics, or per-unit result rows that follow alphabetically are missing.

## THE CHECK A READER CANNOT DO
A reader cannot determine what headline claim or verdict the artifact makes—including whether the task was blocked (and why) or whether a comparative claim was made with per-unit rows versus aggregates only.

## experiment_9895_v835_summ_shifted_self_learning.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim can be determined because the JSON artifact is truncated mid-string inside `carried_shadow_summaries` before any verdict, gate result, or evaluation summary appears.

## WHAT IS MISSING
Only the alphabetically early top-level keys `MODEL_SPECS`, `block_acceptance_summary`, `block_count`, and `carried_shadow_summaries` (`v825_shadows`, `v826_shadows`, `v827_shadows`, and `v828_shadows` truncated mid-value at `"selected_from_past": "adaptive_kan_t`) are present. The entire remainder of the JSON object is missing—including any headline verdict or claim fields, comparative arm evaluation metrics, per-unit/per-item evaluation rows, and any blocker or gate diagnostic fields (such as `gate_check_summary`).

## THE CHECK A READER CANNOT DO
Whether this experiment made a comparative claim or ended in a blocked/gated state—and whether any such claim or blocker is supported by per-unit evaluation rows or a failing-check diagnostic—cannot be answered because the artifact is cut off before its results and verdict sections.

## experiment_9896_v835_summ_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact is truncated before its top-level verdict and primary results appear, though `final_artifact_checks` (`verifier_report.reports[0].honest_verdict`) references a positive headline verdict (`complete_positive_v835_summ_decision_audit`) for an `authenticated_document_paired_bootstrap` audit with `fair_comparator` `probability_length_rich`.

## WHAT IS MISSING
The JSON payload is truncated mid-string inside `health_run.observed_test_failures[0].stderr_path` (`"/home/ianblen`), cutting off every top-level field alphabetically after `health_run`. Only `MODEL_SPECS`, `authentication_monotonic_timestamp_ns`, `bootstrap_draws`, `code_references`, `concor_grounding_margin_diagnostic`, `crc_feasibility_2606_29054`, `current_work_receipts`, `duration_s`, `experiment_id`, `final_artifact_checks`, `gap_oracle_distinct`, `gate_check_summary`, `gate_policy`, `generated_tokens`, and the partial `health_run` are present. Missing are the top-level verdict/claim fields (`honest_verdict`/`verdict`), the primary paired-bootstrap comparison metrics and gate thresholds against `probability_length_rich`, and any primary per-unit rows (per-item scores, decisions, and ground-truth labels for both arms). The sections that are present cannot substitute for the truncated primary results: `concor_grounding_margin_diagnostic` is explicitly `"diagnostic_only": true` (and its `per_unit` entries contain only `item_id` and `margin`, without labels or comparator scores), `crc_feasibility_2606_29054` is `"descriptive_only": true` and `"affects_gate": false`, and `gate_check_summary` vs. `final_artifact_checks` report different `honest_verdict` strings (`complete_disqualified_v835_summ_decision_audit` vs. `complete_positive_v835_summ_decision_audit`) with no primary results block to inspect.

## THE CHECK A READER CANNOT DO
Whether the primary audit actually beat `probability_length_rich` across individual summarization items—or even whether the untruncated artifact records per-unit scores, decisions, and ground-truth labels for that comparison rather than aggregate statistics alone.

## experiment_9897_v835_summ_complete_cost.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Cannot be determined because the JSON artifact is truncated mid-entry inside `adaptation_guard_overhead.pure_CAL_certification.eclosure.targets["0.2"].states` before any top-level verdict, gate outcome, or headline claim appears.

## WHAT IS MISSING
Only the first three alphabetically sorted top-level keys are present—`"MODEL_SPECS"`, `"adaptation_cost_ready_score"`, and an incomplete `"adaptation_guard_overhead"` (containing `"complete_clock_s"`, `"completed_blocks"`, `"component_clocks_s"`, `"cost_accounting"`, `"cpu_clocks_s"`, `"evaluator_vault_opened"`, `"gate_policy"`, `"guard_tracks"` with per-block `"trace"` arrays, `"individual_paper_cost_s"`, `"noninterference"`, `"paraphrase_uq"`, and the start of `"pure_CAL_certification"` with `"arm"` and `"eclosure"`). The remainder of the JSON after the truncated `"all` field in `targets["0.2"].states` is missing, including the rest of `"pure_CAL_certification"`, any results for `"hierarchical_family_fst_cp"` and `"minimum_support_oof_quantile_fst_cp"` (listed in `"component_clocks_s"`), and all subsequent top-level fields such as the headline verdict, `"gate_check_summary"`, arm-to-arm comparison metrics, and any per-unit evaluation rows.

## THE CHECK A READER CANNOT DO
Did the `"pure/localized_contrastive_energy"` arm pass or fail the `"current_milestone_only_v1"` gate (or get blocked), and if it made a comparative claim or reported a block, does the rest of the artifact provide per-unit rows or a failing-check diagnostic?

## experiment_9898_v835_summ_rust_parity.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact claims complete Rust-vs-Python float64 scoring and seal-replay parity (`honest_verdict`: `"complete_positive_v835_summ_rust_parity"`) across 15 heads, 2 calibration lanes, and 900 items with `decision_agreement_rate: 1.0` and `max_abs_prob_diff_all_heads: 1.1102230246251565e-15` (and also reports `observed_speedup_ratio: 18.75353413057941`, though `methodology` disclaims an acceleration claim).

## WHAT IS MISSING
The artifact JSON is truncated mid-key inside `parity_breakdown` at `"pure_cal150::localized_contrastive_energy": { "agreement_rate": 1.0, "citeguard_rank_di`, cutting off the remainder of the file. Although `head_count` is `15` and `calibration_lane_count` is `2`, `parity_breakdown` only contains complete entries for 14 unprefixed heads (`combined_rich` through `probability_length_rich`) and 12 `pure_cal150::` heads (`pure_cal150::combined_rich` through `pure_cal150::length_only`), leaving out the rest of `pure_cal150::localized_contrastive_energy`, all of `pure_cal150::probability_length_rich`, and the 15th head in both lanes. Because top-level keys are sorted alphabetically (`MODEL_SPECS` through `parity_breakdown`), every top-level field after `parity_breakdown` is also missing—including any per-unit rows, decision/acceptance counts (e.g., whether decisions were non-degenerate given `methodology`'s note that "Null threshold certificates accept nothing"), or Python timing measurements corresponding to `observed_speedup_ratio` alongside `current_work_receipts[0].receipt.wall_time_s`.

## THE CHECK A READER CANNOT DO
From what is written down, a reader cannot verify whether the truncated 15th head (in both lanes), `pure_cal150::probability_length_rich`, and the rest of `pure_cal150::localized_contrastive_energy` actually achieved `agreement_rate: 1.0` and `sealed_max_abs_prob_diff <= 1.1102230246251565e-15`, nor whether the truncated tail after `parity_breakdown` contains per-unit rows or non-degeneracy / timing receipts that substantiate the headline parity and speedup numbers.

## experiment_9899_v835_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This is an administrative reconciliation receipt (`honest_verdict`: `"complete_positive_v835_reconciliation"`) claiming that all twelve upstream V835 outcome slots were authenticated and all thirteen `2026.12.835` slots were reconciled without making any comparative scientific claim (`claim_scope`: `"Administrative reconciliation only; upstream nulls, blocks and missing measurements remain unchanged."`).

## WHAT IS MISSING
nothing — `honest_verdict`, `claim_scope`, `methodology`, `preconditions_checked`, `gate_check_summary`, `outcome_rows`, `per_unit_rows` (all 13 individual slot rows for experiments 9887–9899 with per-slot `disposition`, `verdict_class`, `readiness`, `identity_issues`, `scientific_success_inferred`, and sha256 `reference`), `continuation_decisions`, `cached_manifest_profile`, `owned_statement_coverage`, and `health_run` are all present and checkable.

## THE CHECK A READER CANNOT DO
none
