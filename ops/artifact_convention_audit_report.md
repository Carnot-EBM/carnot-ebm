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

## experiment_9957_v840_mmlupro_admission.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This is a non-comparative dataset-admission and numerical-verification receipt (`honest_verdict`: `complete_positive_v840_mmlupro_admission`, `mmlupro_admission_ready_score`: `1`) claiming that the 900-item MMLU-Pro roster and 90 independently cold-reduced float32 logit pairs pass integrity and `1e-12` recomputation tolerance checks with no model load, label access, or efficacy measurement.

## WHAT IS MISSING
nothing — the artifact makes no comparative efficacy claim (`methodology` explicitly states no model load, inference, generation, labels, or efficacy measurement; `MODEL_SPECS` is empty, `generated_tokens` is `0`, `label_access_count` is `0`, `evaluator_labels_unopened` is `true`), is not blocked (all 10 checks in `gate_check_summary` have `passed: true`, and the non-gating `health_run` failure records `timeouts: ["repository_health"]` and `exit_code: -9`), and includes `domain_counts_by_role`, `max_abs_recompute_diff`, `max_abs_token_recompute_diff`, and `per_unit_rows` with per-item recomputation diffs and sha256 input references (the pasted excerpt is truncated mid-array inside `per_unit_rows` at `selection_order: 550`).

## THE CHECK A READER CANNOT DO
none

## experiment_9958_v840_mmlupro_prospective_energy.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Cannot be determined because the JSON artifact is truncated mid-object before any verdict, headline claim, or summary fields appear (the four complete visible arms in `"clift_cal240_summary"` all report `"diagnostic_only": true`, `"target_certificate_claimed": false`, and `"chosen": null`).

## WHAT IS MISSING
The entire remainder of the JSON after `"clift_cal240_summary"."arms"."gsmplus_transfer"."bank"[1]."grid"[1]."threshold":`, which omits the remaining 16 of the 21 arms declared in `"arm_count": 21` and every top-level key sorted alphabetically after `"clift_cal240_summary"` (including any verdict, headline comparative metrics, `gate_check_summary`, or per-item outcome rows). Only `"MODEL_SPECS"`, `"access_audit"` (with `"phase"` entries `"train360_fit"`, `"all_heads_and_choices_frozen"`, and `"cal240_certification"`, plus `"label_item_ids"` and `"sha256"`), `"arm_count"`, `"cal240_touched_before_pure_cert"`, and the beginning of `"clift_cal240_summary"."arms"` (`"combined_rich"`, `"dialogue_transfer"`, `"fever_contradiction_transfer"`, `"general_transfer"`, and a partial `"gsmplus_transfer"`) are present.

## THE CHECK A READER CANNOT DO
What headline claim or verdict does this run actually make across its 21 arms, and—if it makes a comparative claim or reports a blocked gate—do the truncated sections contain per-item/per-unit rows or blocking diagnostics to verify it?

## experiment_9959_v840_mmlupro_shifted_self_learning.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This artifact reports an honest null (`honest_verdict`: `"complete_null_v840_mmlupro_shifted_learning"`) and online-prediction readiness (`mmlupro_online_predictions_ready_score`: `1`) with all 13 checks in `gate_check_summary` passing, explicitly making no comparative TEST efficacy, active compensation, or formal conformal certificate claim (`methodology`, `corrupted_feedback_ocp_shadow_summary.methodology`, `kan_cl_summary.scope`).

## WHAT IS MISSING
nothing (checked `honest_verdict`, `methodology`, `gate_check_summary`, `exit73_recovery_summary`, `health_run`, `corrupted_feedback_ocp_shadow_summary.trace`, `kan_cl_summary`, `label_access_audit`, `owned_statement_coverage`, `mmlupro_online_predictions_ready_score`, and `per_unit_rows`; the artifact is not blocked—the non-gating `health_run` timeout has `affects_gate: false` and records `exit_code: -9` and `timed_out: true`—and records both per-block traces and item-level `per_unit_rows`, though the provided text excerpt cuts off inside `per_unit_rows` after the 14th row of `frozen_prmbench_prior` block 0).

## THE CHECK A READER CANNOT DO
none

## experiment_9960_v840_mmlupro_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Experiment 9960 reports a null outcome (`honest_verdict`: `"complete_null_v840_mmlupro_decision_audit"`, `independent_generalization_score`: `0`) for an authenticated unique-CID paired-bootstrap MMLU-Pro decision audit on TEST300, with all visible arms in `lane_a_certification_test300` failing sealed calibration (`certified`: `false`, `accepted_count`: `0` of `sample_size`: `300`).

## WHAT IS MISSING
The artifact JSON is truncated mid-key inside `lane_a_certification_test300.arms.kan_tsl_energy.SCoRE_betting_evalues["0.4"]` (ending at `"accepted_error_count":0,"e`). Because the visible top-level keys are alphabetically ordered (`MODEL_SPECS`, `authentication_monotonic_timestamp_ns`, `bootstrap_draws`, `bootstrap_sampling_unit`, `code_references`, `current_work_receipts`, `duration_s`, `experiment_id`, `final_artifact_checks`, `gate_check_summary`, `gate_policy`, `generated_tokens`, `health_run`, `honest_verdict`, `independent_generalization_score`, `inference_substrate`, `inference_substrate_class`, `inspection_root`, `label_open_monotonic_timestamp_ns`, `lane_a_certification_test300`), every field after that cutoff is absent: the remaining arms of `lane_a_certification_test300`, any subsequent lanes or paired-bootstrap comparison results implied by `current_work_receipts.inference_substrate_details.operation` (`"authenticated_unique_cid_paired_bootstrap"`), any per-unit rows keyed by `bootstrap_sampling_unit` (`"unique TEST300 cid"`) checked by `final_artifact_checks`'s `row_lint`, and any verdict-rationale or summary fields alphabetically after `lane_a_certification_test300`. Without the untruncated tail, a reader cannot determine whether per-unit rows were recorded or omitted, nor what the remaining arms and comparisons show.

## THE CHECK A READER CANNOT DO
Do the truncated arms after `kan_tsl_energy`, the paired-bootstrap comparisons, and the per-CID (`unique TEST300 cid`) rows exist and actually support `"complete_null_v840_mmlupro_decision_audit"`, or does the full artifact omit per-unit rows or contain non-null/degenerate results in the cut-off sections?

## experiment_9961_v840_mmlupro_complete_cost.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be determined because the JSON is truncated mid-object before any verdict, gate decision, or comparative outcome fields appear.

## WHAT IS MISSING
The entire remainder of the truncated JSON after `"prio` inside `adaptation_guard_overhead.guard_tracks.v837_shadows_summary.tracks[0].trace[2]` is missing, leaving out all top-level keys alphabetically following `adaptation_guard_overhead` (such as any verdict, status, comparative results, per-unit rows, or blocker diagnostic like `gate_check_summary`). The only fields present are `MODEL_SPECS`, `adaptation_cost_ready_score`, and a partial `adaptation_guard_overhead` containing `complete_clock_s`, `completed_blocks`, `component_clocks_s`, `cpu_clocks_s`, `guard_names`, and `guard_tracks` (`v825_shadows_summary` through the truncated `v837_shadows_summary`, each labeled as non-interfering diagnostic proxies).

## THE CHECK A READER CANNOT DO
A reader cannot determine what headline claim or verdict (pass, comparative gain, null, or blocked) the experiment reported, nor verify whether any comparative claim has per-unit rows or whether any block/gate failure has a recorded failing check and observed value.

## experiment_9962_v840_mmlupro_rust_parity.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
The artifact claims full float64 numerical and decision parity (`honest_verdict`: `complete_positive_v840_mmlupro_rust_parity`, `decision_agreement_rate`: `1.0`, `max_abs_prob_diff_all_heads`: `8.881784197001252e-16`, `unsafe_block_count`: `0`) between independent Python and zero-unsafe Rust replays across all 21 frozen heads and 900 MMLU-Pro items, backed by per-head and per-split (`TRAIN360`, `CAL240`, `TEST300`) worst-case error and agreement cells in `parity_breakdown`, all 17 passing checks in `gate_check_summary`, and a content-addressed `per_unit_rows` reference, with no efficacy or speedup claim.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9963_v840_eleven_benchmark_regime_synthesis.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be read because the JSON is truncated mid-token inside `conformal_certification_regime_summary` before any top-level verdict, summary, gate outcome, or cross-benchmark claim appears.

## WHAT IS MISSING
The artifact only contains the alphabetically first top-level fields — `MODEL_SPECS`, `aggregation_only`, `authenticated_audit_references`, `benchmark_count`, and a partial `conformal_certification_regime_summary` (`grounded long-form synthesis` for `dialogue` and `summ`, plus `grounded short QA/claim` for `qa` and part of `fever`, cutting off at `f` inside `protocol.comparison_methods.score_evalue_cal150.arms.kan_tsl_energy["0.2"].sealed_cal150.deploy`). Missing due to truncation are the remainder of `fever`, the other 7 of 11 benchmarks listed in `authenticated_audit_references` (`general`, `prmbench`, `gsmplus`, `readme`, `tool`, `nlifever`, `mmlupro`), and all subsequent top-level fields where any headline claim, comparative results, per-unit rows, `verdict`, or `gate_check_summary` would appear.

## THE CHECK A READER CANNOT DO
What headline verdict, gate status, or comparative claim does this 11-benchmark aggregation make, and does the truncated remainder of the artifact back it with per-benchmark/per-unit rows or blocker diagnostics?

## experiment_9964_v840_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
No scientific or comparative claim: this is an administrative reconciliation receipt (`claim_scope`: "Administrative reconciliation only; no scientific success inferred.") reporting `honest_verdict` = `complete_positive_v840_reconciliation` with owned-code gates `g1`–`g4` passing in `gate_check_summary`, per-experiment reconciliation rows in `outcome_rows`, and all scientific workstreams in `continuation_decisions` preserved as `null` or `disqualified`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none
