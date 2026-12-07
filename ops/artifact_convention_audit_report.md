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

## experiment_9931_v838_nlifever_logits_c.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim is visible because the artifact is truncated mid-JSON inside `current_work_receipts` before any claim, results, or verdict fields appear.

## WHAT IS MISSING
The JSON object is ASCII-sorted by key and cuts off mid-integer at `"owner_pid": 33070` inside `current_work_receipts[0].current_invocation_events` (`"call_id": "206"`). The only top-level fields present are `"MODEL_SPECS"`, `"collection_forward_count"`, `"concurrent_model_count"`, and the incomplete `"current_work_receipts"` array (whose event objects contain `"call_id"`, `"monotonic_ns"`, `"operation"`, `"owner_pid"`, `"run_id"`, `"scope"`, `"state"`, and `"transport"`). The remainder of `current_invocation_events` and every top-level field alphabetically after `"current_work_receipts"`—including any verdict/status field, comparative results or metrics, per-unit rows, or blocker diagnostic such as `gate_check_summary`—are missing due to truncation.

## THE CHECK A READER CANNOT DO
Whether this artifact makes a comparative claim or reports a blocked gate—and, if it does, whether the omitted remainder of the JSON contains per-unit rows or a diagnostic reason for a block.

## experiment_9932_v838_nlifever_admission.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This is a dataset-admission and reproducibility receipt making no comparative or efficacy claim, asserting only that 900 NLI-FEVER items and 90 dual-pass NPY pairs from Exp9927 and Exp9929–9931 authenticated and cold-reduced with 0.0 recompute diff, 0 cross-shard CID overlap, and 0 label accesses (`honest_verdict`: `complete_positive_v838_nlifever_admission`, `nlifever_admission_ready_score`: 1).

## WHAT IS MISSING
nothing (checked `honest_verdict`, `methodology`, `gate_check_summary`, `health_run`, `admitted_item_count`, `item_count`, `cross_shard_cid_overlap_count`, `label_access_count`, `evaluator_labels_unopened`, `max_abs_recompute_diff`, `max_abs_token_recompute_diff`, and `per_unit_rows`; all 10 gating checks in `gate_check_summary` passed, `health_run` has `affects_gate: false`, no comparative claim is made, and `per_unit_rows` records per-unit `item_id`, `shard`, `selection_order`, `status`, `max_abs_recompute_diff`, `max_abs_token_recompute_diff`, and hashed file references—truncated only by the pasted excerpt length after `selection_order` 550).

## THE CHECK A READER CANNOT DO
none

## experiment_9933_v838_nlifever_prospective_energy.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim is visible because the JSON artifact is truncated mid-value inside `csa_cal240_summary` before any verdict, gate result, or comparative summary fields appear.

## WHAT IS MISSING
The artifact only contains the alphabetically ordered prefix keys `MODEL_SPECS`, `access_audit`, `arm_count` (`19`), `cal240_touched_before_pure_cert`, `code_references`, and a truncated `csa_cal240_summary` (cut off mid-float at `1.8597872561146` inside `csa_cal240_summary.arms.combined_rich.grid[2].eprocess`, which is itself marked `diagnostic_only: true`). Missing are the rest of the JSON file: the remaining 18 of 19 arms, any headline claim, verdict, or blocking/gating fields (e.g., `verdict`, `gate_check_summary`, or arm-comparison metrics), and any per-unit evaluation rows corresponding to the `label_item_ids` listed in `access_audit`.

## THE CHECK A READER CANNOT DO
What headline claim, arm comparison, or gate verdict does this 19-arm experiment report, and does the untruncated artifact provide per-unit metric rows or a blocking diagnostic to verify it?

## experiment_9934_v838_nlifever_shifted_self_learning.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
The artifact reports an honest null (`honest_verdict`: `"complete_null_v838_nlifever_shifted_learning"`) with deterministic online predictions ready (`nlifever_online_predictions_ready_score`: `1`) and explicitly claims no TEST efficacy or formal conformal certificate.

## WHAT IS MISSING
nothing — the artifact includes `honest_verdict`, `methodology`, `gate_check_summary` (all 13 checks `passed: true`, including `cold_replay`, `verifier_check`, and `row_lint`; `health_run` is non-gating with `affects_gate: false`), `exit73_recovery_summary`, `label_access_audit`, `kan_cl_regularization_summary`, `online_predictions_reference`, `online_prediction_seal_reference`, and granular `per_unit_rows` (`arm`, `block`, `brier`, `decision`, `item_id`, `p_error`, `released_label`, `role`), though the provided excerpt is truncated mid-`per_unit_rows` after 101 block-0 rows.

## THE CHECK A READER CANNOT DO
none

## experiment_9935_v838_nlifever_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The visible portion indirectly references an `honest_verdict` of `"complete_null_v838_nlifever_decision_audit"` (inside `final_artifact_checks`) and reports a comparative bootstrap contrast (`cross_regime_extrinsic_vs_contradiction_transfer_contrast`) where `summ_transfer` scores worse than `fever_contradiction_transfer` on Brier (`-0.0687`, 95% CI `[-0.0999, -0.0381]`), but the artifact's own top-level verdict and primary result fields are cut off by truncation.

## WHAT IS MISSING
The JSON artifact is sorted alphabetically by top-level key and truncated mid-value inside `health_run` (`health_run.observed_test_failures[1].stdout_sha256`), cutting off every top-level field after `health_run`—including the artifact's actual top-level verdict/claim fields (e.g., `honest_verdict`, `verdict`, `summary`, primary arm comparisons/gate evaluations) and any per-unit rows for the `bootstrap_sampling_unit` (`"unique TEST300 cid"`, e.g., `rows`, `per_cid_rows`, or `item_rows`). The present fields (`bootstrap_draws`, `bootstrap_sampling_unit`, `cross_regime_extrinsic_vs_contradiction_transfer_contrast`, `evidence_length_tertile_slices`, `final_artifact_checks`, `gate_check_summary`, and the truncated `health_run`) show only aggregate contrast/tertile metrics and a passing `row_lint` check (`verdict_row_consistency_lint.py`), leaving it unknown whether per-`cid` unit rows and the primary verdict justification exist in the truncated remainder or are absent altogether.

## THE CHECK A READER CANNOT DO
Does the full artifact contain per-`unique TEST300 cid` unit rows and the top-level verdict rationale needed to verify the `complete_null_v838_nlifever_decision_audit` outcome and the `cross_regime_extrinsic_vs_contradiction_transfer_contrast` (including whether the `-0.0687` Brier difference was driven by broad degradation or a few outlier `cid`s, and why `gate_check_summary` logged `"complete_disqualified_v838_nlifever_decision_audit"` while `final_artifact_checks` logged `"complete_null_v838_nlifever_decision_audit"`), or did it omit per-unit rows entirely?

## experiment_9936_v838_nlifever_complete_cost.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Unknown — the JSON artifact is truncated before any headline claim, verdict, or gate result appears.

## WHAT IS MISSING
The artifact contains only three top-level keys in alphabetical order — `MODEL_SPECS`, `adaptation_cost_ready_score`, and an incomplete `adaptation_guard_overhead` (containing `complete_clock_s`, `completed_blocks`, `component_clocks_s`, `cpu_clocks_s`, `guard_names`, and `guard_tracks` from `v825_shadows_summary` through `v837_shadows_summary`) — before cutting off mid-array after `block: 1` of `v837_shadows_summary.tracks[0].trace`. Missing is the entire remainder of the JSON object, including any top-level headline claim, verdict/status field, `gate_check_summary` (or blocker diagnostic), comparative evaluation metrics, and per-unit result rows that would follow `adaptation_guard_overhead`.

## THE CHECK A READER CANNOT DO
A reader cannot determine what headline claim or gate verdict this experiment actually reached, nor whether that verdict is backed by per-unit rows (if comparative) or a recorded failing check and value (if blocked).

## experiment_9937_v838_nlifever_rust_parity.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
A zero-unsafe native Rust float64 implementation achieves full decision parity (`decision_agreement_rate: 1.0`) and floating-point agreement within `8.881784197001252e-16` (`max_abs_prob_diff_all_heads`) against the Python reference across all 19 frozen heads and 900 admitted NLI FEVER items (`honest_verdict: "complete_positive_v838_nlifever_rust_parity"`), with no efficacy, exchangeability, target-certificate, or gating speedup claim (`methodology`, `timing_scope`).

## WHAT IS MISSING
nothing (checked `honest_verdict`, `verdict_class`, `methodology`, `decision_agreement_rate`, `max_abs_prob_diff_all_heads`, `head_count`, `item_count`, `parity_breakdown` covering all 19 heads across all 3 splits `CAL240`/`TEST300`/`TRAIN360` with per-cell `item_count`, `decision_agreement_rate`, `max_abs_prob_diff`, and `max_abs_dscp_pvalue_diff`, `rows`, `per_unit_rows`, `gate_check_summary`, and `health_run`).

## THE CHECK A READER CANNOT DO
none

## experiment_9938_v838_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This is an administrative reconciliation receipt (`honest_verdict`: `"complete_positive_v838_reconciliation"`) reporting that twelve upstream V838 artifacts (experiments 9926–9937) were authenticated and reconciled with all owned-code validation gates passing, while explicitly inferring no scientific success (`claim_scope`: `"Administrative reconciliation only; no scientific success inferred."`).

## WHAT IS MISSING
nothing — inspected `claim_scope`, `honest_verdict`, `methodology`, `current_science_paper_ready`, `current_work_receipts`, `authentication_issues`, `identity_issues`, `gate_check_summary`, `health_run`, `continuation_decisions`, `cached_manifest_profile`, `nlifever_cohort_and_shards_summary`, `nlifever_cost_summary`, `nlifever_rust_parity_summary`, `nlifever_science_summary`, and per-experiment `outcome_rows` (experiments 9926–9937). No comparative scientific claim is made (all scientific tracks are `null` or `disqualified` with `scientific_success_inferred: false`), the artifact is not blocked (all ten checks in `gate_check_summary` have `passed: true` and `exit_code: 0`, and the timed-out checks in `health_run` have `affects_gate: false` with full exit-code and wall-time diagnostics), and per-unit rows are present for the upstream experiments and parsed manifest files.

## THE CHECK A READER CANNOT DO
none
