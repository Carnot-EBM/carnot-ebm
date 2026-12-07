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

## experiment_9918_v837_tool_logits_c.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim is visible in the provided text because the JSON artifact is truncated mid-record inside `current_work_receipts` before any verdict, summary, or end-of-document appears.

## WHAT IS MISSING
The artifact only contains the alphabetically ordered top-level fields `MODEL_SPECS`, `concurrent_model_count`, and the beginning of `current_work_receipts` (containing nested `MODEL_SPECS` and `current_invocation_events` entries with `call_id`, `monotonic_ns`, `operation`, `owner_pid`, `run_id`, `scope`, `state`, and `transport`), and then cuts off abruptly mid-object inside `call_id: "206"` right after `"run_id": "worker",`. Missing is the entire remainder of the JSON document: the rest of `current_work_receipts` and every top-level field that would follow alphabetically (such as any `verdict`, `status`, `gate_check_summary`, `summary`, `metrics`, `results`, or per-unit rows — or the closing braces confirming that this is a claimless runtime receipt).

## THE CHECK A READER CANNOT DO
Whether the truncated portion of the artifact after `current_work_receipts` makes a comparative claim (and supplies per-unit rows to verify it), reports a blocked verdict (and supplies a diagnostic explaining which check failed), or terminates as a claimless execution receipt.

## experiment_9919_v837_tool_admission.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This is an integrity-only dataset admission receipt (`honest_verdict`: `"complete_positive_v837_tool_admission"`) claiming that pinned Exp9914/Exp9916–Exp9918 manifests and 90 raw dual-pass NPY pairs recompute with `0.0` maximum absolute difference across 900 unique items without model loading, training, label access, or any efficacy/comparative claim.

## WHAT IS MISSING
nothing. The artifact makes no comparative claim (`methodology` states `"Integrity only; no efficacy claim."`, `diagnostic_schema.TokenHD_PALIMPSEST.efficacy_measured` is `false`, `current_work_receipts[0].model_invoked` is `false`, and `label_access_count` is `0`), is not blocked (`honest_verdict` is `"complete_positive_v837_tool_admission"` and all entries in `gate_check_summary` have `"passed": true`, while `health_run` has `"affects_gate": false` and still logs the timeout diagnostic), and supplies per-unit verification entries in `per_unit_rows` (`item_id`, `shard`, `selection_order`, `feature_diffs`, `max_abs_recompute_diff`, `max_abs_token_trace_recompute_diff`, and file `sha256` digests) backing the top-level `max_abs_recompute_diff` and `max_abs_token_trace_recompute_diff` summaries (even though the excerpt text cuts off mid-array in `per_unit_rows`).

## THE CHECK A READER CANNOT DO
none

## experiment_9920_v837_tool_prospective_energy.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be determined because the JSON is truncated mid-array inside `citeguard_window_ebh_cal240_summary.arms.combined_rich.pvalues` before any verdict, gate outcome, or primary evaluation section appears.

## WHAT IS MISSING
Only the alphabetically early keys `MODEL_SPECS`, `access_audit`, `arm_count`, `cal240_touched_before_pure_cert`, `cfc_pac_cal240_summary` (explicitly marked `diagnostic_only: true` with `target_certificate_claimed: false` for all 17 arms), and the start of `citeguard_window_ebh_cal240_summary` are present; the entire remainder of the JSON after `citeguard_window_ebh_cal240_summary.arms.combined_rich.pvalues` is missing, including the other 16 arms of `citeguard_window_ebh_cal240_summary`, any top-level verdict/status or comparative claim fields, any `gate_check_summary` or blocker diagnostics, and any per-unit/per-item outcome rows needed to audit the experiment's conclusion.

## THE CHECK A READER CANNOT DO
Does the full artifact make a comparative claim, report a blocked gate, or record a non-comparative null, and does the truncated portion of the JSON provide per-unit metric rows or a `gate_check_summary` diagnostic to verify that outcome?

## experiment_9921_v837_tool_shifted_self_learning.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim or verdict is visible because the JSON artifact is truncated mid-object before any results, gate checks, or verdict fields appear.

## WHAT IS MISSING
The remainder of the JSON document after `"upper_risk": 0.7168` inside `carried_shadow_summaries.v829_shadows.tracks[0].trace[5]` is cut off. Because top-level keys are alphabetically ordered, only `MODEL_SPECS` (empty), `block_acceptance_summary` (72 per-block, per-arm refit loss rows across `block_count`: 12 and `block_size`: 30), and the partial `carried_shadow_summaries` (`v825_shadows`, `v826_shadows`, `v827_shadows`, `v828_shadows`, and truncated `v829_shadows`) are present; any top-level fields for the headline claim, verdict, `gate_check_summary`, comparative evaluation metrics, or per-unit/per-example evaluation rows are missing due to truncation.

## THE CHECK A READER CANNOT DO
A reader cannot determine what headline claim or verdict the experiment reached (whether it passed a comparative gate, reported an honest null, or was blocked), nor whether the truncated remainder of the artifact includes per-unit evaluation rows or a diagnostic blocker reason.

## experiment_9922_v837_tool_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim can be read from the provided text because the alphabetically sorted JSON artifact is truncated mid-entry inside `concor_grounding_margin_diagnostic.per_unit` before any verdict, gate decision, or primary comparison fields appear.

## WHAT IS MISSING
The visible portion contains only `MODEL_SPECS`, `authentication_monotonic_timestamp_ns`, `bootstrap_draws`, `bootstrap_tail`, `category_slices` (explicitly marked `"descriptive_only": true` with aggregate `arms` metrics across hallucinated-only slices), `code_references`, and the start of `concor_grounding_margin_diagnostic` (marked `"diagnostic_only": true`, with `metrics` for `sample_size: 300` and a `per_unit` array cut off mid-object at `{"item_id":"lettucedetect-tool-output:train:7257","`). Everything after that truncation point—all top-level keys alphabetically following `concor_grounding_margin_diagnostic`—is missing, including any headline verdict or status field, primary comparative results or gate outcomes across the 17 arms (`combined_rich`, `kan_tsl_energy`, `length_only`, etc.), any `gate_check_summary` or blocker diagnostic if the run was gated, top-level per-unit arm scores/outcomes, and the remainder of `concor_grounding_margin_diagnostic.per_unit` (along with per-item ground-truth labels needed to verify `auroc: 0.5214222222222222`).

## THE CHECK A READER CANNOT DO
What headline verdict, gate outcome, or comparative claim across the 17 arms did this experiment actually reach, and does the truncated remainder of the artifact supply the per-unit arm rows or blocker diagnostics required to verify it?

## experiment_9923_v837_tool_complete_cost.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be determined because the JSON is truncated mid-object inside `adaptation_guard_overhead` before any verdict, gate outcome, or evaluation summary appears.

## WHAT IS MISSING
The artifact only contains the first three alphabetically ordered top-level keys—`MODEL_SPECS`, `adaptation_cost_ready_score`, and `adaptation_guard_overhead` (with `complete_clock_s`, `completed_blocks`, `component_clocks_s`, and `guard_tracks.causal_shadows` covering `v825_shadows` through `v829_shadows`, before cutting off inside `v830_shadows_summary.tracks[0].trace[0]` right after `regime_support`). Missing due to truncation are the rest of the JSON file: the remaining `guard_tracks` and outputs for `v834`, `v835`, `v836`, and `v837` (timed in `component_clocks_s`), any top-level verdict or headline claim, comparative metrics and per-unit/per-block evaluation rows for the `learning` phase (8.855s of 9.532s total clock) and the arms referenced in `v828_shadows` (`adaptive_kan_cl_refit`, `adaptive_probability_length_rich`) and `v826_shadows`/`v827_shadows` (adaptive vs. frozen), and any gate status or `gate_check_summary`.

## THE CHECK A READER CANNOT DO
What is the experiment's actual verdict or comparative result across its learning arms and gates, and is that result backed by per-unit rows or a concrete failure diagnostic?

## experiment_9924_v837_tool_rust_parity.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
The Rust implementation (`contrastive_energy_9924`) achieves float64 numerical and decision parity with the Python reference across all 17 item heads, 4 token heads, and 900 items (`honest_verdict`: `complete_positive_v837_tool_rust_parity`, `tool_rust_parity_ready_score`: `1`, `decision_agreement_rate`: `1.0`, `max_abs_prob_diff_all_heads`: `8.881784197001252e-16`, `max_abs_token_score_diff`: `3.3306690738754696e-16`), with all owned engineering gates passing and no efficacy claim.

## WHAT IS MISSING
nothing — `parity_breakdown` reports every one of the 21 heads (matching `rows`, `head_count`, and `token_head_count`) and all three splits (`CAL240`, `TEST300`, `TRAIN360`, summing to `item_count`: 900) using worst-case supremum bounds (`max_abs_score_diff`, `max_abs_dscp_pvalue_diff`, `max_abs_rank_diff`) and exact unanimity (`agreement_rate`: `1.0`, `dscp_decision_agreement_rate`: `1.0`), so every headline parity number can be checked directly and no outlier item can hide behind a pooled mean; `gate_check_summary` and `health_run` itemize all gate and health results; `per_unit_rows` hashes the 900-row output file; and `observed_speedup_ratio` is explicitly scoped as descriptive-only and matches `python_batch_ms` / `rust_batch_ms`.

## THE CHECK A READER CANNOT DO
none

## experiment_9925_v837_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This capstone receipt artifact (`honest_verdict`: `"complete_positive_v837_reconciliation"`, `reconciliation_ready_score`: `1`) makes an administrative reconciliation claim only (`claim_scope`: `"Administrative reconciliation only; no scientific success inferred."`) that all 13 V837 experiment slots (9913–9925) were authenticated and reconciled and all owned-code verification gates passed, with no comparative scientific claim.

## WHAT IS MISSING
nothing — checked `honest_verdict`, `claim_scope`, `preconditions_checked`, `gate_check_summary` (all 10 checks `passed: true` with `exit_code: 0`), `outcome_rows` and `per_unit_rows` (all 13 individual slots 9913–9925 with per-slot `disposition`, `readiness`, `identity_issues`, `reference`, and `blocked_diagnostic`, including the exact `TAUTOLOGY` details in `corrigendum_pending` for blocked slot 9921), `continuation_decisions`, `owned_statement_coverage`, `publication_gate_snapshot`, and `health_run`.

## THE CHECK A READER CANNOT DO
none
