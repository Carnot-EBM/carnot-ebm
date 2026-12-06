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

## experiment_9879_v834_gsmplus_logits_c.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim is visible because the JSON artifact is truncated mid-entry before any verdict, gate status, or result fields appear.

## WHAT IS MISSING
Only the top-level fields `MODEL_SPECS`, `concurrent_model_count`, and the beginning of `current_work_receipts` (containing nested `MODEL_SPECS` and `current_invocation_events` entries with `call_id`, `monotonic_ns`, `operation`, `owner_pid`, `run_id`, `scope`, `state`, and `transport`) are present before the file cuts off mid-key (`"ope`) inside `call_id` `"206"`. Everything after that point is missing, including any verdict or claim field, gate diagnostic fields (such as `gate_check_summary`), aggregate metrics, or per-unit result rows that would follow `current_work_receipts`.

## THE CHECK A READER CANNOT DO
Does this artifact make a comparative claim or report a blocked verdict after `current_work_receipts`, and if so, does it provide per-unit rows or a diagnostic explaining which check failed?

## experiment_9880_v834_gsmplus_admission.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This is a non-blocked data-admission and tensor-reduction receipt (`honest_verdict`: `"complete_positive_v834_gsmplus_admission"`, `gsmplus_admission_ready_score`: `1`, all 10 `gate_check_summary` checks passed) making no comparative or efficacy claim (`methodology`, `MODEL_SPECS`: `[]`, `label_access_count`: `0`, `generated_tokens`: `0`) and recording per-unit `feature_diffs` and `max_abs_recompute_diff`: `0.0` in `per_unit_rows`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9881_v834_gsmplus_prospective_energy.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The visible prefix reports `honest_verdict: "complete_positive_v834_gsmplus_prospective_static"` and `gsmplus_static_predictions_ready_score: 1` for fitting, calibrating, and sealing 14 GSM-Plus heads on `TRAIN450`/`CAL150` (with `methodology` disclaiming any `TEST300` superiority or compute-savings claim), but the artifact is truncated before any post-`per_unit_rows` results or claim-summary sections appear.

## WHAT IS MISSING
The artifact JSON is hard-truncated mid-object inside `per_unit_rows` immediately after `"prediction_row": 178` (`"static_role": "TRAIN450"`). Because the top-level keys are alphabetically sorted (`MODEL_SPECS`, `access_audit`, `arm_count`, `conformal_thinking_dual_threshold_summary_2602_03814`, `current_work_receipts`, `fitted_heads_reference`, `full_prediction_reference`, `gate_check_summary`, `honest_verdict`, `methodology`, `owned_statement_coverage`, `per_unit_rows`), the truncation cuts off:
1. All top-level fields alphabetically after `per_unit_rows` (e.g., the actual SAFER CP101, SCRC Hoeffding101, SCoRE, FST-CP/CARE, e-closure, per-arm/alpha certification results, and any comparative summaries or verdict rationale described in `methodology`).
2. The rest of `per_unit_rows` (rows 179 onward, including all `CAL150` items listed in `access_audit`), leaving it unverifiable whether `CAL150` rows carry per-unit arm scores/labels or—like visible `TRAIN450` rows 0–178—contain only `item_id`, `prediction_row`, and `static_role` pointers into the external `full_prediction_reference` and `evaluator_labels_reference` files.
3. Per-unit `CAL150` scores/decisions backing the aggregate per-arm counts (`accept_count`, `reject_count`, `continue_count`, `premature_reject_count`, `wrong_accept_count`) shown in `conformal_thinking_dual_threshold_summary_2602_03814.arms`.

## THE CHECK A READER CANNOT DO
What exact results or comparative claims in the truncated tail justify `honest_verdict: "complete_positive_v834_gsmplus_prospective_static"`, and do the unseen `CAL150` entries of `per_unit_rows` (or a later table) record inline per-unit arm metrics rather than leaving them solely in the external `full_predictions.json`?

## experiment_9882_v834_gsmplus_shifted_self_learning.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim or verdict is visible because the JSON artifact is truncated mid-object before any summary, gate, or verdict fields appear.

## WHAT IS MISSING
The remainder of the JSON payload after `carried_shadow_summaries.v828_shadows.tracks[0].trace[11]` is cut off, omitting all top-level keys alphabetically following `carried_shadow_summaries` (including any verdict, comparative headline claim, `gate_check_summary`, final arm metrics, or per-unit evaluation rows). Only `MODEL_SPECS` (empty), `block_acceptance_summary`, `block_count`, and a partial `carried_shadow_summaries` (`v825_shadows`, `v826_shadows`, `v827_shadows`, and truncated `v828_shadows`) are present.

## THE CHECK A READER CANNOT DO
A reader cannot determine what headline claim or gate status this run produced—or whether the missing verdict is backed by per-unit evaluation rows or a diagnostic failure reason—because the artifact terminates mid-trace before those sections appear.

## experiment_9883_v834_gsmplus_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim or gate verdict is present because the artifact is truncated mid-JSON inside a descriptive-only diagnostic section (`cold_length_tertile_slices.tertiles.long.static_arm_metrics.svgp_kan_energy.decision_counts`).

## WHAT IS MISSING
The remainder of the alphabetically keyed JSON document after `cold_length_tertile_slices`. Only `MODEL_SPECS`, `authentication_monotonic_timestamp_ns`, `bootstrap_draws`, `cct_transfer_calibration_diagnostic_2609_10737`, `code_references`, and part of `cold_length_tertile_slices` (all substantive sections marked `"affects_gate": false` and `"descriptive_only": true`) appear before truncation. Missing are any headline claim, gate verdict, `gate_check_summary` (or blocker diagnostic), primary comparative metrics, and—even for the visible `cold_length_tertile_slices` aggregate arm metrics (`raw_arm_metrics`, `residual_arm_metrics`, `tertiles.long.online_arm_metrics`, `tertiles.long.static_arm_metrics`)—per-item ground-truth error labels and per-item predictions/decisions across arms (since `cold_length_tertile_slices.per_unit` records only `item_id`, `control_residual_logit`, and `primary_residual_logit`).

## THE CHECK A READER CANNOT DO
A reader cannot determine what the experiment's headline claim or gate outcome is—or whether the rest of the artifact supplies per-unit rows (or a blocker diagnostic) to verify it—because the JSON cuts off before any gating/verdict fields or full per-item evaluation records appear.

## experiment_9884_v834_gsmplus_complete_cost.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact is truncated mid-JSON inside `adaptation_guard_overhead.state_reference.path` before any top-level verdict, gate outcome, or five-arm comparative claim appears, leaving only `adaptation_cost_ready_score` (`1`), block-level diagnostic traces (`guard_tracks`), and single-arm `pure_CAL_certification` outputs visible.

## WHAT IS MISSING
The entire remainder of the JSON document after `adaptation_guard_overhead.state_reference.path` (cut off mid-string at `"/home/ianblenke/github.com/ianblenke/carnot/results/raw/experiment_9884_`). Only the top-level keys `MODEL_SPECS`, `adaptation_cost_ready_score`, and a partial `adaptation_guard_overhead` (containing `complete_clock_s`, `completed_blocks`, `component_clocks_s`, `cost_accounting`, `cpu_clocks_s`, `evaluator_vault_opened`, `gate_policy`, `guard_tracks`, `individual_paper_cost_s`, `noninterference`, `pure_CAL_certification`, `readback_exact`, `runner_identity`, `scope`, and the truncated `state_reference`) are present; any top-level verdict, `gate_check_summary`, headline comparative claim across the five arms referenced in `adaptation_guard_overhead.scope`, and per-unit or per-arm outcome rows are cut off.

## THE CHECK A READER CANNOT DO
What is the experiment's overall verdict or five-arm comparative result under `gate_policy` (`"current_milestone_only_v1"`), and does the truncated remainder of the artifact supply per-unit rows (or a blocking diagnostic if gated) to verify it?

## experiment_9885_v834_gsmplus_rust_parity.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
The artifact makes no efficacy, training, inference, or acceleration claim (`methodology`) and claims only deterministic Rust-vs-Python numerical and decision-replay parity (`honest_verdict`: `"complete_positive_v834_gsmplus_rust_parity"`, `gsmplus_rust_parity_ready_score`: `1`, `decision_agreement_rate`: `1.0`, `max_abs_prob_diff_all_heads`: `6.661338147750939e-16`), backed by per-head, per-split (`TRAIN450`, `CAL150`, `TEST300`), and per-rule worst-case diffs and agreement rates across all 28 heads in `parity_breakdown`, passing gates in `gate_check_summary`, and a content-addressed `per_unit_rows` reference (`row_count`: `900`).

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9886_v834_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This is an administrative reconciliation receipt (`honest_verdict`: `"complete_positive_v834_reconciliation"`, `claim_scope`: `"Administrative reconciliation only; upstream nulls, blocks and missing measurements remain unchanged."`) claiming only that the 12 upstream V834 experiment slots and the capstone slot (13 total) were authenticated and reconciled with all scientific outcomes preserved as `null` and `current_science_paper_ready: false`.

## WHAT IS MISSING
nothing — checked `claim_scope`, `honest_verdict`, `methodology`, `outcome_rows` (all 13 experiment slots 9874–9886 present in full with per-slot `disposition`, `readiness`, `identity_issues`, and `reference` hashes), `gate_check_summary` (all 10 checks with `passed: true`, `exit_code`, and log references), `continuation_decisions`, `gsmplus_science_summary` (all scientific scores `0` / `disposition: "null"`), `cached_manifest_profile` (`savings_claim: null`, per-file `content_profiles`), and `owned_statement_coverage`; although the provided excerpt truncates `per_unit_rows` at experiment 9882, it duplicates `outcome_rows`, which is already complete.

## THE CHECK A READER CANNOT DO
none
