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

## experiment_9827_v830_qa_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline verdict is an honest null on the V830 HaluEval/QA decision audit (`honest_verdict: "complete_null_v830_qa_decision_audit"`, `independent_generalization_score: 0`), accompanied by descriptive-only cross-dataset transfer contrasts in `cross_dataset_transfer_summary` showing `frozen_dialogue_localized_transfer` beating `frozen_general_localized_transfer` and losing to `localized_contrastive_energy`.

## WHAT IS MISSING
The JSON artifact is truncated mid-object inside `length_tertile_slices.long.static_arm_metrics.prevalence.decision_counts`, cutting off the rest of `length_tertile_slices` (including the `medium` and `short` slices) and every top-level key alphabetically after `length_tertile_slices`. Every metric block present before truncation (`crc_feasibility_phase_2606_29054`, `cross_dataset_transfer_summary`, and `length_tertile_slices.long`) is explicitly marked `"affects_gate": false` and `"descriptive_only": true` and contains only aggregate arm/cell metrics (plus `item_ids` in `length_tertile_slices.long` without per-item scores or labels). Missing from the visible text are: (1) the primary, gate-affecting evaluation results and contrasts that determine `honest_verdict` and `independent_generalization_score` (and would clarify why `gate_check_summary`'s `verifier_check.verifier_report.reports[0].honest_verdict` instead says `"complete_disqualified_v830_qa_decision_audit"`), and (2) any per-unit/per-query rows (for the 300 TEST queries referenced in `cross_dataset_transfer_summary.contrasts`) that may or may not reside in keys after `length_tertile_slices` (note that `gate_check_summary` records `row_lint` passing, so their presence or absence in the truncated tail cannot be inferred).

## THE CHECK A READER CANNOT DO
Whether the primary V830 QA decision audit arms actually produced a genuine null across the 300 TEST queries (and whether per-query rows exist to audit arm behavior, outliers, or degeneracy) rather than an artifact of truncation or disqualification.

## experiment_9828_v830_qa_complete_cost.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be read because the JSON is truncated mid-object before any verdict, gate outcome, or comparative result section appears.

## WHAT IS MISSING
Only the first three alphabetically ordered top-level keys are visible—`MODEL_SPECS`, `adaptation_cost_ready_score`, and an incomplete `adaptation_guard_overhead` (containing `complete_clock_s`, `completed_blocks`, `component_clocks_s`, `cost_accounting`, `cpu_clocks_s`, `gate_policy`, and `guard_tracks` for `"replay"`, `"mechanism"`, `"safer"`, and `"eprocess"`). The payload cuts off mid-key at `"block"` inside the `"eprocess"` track's `trace` (after block 10 of `completed_blocks`: 15), so the remainder of `adaptation_guard_overhead` and every subsequent top-level field—including the headline verdict/claim, any `gate_check_summary` corresponding to `gate_policy` (`"current_milestone_only_v1"`), and any aggregate or per-unit results for the six arms referenced in `component_clocks_s.durable_six_arm_learning`—are missing.

## THE CHECK A READER CANNOT DO
Does this run claim a comparative win or a blocked gate for its six-arm learning experiment (`durable_six_arm_learning`), and if so, does the untruncated artifact back that verdict with per-unit rows or a failing-check diagnostic?

## experiment_9829_v830_qa_rust_parity.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
The Rust `contrastive_energy_9829` implementation achieves exact float64 scoring and decision parity with the Python reference (`max_abs_prob_diff_all_heads = 0.0`, `all_rules_decision_agreement_rate = 1.0`, and `sealed_max_abs_prob_diff <= 4.44e-16` against sealed Exp9825 predictions) across all 4 frozen heads, 3 splits (900 items), and all selective rules, while explicitly making no efficacy or acceleration claim (`methodology`, `timing_scope`).

## WHAT IS MISSING
nothing (checked `rows`, `parity_breakdown`, `per_unit_rows`, `methodology`, `timing_scope`, `gate_check_summary`, `health_run`, `honest_verdict`, and `verdict_class`: every head × split cell reports an exact worst-case `max_abs_prob_diff` of `0.0` rather than a pooled mean, every head × rule × alpha cell reports an exact `1.0` agreement rate, the 900 item-level rows are referenced by `row_count` and `sha256` in `per_unit_rows`, and the task is not blocked, with all 17 checks in `gate_check_summary` passing).

## THE CHECK A READER CANNOT DO
none

## experiment_9830_v830_fever_gold_cohort_authority.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This is a non-comparative scaffolding and receipt artifact claiming that the FEVER gold cohort authority (`item_count`: 900, `fever_cohort_authority_ready_score`: 1, `honest_verdict`: `complete_positive_v830_fever_gold_cohort_authority`) was constructed, sealed before label access (`label_metadata.roles_sealed_before_label_access`: true), and passed all milestone checks in `gate_check_summary`, with no model load or detector efficacy measured (`inference_substrate_class`: `no_model_load`, `methodology`, `MODEL_SPECS`: `[]`).

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9831_v830_fever_logits_a.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Cannot be determined because the JSON artifact is truncated mid-object inside its invocation event log before any claim, outcome, or verdict fields appear.

## WHAT IS MISSING
The artifact is cut off mid-JSON inside `current_work_receipts` -> `current_invocation_events` at `call_id` `"206"` right after `"operation": "forward",` (with no closing braces or brackets). The only fields present are top-level `MODEL_SPECS` (`hf_id`, `quantization`), `concurrent_model_count`, and the partial `current_work_receipts` array (containing inner `MODEL_SPECS` and `current_invocation_events` entries with `call_id`, `monotonic_ns`, `operation`, `owner_pid`, `run_id`, `scope`, `state`, and `transport`). Because the JSON keys are alphabetically sorted, the entire remainder of the file after `current_work_receipts` is missing—so a reader cannot see whether any verdict, gate/blocker diagnostic (`gate_check_summary`, `status`, `verdict`), comparative summary (`metrics`, `results`, `summary`), or per-unit result rows exist at all, or whether the file is purely a work-receipt log.

## THE CHECK A READER CANNOT DO
Does the untruncated artifact make a comparative claim or report a blocked verdict—and if so, does it supply per-unit rows to verify the comparison or a diagnostic naming the failed check and observed value?

## experiment_9832_v830_fever_logits_b.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Cannot be determined because the JSON artifact is truncated mid-object inside `current_work_receipts` before any headline claim, verdict, or result section appears.

## WHAT IS MISSING
Only the top-level fields `MODEL_SPECS`, `concurrent_model_count`, and the beginning of `current_work_receipts` (with nested `MODEL_SPECS` and `current_invocation_events` entries containing `call_id`, `monotonic_ns`, `operation`, `owner_pid`, `run_id`, `scope`, `state`, and `transport`, cut off at `call_id` `"206"` after `"operation": "forward",`) are present. Because the top-level keys are alphabetically sorted and the file is truncated inside `current_work_receipts`, the entire remainder of the JSON object is missing—including any verdict/status/claim fields, aggregate summary metrics, per-unit/per-condition result rows, or blocker diagnostics such as `gate_check_summary`.

## THE CHECK A READER CANNOT DO
Does the truncated remainder of this artifact make a comparative claim or report a blocked verdict, and if so, does it back that up with per-unit result rows or a concrete blocker diagnostic?

## experiment_9833_v830_fever_logits_c.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim is visible because the JSON artifact is truncated mid-object inside `"current_work_receipts"` before any verdict, metrics, or summary fields appear.

## WHAT IS MISSING
The artifact only contains the top-level fields `"MODEL_SPECS"`, `"concurrent_model_count"`, and the beginning of `"current_work_receipts"` (containing nested `"MODEL_SPECS"` and `"current_invocation_events"` entries with `"call_id"`, `"monotonic_ns"`, `"operation"`, `"owner_pid"`, `"run_id"`, `"scope"`, `"state"`, and `"transport"`), cutting off mid-entry at `"call_id": "206"`, `"operation": "forward"`. The entire remainder of the JSON document is missing, including any verdict/status field, comparative claim or metrics, per-unit rows, or blocking diagnostic (such as `gate_check_summary`) that would appear alphabetically after `"current_work_receipts"`.

## THE CHECK A READER CANNOT DO
Did this artifact record a comparative claim or a blocked verdict in its truncated remainder, and if so, does it include per-unit outcome rows or a blocking diagnostic explaining which check failed and what value it observed?

## experiment_9834_v830_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This artifact makes no comparative scientific claim; it is an administrative reconciliation receipt (`honest_verdict`: `"complete_positive_v830_reconciliation"`, `claim_scope`: `"Administrative reconciliation only; upstream nulls, blocks and missing measurements remain unchanged."`) confirming that twelve upstream experiment slots (9822–9833) were authenticated and reconciled with all milestone gate checks passing.

## WHAT IS MISSING
nothing (inspected `claim_scope`, `honest_verdict`, `current_science_paper_ready`, `current_work_receipts`, `outcome_rows`, `per_unit_rows`, `gate_check_summary`, `health_run`, `continuation_decisions`, and `fever_cohort_and_shards_summary`; although the provided JSON truncates inside `per_unit_rows` at `experiment_id` 9833, all 13 per-experiment rows are already complete in `outcome_rows` and no comparative efficacy claim is made).

## THE CHECK A READER CANNOT DO
none
