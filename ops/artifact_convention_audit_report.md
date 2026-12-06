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

## experiment_9866_v833_prmbench_logits_c.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Unknown because the artifact is truncated mid-JSON inside `current_work_receipts` before any verdict, claim, or results fields appear.

## WHAT IS MISSING
The entire remainder of the JSON document after the truncation point at `"call_id": "206"`, `"monotonic_ns": 1831108832164564`, `"ope`—including any top-level fields sorted alphabetically after `"current_work_receipts"` (such as a verdict/status field, comparative results/metrics, per-unit rows, or `gate_check_summary`). Only top-level `"MODEL_SPECS"`, `"concurrent_model_count"`, and an unclosed `"current_work_receipts"` array containing nested `"MODEL_SPECS"` and an unclosed `"current_invocation_events"` list (with `"call_id"`, `"monotonic_ns"`, `"operation"`, `"owner_pid"`, `"run_id"`, `"scope"`, `"state"`, and `"transport"`) are present.

## THE CHECK A READER CANNOT DO
Does the truncated remainder of this artifact after `current_work_receipts` make a comparative claim without per-unit rows or report a blocked verdict without a diagnostic (such as `gate_check_summary`), or is it merely a receipt with no claim?

## experiment_9867_v833_prmbench_admission.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This is a data-admission and cold-reduction receipt artifact (`honest_verdict: "complete_positive_v833_prmbench_admission"`) claiming authentication and admission of 600 unique PRMBench items with exact float64 cold-reduction (`max_abs_recompute_diff: 0.0`) across 60 dual-pass NPY pairs, and explicitly making no model load, label access, or comparative efficacy claim.

## WHAT IS MISSING
nothing — this artifact is not blocked and makes no comparative claim (`honest_verdict`, `methodology`, `admitted_item_count`, `category_counts`, `label_access_count`, `max_abs_recompute_diff`, `current_work_receipts`, `gate_check_summary`, and `per_unit_rows` with per-item `feature_diffs` and `max_abs_recompute_diff` are present; the only omission is input truncation of the pasted JSON mid-array inside `per_unit_rows` at `selection_order: 430`).

## THE CHECK A READER CANNOT DO
none

## experiment_9868_v833_prmbench_prospective_energy.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact declares a positive prospective static result across 13 arms (`honest_verdict: "complete_positive_v833_prmbench_prospective_static"` with `arm_count: 13`, while `methodology` disclaims any unconditional certificate or TEST efficacy/superiority claim), but the actual headline quantitative claim and results are cut off because the JSON is truncated.

## WHAT IS MISSING
The artifact is truncated mid-object at element 136 of `per_unit_rows` (ending abruptly at `{"item_id"`), so it is missing the rest of `per_unit_rows` (all remaining `TRAIN300` rows and all `CAL100` rows) as well as every top-level field alphabetically after `per_unit_rows` (where arm-level results, metrics, certificates, or summary tables would appear). Among the fields that ARE present—`honest_verdict`, `arm_count`, `methodology`, `access_audit`, `current_work_receipts`, `gate_check_summary`, and `per_unit_rows` (rows 0–135)—no experimental metrics or outcomes appear at all: the visible `per_unit_rows` entries contain only `item_id`, `prediction_row`, and `static_role`, while predictions, fitted heads, and labels are only pointed to via external paths in `full_prediction_reference`, `fitted_heads_reference`, and `evaluator_labels_reference`.

## THE CHECK A READER CANNOT DO
What quantitative result justifies `honest_verdict: "complete_positive_v833_prmbench_prospective_static"` across the 13 arms, and do the truncated `CAL100` rows or post-`per_unit_rows` fields provide per-unit scores/outcomes to verify it or only aggregate summaries?

## experiment_9869_v833_prmbench_shifted_self_learning.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The headline claim cannot be read because the JSON artifact is truncated mid-object inside `carried_shadows_summary` before any verdict, gate check, or comparative evaluation summary appears.

## WHAT IS MISSING
Only the alphabetically first top-level fields are present—`MODEL_SPECS`, `block_acceptance_summary`, `block_count`, and an incomplete `carried_shadows_summary` (containing `v825_shadows`, `v826_shadows`, `v827_shadows`, and `v828_shadows`, which cuts off mid-entry at `"block": ` in the `bandit` track). The rest of the JSON payload is missing, including any headline claim or `verdict` field, any `gate_check_summary` / blocking diagnostic, any comparative evaluation summary (such as the arm-level Brier scores referenced in `carried_shadows_summary`), and any per-unit or per-example evaluation rows.

## THE CHECK A READER CANNOT DO
Did this experiment report a comparative win, a null result, or a blocked verdict in the truncated remainder of the artifact, and if so, does that omitted section include per-unit evaluation rows or a `gate_check_summary` diagnostic?

## experiment_9870_v833_prmbench_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be identified because the JSON is truncated mid-key inside `crc_feasibility_2606_29054.cells` (`{"bernstein_u`) before any verdict, gate outcome, or primary claim fields appear, while both visible analysis blocks are explicitly marked non-gating (`"affects_gate": false`).

## WHAT IS MISSING
The entire remainder of the alphabetically sorted JSON after the present top-level keys (`MODEL_SPECS`, `authentication_monotonic_timestamp_ns`, `bayesianprm_uncertainty_slice`, `bootstrap_draws`, `code_references`, and the truncated `crc_feasibility_2606_29054`) is missing—specifically any headline verdict/status field, primary comparative results, `gate_check_summary` (or blocker diagnostics if gated), and any top-level per-unit evaluation rows. In addition, within the visible `bayesianprm_uncertainty_slice` (which declares `"descriptive_only": true`, `"affects_gate": false`, and `"target_certificate_claimed": false`), `per_unit` contains only `item_id`, `mean_p_error`, `conservative_p_error`, and `disagreement`, omitting per-item ground-truth labels and per-arm scores/decisions needed to recompute `conservative_brier` or the aggregate `high`/`low` `online_arm_metrics` and `static_arm_metrics`.

## THE CHECK A READER CANNOT DO
Did this experiment pass a comparative gate, report a null, or get blocked—and does the truncated remainder of the artifact record per-unit rows (or a `gate_check_summary` diagnostic) to verify that headline outcome?

## experiment_9871_v833_prmbench_complete_cost.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be read because the JSON is truncated mid-object inside `adaptation_guard_overhead.pure_CAL_certification.eclosure.targets["0.2"].states` before any top-level verdict, gate outcome, or five-arm comparison results appear.

## WHAT IS MISSING
The remainder of the JSON document after the truncated token inside `adaptation_guard_overhead.pure_CAL_certification.eclosure.targets["0.2"].states[13]`. Only the top-level fields `MODEL_SPECS`, `adaptation_cost_ready_score`, and the incomplete `adaptation_guard_overhead` object (containing `complete_clock_s`, `completed_blocks`, `component_clocks_s` including `durable_five_arm_learning`, `cpu_clocks_s`, `gate_policy`, `guard_tracks`, `noninterference`, and partial `pure_CAL_certification`) are present; all subsequent fields in `adaptation_guard_overhead` and all top-level fields alphabetically after `adaptation_guard_overhead` (such as the overall verdict, `gate_check_summary`, five-arm learning metrics, and any per-unit/per-arm comparison rows) are cut off.

## THE CHECK A READER CANNOT DO
Did the experiment's headline claim or `current_milestone_only_v1` gate pass, fail, or block—and if it claimed a comparative improvement across the arms timed in `component_clocks_s.durable_five_arm_learning` or reported a block, did the truncated portion record per-unit rows or the failing gate diagnostic?

## experiment_9872_v833_prmbench_rust_parity.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
The Rust `contrastive_energy_9872` binary achieves numerical and decision parity with Python on frozen float64 head scoring and seal replay across 26 heads and 600 items (`max_abs_prob_diff_all_heads` = `8.881784197001252e-16`, `decision_agreement_rate` = `1.0`, `honest_verdict` = `complete_positive_v833_prmbench_rust_parity`), with `methodology` explicitly disclaiming any efficacy, training, inference, or acceleration claim.

## WHAT IS MISSING
nothing (the artifact is not blocked, makes no comparative efficacy claim, and provides complete per-head, per-split, and per-rule worst-case bounds and exact agreement rates in `parity_breakdown` matching `decision_agreement_rate`, `max_abs_prob_diff_all_heads`, and `rows`, alongside a hashed `per_unit_rows` reference, timing inputs `python_batch_ms`/`rust_batch_ms` matching `observed_speedup_ratio`, and full passing gate receipts in `gate_check_summary`).

## THE CHECK A READER CANNOT DO
none

## experiment_9873_v833_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This capstone artifact makes an administrative reconciliation claim only (`honest_verdict`: `"complete_positive_v833_reconciliation"` across 13 V833 experiment slots, with `claim_scope` explicitly limiting it to administrative reconciliation and `current_science_paper_ready`: `false`, making no comparative scientific claim).

## WHAT IS MISSING
nothing (`claim_scope`, `honest_verdict`, `per_unit_rows` and `outcome_rows` for all 13 individual slots 9861–9873 with per-slot `disposition`, `readiness`, `identity_issues`, `reported_milestone`, `reported_task_id`, and `reference` hashes, plus `gate_check_summary`, `health_run`, `continuation_decisions`, `owned_statement_coverage`, and `cached_manifest_profile.content_profiles` are all present, allowing a reader to directly inspect every slot's status—including the 3 nulls and 2 disqualified slots—and every gate check).

## THE CHECK A READER CANNOT DO
none
