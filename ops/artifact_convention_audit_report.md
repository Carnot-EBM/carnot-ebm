# Artifact convention audit

Can a stranger CHECK each artifact's claim, or must they trust it? Two conventions:
a comparative claim records PER-UNIT ROWS; a blocked verdict records WHY.

This audit never edits an artifact and never blocks anything. It surfaces; the operator
decides. Verdicts downgraded to CANNOT_DETERMINE by the audit-integrity guard rest on
evidence the reviewer could not have read -- do NOT act on them.

| verdict | count |
|---|---|
| CHECKABLE | 5 |
| CANNOT_DETERMINE | 3 |

## experiment_9785_v827_contract.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The visible prefix reports a contract-readiness receipt for `experiment_id` 9785 (`exp9785-contract`) with `contract_ready_score: 1` and 8/8 passing checks in `gate_check_summary` (`MODEL_SPECS: []`, `generated_tokens: 0`), but the artifact is truncated before any top-level verdict or claim fields alphabetically after `health_run`.

## WHAT IS MISSING
The provided JSON is truncated mid-string inside `health_run.planned_tests.historical_v808` (`"tests/python/test_v808_`). The only top-level fields present are `MODEL_SPECS`, `compact_table_references`, `contract_ready_score`, `current_work_receipts`, `duration_s`, `experiment_id`, `field_principles`, `flagged_adversarial`, `full_task_objects`, `gate_check_summary`, `gate_policy`, `gating_checks`, `generated_tokens`, and the start of `health_run`. Every top-level field alphabetically after `health_run`—such as `status`, `verdict`, `summary`, `results`, `metrics`, or any qualification/row tables—is cut off, and the `authority_tables.json` file named in `compact_table_references` is only an external path and SHA-256 reference.

## THE CHECK A READER CANNOT DO
Whether the truncated second half of the artifact (keys after `health_run`) records a blocked verdict without diagnostics or makes any comparative/qualification score claim unsupported by per-unit rows, rather than being a pure scaffolding receipt.

## experiment_9786_v827_halueval_logits_a.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The headline claim cannot be determined because the JSON artifact is truncated mid-object inside `current_work_receipts`, leaving only `cross_run_vs_exp9776_max_abs_diff: 0.0` visible and cutting off all subsequent top-level fields where any verdict, summary claim, or gate result would appear.

## WHAT IS MISSING
Only the first four alphabetically ordered top-level fields are present (`MODEL_SPECS`, `concurrent_model_count`, `cross_run_vs_exp9776_max_abs_diff`, and an incomplete `current_work_receipts` whose nested `current_invocation_events` array cuts off mid-entry at `"call_id": "206"`). Everything after that truncation point is missing: the rest of `current_work_receipts`, any top-level verdict/status or comparative claim fields, any per-unit or per-invocation metric rows needed to verify `cross_run_vs_exp9776_max_abs_diff` or any headline claim, and any `gate_check_summary` or blocker diagnostic field if the task was gated or blocked.

## THE CHECK A READER CANNOT DO
Whether this artifact makes a comparative claim backed by per-unit rows, reports a blocked verdict with or without a diagnostic, or is merely an unblocked receipt—and whether the truncated fields actually support `cross_run_vs_exp9776_max_abs_diff: 0.0` across individual units.

## experiment_9787_v827_victris_shiftjev_pause_d2d.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim can be identified because the artifact is truncated mid-JSON before any verdict, summary, or result fields appear.

## WHAT IS MISSING
The artifact only contains the alphabetically sorted top-level fields `MODEL_SPECS`, `archive_versions`, and an incomplete `archived_conformal_elo_rows` object (containing `calibration_n`, `calibration_traces`, `conformal_probability_radius`, `evaluation_n`, and a truncated `evaluation_traces` array that cuts off at `[49, 1` without closing brackets or braces). Missing are the rest of `evaluation_traces` and all subsequent top-level fields of the JSON document—including any claim, `verdict`, `status`, `gate_check_summary`, comparative metrics, or per-unit rows needed to know whether the artifact makes a comparative claim, is blocked, or is checkable.

## THE CHECK A READER CANNOT DO
What headline claim or blocked verdict (if any) did the full artifact record after `archived_conformal_elo_rows`, and does the truncated portion include per-unit rows or blocker diagnostics to substantiate it?

## experiment_9788_v827_halueval_admission.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This artifact reports an honest null (`honest_verdict`: `"complete_null_v827_halueval_admission"`) documenting deterministic float64 tensor reduction of 90 archived HaluEval/general logit pairs (`max_abs_recompute_diff`: `0.0`) with zero label inspection (`label_access_count`: `0`) and explicitly makes no comparative or predictive efficacy claim.

## WHAT IS MISSING
nothing (checked `honest_verdict`, `methodology`, `label_access_count`, `admission_ready_score`, `max_abs_recompute_diff`, `designated_raw_pair_count`, `per_unit_rows` with per-item `feature_diffs` and `max_abs_recompute_diff`, and `gate_check_summary` including the `adversarial` check's `verifier_report` diagnostic).

## THE CHECK A READER CANNOT DO
none

## experiment_9789_prospective_contrastive_energy.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9789 was blocked at `conductor_pre_gate` (`status`: `"blocked"`, `honest_verdict`: `"blocked_gate_check_failed"`) because 1 of 2 upstream pre-gates failed—specifically `exp9788-halueval-admission.admission_ready_score` had observed value `0` instead of expected `1` (while `exp9785-contract.static_methods_ready_score` passed with `1 == 1`), as recorded in `gate_check_summary`, `blocked_diagnostic_contract`, and `gates_evaluated`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9790_shifted_stream_self_learning.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9790 was blocked at `conductor_pre_gate` (`status`: `blocked`, `honest_verdict`: `blocked_gate_check_failed`) because 1 of 2 upstream gates in `gates_evaluated` failed—specifically `exp9788-halueval-admission` had `admission_ready_score` equal to `0` instead of expected `1`, as also recorded in `gate_check_summary`, `blocked_diagnostic_contract`, `failed_upstream`, `failed_field`, `failed_observed`, `failed_expected`, and `failed_evidence_sha256`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9794_v827_halueval_dialogue_cohort_authority.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
The artifact is a cohort-sealing and tokenizer-metadata receipt reporting an honest null (`honest_verdict`: "complete_null_v827_halueval_dialogue_cohort_authority", `dialogue_cohort_authority_ready_score`: 0, `methodology` stating no forward pass, generation, or detector efficacy measurement) with one failing gate (`adversarial`, `returncode`: 1) logged in `gate_check_summary`.

## WHAT IS MISSING
nothing (inspected `honest_verdict`, `methodology`, `MODEL_SPECS`, `generated_tokens`, `dialogue_cohort_authority_ready_score`, `eligible_candidate_count`, `excluded_counts`, `item_count`, `evaluator_labels_unopened`, `per_unit_rows`, and `gate_check_summary`; no comparative claim is made, per-unit rows are recorded, and the sole failing gate `adversarial` is explicitly identified in `gate_check_summary` with `passed: false`, `returncode: 1`, `argv`, and `stdout`/`stderr` path and sha256 references, even though the pasted excerpt truncates mid-`per_unit_rows`).

## THE CHECK A READER CANNOT DO
none

## experiment_9795_v827_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This synthesis-only capstone (`honest_verdict`: `complete_positive_v827_reconciliation`, `reconciliation_ready_score`: 1) claims only to have completed administrative reconciliation of the 11 v827 outcome slots with all 10 checks in `gate_check_summary` passing and every slot's disposition preserved unchanged in `per_unit_rows`, while making no comparative scientific claim (`claim_scope`, `current_science_paper_ready`: false).

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none
