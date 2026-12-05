# Artifact convention audit

Can a stranger CHECK each artifact's claim, or must they trust it? Two conventions:
a comparative claim records PER-UNIT ROWS; a blocked verdict records WHY.

This audit never edits an artifact and never blocks anything. It surfaces; the operator
decides. Verdicts downgraded to CANNOT_DETERMINE by the audit-integrity guard rest on
evidence the reviewer could not have read -- do NOT act on them.

| verdict | count |
|---|---|
| CHECKABLE | 6 |
| CANNOT_DETERMINE | 2 |

## experiment_9840_v831_fever_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact claims a completed null outcome (`honest_verdict`: `"complete_null_v831_fever_decision_audit"`, `independent_generalization_score`: `0`, `fever_audit_complete_score`: `1`) on the V831 FEVER decision audit while reporting descriptive-only CRC feasibility, cross-dataset transfer, and FST-CP summaries.

## WHAT IS MISSING
The artifact JSON is sorted alphabetically by top-level key (`MODEL_SPECS` through `length_tertile_slices`) and truncated mid-string inside `length_tertile_slices.long.item_ids` (ending at `"fe`). Because every analysis block visible before truncation—`crc_feasibility_phase_2606_29054`, `cross_dataset_transfer_summary`, and `fst_cp_test300_summary`—explicitly sets `"affects_gate": false` and `"descriptive_only": true`, the artifact is missing:
1. The primary gate-evaluating results (primary arm metrics, primary paired contrasts on FEVER TEST300, and gate criteria) that substantiate `honest_verdict` (`"complete_null_v831_fever_decision_audit"`) and `independent_generalization_score` (`0`), as well as anything explaining the discrepancy with `gate_check_summary`'s `verifier_check.verifier_report` entry reporting `"complete_disqualified_v831_fever_decision_audit"`.
2. Any per-claim/per-unit rows (per-item predictions, decisions, and labels across the 300 TEST claims) for both the primary arms and the `cross_dataset_transfer_summary` arms—since keys alphabetically after `length_tertile_slices` (e.g., `per_item_*`, `predictions`, `primary_*`, `results`, `rows`, `summary`) are cut off, it cannot be verified whether per-unit rows exist in the full file or were omitted (even though `gate_check_summary` shows `row_lint` passed).

## THE CHECK A READER CANNOT DO
Whether the primary FEVER TEST300 null comparison behind `honest_verdict = "complete_null_v831_fever_decision_audit"` and `independent_generalization_score = 0` is backed by per-claim rows (and what its primary arm metrics and contrasts even are), or whether the truncated remainder of the artifact records only aggregate numbers.

## experiment_9841_v831_fever_complete_cost.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim can be read because the JSON artifact is truncated mid-array before any verdict, gate outcome, or six-arm comparison results appear (only `adaptation_cost_ready_score: 1` and partial timing/guard traces are visible).

## WHAT IS MISSING
The artifact is cut off mid-JSON inside `adaptation_guard_overhead.guard_tracks` (`key: "eprocess"`, `block: 6`, inside the 101-element `evalues_before` array after `6.215121390205667e-08,`), leaving the JSON unclosed after only three alphabetically sorted top-level keys: `MODEL_SPECS`, `adaptation_cost_ready_score`, and `adaptation_guard_overhead` (which itself contains `complete_clock_s`, `completed_blocks`, `component_clocks_s`, `cost_accounting`, `cpu_clocks_s`, `gate_policy`, and `guard_tracks` for `laci`, `cop`, `retro`, `pricecheck`, `replay`, `mechanism`, `safer`, and the truncated `eprocess`). Missing due to truncation are the rest of the `eprocess` trace (blocks 6–14) and all subsequent top-level fields: the headline claim/verdict, the gate evaluation or `gate_check_summary` for `gate_policy: "current_milestone_only_v1"`, the arm-level comparison metrics for `component_clocks_s.durable_six_arm_learning`, and any per-unit or per-arm result rows needed to audit them.

## THE CHECK A READER CANNOT DO
Did the experiment pass, fail, or get blocked under `gate_policy: "current_milestone_only_v1"`, and—if it made a comparative claim across the six arms referenced in `durable_six_arm_learning`—do per-unit rows exist to verify that claim (or, if blocked, does a diagnostic record which check failed)?

## experiment_9842_v831_fever_rust_parity.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
The artifact claims deterministic Rust-vs-Python implementation parity (`honest_verdict: "complete_positive_v831_fever_rust_parity"`, `max_abs_prob_diff_all_heads: 0.0`, `all_rules_decision_agreement_rate: 1.0`) across all 12 frozen heads, 3 splits (`CAL150`, `TEST300`, `TRAIN450`), and all 6 decision rules/alphas reported per condition in `parity_breakdown` with all gates passing in `gate_check_summary`, while explicitly disclaiming any efficacy, inference, or acceleration claim in `methodology` and `timing_scope`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9843_v831_prmbench_cohort_authority.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
No comparative claim: this cohort-authority scaffolding/receipt artifact builds and seals a 600-item PRMBench cohort (`no_model_load`, no inference or detector evaluation) and records a disqualified verdict (`complete_disqualified_v831_prmbench_cohort_authority`) due to a failed `outside_checkout_cold_replay` gate.

## WHAT IS MISSING
nothing — checked `honest_verdict` (`complete_disqualified_v831_prmbench_cohort_authority`), `methodology`, `MODEL_SPECS` (`[]`), `generated_tokens` (`0`), `inference_substrate_class` (`no_model_load`), `gate_check_summary` (which explicitly identifies the failing check `outside_checkout_cold_replay` with `passed: false`, `returncode: 1`, `timed_out: false`, `argv`, and `stderr` path/sha256 while the other nine gates record `passed: true`), `health_run` (`affects_gate: false`), `category_counts`, `excluded_counts`, and `per_unit_rows`.

## THE CHECK A READER CANNOT DO
none

## experiment_9844_prmbench_logits_a.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9844 was blocked at `conductor_pre_gate` (`status: "blocked"`, `honest_verdict: "blocked_gate_check_failed"`) because 1 of 2 upstream gates failed—specifically `exp9843-prmbench-cohort-authority.prmbench_cohort_authority_ready_score` observed `0` when expecting `1`—with full per-gate results, expected/actual values, evidence paths, and SHA-256 hashes recorded in `gate_check_summary`, `blocked_diagnostic_contract`, and `gates_evaluated`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9845_prmbench_logits_b.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Exp9845 makes no comparative experimental claim and reports that it was blocked at `conductor_pre_gate` (`honest_verdict`: `blocked_gate_check_failed`) because 1 of 2 upstream gates failed (`exp9843-prmbench-cohort-authority.prmbench_cohort_authority_ready_score` observed `0` when `1` was expected).

## WHAT IS MISSING
nothing — inspected `status`, `honest_verdict`, `blocked_at_layer`, `blocked_reason`, `failed_upstream`, `failed_field`, `failed_operator`, `failed_expected`, `failed_observed`, `failed_evidence_path`, `failed_evidence_sha256`, `blocked_diagnostic_contract`, `gate_check_summary`, and `gates_evaluated`, which record every gate checked, the exact failing condition, observed vs. expected values, and the upstream artifact path and SHA-256 digest.

## THE CHECK A READER CANNOT DO
none

## experiment_9846_prmbench_logits_c.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9846 was blocked at `conductor_pre_gate` because 1 of 2 upstream pre-gates failed (`exp9843-prmbench-cohort-authority.prmbench_cohort_authority_ready_score` observed `0` when `== 1` was expected).

## WHAT IS MISSING
nothing (checked `status`, `honest_verdict`, `blocked_at_layer`, `gate_check_summary`, `blocked_reason`, `failed_upstream`, `failed_field`, `failed_operator`, `failed_expected`, `failed_observed`, `failed_evidence_path`, `failed_evidence_sha256`, `blocked_diagnostic_contract`, and `gates_evaluated`).

## THE CHECK A READER CANNOT DO
none

## experiment_9847_v831_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
No comparative scientific claim; the artifact makes only an administrative reconciliation receipt claim (`complete_positive_v831_reconciliation`, `reconciliation_ready_score: 1`) that twelve upstream V831 slots and this capstone were authenticated and reconciled with upstream nulls, disqualifications, and blocks preserved unchanged (`claim_scope`, `current_science_paper_ready: false`).

## WHAT IS MISSING
nothing (checked `claim_scope`, `honest_verdict`, `methodology`, `reconciliation_ready_score`, `current_science_paper_ready`, `outcome_rows`, `per_unit_rows`, `gate_check_summary`, `continuation_decisions`, `current_work_receipts`, `health_run`, `compact_table_references`, and `publication_gate_snapshot`; all 13 per-slot rows and all 10 passing local gate checks are recorded)

## THE CHECK A READER CANNOT DO
none
