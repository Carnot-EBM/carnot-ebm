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

## experiment_9814_v829_dialogue_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact claims a completed null outcome on the V829 HaluEval/dialogue decision audit (`honest_verdict: "complete_null_v829_dialogue_decision_audit"`, `dialogue_audit_complete_score: 1`, `independent_generalization_score: 0`), while descriptively reporting negative AUROC and Brier contrasts for frozen general-to-dialogue transfer arms against dialogue-fit controls.

## WHAT IS MISSING
The artifact JSON is truncated mid-field inside `length_tertile_slices.long.static_arm_metrics.kan_tsl_energy` (stopping at `"accepted`), cutting off the rest of `length_tertile_slices` and all top-level keys alphabetically after `length_tertile_slices` (the present top-level keys are sorted alphabetically from `MODEL_SPECS` through `length_tertile_slices`). Every quantitative block visible before the cutoff—`crc_feasibility_phase_2606_29054`, `cross_dataset_transfer_summary`, and `length_tertile_slices.long`—is explicitly marked `"affects_gate": false` and `"descriptive_only": true` (as is `health_run`), and shows only aggregate metrics (`cells`, bootstrap `contrasts`, `primary_cut_risk`, `sealed_cal150_risk`, `online_arm_metrics`, and `static_arm_metrics`) plus `item_ids` without per-query scores, decisions, or labels. As a result, the reader cannot find (a) the primary gate-evaluating comparison/metrics section supporting `honest_verdict` and `independent_generalization_score`, (b) any per-unit rows for the 300 TEST queries (which `gate_check_summary`'s passing `row_lint` check suggests may reside in truncated keys after `l`), or (c) any rationale reconciling top-level `honest_verdict: "complete_null_v829_dialogue_decision_audit"` with `gate_check_summary`'s `verifier_check.verifier_report` entry showing `"honest_verdict": "complete_disqualified_v829_dialogue_decision_audit"`.

## THE CHECK A READER CANNOT DO
Whether the primary TEST300 gate-determining comparisons and per-query rows exist in the truncated remainder of the artifact and actually support `honest_verdict: "complete_null_v829_dialogue_decision_audit"` (rather than relying on aggregates alone or degenerate/zero-acceptance arms across the 300 queries).

## experiment_9815_v829_dialogue_complete_cost.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The truncated JSON excerpt declares a `claim_scope` of "native probability parity and measured service cost only", reports `adaptation_cost_ready_score: 1`, `cost_inventory_ready_score: 1`, and two `amdahl_ceiling_summary` fractions (`0.9181` for `frozen_LLM` and `0.0598` for `statistics_and_heads`), and includes per-block `adaptation_guard_overhead.rows`, but cuts off mid-object before any headline verdict, gate status, or parity/service-cost results appear.

## WHAT IS MISSING
The artifact is truncated mid-JSON inside `current_work_receipts[0].current_invocation_events` immediately after `call_id: "86"` (`state: "completed"`). Because top-level keys are serialized in alphabetical order—showing only `MODEL_SPECS`, `adaptation_cost_ready_score`, `adaptation_guard_overhead`, `amdahl_ceiling_summary`, `claim_scope`, `code_references`, `cold_model_load_timings_s`, `concurrent_model_count`, `cost_inventory_ready_score`, and the incomplete `current_work_receipts`—every top-level field after `current_work_receipts` is missing, including:
- The headline outcome and gate diagnostics (e.g., `verdict`, `status`, `gate_check_summary`), so a reader cannot tell whether the run passed, failed, or was blocked (with or without diagnostics).
- Any native probability parity metrics or per-unit comparison rows supporting the "native probability parity" portion of `claim_scope`.
- The service-cost timing breakdown and per-unit rows needed to verify `cost_inventory_ready_score: 1` and the aggregate `measured_fraction` values in `amdahl_ceiling_summary`, along with the rest of `current_work_receipts`.

## THE CHECK A READER CANNOT DO
Did this run actually pass or get blocked, and do the missing native probability parity and service-cost sections after `current_work_receipts` contain per-unit rows that verify parity and reproduce the `amdahl_ceiling_summary` fractions (`0.9181` for `frozen_LLM` and `0.0598` for `statistics_and_heads`)?

## experiment_9816_v829_dialogue_rust_parity.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
The artifact reports an honest null (`honest_verdict: "complete_null_v829_dialogue_rust_parity"`, `dialogue_rust_parity_ready_score: 0`) for a Rust-vs-Python float64 head-scoring parity check across 900 items (`decision_agreement_rate: 1.0`, `max_abs_prob_diff_*` <= 6.66e-16), explicitly disclaims any efficacy or acceleration claim in `methodology`, and records a failing `verifier_check` gate with its full `TAUTOLOGY` diagnostic.

## WHAT IS MISSING
nothing — checked `honest_verdict`, `dialogue_rust_parity_ready_score`, `methodology`, `item_count`, `decision_agreement_rate`, `max_abs_prob_diff_kan_tsl`, `max_abs_prob_diff_linear`, `max_abs_prob_diff_transfer`, `observed_speedup_ratio`, `current_work_receipts`, `health_run`, `gate_check_summary` (which records the failing `verifier_check` with `exit_code: 1` and `verifier_report` detailing the critical `TAUTOLOGY` flag on `max_abs_prob_diff_linear` and `sealed_test300_max_abs_diff`), and `per_unit_rows` (which records per-item `item_id`, `static_role`, and per-arm `python_probability`, `rust_probability`, `sealed_probability`, `abs_prob_diff`, `python_decision`, `rust_decision`, `python_scrc_accept`, and `rust_scrc_accept`; the pasted excerpt is truncated inside `per_unit_rows`, but the per-unit schema and gate diagnostics are present).

## THE CHECK A READER CANNOT DO
none

## experiment_9817_v829_halueval_qa_cohort_authority.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
No comparative claim: this is a cohort-authority receipt artifact (`honest_verdict`: `complete_positive_v829_halueval_qa_cohort_authority`) asserting that a 900-item HaluEval/qa cohort was tokenized, role-sealed with `evaluator_labels_unopened: true`, and passed all 11 current-milestone engineering and verification checks without loading inference weights or measuring detector efficacy.

## WHAT IS MISSING
nothing (inspected `honest_verdict`, `methodology`, `inference_substrate_class`, `generated_tokens`, `gate_check_summary`, `owned_statement_coverage`, `health_run`, `current_work_receipts`, `eligible_candidate_count`, `excluded_counts`, `item_count`, `max_total_tokens`, and `per_unit_rows`).

## THE CHECK A READER CANNOT DO
none

## experiment_9818_v829_qa_logits_a.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No claim is visible because the JSON artifact is truncated mid-entry inside the invocation log before any results, summary, or verdict fields appear.

## WHAT IS MISSING
The artifact contains only the top-level fields `"MODEL_SPECS"`, `"concurrent_model_count"`, and an incomplete `"current_work_receipts"` array (whose first element contains `"MODEL_SPECS"` and a `"current_invocation_events"` list of entries with `"call_id"`, `"monotonic_ns"`, `"operation"`, `"owner_pid"`, `"run_id"`, `"scope"`, `"state"`, and `"transport"`), cutting off abruptly mid-object at `"call_id": "206"` after `"operation": "forward",`. Because the top-level keys are alphabetically ordered, the entire remainder of the JSON document after `"current_work_receipts"` is missing—including any verdict/status field, comparative metric or summary fields, per-unit result rows, or diagnostic fields such as `gate_check_summary`.

## THE CHECK A READER CANNOT DO
Does the truncated remainder of this artifact after `"current_work_receipts"` assert a comparative claim or a blocked verdict—and if so, does it back that claim with per-unit rows or a blocker diagnostic?

## experiment_9819_v829_qa_logits_b.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be read because the JSON is truncated mid-object inside `current_work_receipts[0].current_invocation_events` (at `call_id: "206"`), cutting off the entire remainder of the file.

## WHAT IS MISSING
The remainder of the JSON document after the truncated entry in `current_invocation_events` is missing: the only fields visible are top-level `MODEL_SPECS`, `concurrent_model_count`, and the beginning of `current_work_receipts` (which contains `MODEL_SPECS` and `current_invocation_events` entries with `call_id`, `monotonic_ns`, `operation`, `owner_pid`, `run_id`, `scope`, `state`, and `transport`). Because the keys are sorted alphabetically, any top-level fields after `current_work_receipts`—such as verdict/status fields, comparative claims or metrics, per-unit result rows, or `gate_check_summary`—are absent due to truncation.

## THE CHECK A READER CANNOT DO
Does this artifact report a comparative claim (and if so, are per-unit rows present to audit it), report a blocked verdict (and if so, which check failed and with what observed value), or simply contain runtime receipts with no claim at all?

## experiment_9820_v829_qa_logits_c.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Cannot be determined because the JSON artifact is truncated mid-object inside `"current_work_receipts"` before any verdict, headline claim, or result fields appear.

## WHAT IS MISSING
The visible text contains only the alphabetically early top-level fields `"MODEL_SPECS"` (with `"hf_id"` and `"quantization"`), `"concurrent_model_count"`, and an incomplete `"current_work_receipts"` array whose first element contains `"MODEL_SPECS"` and `"current_invocation_events"` (entries with `"call_id"`, `"monotonic_ns"`, `"operation"`, `"owner_pid"`, `"run_id"`, `"scope"`, `"state"`, and `"transport"`), cutting off abruptly inside `"call_id": "206"` right after `"operation": "forward",`. Missing is the entire truncated remainder of the JSON file — including the rest of `"current_work_receipts"` and every top-level field sorted after `"current_work_receipts"` (such as any verdict/status field, comparative metric or summary fields, per-unit result rows, or blocking diagnostics like `"gate_check_summary"`).

## THE CHECK A READER CANNOT DO
Does the truncated remainder of this artifact after `"current_work_receipts"` assert a comparative claim or report a blocked status, and if so, does it provide per-unit metric rows or a blocking diagnostic to verify that outcome?

## experiment_9821_v829_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Administrative reconciliation only (no comparative scientific claim): all 13 v829 milestone outcome slots enumerated in `per_unit_rows`/`outcome_rows`/`rows` (experiments 9809–9821) and all 10 checks in `gate_check_summary` were reconciled as `honest_verdict` `complete_positive_v829_reconciliation` (`reconciliation_ready_score` = 1, `unmet_gates` = `[]`, `current_science_paper_ready` = `false`) while preserving upstream nulls and blocks unchanged.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none
