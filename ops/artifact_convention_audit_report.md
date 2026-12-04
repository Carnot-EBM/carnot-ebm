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

## experiment_9773_v826_contract.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The visible prefix of this artifact (`experiment_id` 9773, `exp9773-contract`) reports contract readiness (`contract_ready_score`: 1 and 8/8 required checks passed in `gate_check_summary` with `MODEL_SPECS: []` and `generated_tokens: 0`), but the JSON is truncated before any final verdict or post-`health_run` fields appear.

## WHAT IS MISSING
The artifact is truncated mid-array inside `health_run.planned_tests.historical_v808` (cutting off right after `"tests/python/test_v808_capstone_9548.py",` with no closing brackets). Because the top-level keys are alphabetically ordered and only run from `MODEL_SPECS` through `health_run` (`MODEL_SPECS`, `compact_table_references`, `contract_ready_score`, `current_work_receipts`, `duration_s`, `experiment_id`, `field_principles`, `flagged_adversarial`, `full_task_objects`, `gate_check_summary`, `gate_policy`, `gating_checks`, `generated_tokens`, `health_run`), the rest of `health_run` and every top-level field alphabetically after `health_run`—such as `verdict`, `status`, `summary`, or any `results`, `scores`, or per-unit `rows` fields—are missing from the artifact. (Although `gate_check_summary`, `gating_checks`, and `current_work_receipts` itemize all 8 passing checks and `health_run.affects_gate` is `false`, any diagnostic output for `health_run.failed: ["historical_v816"]`, the external `authority_tables.json` in `compact_table_references`, and the entire tail of the JSON after `health_run` are absent.)

## THE CHECK A READER CANNOT DO
Does the truncated tail of the JSON after `health_run` contain a final `verdict` or `status` (e.g., blocked vs. ready), any comparative or aggregate claims without per-unit rows, or diagnostic details explaining why `historical_v816` failed in `health_run.failed`?

## experiment_9774_v826_pad512_runtime_determinism.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
From the visible prefix, the artifact documents a "Finite six-unit dual-pass qualification" (`claim_scope`) showing bit-exact cross-process determinism across six units (`cross_process_rows`) and passing GPU-vs-CPU alignment (`cpu_alignment_summary.passed: true`), but the artifact is truncated before any overall verdict or headline summary appears.

## WHAT IS MISSING
The JSON artifact is truncated mid-value inside `current_work_receipts` (at `"call_id": "182"`, `"monotonic_ns": 16590902254`). Because the top-level keys present so far are alphabetically sorted (`MODEL_SPECS`, `claim_scope`, `concurrent_model_count`, `cpu_alignment_summary`, `cpu_only_isolation_receipts`, `cross_process_rows`, `current_work_receipts`), every top-level field alphabetically after `current_work_receipts` is missing: the overall verdict/status and gate diagnostics (e.g., `gate_check_summary`, `overall_passed`, `status`, `verdict`), any remaining check tables (e.g., within-process or dual-pass row tables such as `same_process_rows`), and any per-unit breakdown or pass thresholds backing the aggregate `cpu_alignment_summary` (`answer_token_count`, `correlations`, `mean_abs_delta_nll`, `top1_token_agreement_rate`, `passed`).

## THE CHECK A READER CANNOT DO
Did the overall qualification actually pass (rather than fail or block on an unseen gate in the truncated tail), and do the aggregate `cpu_alignment_summary` metrics (`mean_abs_delta_nll: 0.0380`, `top1_token_agreement_rate: 0.9809` across `answer_token_count: 892`) hold across each of the six units rather than hiding a per-unit failure?

## experiment_9775_v826_victris_adversarial_shift_stream.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be read because the JSON is truncated mid-array inside `conformal_elo_summary.calibration_traces`, before any verdict, gate result, or summary fields appear (only `claim_scope`, `"offline mathematical qualification; offline synthetic Elo is not arena strength"`, is visible).

## WHAT IS MISSING
The JSON cuts off abruptly inside `conformal_elo_summary.calibration_traces` (after `[225,`), omitting the rest of `conformal_elo_summary` and every top-level key alphabetically after it. The fields that ARE present are `MODEL_SPECS`, `adversarial_injection_guard_2611_28579`, `archive_versions` (`v1_exp9258` through `v27_exp9775`), `archived_conformal_elo_rows` (`v1_exp9258` through `v26_exp9762`), `arena_sim_installed`, `arena_strength_established`, `claim_scope`, and the truncated `conformal_elo_summary` (`calibration_n` and partial `calibration_traces`). Missing from the truncated tail are the artifact's verdict/status field, its headline claim or comparative evaluation (including any results for `v27_exp9775`), any `gate_check_summary` or blocker diagnostic fields, and any per-unit rows backing whatever final claim is recorded.

## THE CHECK A READER CANNOT DO
Whether the experiment's final verdict (and any evaluation of `v27_exp9775`) passed, failed, or was blocked—and whether that omitted verdict is backed by per-unit rows or a blocker diagnostic rather than aggregate-only numbers.

## experiment_9776_v826_halueval_logits_a.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be determined because the JSON is truncated mid-object inside `"current_work_receipts"` before any verdict, claim, gate status, or results section appears.

## WHAT IS MISSING
The entire remainder of the JSON document after `"current_work_receipts"[0]["current_invocation_events"]` at `"call_id": "206",` is missing due to truncation. Only the top-level fields `"MODEL_SPECS"` and `"concurrent_model_count"`, and the beginning of `"current_work_receipts"` (containing nested `"MODEL_SPECS"` and `"current_invocation_events"` entries with `"call_id"`, `"monotonic_ns"`, `"operation"`, `"owner_pid"`, `"run_id"`, `"scope"`, `"state"`, and `"transport"`), are present; any subsequent fields (such as a verdict, comparative claim, `gate_check_summary`, aggregate metrics, or per-unit result rows) are cut off.

## THE CHECK A READER CANNOT DO
Whether this artifact makes a comparative claim, records a blocked verdict, or includes per-unit result rows or blocker diagnostics in the truncated portion of the JSON following `"current_work_receipts"`.

## experiment_9777_v826_halueval_logits_b.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be determined because the JSON is truncated mid-object inside `current_work_receipts` before any claim, verdict, or status fields appear.

## WHAT IS MISSING
The remainder of the JSON document is missing: the text cuts off mid-entry right after `"call_id": "206",` inside `current_work_receipts[0].current_invocation_events`. The only top-level fields present are `MODEL_SPECS`, `concurrent_model_count`, and the incomplete `current_work_receipts` array (containing nested `MODEL_SPECS` and `current_invocation_events` entries with `call_id`, `monotonic_ns`, `operation`, `owner_pid`, `run_id`, `scope`, `state`, and `transport`). Because the keys are sorted in ASCII order, any subsequent top-level fields that would reveal a headline claim, a blocked status, per-unit rows, or a `gate_check_summary` diagnostic are completely absent due to truncation.

## THE CHECK A READER CANNOT DO
Does the omitted remainder of this artifact make a comparative claim backed by per-unit rows, report a blocked verdict with a diagnostic reason, or make no claim at all?

## experiment_9778_v826_halueval_logits_c.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Cannot be determined because the JSON artifact is truncated mid-object inside `current_work_receipts` before any verdict, results, or summary fields appear.

## WHAT IS MISSING
The remainder of the JSON document after `"call_id": "206"` inside `current_work_receipts[0].current_invocation_events` is missing due to truncation. The only visible top-level fields are `MODEL_SPECS`, `concurrent_model_count`, and the start of `current_work_receipts` (containing nested `MODEL_SPECS` and `current_invocation_events` entries with `call_id`, `monotonic_ns`, `operation`, `owner_pid`, `run_id`, `scope`, `state`, and `transport`). Because the JSON keys are sorted alphabetically, any top-level fields after `current_work_receipts`—such as a verdict, headline claim, `gate_check_summary`, aggregate metrics, or per-unit rows—are cut off, as is the closing structure needed to confirm whether this is merely a receipt file with no claim.

## THE CHECK A READER CANNOT DO
Does the truncated remainder of this artifact after `current_work_receipts` make a comparative claim or report a blocked verdict, and if so, does it supply the per-unit rows or blocker diagnostics required to verify it?

## experiment_9779_halueval_admission.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9779 was blocked at `conductor_pre_gate` because 1 of 4 upstream gates failed (`exp9776-halueval-logits-a.logits_a_ready_score` observed `0` against expected `== 1`, while the other three gates in `gates_evaluated` passed).

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9784_v826_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This synthesis-only capstone artifact claims only that administrative reconciliation of all 12 milestone `2026.12.826` outcome slots succeeded (`honest_verdict: "complete_positive_v826_reconciliation"`, `reconciliation_ready_score: 1`, `unmet_gates: []`), explicitly making no comparative scientific claim (`current_science_paper_ready: false`, `claim_scope: "Administrative reconciliation only; upstream nulls, blocks and missing measurements remain unchanged."`) while listing every slot in `per_unit_rows` / `outcome_rows` / `rows` and every gate in `gate_check_summary`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none
