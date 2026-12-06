# Artifact convention audit

Can a stranger CHECK each artifact's claim, or must they trust it? Two conventions:
a comparative claim records PER-UNIT ROWS; a blocked verdict records WHY.

This audit never edits an artifact and never blocks anything. It surfaces; the operator
decides. Verdicts downgraded to CANNOT_DETERMINE by the audit-integrity guard rest on
evidence the reviewer could not have read -- do NOT act on them.

| verdict | count |
|---|---|
| CHECKABLE | 7 |
| CANNOT_DETERMINE | 1 |

## experiment_9847_v831_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Administrative reconciliation receipt for milestone `2026.12.831` (`honest_verdict`: `"complete_positive_v831_reconciliation"`, `claim_scope`: `"Administrative reconciliation only; upstream nulls, blocks and missing measurements remain unchanged."`), authenticating twelve upstream outcomes across thirteen slots with no comparative scientific claim (`current_science_paper_ready`: `false`, `MODEL_SPECS`: `[]`, `generated_tokens`: `0`).

## WHAT IS MISSING
nothing (inspected `claim_scope`, `honest_verdict`, `reconciliation_ready_score`, `per_unit_rows`, `outcome_rows`, `gate_check_summary`, `continuation_decisions`, `publication_gate_snapshot`, `owned_statement_coverage`, and `health_run`; all 13 per-experiment rows 9835–9847 and all 10 passing gate checks are present, and the artifact is neither blocked nor making an unbacked comparative claim)

## THE CHECK A READER CANNOT DO
none

## experiment_9848_v832_contract.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's top-level headline claim and verdict are cut off by truncation, though the visible portion points to a v832 contract check (`"contract_ready_score": 1` and 10/10 passing checks in `"gate_check_summary"`) whose nested adversarial verifier receipt records `"honest_verdict": "complete_disqualified_v832_contract"`.

## WHAT IS MISSING
The alphabetically sorted JSON is truncated mid-key (`"log_pa`) inside `"health_run"."receipts"[1]`, so every top-level key after `"health_run"` is missing—including the top-level `"honest_verdict"` / `"verdict"`, `"summary"`, `"results"`, per-unit `"rows"` (if any), and any diagnostic field explaining why the verdict is `"complete_disqualified_v832_contract"`. What IS present is `"MODEL_SPECS": []`, `"compact_table_references"` (an external path/sha256 to `authority_tables.json` whose contents are not inlined), `"contract_ready_score": 1`, `"current_work_receipts"`, `"diagnostic_only"` (referencing `experiment_9843` with `"direct_retention_ready": false` and `"zero_gpu_audit_ready": false`), `"full_task_objects"`, `"gate_check_summary"` (10/10 passed), `"gate_policy"`, `"gating_checks"` (containing `"verifier_report"."reports"[0]."honest_verdict"`), `"generated_tokens": 0`, and a truncated `"health_run"`.

## THE CHECK A READER CANNOT DO
Whether the omitted portion of the JSON after `"health_run"` makes a comparative claim lacking per-unit rows, reports a blocked/disqualified status without stating the failing criterion behind `"complete_disqualified_v832_contract"`, or simply closes out a non-comparative contract receipt artifact.

## experiment_9849_v832_prmbench_cohort_authority.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9849 (`exp9849-prmbench-cohort-authority`) is disqualified (`complete_disqualified_v832_prmbench_cohort_authority`) without running model inference or making any comparative claim because only 88 eligible unique questions remained after prior-public-corpus exposure rejection, below the 600 required.

## WHAT IS MISSING
nothing (inspected `honest_verdict`, `verdict_class`, `admission_complete`, `admission_failure`, `eligible_candidate_count`, `excluded_counts`, `exposure_rejected_question_count`, `inference_substrate_class`, and `gate_check_summary`, which explicitly records the failed `cohort_admission` gate with `eligible_candidate_count: 88` against `required: 600` while all other gates passed).

## THE CHECK A READER CANNOT DO
none

## experiment_9850_v832_victris_eclosure_caea_crt.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
The artifact records an honest null (`honest_verdict`: `"complete_null_victris_v33_eclosure_caea_crt"`) establishing offline finite-law calibration qualification across 16 passing milestone gates with no arena strength established (`claim_scope`: `"offline finite-law calibration qualification; no arena strength established"`, `arena_strength_established`: `false`).

## WHAT IS MISSING
nothing (all required per-unit rows and gate diagnostics are present in `honest_verdict`, `claim_scope`, `gate_check_summary`, `caea_summary_2605_06788.rows`, `care_crt_summary.rows` including per-fold `folds`, `conformal_elo_summary.ratings`, `eclosure_summary_2610_35821.rows`, `fixture_utility_rows`, and non-gating `health_run`).

## THE CHECK A READER CANNOT DO
none

## experiment_9851_prmbench_logits_a.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9851 was blocked at `conductor_pre_gate` (`honest_verdict`: `blocked_gate_check_failed`) because 1 of 2 upstream gates failed (`exp9849-prmbench-cohort-authority.prmbench_cohort_authority_ready_score` observed `0` when expecting `1`, while `exp9848-contract.v826_runtime_retained_score` passed with `1 == 1`).

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9852_prmbench_logits_b.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9852 was blocked at `conductor_pre_gate` (`status: "blocked"`, `honest_verdict: "blocked_gate_check_failed"`) because 1 of 2 upstream gates failed (`exp9849-prmbench-cohort-authority.prmbench_cohort_authority_ready_score` had observed `0` against expected `1`, as recorded in `gate_check_summary`, `blocked_diagnostic_contract`, and `gates_evaluated`).

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9853_prmbench_logits_c.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9853 was blocked at the `conductor_pre_gate` layer because 1 of 2 upstream pre-gates failed (`exp9849-prmbench-cohort-authority.prmbench_cohort_authority_ready_score` observed `0` when `1` was expected).

## WHAT IS MISSING
nothing — all required blocked-gate diagnostic fields are present, including `status`, `honest_verdict`, `blocked_reason`, `failed_upstream`, `failed_field`, `failed_operator`, `failed_expected`, `failed_observed`, `failed_evidence_path`, `failed_evidence_sha256`, `blocked_diagnostic_contract`, `gate_check_summary`, and `gates_evaluated`.

## THE CHECK A READER CANNOT DO
none

## experiment_9860_v832_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This synthesis-only capstone receipt makes no comparative scientific claim (`claim_scope`: administrative reconciliation only, `current_science_paper_ready`: false) and claims only to have authenticated and reconciled 13 V832 administrative outcome slots (`honest_verdict`: `complete_positive_v832_reconciliation`, `reconciliation_ready_score`: 1), with all 13 individual slot rows recorded in `per_unit_rows` / `outcome_rows` / `rows` and all individual checks recorded in `gate_check_summary` and `publication_gate_snapshot`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none
