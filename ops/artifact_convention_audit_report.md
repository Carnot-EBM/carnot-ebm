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

## experiment_9939_v839_contract.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's own top-level headline claim and verdict are cut off by truncation, although visible fields (`contract_ready_score: 1`, `gate_check_summary` with 10/10 checks passed, `MODEL_SPECS: []`, `generated_tokens: 0`, and `verifier_report.reports[0].honest_verdict: "complete_disqualified_v839_contract"` on `cold_candidate.json`) point to a v839 contract-readiness receipt artifact rather than an empirical arm comparison.

## WHAT IS MISSING
The provided JSON is truncated mid-object inside `health_run.receipts[0]` immediately after `stderr_sha256`, so every top-level field alphabetically after `health_run` is missing—including this artifact's own top-level verdict, claim, summary, and any per-unit result/row tables (e.g., `honest_verdict`, `verdict`, `summary`, `results`, `rows`). The remainder of `health_run` (including the `repository_suite` receipt and any timeout accounting alongside `health_run.failed: []` and `health_run.passed: []` despite `historical_e2e` having `passed: false` and `exit_code: -9`) is also cut off, and `compact_table_references` points only to an external `authority_tables.json` file whose contents are not inline. Fields present and inspected: `MODEL_SPECS`, `cached_manifest_profile`, `compact_table_references`, `contract_ready_score`, `current_work_receipts`, `diagnostic_only`, `duration_s`, `experiment_id`, `flagged_adversarial`, `full_task_objects`, `gate_check_summary`, `gate_policy`, `gating_checks` (including `adversarial`'s `verifier_report`), `generated_tokens`, and the partial `health_run`.

## THE CHECK A READER CANNOT DO
Does the truncated portion of the artifact after `health_run` (or the external `authority_tables.json` referenced by `compact_table_references`) record a top-level comparative claim or blocked verdict, and if so, does it include the per-unit rows or failure diagnostics needed to verify it?

## experiment_9940_v839_mmlupro_cohort_authority.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
No comparative claim: this is a zero-inference cohort-custody receipt claiming that the 900-item V839 MMLU-Pro dataset split passed cohort admission, cold replay, test, coverage, and lint gates (`honest_verdict: "complete_positive_v839_mmlupro_cohort_authority"`, `mmlupro_cohort_authority_ready_score: 1`) without claiming any model efficacy or arm comparison.

## WHAT IS MISSING
nothing — inspected `honest_verdict`, `methodology`, `MODEL_SPECS` (`[]`), `generated_tokens` (`0`), `inference_substrate_class` (`"no_model_load"`), `gate_check_summary` (all 11 checks `passed: true`), `cold_replay_summary`, `owned_statement_coverage`, `domain_balance_summary`, `length_anti_shortcut_summary`, `eligible_counts`, `excluded_counts`, `evaluator_labels_unopened`, `health_run`, and `per_unit_rows`.

## THE CHECK A READER CANNOT DO
none

## experiment_9941_v839_victris_clift_crc_routing.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Cannot be determined because the artifact is truncated mid-JSON inside `conformal_elo_summary.calibration_traces` before any headline claim, verdict, or comparison result appears (only `claim_scope`, `clift_verification_summary`, and the start of `conformal_elo_summary` are visible).

## WHAT IS MISSING
The remainder of the JSON object after `conformal_elo_summary.calibration_traces` entry `cal:15:26` (which cuts off mid-string at `"version": "v16_exp`), including the rest of `conformal_elo_summary` (e.g., Elo scores, bounds, or evaluation rows) and all alphabetically subsequent top-level fields (e.g., verdict, status, `gate_check_summary`, or headline evaluation metrics). Fields present and inspected: `MODEL_SPECS`, `archive_versions`, `arena_sim_installed`, `arena_strength_established`, `claim_scope`, `clift_verification_summary` (`certificates`, `limitation`, `rows`), and the partial `conformal_elo_summary` (`block_size`, `calibration_n`, `calibration_seed`, `calibration_traces`).

## THE CHECK A READER CANNOT DO
A reader cannot determine what verdict or comparative claim the experiment actually made—or check whether that claim is backed by per-unit evaluation rows or whether a blocked verdict recorded the failing gate and observed value—because the artifact ends before those sections appear.

## experiment_9942_v839_mmlupro_logits_a.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim can be determined because the JSON artifact is truncated mid-stream inside `current_work_receipts` before any claim, verdict, status, or result fields appear.

## WHAT IS MISSING
Only four top-level keys are present before truncation: `"MODEL_SPECS"`, `"collection_forward_count"`, `"concurrent_model_count"`, and `"current_work_receipts"` (containing `"MODEL_SPECS"` and `"current_invocation_events"` entries with `"call_id"`, `"monotonic_ns"`, `"operation"`, `"owner_pid"`, `"run_id"`, `"scope"`, `"state"`, and `"transport"`). The file cuts off mid-integer at `"owner_pid": 36760` inside `"call_id": "206"`, leaving the JSON unclosed and omitting the rest of `"current_invocation_events"` as well as all subsequent top-level fields alphabetically after `"current_work_receipts"`—including any verdict/status field, `gate_check_summary`, headline/aggregate metrics, and per-unit result rows.

## THE CHECK A READER CANNOT DO
Does this artifact end in a comparative claim (and if so, does it include per-unit rows), a blocked status (and if so, with a diagnostic in `gate_check_summary`), or merely a no-claim execution receipt—and did all 600 forward passes claimed by `"collection_forward_count"` actually complete?

## experiment_9943_v839_mmlupro_logits_b.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be determined because the JSON is truncated mid-object inside `current_work_receipts` before any verdict, status, or results section appears.

## WHAT IS MISSING
The remainder of the JSON document after `"owner_pid": 36866` in `call_id` `"206"` of `"current_work_receipts"[0]["current_invocation_events"]`, including the remaining events for `"collection_forward_count": 600` and all top-level keys alphabetically following `"current_work_receipts"` (the only visible top-level fields are `"MODEL_SPECS"`, `"collection_forward_count"`, `"concurrent_model_count"`, and the truncated `"current_work_receipts"`), where any verdict, status, `gate_check_summary`, aggregate metrics, or per-unit rows would be recorded.

## THE CHECK A READER CANNOT DO
Whether this artifact makes a comparative claim backed by per-unit rows, reports a blocked status with or without a diagnostic reason, or is merely an unclaiming receipt—and whether all 600 forwards reported in `collection_forward_count` actually completed.

## experiment_9944_v839_mmlupro_logits_c.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim is visible because the JSON artifact is truncated mid-stream inside `current_work_receipts` before any results, verdict, or summary fields appear.

## WHAT IS MISSING
The artifact only contains four alphabetically ordered top-level keys—`MODEL_SPECS`, `collection_forward_count` (600), `concurrent_model_count` (1), and `current_work_receipts` (containing nested `MODEL_SPECS` and `current_invocation_events` entries with `call_id`, `monotonic_ns`, `operation`, `owner_pid`, `run_id`, `scope`, `state`, and `transport`)—and is cut off mid-value at `"owner_pid": 37489` on `"call_id": "206"`. The entire remainder of the JSON object is missing, including any top-level fields alphabetically after `current_work_receipts` such as a verdict/status field, comparative metrics or gate outcome, per-unit result rows, or a blocker diagnostic like `gate_check_summary`.

## THE CHECK A READER CANNOT DO
Whether this artifact makes a comparative claim backed by per-unit rows, reports a blocked verdict with a diagnostic reason, or is merely an execution receipt making no claim at all.

## experiment_9945_mmlupro_admission.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9945 was blocked at `conductor_pre_gate` (`honest_verdict`: `"blocked_gate_check_failed"`) because 3 of 4 upstream readiness gates detailed in `gate_check_summary`, `blocked_diagnostic_contract`, and `gates_evaluated` failed with observed value `0` instead of expected value `1`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9951_v839_capstone.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Administrative reconciliation of the V839 milestone slots completed (`honest_verdict: "complete_positive_v839_reconciliation"`, `g1`–`g4: true`) with no scientific or comparative claim inferred (`claim_scope: "Administrative reconciliation only; no scientific success inferred."`, `current_science_paper_ready: false`).

## WHAT IS MISSING
nothing — checked `claim_scope`, `honest_verdict`, `methodology`, `MODEL_SPECS`, `generated_tokens`, `current_work_receipts`, `g1`–`g4`, `gate_check_summary`, `health_run`, `continuation_decisions`, `cached_manifest_profile`, `mmlupro_cohort_and_shards_summary`, `mmlupro_cost_summary`, `mmlupro_rust_parity_summary`, `mmlupro_science_summary`, and `outcome_rows` (the artifact makes no comparative scientific claim, is not blocked, records per-check gate results, per-shard rows, and per-experiment reconciliation rows including full `conductor_blocker` diagnostics for blocked Exp9945; although the provided text is truncated mid-row inside `outcome_rows` for Exp9948, all track dispositions and the non-comparative receipt scope are already present).

## THE CHECK A READER CANNOT DO
none
