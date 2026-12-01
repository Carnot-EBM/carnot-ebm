# Artifact convention audit

Can a stranger CHECK each artifact's claim, or must they trust it? Two conventions:
a comparative claim records PER-UNIT ROWS; a blocked verdict records WHY.

This audit never edits an artifact and never blocks anything. It surfaces; the operator
decides. Verdicts downgraded to CANNOT_DETERMINE by the audit-integrity guard rest on
evidence the reviewer could not have read -- do NOT act on them.

| verdict | count |
|---|---|
| CHECKABLE | 4 |
| CANNOT_DETERMINE | 4 |

## experiment_9639_logits_b.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9639 was blocked at `conductor_pre_gate` (`honest_verdict`: `blocked_gate_check_failed`) because 2 of 3 upstream gates failed (`exp9637-logit-runtime.logit_runtime_ready_score` and `exp9637-logit-runtime.shard_feasible_score` both observed `0` instead of expected `1`, as documented in `gate_check_summary`, `blocked_diagnostic_contract`, and `gates_evaluated`).

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9640_logits_c.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9640 was blocked at `conductor_pre_gate` (`status`: `"blocked"`, `honest_verdict`: `"blocked_gate_check_failed"`) because 2 of 3 upstream gates failed (`exp9637-logit-runtime.logit_runtime_ready_score` and `exp9637-logit-runtime.shard_feasible_score` both observed `0` when expecting `1`), as fully documented in `gate_check_summary`, `blocked_diagnostic_contract`, and `gates_evaluated`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9645_complete_cost.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9645 was blocked at `conductor_pre_gate` because the required upstream gate `exp9637-logit-runtime.logit_runtime_ready_score` failed (`actual=0`, `expected=1`, operator `==`), as recorded in `gate_check_summary`, `gates_evaluated`, and `blocked_diagnostic_contract`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9646_v815_capstone.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be determined because the JSON is truncated mid-array inside `ca_ocrc_summary.ca_ocrc_protocol_reference.proxy_delay_seeds` before any overall verdict, summary, or results fields appear.

## WHAT IS MISSING
Only three top-level keys are present before truncation: `MODEL_SPECS` (empty list), `acceptance_gates` (containing only `condition` and `principle` definitions for `accounting`, `compactness`, `independence`, and `validation`), and an incomplete `ca_ocrc_summary` (containing `branches` for `capacity_1`, `capacity_2`, and `capacity_5`—each marked `"status": "blocked"` with `"censor_reason": "missing_frozen_scientific_predictions"` and `"denominator": 0`—and `ca_ocrc_protocol_reference`, which declares `"proxy_delay_seed_count": 150` but cuts off mid-entry inside `proxy_delay_seeds`). Missing are the rest of the `proxy_delay_seeds` entries and all subsequent top-level fields of the JSON document, including any overall verdict or headline claim field, `gate_check_summary` (or pass/fail evaluations and observed values for the four gates defined in `acceptance_gates`), the referenced `independent_generalization_score` and fourteen ordered outcomes, and any per-unit metric rows or experiment-level blocker diagnostics.

## THE CHECK A READER CANNOT DO
What headline claim or overall verdict did this run reach, and do the truncated sections after `ca_ocrc_summary` support that verdict with per-unit rows or explicit gate-failure diagnostics?

## experiment_9647_v816_contract.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The visible portion of this contract receipt (`experiment_id: 9647`, `contract_ready_score: 0`, `gate_check_summary.complete: false`) records an incomplete validation gate (7 of 8 required checks passed, with `direct_importers` failing on timeout) rather than a completed headline verdict, because the artifact is truncated before any top-level verdict or summary fields appear.

## WHAT IS MISSING
The JSON payload is truncated mid-field inside `health_run.receipts[3]` at `"started_wall_ns": `, omitting the remainder of `health_run` and every top-level key sorted alphabetically after `health_run` (such as `verdict`, `status`, `summary`, `readiness`, or `historical_scores`—the latter two concepts are explicitly named in `field_principles`). In addition, `compact_table_references` points only to an external `authority_tables.json` path and sha256 without inline contents. (Note that on the visible fields alone—`MODEL_SPECS`, `generated_tokens`, `contract_ready_score`, `gate_check_summary`, `current_work_receipts`, and `gating_checks`—no comparative claim is visible, and the sole failing gate check `direct_importers` IS diagnosed with `timed_out: true`, `actual_exit: -9`, `expected_exit: 0`, `duration_s: 1800.084202254`, and `deadline_s: 1800`.)

## THE CHECK A READER CANNOT DO
What final `verdict` or headline claim (if any) is recorded in the truncated tail of the artifact after `health_run`, and does it make any comparative or readiness claim that is unsupported by or inconsistent with `contract_ready_score: 0`, `gate_check_summary`, and `gating_checks`?

## experiment_9648_qwen35_chunk_parity_diagnosis.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9648 was blocked at the conductor pre-gate layer because 1 of 3 upstream gate checks failed (`exp9647-contract.contract_ready_score` observed 0 instead of expected 1).

## WHAT IS MISSING
nothing (checked `status`, `honest_verdict`, `blocked_reason`, `failed_upstream`, `failed_field`, `failed_operator`, `failed_expected`, `failed_observed`, `failed_evidence_path`, `failed_evidence_sha256`, `blocked_diagnostic_contract`, `gate_check_summary`, `gates_evaluated`, and `blocked_at_layer`).

## THE CHECK A READER CANNOT DO
none

## experiment_9649_v816_victris_pace_recursive_conformal.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact reports an honest null (`honest_verdict`: `complete_null_victris_v17_pace_recursive_conformal`) scoped to synthetic methods diagnostics and fixture Elo only (`claim_scope`) while asserting in `gate_check_summary` that all eight milestone gates passed (`authenticated_lineage`, `pace_proactive_rows`, `recursive_selection_rows`, `abstention_policy_rows`, `seventeen_generations`, `external_1000ms_reply_budget`, `owned_validation`, and `cold_replay`).

## WHAT IS MISSING
The artifact JSON is truncated mid-value inside `per_unit_rows` (at `"coverage_tracking_rmse": 0.05557460078`). While the visible portion contains per-unit rows for `abstention_policy_rows`, `conformal_elo_rows`, `fixture_utility_rows`, and `pace_proactive_rows`, plus `lineage_record`, `owned_statement_coverage`, and `gate_check_summary`, all fields alphabetically after `per_unit_rows`—which `field_principles` indicates were part of the artifact—are cut off and unreadable, specifically: the rest of `per_unit_rows`, `recursive_selection_rows`, `tick_latency_rows`, `tick_latency_measurements`, `within_1000ms_budget`, `validation`, `validation_receipts`, `synthetic_matchup_rows`, `rows`, `required_checks_passed`, `scientific_effect_measured`, `verdict_class`, and `victris_v17_ready_score`.

## THE CHECK A READER CANNOT DO
Because the artifact is truncated before their backing fields appear, can the reader verify that the `passed: true` entries in `gate_check_summary` for `recursive_selection_rows`, `external_1000ms_reply_budget`, `owned_validation`, and `cold_replay` are backed by valid per-unit rows and receipts (for example, that every per-tick measurement in `tick_latency_rows` stayed within 1000ms and `recursive_selection_rows` was non-degenerate) rather than aggregate-only summaries or empty records?

## experiment_9659_v816_capstone.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim or overall verdict can be read because the JSON artifact is truncated mid-object inside `ca_ocrc_summary.ca_ocrc_protocol_reference.proxy_delay_seeds` before any overall verdict, gate results, or outcome sections appear.

## WHAT IS MISSING
The artifact is cut off alphabetically after top-level keys `MODEL_SPECS`, `acceptance_gates` (`accounting`, `compactness`, `independence`, `validation`), and an incomplete `ca_ocrc_summary` (which shows `branches.capacity_1`, `branches.capacity_2`, and `branches.capacity_5` as `"status": "blocked"` with `"censor_reason": "missing_frozen_scientific_predictions"` and `"denominator": 0`, followed by `ca_ocrc_protocol_reference` stopping at entry 126 of the declared `proxy_delay_seed_count: 150` in `proxy_delay_seeds`). Missing due to truncation are the remainder of `proxy_delay_seeds`, the rest of `ca_ocrc_summary`, and all subsequent top-level fields needed to audit the experiment—such as the overall verdict/status, `gate_check_summary` (or gate evaluation results for the `acceptance_gates` criteria including `independent_generalization_score` and the "thirteen exact ordered outcomes"), any comparative claims or summary metrics, and any per-unit outcome rows.

## THE CHECK A READER CANNOT DO
What overall verdict or headline claim does this artifact make—and do its omitted evaluation sections (beyond the blocked `ca_ocrc_summary.branches`) pass or block with diagnostics and per-unit rows?
