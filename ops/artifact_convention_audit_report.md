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

## experiment_9493_v805_contract.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be determined because the JSON document is truncated mid-object before any verdict, gate outcome, or experimental result appears.

## WHAT IS MISSING
The entire remainder of the alphabetically sorted JSON object after `ca_ocrc_protocol_reference` is cut off. The present top-level fields are only `MODEL_SPECS`, `acceptance_gates` (containing `condition` and `principle` specifications with no observed values or pass/fail outcomes), `activation_authorized` (`false`), `ambiguity_masks_reference`, `archive_lag`, `attempted_count` (`14`), and an incomplete `ca_ocrc_protocol_reference` (truncated mid-entry inside `proxy_delay_seeds` before reaching `proxy_delay_seed_count` of `150`). Missing due to truncation are any headline verdict/status fields, `gate_check_summary` (or observed gate check values/failure reasons explaining `activation_authorized: false`), comparative metrics, and per-unit outcome rows.

## THE CHECK A READER CANNOT DO
Whether this run reported a comparative claim (and if so, whether per-unit outcome rows back it) or was blocked (and if so, which check failed and what value it observed) cannot be answered from the truncated artifact.

## experiment_9496_v805_victris_cfr_opponent_search.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
From `claim_scope.allowed_claims` and `acceptance_gates`, the artifact appears to claim synthetic-fixture qualification of depth-limited CFR+ exploitability reduction, non-stationary opponent-mixture regret improvement (`adaptive_mixture_regret < fixed_prior_regret`), 6-generation replay/Conformal Elo ordering, and sub-5ms bundle latency without `arena_sim`, but the headline verdict fields themselves are cut off by truncation.

## WHAT IS MISSING
The JSON artifact is truncated mid-object inside `heldout_summary`, omitting the entire second half of the top-level keys that `field_principles` indicates belong to the file:
- Headline verdict and claim fields: `honest_verdict`, `verdict_class`, `scientific_effect_measured`, `victris_cfr_search_ready_score`, and `required_checks_passed`.
- Row-level evidence tables: `rows`, `opponent_shift_rows`, `replay_audit_rows`, and `tick_latency_rows` (as well as the remainder of `heldout_summary`, `site_rules_checks`, `owned_statement_coverage`, and `validation_receipts`).

In the portion that IS present (`acceptance_gates`, `adaptation_round_rows`, `archive_versions`, `cfr_convergence_rows`, `claim_scope`, `conformal_shadow_summary`, `ensemble_calibration_rows`, `field_principles`, `gate_check_summary`, and partial `heldout_summary`), `cfr_convergence_rows` reports only 6 `(depth, iterations)` cell aggregates (`mean_safety_bound`, `certificate_acceptance_rate`, `max_tick_ms`) and `conformal_shadow_summary` reports only pooled scalars, while `gate_check_summary` records failing `arena_sim_module_import` and `arena_sim_wheel_sha256` checks alongside passing `victris_cfr_search_controls`; without the truncated fields, it is impossible to tell what the final verdict is or whether per-unit rows exist in `rows`, `opponent_shift_rows`, `replay_audit_rows`, and `tick_latency_rows`.

## THE CHECK A READER CANNOT DO
Do the truncated fields (`honest_verdict`, `verdict_class`, `rows`, `opponent_shift_rows`, `replay_audit_rows`, and `tick_latency_rows`) assert a comparative pass backed by per-scenario/per-match rows verifying CFR+ convergence, `adaptive_mixture_regret < fixed_prior_regret`, and 6-generation Conformal Elo ordering, or do they omit per-unit rows altogether?

## experiment_9506_v805_capstone.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's overall headline claim cannot be determined because the JSON is truncated mid-file inside `arc_summary.rows`, leaving only a partial prefix that reports passing FoVer reproducibility gates (`G1`–`G4`), `activation_authorized: false`, and an ARC routing regression fix (`before_mismatches: 22` to `after_mismatches: 0` across `124` units with `required_checks_passed: false`).

## WHAT IS MISSING
The artifact is truncated mid-array inside the 21st entry of `arc_summary.rows` (immediately after `"object_motion_world_model",` in the `"before"` list following `unit_id: "routing-019"`), so the reader is missing:
- Every top-level field alphabetically after `arc_summary` (we see only `G1`, `G2`, `G3`, `G4`, `MODEL_SPECS`, `acceptance_gates`, `activation_authorized`, and the truncated `arc_summary`), including any overall `verdict`, `status`, `headline`/`summary`, or `gate_check_summary` explaining the headline claim or why `activation_authorized` and `arc_summary.required_checks_passed` are `false`.
- The remaining 104 of `arc_summary.completed` (`124`) per-unit rows in `arc_summary.rows` (only 20 complete rows, `routing-000` through `routing-019`, are present—covering only 3 `before_mismatch: true` cases and 0 of the `arc_summary.regression_result.legacy_controls: 72` units needed to audit `equality_numerator: 124`, `denominator: 124`, `before_mismatches: 22`, and `after_mismatches: 0`).
- Any evaluated outcomes or per-unit rows for the 15 entries in `acceptance_gates` (which list only `condition` and `principle`) and for the comparative FoVer metrics in `G1`/`G2` (`condition_A` AUROC CI `[0.9027, 0.9235]` and `learning_contribution` CI `[0.0125, 0.0245]`, which point only to external file `experiment_2850_fover_dual_condition_integrity_v4.json`).

## THE CHECK A READER CANNOT DO
What is this artifact's actual headline verdict and blocking/passing status—and do the 104 truncated rows of `arc_summary.rows` actually reconcile `equality_numerator: 124`, `after_mismatches: 0`, `before_mismatches: 22`, and `legacy_controls: 72`, or does a truncated `gate_check_summary` / results section record a failure or aggregate-only claim?

## experiment_9494_validation_closure.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9494 was blocked at `conductor_pre_gate` because 2 of 2 upstream pre-gate checks on `exp9493-contract` failed (`contract_ready_score` and `replay_authority_ready_score` both had actual value `0` instead of expected `1`).

## WHAT IS MISSING
nothing (`gate_check_summary`, `gates_evaluated`, `blocked_diagnostic_contract`, `blocked_reason`, `failed_upstream`, `failed_field`, `failed_operator`, `failed_expected`, `failed_observed`, `failed_evidence_path`, `failed_evidence_sha256`, and `blocked_at_layer` are all present and specify every failed check, expected/observed values, and the upstream artifact path and SHA-256).

## THE CHECK A READER CANNOT DO
none

## experiment_9507_v806_contract.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be determined because the JSON payload is truncated mid-object before any verdict, status, or experimental outcome fields appear.

## WHAT IS MISSING
The artifact contains only alphabetically ordered top-level keys from `MODEL_SPECS` through `ca_ocrc_protocol_reference` (`MODEL_SPECS`, `acceptance_gates`, `activation_authorized`, `ambiguity_masks_reference`, `archive_lag`, `attempted_count`, and `ca_ocrc_protocol_reference`), and cuts off abruptly mid-element inside `ca_ocrc_protocol_reference.proxy_delay_seeds` (after `"qid": "hotpotqa_s00894"`, `"sibling": "gemma-2-9b",`). Every top-level key alphabetically after `ca_ocrc_protocol_reference` is missing, including any headline outcome or verdict field (e.g., `verdict`, `status`, `summary`), any blocker diagnostic (e.g., `gate_check_summary` or failed-check values explaining `activation_authorized: false`), and any comparative metrics or per-unit result rows.

## THE CHECK A READER CANNOT DO
Does the truncated remainder of this artifact make a comparative claim (and provide per-unit metric rows to back it up) or record a blocked verdict (and include a diagnostic naming which check failed and what value it observed)?

## experiment_9508_validation_closure.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9508 was blocked at the `conductor_pre_gate` layer (`status: "blocked"`, `honest_verdict: "blocked_gate_check_failed"`) because 2 of 2 pre-gate checks on `exp9507-contract` failed (`contract_ready_score` and `replay_authority_ready_score` were both observed as `0` instead of expected `1`).

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9510_v806_victris_consistent_exploitation.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
From `acceptance_gates` and `claim_scope.allowed_claims`, the experiment targets comparative and safety claims that sequence-form PGD achieves lower L1 error than heuristic EMA across opponent regimes, StratFormer blending satisfies CPC and Safe-Subgame bounds, corrupted-feedback conformal compensation maintains >= 0.80 coverage and beats uncompensated coverage at 0%/10%/25% corruption, vectorized matrix CFR+ matches scalar CFR+ within 1e-12 under 5ms/tick, and 7-generation Bradley-Terry/Conformal Elo ordering holds (`v1_exp9258`..`v7_exp9510`), but the artifact's actual headline verdict is cut off by truncation.

## WHAT IS MISSING
The artifact JSON is truncated mid-entry inside `gate_check_summary` (after only two complete upstream hash/score checks and a partial third entry). While `acceptance_gates`, `adaptation_round_rows`, `archive_versions`, `cfr_convergence_rows`, `claim_scope`, `conformal_shadow_summary`, `ensemble_calibration_rows`, `field_principles`, and the beginning of `gate_check_summary` are present, the truncation removes all subsequent top-level fields catalogued in `field_principles`: the outcome and gate-status fields (`honest_verdict`, `verdict_class`, `scientific_effect_measured`, `required_checks_passed`, `victris_v7_ready_score`, `heldout_summary`, `heldout_matches_played`, and the rest of `gate_check_summary`) as well as all per-unit and comparison row tables (`per_unit_rows`, `rows`, `regime_comparison_rows`, `opponent_shift_rows`, `replay_audit_rows`, and `tick_latency_rows`).

## THE CHECK A READER CANNOT DO
Did this run actually pass or get blocked on its gates, and do the truncated tables (`per_unit_rows`, `rows`, `regime_comparison_rows`, `opponent_shift_rows`, `replay_audit_rows`, `tick_latency_rows`) contain per-unit results verifying the PGD-vs-EMA L1 comparison, compensated-vs-uncompensated conformal coverage under corruption, CFR+ parity, and per-match outcomes underlying `archive_versions`?

## experiment_9520_v806_capstone.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's overall headline claim cannot be read because the JSON is truncated mid-file, with the visible prefix showing only passing ship-gate summaries (`G1`–`G4` referencing FoVer AUROC `[0.9027, 0.9235]` and `learning_contribution` `[0.0125, 0.0245]`), `acceptance_gates` definitions, `activation_authorized: false`, and a partial `arc_summary` reporting `equality_numerator: 124` of `denominator: 124`, `before_mismatches: 22` reduced to `after_mismatches: 0`, and `required_checks_passed: false`.

## WHAT IS MISSING
The JSON is truncated mid-token inside `arc_summary.rows[20]` (`"cast_grid_phase_fsm_`). Only the alphabetically earliest top-level keys are present (`G1`, `G2`, `G3`, `G4`, `MODEL_SPECS`, `acceptance_gates`, `activation_authorized`, and a partial `arc_summary` containing `compatibility_matrix`, `completed`, `consumer_reachability`, `current_ARC_experiment_scheduled`, `denominator`, `equality_numerator`, `historical_experiment_id`, `live_path_observed`, `regression_result`, `required_checks_passed`, and the first 20 complete entries of `rows`, `routing-000` through `routing-019`). Missing from the artifact are: (1) the remaining 104 of 124 entries in `arc_summary.rows` needed to check `equality_numerator: 124` and `regression_result.before_mismatches: 22` / `after_mismatches: 0` (only 3 `before_mismatch: true` rows appear in `routing-000`–`routing-019`); and (2) every top-level field alphabetically after `arc_summary`, including the artifact's own verdict/status, headline claim, any `gate_check_summary` or blocker diagnostic explaining `activation_authorized: false` and `arc_summary.required_checks_passed: false`, and any per-unit rows or results backing `G1`/`G2` and the 15 `acceptance_gates` domains (`CES`, `conformal`, `learning`, `victris`, etc.).

## THE CHECK A READER CANNOT DO
What is this artifact's actual top-level verdict and headline claim—and do the truncated remainder and the missing 104 entries of `arc_summary.rows` contain complete per-unit rows verifying `before_mismatches: 22` to `after_mismatches: 0` (and any other comparative claims) as well as a diagnostic explaining `activation_authorized: false` and `arc_summary.required_checks_passed: false`?
