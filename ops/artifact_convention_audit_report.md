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

## experiment_9507_v806_contract.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be read because the JSON is truncated mid-object inside `ca_ocrc_protocol_reference.proxy_delay_seeds` before any verdict, status, summary, or results fields appear.

## WHAT IS MISSING
The entire remainder of the JSON after `ca_ocrc_protocol_reference` (truncated mid-entry at `"qid": "hotpotqa_s00894"`, `"sibling": "gemma-2-9b",`) is missing, including any headline claim, `status`/`verdict`, `gate_check_summary` (or blocker diagnostic), and any aggregate metrics or per-unit result rows. The only top-level fields present in the snippet are `MODEL_SPECS`, `acceptance_gates`, `activation_authorized` (`false`), `ambiguity_masks_reference`, `archive_lag` (`archive_lagged: true`), `attempted_count` (`14`), and the partial `ca_ocrc_protocol_reference` (`proxy_delay_seed_count: 150` with `proxy_delay_seeds` cut off partway through).

## THE CHECK A READER CANNOT DO
Whether the omitted portion of the artifact after `ca_ocrc_protocol_reference` makes a comparative claim backed by per-unit rows, reports a blocked verdict with a diagnostic in a field like `gate_check_summary`, or records only a non-comparative receipt.

## experiment_9508_validation_closure.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9508 reports `status` `"blocked"` (`honest_verdict` `"blocked_gate_check_failed"`) at `blocked_at_layer` `"conductor_pre_gate"` because both prerequisite gates in `gates_evaluated` (`contract_ready_score` and `replay_authority_ready_score` on `exp9507-contract`, summarized in `gate_check_summary` and `blocked_diagnostic_contract` with `artifact_path` and `artifact_sha256`) observed `0` when expecting `1`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9510_v806_victris_consistent_exploitation.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
From `claim_scope.allowed_claims` and `acceptance_gates`, the artifact targets comparative and gate-level claims on `synthetic_tactical_fixture_not_arena_sim`—including that sequence-form PGD beats heuristic EMA on L1 error across all opponent regimes, corrupted-feedback conformal compensation maintains >= 0.80 coverage and exceeds uncompensated coverage under 0%/10%/25% corruption, vectorized matrix CFR+ matches scalar CFR+ within <= 1e-12 under 5 ms/tick, StratFormer blending obeys CPC/Safe-Subgame bounds, and 7-generation Bradley-Terry + Conformal Elo ordering holds—but the artifact is truncated before its actual verdict or outcome fields appear.

## WHAT IS MISSING
The artifact JSON cuts off mid-entry inside the third element of `gate_check_summary`. While `acceptance_gates`, `adaptation_round_rows`, `archive_versions`, `cfr_convergence_rows`, `claim_scope`, `conformal_shadow_summary`, `ensemble_calibration_rows`, and `field_principles` are present, every top-level field listed in `field_principles` alphabetically after `gate_check_summary` is missing due to truncation—specifically the verdict and gate-outcome fields (`honest_verdict`, `verdict_class`, `scientific_effect_measured`, `victris_v7_ready_score`, `required_checks_passed`, `heldout_summary`, `heldout_matches_played`, and the rest of `gate_check_summary`) and the row tables where per-unit comparative evidence would reside (`per_unit_rows`, `rows`, `regime_comparison_rows`, `opponent_shift_rows`, `replay_audit_rows`, and `tick_latency_rows`).

## THE CHECK A READER CANNOT DO
Whether this run claimed a pass or was blocked (and with what diagnostic), and whether the cut-off tables (`per_unit_rows`, `rows`, `regime_comparison_rows`, `opponent_shift_rows`, `replay_audit_rows`, `tick_latency_rows`) actually provide non-empty per-unit rows verifying that sequence-form PGD beat heuristic EMA across each opponent regime and that compensated conformal coverage beat uncompensated coverage under 10% and 25% corruption rather than only reporting aggregates.

## experiment_9520_v806_capstone.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The visible prefix of this truncated JSON artifact asserts that Phase-1 FoVer reproducibility gates `G1`–`G4` pass (citing `condition_A` AUROC in `[0.9027, 0.9235]` and `learning_contribution` in `[0.0125, 0.0245]`) and that ARC routing reduced `before_mismatches: 22` to `after_mismatches: 0` across 124 units while `activation_authorized` and `arc_summary.required_checks_passed` are `false`, but the artifact's overall headline claim and verdict are cut off by truncation.

## WHAT IS MISSING
The artifact is sorted alphabetically by top-level key and only contains `G1`, `G2`, `G3`, `G4`, `MODEL_SPECS`, `acceptance_gates` (defining 15 gates such as `CES`, `conformal`, `learning`, `remediation`, and `victris`), `activation_authorized`, and a partial `arc_summary` (`compatibility_matrix`, `completed`, `consumer_reachability`, `current_ARC_experiment_scheduled`, `denominator`, `equality_numerator`, `historical_experiment_id`, `live_path_observed`, `regression_result`, `required_checks_passed`, and `rows`) before terminating mid-string (`"cast_grid_phase_fsm_`) inside the 21st entry of `arc_summary.rows`. Because of this truncation, a reader is missing:
- The remaining 104 of 124 entries in `arc_summary.rows` (only `routing-000` through `routing-019` are complete, accounting for only 3 of the 22 claimed `regression_result.before_mismatches` and 20 of `denominator: 124` / `equality_numerator: 124`).
- Every top-level field alphabetically after `arc_summary`, including any overall `verdict`, `status`, `summary`/`headline_claim`, `gate_check_summary` (needed to determine whether `activation_authorized: false` and `arc_summary.required_checks_passed: false` constitute a blocked run with or without a diagnostic), and any result tables or per-unit rows for the 15 domains defined in `acceptance_gates`.
- Any per-unit rows backing the FoVer AUROC and `learning_contribution` figures summarized in `G1`, `G2`, and `G4`, which are only referenced via external artifact `experiment_2850_fover_dual_condition_integrity_v4.json`.

## THE CHECK A READER CANNOT DO
Can a reader determine the artifact's overall verdict and whether its claims are substantiated by complete per-unit rows or blocker diagnostics when the JSON cuts off mid-token inside `arc_summary.rows[20]`, hiding 104 of the 124 `arc_summary.rows` entries and every top-level field alphabetically after `arc_summary` (including any `verdict`, `gate_check_summary`, and evaluations for the 15 `acceptance_gates`)?

## experiment_9521_v807_contract.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim can be identified because the JSON artifact is truncated mid-object inside `ca_ocrc_protocol_reference.proxy_delay_seeds` (at `"qid"`), cutting off all alphabetically subsequent top-level fields.

## WHAT IS MISSING
The visible top-level fields are only `MODEL_SPECS`, `acceptance_gates`, `activation_authorized` (`false`), `ambiguity_masks_reference`, `archive_lag`, `attempted_count` (`14`), and a truncated `ca_ocrc_protocol_reference` (which declares `proxy_delay_seed_count: 150` but cuts off before the array ends). Missing from the truncated portion are the artifact's `verdict`/`status` or headline outcome fields, any `gate_check_summary` (or diagnostic reason explaining whether/why execution was blocked), and any `results`, `metrics`, or per-unit evaluation rows corresponding to `acceptance_gates` and `attempted_count`.

## THE CHECK A READER CANNOT DO
Whether this artifact actually makes a comparative claim, reports a blocked verdict, or is merely an unexecuted protocol/manifest—and if it does report an outcome or block, whether per-unit rows or failing gate diagnostics were recorded in the cut-off fields.

## experiment_9522_validation_closure.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9522 was blocked at `conductor_pre_gate` (`honest_verdict`: `blocked_gate_check_failed`) because both upstream gates on `exp9521-contract` (`contract_ready_score` and `replay_authority_ready_score`) failed with observed value `0` against expected value `1`.

## WHAT IS MISSING
nothing (checked `status`, `honest_verdict`, `blocked_at_layer`, `gate_check_summary`, `blocked_reason`, `failed_upstream`, `failed_field`, `failed_operator`, `failed_expected`, `failed_observed`, `failed_evidence_path`, `failed_evidence_sha256`, `blocked_diagnostic_contract`, and the full per-gate entries in `gates_evaluated`).

## THE CHECK A READER CANNOT DO
none

## experiment_9524_v807_victris_depth_limited_counter.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact is truncated before its verdict appears, so the actual outcome is unseen, while `claim_scope.allowed_claims` and `acceptance_gates` frame comparative claims that depth-limited matrix-valued counter-strategy leaf evaluation, GLCP with corrupted-feedback OCP, and StratFormer/vectorized matrix CFR+ outperform Nash-leaf and unlocalized global ACI baselines within safety, <=1e-12 parity, and sub-5ms latency bounds on `synthetic_tactical_fixture_not_arena_sim`.

## WHAT IS MISSING
The JSON payload is truncated mid-string inside `field_principles.validation_receipts` (`"Bound by authenticated Exp9258, Exp9272, Exp9286, E`), cutting off every top-level field alphabetically after `field_principles`. Present fields inspected include `MODEL_SPECS`, `acceptance_gates`, `adaptation_round_rows`, `archive_versions`, `arena_sim_installed`, `cfr_convergence_rows`, `claim_scope`, `code_config_hashes`, `conformal_shadow_summary`, `current_llm_invocations`, `current_work_receipts`, `duration_s`, `ensemble_calibration_rows`, `experiment_id`, and the partial `field_principles`. Because of truncation, a reader cannot find any of the subsequent fields named in `field_principles` that would establish both the verdict and whether per-unit evidence exists: `honest_verdict`, `gate_check_summary`, `scientific_effect_measured`, `heldout_summary`, `per_unit_rows`, `rows`, `regime_comparison_rows`, `opponent_shift_rows`, `replay_audit_rows`, `tick_latency_rows`, `required_checks_passed`, `owned_statement_coverage`, and `validation_receipts`. None of the visible tables (`adaptation_round_rows`, `archive_versions`—which have `dev_win_rate: null` and `dev_ci95: null`—`cfr_convergence_rows`, `conformal_shadow_summary`, `ensemble_calibration_rows`) record the headline gate outcomes or the comparative per-unit metrics (`matrix_leaf_ev` vs. `nash_leaf_ev`, GLCP vs. global ACI calibration error/coverage at 0%/10%/25% corruption, or vectorized vs. scalar CFR+ L-inf error).

## THE CHECK A READER CANNOT DO
Did this run actually pass its comparative gates or get blocked, and do the truncated fields (`honest_verdict`, `gate_check_summary`, `per_unit_rows`, `regime_comparison_rows`, `opponent_shift_rows`, `rows`) provide per-unit evidence (or a blocker diagnostic) rather than aggregate-only numbers?

## experiment_9534_v807_capstone.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be determined because the JSON is truncated mid-array inside `arc_summary.rows`, though the visible prefix reports passing FoVer reproduction gates (`G1`–`G4`), `activation_authorized: false`, and an ARC routing regression improvement (`after_mismatches: 0` vs `before_mismatches: 22` across `completed: 124`).

## WHAT IS MISSING
The artifact is truncated mid-entry inside the 21st element of `arc_summary.rows` (after `unit_id: "routing-019"`, inside the `before` list). Because top-level keys are ordered alphabetically, only `G1`, `G2`, `G3`, `G4`, `MODEL_SPECS`, `acceptance_gates` (`CES` through `victris`), `activation_authorized`, and the beginning of `arc_summary` (`compatibility_matrix`, `completed`, `consumer_reachability`, `current_ARC_experiment_scheduled`, `denominator`, `equality_numerator`, `historical_experiment_id`, `live_path_observed`, `regression_result`, `required_checks_passed`, and the first 20 complete `rows`) are present. Missing because of truncation:
1. The remaining 104 rows of `arc_summary.rows` (needed to verify `equality_numerator: 124`, `before_mismatches: 22`, `after_mismatches: 0`, `legacy_controls: 72`, and `recognized_total: 52`, as only 3 `before_mismatch: true` rows appear in `routing-000` through `routing-019`).
2. All top-level fields alphabetically after `arc_summary`, including the artifact's headline verdict/status, any diagnostic field such as `gate_check_summary` explaining why `activation_authorized` and `arc_summary.required_checks_passed` are `false`, any evaluation outcomes or per-unit rows for the 15 `acceptance_gates`, and any per-unit rows underlying `G1`/`G2` (`condition_A` AUROC `[0.9027, 0.9235]` and `learning_contribution` `[0.0125, 0.0245]`).

## THE CHECK A READER CANNOT DO
Does the truncated remainder of this JSON contain a headline verdict with a diagnostic (such as `gate_check_summary`) explaining `activation_authorized: false` and `arc_summary.required_checks_passed: false`, along with the remaining 104 rows of `arc_summary.rows` (and per-unit data for `G1`/`G2` and `acceptance_gates`) needed to verify `before_mismatches: 22` and `after_mismatches: 0`?
