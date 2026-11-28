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

## experiment_9314_v792_victris_td_calibration_replay.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
While honestly reporting a simulator null due to a missing wheel (`honest_verdict`: `complete_null_victris_td_calibration_qualified_no_arena_sim`, `heldout_matches_played: 0`, `independent_generalization_score: 0`), the artifact claims offline synthetic-fixture qualification (`required_checks_passed: true`, `claim_scope.allowed_claims`, `gate_check_summary` check `victris_td_calibration_controls`) for a multi-step TD(lambda) horizon-energy critic over `H in [3, 5, 10]`, a continual-calibration replay buffer across regime shifts, a corrupted-feedback ACI filter bounding miscoverage below the unfiltered baseline, 5-generation Bradley-Terry ordering (`v1` through `v5`), and sub-5ms standalone bot latency.

## WHAT IS MISSING
The artifact JSON is truncated mid-object inside `rows` (on the 7th row, cut off at `"energy_`), so the remainder of `rows` and all subsequent top-level fields declared in `field_principles` are missing from the text: `td_calibration_rows`, `tick_latency_rows`, `verdict_class`, `scientific_effect_measured`, `sample_size_budget`, `site_rules_checks`, `standalone_bundle_reference`, `validation_receipts`, `validation_scope_manifest`, and `victris_td_calibration_ready_score`. While `gate_check_summary` and `preconditions_checked` do document the simulator blocker (`arena_sim_module_import` observed `false` and `arena_sim_wheel_sha256` observed `"missing_file"`), and the visible prefix of `rows` does contain 6 per-unit rows (`victris_synth_00` through `victris_synth_05`), the visible comparative tables—`adaptation_round_rows` (3 round-level aggregates), `corrupted_feedback_rows` (3 epsilon-level aggregates where `filtered_miscoverage` equals `unfiltered_miscoverage` on every row and no per-tick rows appear), `ensemble_calibration_rows` (5 head-level aggregates), and `replay_audit_rows` (5 aggregate `bradley_terry_rating`/`bt_ci95` rows with no pairwise match-outcome field listed in `field_principles`, `heldout_summary` showing `n: 0`, and `archive_versions` showing `dev_win_rate: null`)—contain only aggregate summaries; because `rows`, `td_calibration_rows`, `tick_latency_rows`, and `verdict_class` are truncated, a reader cannot determine whether the untruncated artifact supplies per-episode/per-tick/per-unit rows for these claims or is aggregate-only.

## THE CHECK A READER CANNOT DO
Can a reader verify from per-unit, per-episode, and per-tick records that TD(lambda) Brier reduction across `H in [3, 5, 10]`, continual-replay coverage under regime shifts, corrupted-feedback ACI filtering across `epsilon in [0.0, 0.05, 0.10]`, 5-generation Bradley-Terry ordering, and sub-5ms tick latency hold consistently across units rather than being artifacts of aggregation or unrecorded/degenerate controls, when `rows` cuts off after 6 units and `td_calibration_rows`, `tick_latency_rows`, and `verdict_class` are missing due to truncation?

## experiment_9325_v793_contract.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim or final verdict can be determined because the JSON artifact is truncated mid-object inside `ca_ocrc_protocol_reference.proxy_delay_seeds` before any results, verdict, or summary fields appear.

## WHAT IS MISSING
The remainder of the alphabetically ordered JSON artifact after the present top-level fields (`MODEL_SPECS`, `acceptance_gates`, `activation_authorized`, `ambiguity_masks_reference`, `archive_lag`, `attempted_count`, and the truncated `ca_ocrc_protocol_reference`, which stops mid-entry in `proxy_delay_seeds` at `"qid": "hotpotqa_s00894"`, `"sibling": "gemma-2-9b"` despite `proxy_delay_seed_count` being `150`). Because the file is cut off at the letter "c", any verdict/status field, `gate_check_summary` or blocker diagnostic, comparative claim, aggregate metrics, or per-unit outcome rows are missing.

## THE CHECK A READER CANNOT DO
Whether this artifact reports a comparative result (and if so, whether it backs it with per-unit rows) or a blocked state (and if so, which gate check failed and what value caused `activation_authorized` to be `false`).

## experiment_9326_v793_validation_remediation.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9326 makes no comparative or positive readiness claim; its headline verdict (`honest_verdict`: `"complete_disqualified_v793_validation_remediation"`, `required_checks_passed`: `false`) honestly reports that the v793 validation infrastructure remediation failed its conjunctive acceptance gates (`remediated_shards` and `owned_validation_and_coverage`), with 17 of 22 units completing and 5 failing.

## WHAT IS MISSING
Nothing is missing to check the headline disqualification: `acceptance_gates`, `attempted_count`/`completed_count`/`failed_count` (22/17/5), `gate_check_summary` (23 passing precondition/baseline checks), `defect_remediation_rows` (all 5 defect buckets, showing `defect_4_substrate_precedence_and_v784_cli` with `before_failures: 2`, `after_failures: 1`, `passed: false`), `remediated_shard_rows` (`passed_count: 12`, `shard_count: 17`, and all 17 per-shard `summary_rows` giving exact `exit_code`, `failed_nodes`, `error_nodes`, `missing`, and `censored` counts for all 5 failing shards: `shard_consumers_v784`, `historical_successor_v790`, `historical_successor_v791`, `historical_successor_v792`, and `exp9270_corpus_prefilter_parity`), and per-unit `rows` are present. (Note: the excerpt itself is truncated mid-key at `"statu` in `rows[20]`, cutting off `validation_receipts`, `verdict_class`, and `shard_remediation_ready_score` listed in `field_principles`, so the sub-check details for the second failing gate `acceptance_gates.owned_validation_and_coverage` are not visible in the truncated tail, though the conjunctive disqualification is already independently checkable from `remediated_shard_rows`.)

## THE CHECK A READER CANNOT DO
None for verifying the headline disqualification (since `acceptance_gates` is conjunctive and all 5 failing shards in `remediated_shards` have full per-shard diagnostics); only the secondary question of which specific sub-check within `acceptance_gates.owned_validation_and_coverage` (statement coverage, Ruff, mypy, spec coverage, or private CLI) failed cannot be checked because `validation_receipts` was cut off by truncation.

## experiment_9327_forward_qualification.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9327 was blocked at the `conductor_pre_gate` layer because the required upstream gate `exp9326-validation-remediation.shard_remediation_ready_score` evaluated to `0` instead of the expected `1`, as recorded in `gate_check_summary`, `gates_evaluated`, and `blocked_diagnostic_contract`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9493_v805_contract.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Cannot be determined because the JSON artifact is truncated mid-object before any verdict, summary, or results fields appear.

## WHAT IS MISSING
The artifact is alphabetically keyed and abruptly cut off mid-entry inside `ca_ocrc_protocol_reference.proxy_delay_seeds` (at `"qid": "hotpotqa_s00894"`, `"sibling": "gemma-2-9b"`), after only `MODEL_SPECS`, `acceptance_gates`, `activation_authorized`, `ambiguity_masks_reference`, `archive_lag`, `attempted_count`, and part of `ca_ocrc_protocol_reference` have been written. Missing are the rest of the JSON file—including any headline claim, `verdict`/`status` field, `gate_check_summary` (or other failure diagnostic explaining `activation_authorized: false` if blocked), and any aggregate or per-unit experimental outcome fields that would appear alphabetically after `ca_ocrc_protocol_reference`.

## THE CHECK A READER CANNOT DO
A reader cannot determine what the experiment's verdict or headline claim was—and therefore cannot check whether a comparative claim has per-unit outcome rows or whether `activation_authorized: false` reflects a blocked run with a diagnostic in `gate_check_summary`.

## experiment_9496_v805_victris_cfr_opponent_search.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Based on `claim_scope.allowed_claims`, `acceptance_gates`, and `gate_check_summary`, the artifact scopes its intended claims to synthetic-fixture qualification (`synthetic_tactical_fixture_not_arena_sim`) of depth-limited CFR+ exploitability reduction, online opponent-mixture regret improvement (`adaptive_mixture_regret < fixed_prior_regret`), 6-generation replay/Conformal Elo ordering, and sub-5ms bundle parity without `arena_sim`, but the JSON is truncated before its actual verdict fields appear.

## WHAT IS MISSING
The artifact is truncated mid-object inside `heldout_summary`, cutting off every top-level key alphabetically after it. Comparing what IS present (`acceptance_gates`, `adaptation_round_rows`, `archive_versions`, `arena_sim_installed`, `cfr_convergence_rows`, `claim_scope`, `conformal_shadow_summary`, `ensemble_calibration_rows`, `field_principles`, `gate_check_summary`, `heldout_matches_played`, and the start of `heldout_summary`) against the full schema enumerated in `field_principles`, a reader cannot find:
- Verdict and claim-outcome fields: `honest_verdict`, `verdict_class`, `scientific_effect_measured`, `victris_cfr_search_ready_score`, and `required_checks_passed`.
- Data/row tables needed to check comparative claims and distinguish per-unit rows from aggregates: `rows`, `opponent_shift_rows`, `replay_audit_rows`, `tick_latency_rows`, and the remainder of `heldout_summary`.
- Supporting verification fields referenced by `acceptance_gates`: `owned_statement_coverage`, `site_rules_checks`, `validation_receipts`, `standalone_bundle_reference`, and `sample_size_budget`.
(Note: while `cfr_convergence_rows` only reports 6 `(depth, iterations)` cell summaries such as `mean_safety_bound` and `certificate_acceptance_rate` and `conformal_shadow_summary` only reports aggregate metrics, a reader cannot determine whether per-scenario/per-unit rows exist in the truncated `rows` and `opponent_shift_rows` fields, nor whether the final verdict was a pass or a block—though `gate_check_summary` does already record diagnostics for the two failed `arena_sim` checks.)

## THE CHECK A READER CANNOT DO
Whether the experiment actually reported a passing or blocked verdict (`honest_verdict` / `verdict_class`), and whether the truncated `opponent_shift_rows`, `replay_audit_rows`, `tick_latency_rows`, and `rows` tables contain per-unit evidence verifying `adaptive_mixture_regret < fixed_prior_regret`, per-scenario CFR+ exploitability reduction beyond the 6 cell aggregates in `cfr_convergence_rows`, and the 6-generation Bradley-Terry / Conformal Elo ordering.

## experiment_9506_v805_capstone.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact is truncated mid-JSON before any top-level verdict or summary appears, leaving only partial gate statuses (`G1`–`G4` passing for FoVer headline AUROC reproduction, `activation_authorized: false`, and `arc_summary` reporting `124`/`124` operator-list equality with `before_mismatches: 22` reduced to `after_mismatches: 0` while `required_checks_passed: false`).

## WHAT IS MISSING
Because the sorted JSON is cut off mid-array inside the 21st entry of `arc_summary.rows` (immediately after `routing-019`), every field alphabetically after `arc_summary` is missing: the top-level verdict/headline claim field (e.g., `verdict`, `status`, `summary`), any blocking diagnostic such as `gate_check_summary` to explain `activation_authorized: false` and `arc_summary.required_checks_passed: false`, the remaining 104 of 124 per-unit entries in `arc_summary.rows` needed to verify `arc_summary.completed` (`124`), `arc_summary.equality_numerator` (`124`), and `arc_summary.regression_result` (`before_mismatches: 22`, `after_mismatches: 0`, `legacy_controls: 72`, `recognized_total: 52`), and all evaluation results or per-unit data for the 15 `acceptance_gates` (`CES`, `ambiguity`, `compactness`, `conformal`, `contract`, `corpus`, `forwards`, `independence`, `learning`, `remediation`, `selective_deferral`, `spline_support`, `static`, `validation`, `victris`) as well as the underlying FoVer per-unit rows cited in `G1`, `G2`, and `G4`.

## THE CHECK A READER CANNOT DO
Because the artifact is truncated after `routing-019` of `arc_summary.rows`, a reader cannot determine what the artifact's overall verdict is, whether `activation_authorized: false` / `arc_summary.required_checks_passed: false` has a recorded diagnostic in `gate_check_summary`, or whether the remaining 104 rows of `arc_summary.rows` actually account for the claimed `22` `before_mismatches`, `0` `after_mismatches`, and `72` `legacy_controls` (only 3 `before_mismatch: true` rows and 0 legacy controls appear in the 20 complete rows visible).

## experiment_9494_validation_closure.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9494 was blocked at `conductor_pre_gate` because 2 of 2 upstream gate checks on `exp9493-contract` (`contract_ready_score == 1` and `replay_authority_ready_score == 1`) failed with observed values of `0`.

## WHAT IS MISSING
nothing (`status`, `honest_verdict`, `blocked_reason`, `failed_upstream`, `failed_field`, `failed_operator`, `failed_expected`, `failed_observed`, `blocked_diagnostic_contract`, `gate_check_summary`, and `gates_evaluated` all record which checks failed, the expected and actual values, and the upstream `artifact_path` and `artifact_sha256`)

## THE CHECK A READER CANNOT DO
none
