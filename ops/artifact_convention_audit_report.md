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

## experiment_9552_v809_victris_alternating_prm.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Per `claim_scope.allowed_claims` and `acceptance_gates`, the experiment targets showing that Alternating Scale-Invariant Predictive Regret Matching+ (`alt_ir_prm_ev`) beats simultaneous IR-RM (`sim_ir_rm_ev`) and PGD (`pgd_baseline_ev`) while meeting OCEA/CompCRC budgets, randomized/bootstrapped CRC variance reduction (`0 < rand_boot_crc_var < det_crc_var`), and 10-generation Conformal Elo replay gates—but the artifact is truncated before its actual verdict is shown.

## WHAT IS MISSING
The JSON payload is truncated mid-string inside `field_principles.site_rules_checks` (ending at `"(v1_"`), cutting off every top-level field alphabetically after `field_principles`. Present fields are `MODEL_SPECS`, `acceptance_gates`, `adaptation_round_rows`, `archive_versions`, `arena_sim_installed`, `cfr_convergence_rows`, `claim_scope`, `code_config_hashes`, `conformal_shadow_summary`, `current_llm_invocations`, `current_work_receipts`, `duration_s`, `ensemble_calibration_rows`, `experiment_id`, and the partial `field_principles`. Because of the truncation, the top-level fields named inside `field_principles` that are needed to audit the verdict and per-unit evidence are completely absent from the artifact: `honest_verdict`, `gate_check_summary`, `heldout_summary`, `heldout_matches_played`, `per_unit_rows`, `regime_comparison_rows`, `opponent_shift_rows`, `replay_audit_rows`, `rows`, `required_checks_passed`, `owned_statement_coverage`, and `scientific_effect_measured` (plus any keys after `site_rules_checks`). None of the visible tables (`adaptation_round_rows`, `archive_versions`, `cfr_convergence_rows`, `ensemble_calibration_rows`, or `conformal_shadow_summary`) report the gate metrics (`alt_ir_prm_ev`, `sim_ir_rm_ev`, `pgd_baseline_ev`, `ocea_episodic_cost`, `comp_crc_stage_risk_sum`, `rand_boot_crc_var`, `det_crc_var`) or whether the run passed or was blocked.

## THE CHECK A READER CANNOT DO
Did this run actually pass its acceptance gates or get blocked (and with what diagnostic), and do the truncated `per_unit_rows`, `regime_comparison_rows`, `opponent_shift_rows`, `replay_audit_rows`, and `rows` fields contain per-unit values verifying `alt_ir_prm_ev > sim_ir_rm_ev > pgd_baseline_ev` and `0 < rand_boot_crc_var < det_crc_var` without degenerate controls or outliers?

## experiment_9553_logit_runtime.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9553 was blocked at conductor_pre_gate (status "blocked", honest_verdict "blocked_gate_check_failed") because 1 of 2 upstream gates failed: exp9551-forward-qualification.forward_validation_ready_score had actual 0 instead of expected 1 under ==, as recorded in gate_check_summary, blocked_diagnostic_contract, and gates_evaluated.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9562_v809_capstone.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's overall headline claim cannot be read because the JSON is truncated mid-object inside `arc_summary.rows`, leaving only partial prefix claims that `G1`–`G4` passed for FoVer AUROC reproduction, `activation_authorized` is `false`, and `arc_summary` achieved 124/124 operator-list equality (`before_mismatches: 22` to `after_mismatches: 0`) with `required_checks_passed: false`.

## WHAT IS MISSING
Only the alphabetically sorted top-level keys `G1`, `G2`, `G3`, `G4`, `MODEL_SPECS`, `acceptance_gates`, `activation_authorized`, and the beginning of `arc_summary` (including `arc_summary.compatibility_matrix`, `arc_summary.consumer_reachability`, `arc_summary.regression_result`, `arc_summary.required_checks_passed`, and the first 20 complete entries `routing-000` through `routing-019` of `arc_summary.rows`, with the 21st row cut off mid-`before` list) are present. Missing due to truncation are: the remaining 104 of 124 entries in `arc_summary.rows`; all top-level keys sorting after `arc_summary`—including any top-level `verdict`, `status`, headline `summary`/`results`, and `gate_check_summary` (needed to see whether `activation_authorized: false` or `arc_summary.required_checks_passed: false` represents a blocked task with or without a diagnostic); the evaluation outcomes and per-unit rows for the 15 gates listed in `acceptance_gates`; and any underlying per-unit data for the FoVer AUROC CI (`[0.9027, 0.9235]`) and `learning_contribution` CI (`[0.0125, 0.0245]`) cited only via external `source` (`experiment_2850_fover_dual_condition_integrity_v4.json`) in `G1`, `G2`, and `G4`.

## THE CHECK A READER CANNOT DO
What is the artifact's actual top-level verdict/headline claim, does a truncated `gate_check_summary` explain `activation_authorized: false` and `arc_summary.required_checks_passed: false`, and do the 104 missing rows of `arc_summary.rows` actually support `equality_numerator: 124` and `regression_result.before_mismatches: 22` -> `after_mismatches: 0`?

## experiment_9563_v810_contract.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Cannot be determined because the JSON artifact is truncated mid-value inside `"ca_ocrc_protocol_reference"`, cutting off the remainder of the document where any verdict, claim, or results would appear.

## WHAT IS MISSING
The artifact contains only the alphabetically early top-level keys (`"MODEL_SPECS"`, `"acceptance_gates"`, `"activation_authorized"`, `"ambiguity_masks_reference"`, `"archive_lag"`, `"attempted_count"`, and a truncated `"ca_ocrc_protocol_reference"` ending mid-token at `"track_c5_d3": fals` inside `"proxy_delay_seeds"`). The entire truncated tail of the JSON object is missing, including any verdict/status field, any gate-evaluation or blocker-diagnostic field (such as `gate_check_summary`), any comparative summary metrics, and any per-unit experimental outcome rows.

## THE CHECK A READER CANNOT DO
Does the untruncated artifact make a comparative claim or report a blocked verdict—and if so, does the cut-off portion supply per-unit outcome rows or a failing-gate diagnostic to substantiate it?

## experiment_9564_v810_union_remediation.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact reports a disqualified validation-infrastructure remediation run (`honest_verdict`: `complete_disqualified_v810_union_remediation`) in which `acceptance_gates.upstream_preconditions` and `acceptance_gates.four_union_defect_controls` passed (with before/after duration and failure reductions across four defects in `defect_remediation_rows`), while `acceptance_gates.owned_validation_and_coverage` and `acceptance_gates.remediated_shards` failed (`completed_count`: 8, `failed_count`: 3 of `attempted_count`: 11).

## WHAT IS MISSING
The JSON artifact is truncated mid-array inside `owned_statement_coverage.files[0].statements` (ending abruptly at `2002, 20`), cutting off the remainder of the document. Based on what IS present—`acceptance_gates`, `attempted_count`, `completed_count`, `failed_count`, `honest_verdict`, `defect_remediation_rows` (which pools multi-shard `target_shards` durations/failures and marks `passed: false` alongside `remediated_passed: true` on defects 1–3), `gate_check_summary` (which contains only 18 passing upstream and host precondition checks), `heavy_contract_partitions`, `field_principles`, and the incomplete `owned_statement_coverage`—the following fields declared in `field_principles` are cut off and absent from the excerpt: `remediated_shard_rows`, `rows`, `per_unit_rows`, `validation_receipts`, `verdict_class`, `required_checks_passed`, `union_remediation_ready_score`, and the rest of `owned_statement_coverage` (including any remaining owned/modified files and their `missing` statement counts). Because those fields are truncated away rather than provably omitted from the underlying artifact, a reader cannot determine whether the full artifact supplies the per-shard rows and failure diagnostics or is genuinely aggregate-only / missing diagnostics.

## THE CHECK A READER CANNOT DO
Which exact checks and individual shards caused `acceptance_gates.owned_validation_and_coverage` and `acceptance_gates.remediated_shards` to fail (`failed_count`: 3 of `attempted_count`: 11), and do the truncated `remediated_shard_rows`, `rows`, `per_unit_rows`, `validation_receipts`, `verdict_class`, and remaining `owned_statement_coverage` entries actually record the per-shard outcomes and diagnostic values needed to verify both those failures and the before/after improvements summarized in `defect_remediation_rows`?

## experiment_9565_forward_qualification.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9565 was blocked at `conductor_pre_gate` (`honest_verdict`: `blocked_gate_check_failed`) because the single pre-gate check recorded in `gate_check_summary`, `gates_evaluated`, and `blocked_diagnostic_contract` observed `exp9564-union-remediation.union_remediation_ready_score` = `0` (`int`) when `== 1` (`int`) was expected.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9566_v810_victris_constrained_rm.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
In `claim_scope.allowed_claims` and `acceptance_gates`, the artifact scopes comparative claims that Constrained RM+ paired with Scale-Invariant IREG-PRM+ outperforms vanilla RM and PGD on KKT residual and EV, NP-OGD and OCPQ satisfy their constraint/query/coverage budgets, and Randomized/Bootstrapped CRC reduces threshold variance over deterministic CRC, but the actual verdict is cut off by truncation.

## WHAT IS MISSING
The JSON is truncated mid-string inside `field_principles.regime_comparison_rows` (ending at `sub-5ms GC-guarded tick laten`), omitting every top-level key alphabetically after `field_principles`. While `acceptance_gates`, `adaptation_round_rows`, `archive_versions`, `cfr_convergence_rows`, `claim_scope`, `conformal_shadow_summary`, and `ensemble_calibration_rows` are present, the truncation removes the key fields listed in `field_principles` itself—specifically `honest_verdict`, `gate_check_summary`, `per_unit_rows`, `regime_comparison_rows`, `opponent_shift_rows`, `heldout_summary`, `heldout_matches_played`, `owned_statement_coverage`, and `preconditions_checked`—as well as any recorded values for the comparative metrics specified in `acceptance_gates` (`rm_plus_kkt_residual`, `vanilla_rm_kkt_residual`, `constrained_rm_ev`, `vanilla_rm_ev`, `pgd_baseline_ev`, `np_ogd_ccv`, `ocpq_query_rate`, `ocpq_empirical_coverage`, `rand_boot_crc_var`, and `det_crc_var`).

## THE CHECK A READER CANNOT DO
Did this run actually pass, fail, or block on its gates, and do the truncated `per_unit_rows`, `regime_comparison_rows`, and `opponent_shift_rows` actually supply per-unit data to verify the comparative claims in `acceptance_gates` rather than aggregate-only summaries or degenerate baselines?

## experiment_9576_v810_capstone.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact is truncated mid-JSON inside `arc_summary.rows` before any top-level headline claim or overall verdict appears, leaving only ship-gate receipts (`G1`–`G4` passing for external FoVer AUROC CIs), `acceptance_gates` policy definitions, `activation_authorized: false`, and an `arc_summary` reporting `124/124` operator-list equality with `before_mismatches` reduced from `22` to `0` while `required_checks_passed` is `false`.

## WHAT IS MISSING
The JSON is sorted alphabetically by top-level key and cut off mid-string (`"llm_propo`) inside the 21st element of `arc_summary.rows`. Because only `G1`, `G2`, `G3`, `G4`, `MODEL_SPECS`, `acceptance_gates`, `activation_authorized`, and the beginning of `arc_summary` (`compatibility_matrix`, `completed`, `consumer_reachability`, `denominator`, `equality_numerator`, `regression_result`, `required_checks_passed`, and `rows` `routing-000` through `routing-019` plus a partial `routing-020`) are present, a reader is missing:
- All top-level keys alphabetically after `arc_summary`—including any overall `verdict`, `status`, `headline`/`summary`, `gate_check_summary` (needed to see whether the run is blocked and whether a diagnostic was recorded for `activation_authorized: false` and `arc_summary.required_checks_passed: false`), and the actual result/row payloads for the 15 `acceptance_gates` (`CES`, `ambiguity`, `conformal`, `learning`, `selective_deferral`, `static`, `victris`, etc.).
- The remaining 104 per-unit rows of `arc_summary.rows` (`routing-020` through `routing-123`), which are needed to verify `arc_summary.equality_numerator: 124`, `arc_summary.denominator: 124`, and `arc_summary.regression_result` (`before_mismatches: 22`, `after_mismatches: 0`, `legacy_controls: 72`, `recognized_total: 52`; only 3 of the 22 `before_mismatches` and 0 of the 72 `legacy_controls` appear in the 20 complete rows visible).
- Any inline per-unit data for the FoVer AUROC and `learning_contribution` CIs cited in `G1`/`G2`/`G4`, which only reference the external file `experiment_2850_fover_dual_condition_integrity_v4.json`.

## THE CHECK A READER CANNOT DO
Because the artifact is truncated inside `arc_summary.rows`, a reader cannot determine what the artifact's actual headline claim or final verdict is, whether `gate_check_summary` records a diagnostic for `activation_authorized: false` / `arc_summary.required_checks_passed: false`, or whether the truncated sections (including the missing 104 `arc_summary.rows` and any unseen experiment result blocks) substantiate their claims with per-unit rows.
