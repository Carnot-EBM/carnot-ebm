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

## experiment_9538_v808_victris_imperfect_recall_rm.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact scopes comparative claims that Imperfect-Recall Regret Matching outperforms a PGD baseline (`ir_rm_ev > pgd_baseline_ev`), Compositional CRC keeps stage-wise risk sums within budget (`comp_crc_stage_risk_sum <= comp_crc_budget_alpha`), and randomized/bootstrapped CRC reduces threshold variance below deterministic CRC (`0 < rand_boot_crc_var < det_crc_var`) while maintaining >=0.80 GLCP/corrupted-OCP coverage across a 9-generation replay and Conformal Elo audit, though its actual outcome and verdict are cut off by truncation.

## WHAT IS MISSING
The JSON payload is truncated mid-string inside `field_principles.verdict_class`, leaving only alphabetically earlier sections visible (`MODEL_SPECS`, `acceptance_gates`, `adaptation_round_rows`, `archive_versions`, `cfr_convergence_rows`, `claim_scope`, `code_config_hashes`, `conformal_shadow_summary`, `ensemble_calibration_rows`, and a partial `field_principles`). All top-level fields after `field_principles` that are explicitly listed in `field_principles` are missing from the artifact text—most critically `honest_verdict`, `verdict_class`, `gate_check_summary`, `required_checks_passed`, `heldout_summary`, `per_unit_rows`, `regime_comparison_rows`, `opponent_shift_rows`, `replay_audit_rows`, `rows`, and `tick_latency_rows`—so none of the reported gate outcomes or comparative metrics (`ir_rm_ev`, `pgd_baseline_ev`, `ir_rm_gain`, `comp_crc_stage_risk_sum`, `comp_crc_budget_alpha`, `rand_boot_crc_var`, `det_crc_var`) are present to inspect.

## THE CHECK A READER CANNOT DO
Did the experiment actually pass, fail, or get blocked on its acceptance gates—and do the truncated tables (`per_unit_rows`, `regime_comparison_rows`, `opponent_shift_rows`, `rows`) supply per-unit evidence verifying `ir_rm_ev > pgd_baseline_ev`, `0 < rand_boot_crc_var < det_crc_var`, and `comp_crc_stage_risk_sum <= comp_crc_budget_alpha`, or are those claims backed only by aggregates or an undiagnosed blocker?

## experiment_9548_v808_capstone.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's top-level headline claim cannot be determined because the JSON is truncated mid-array inside `arc_summary.rows`, leaving visible only partial sub-claims that `G1`–`G4` passed (including a FoVer AUROC and `learning_contribution` CI reproduction in `G2`), `activation_authorized` is `false`, and `arc_summary` achieved 124/124 operator-list equality with mismatches dropping from 22 to 0 while `required_checks_passed` is `false`.

## WHAT IS MISSING
The JSON is truncated mid-entry inside `arc_summary.rows` (on the 21st element, right after `unit_id` `"routing-019"`, inside `"before"`). Only the alphabetically first top-level keys are present: `G1`, `G2`, `G3`, `G4`, `MODEL_SPECS`, `acceptance_gates`, `activation_authorized`, and an incomplete `arc_summary` (containing `compatibility_matrix`, `completed: 124`, `consumer_reachability`, `denominator: 124`, `equality_numerator: 124`, `regression_result`, `required_checks_passed: false`, and only 20 complete `rows`). Missing because of truncation are: (1) all top-level fields after `arc_summary`, including the artifact's overall verdict/headline claim, any `gate_check_summary` or failing-check diagnostic explaining `activation_authorized: false` and `arc_summary.required_checks_passed: false`, and any evaluation outcomes for the 15 conditions defined in `acceptance_gates`; (2) the remaining 104 of 124 per-unit entries in `arc_summary.rows`; and (3) any per-unit rows or results supporting the aggregate `condition_A` AUROC (`[0.9027, 0.9235]`) and `learning_contribution` (`[0.0125, 0.0245]`) CIs cited in `G2` (which only points to external file `experiment_2850_fover_dual_condition_integrity_v4.json`).

## THE CHECK A READER CANNOT DO
Does the truncated remainder of this artifact after `arc_summary` record the top-level verdict, the exact failing check and value behind `activation_authorized: false` and `arc_summary.required_checks_passed: false`, and the remaining 104 per-unit rows needed to verify `equality_numerator: 124`, `before_mismatches: 22`, and `after_mismatches: 0`?

## experiment_9549_v809_contract.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim can be identified because the JSON artifact is truncated mid-object before any verdict, outcome, or result fields appear (only setup, gate definitions, and references up through `ca_ocrc_protocol_reference` are present).

## WHAT IS MISSING
The entire remainder of the JSON after `ca_ocrc_protocol_reference.proxy_delay_seeds` (which cuts off mid-entry at `qid` `"hotpotqa_s00382"`, `sibling` `"mistral-7b"`, `stream_id` `"stream_08"`, after `"track_c5_d3": false`, before reaching `proxy_delay_seed_count: 150` or closing the object). Because the visible top-level keys are in alphabetical order—`MODEL_SPECS`, `acceptance_gates`, `activation_authorized`, `ambiguity_masks_reference`, `archive_lag`, `attempted_count`, and the partial `ca_ocrc_protocol_reference`—every subsequent top-level field is absent, including any verdict/status field, `gate_check_summary` or per-gate pass/fail outcomes and observed values, and any aggregate results or per-unit metric rows.

## THE CHECK A READER CANNOT DO
Whether the truncated remainder of this artifact makes a comparative claim (and backs it with per-unit rows) or declares a blocked/gated verdict (and records a diagnostic reason such as `gate_check_summary` explaining why `activation_authorized` is `false`).

## experiment_9550_v809_validation_closure.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
This validation-closure artifact (`honest_verdict`: `complete_null_v809_validation_closure`) makes no comparative scientific or model claim and claims only mechanical closure of four residual Exp9326 validation defects and passing fresh-subprocess verification of 18 test shards with 100% owned and modified coverage (`claim_scope.allowed_claims`).

## WHAT IS MISSING
nothing (`claim_scope`, `honest_verdict`, `acceptance_gates`, `required_checks_passed`, `attempted_count`/`completed_count`/`failed_count`/`censored_count`, `gate_check_summary`, `historical_baseline_pins`, `defect_remediation_rows`, `remediated_shard_rows.summary_rows`, and per-unit `rows` are all present and establish that the run is not blocked, makes no comparative model claim, and records per-unit rows for all 4 defects and all 18 shards; only the tail of the JSON excerpt is truncated mid-`rows`, clipping trailing fields such as `validation_receipts` and `verdict_class` listed in `field_principles`).

## THE CHECK A READER CANNOT DO
none

## experiment_9551_v809_forward_qualification.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9551 makes an honest null claim (`honest_verdict: "complete_null_v809_forward_qualification"`, `forward_validation_ready_score: 0`) that V809 forward qualification did not pass because the `complete_node_union_passed` and `required_checks_passed` acceptance gates failed, with no comparative claim and zero LLM invocations.

## WHAT IS MISSING
nothing — `acceptance_gates` identifies the two failed gates (`complete_node_union_passed` and `required_checks_passed`) alongside the seven passing gates, `gate_check_summary` records the expected and observed values for all upstream SHA256 and score checks, top-level counts (`intended_count: 41`, `attempted_count: 39`, `completed_count: 27`, `censored_count: 12`, `failed_count: 2`) summarize execution, and `node_completion_rows` provides per-shard diagnostics naming the exact failing, censored, and missing shards with numeric counts (e.g., `shard_target_corpus`, `shard_consumers_v785_v786`, `shard_consumers_v788_capstone_and_prefilter`, `shard_consumers_v789`, `historical_successor_v793`, `shard_consumers_v809_contract`, `shard_victris_serial`, and `historical_module_1`/`2`/`3`/`6`/`8`), which is sufficient to verify the headline null verdict even though the excerpt is truncated mid-array inside `node_completion_rows` before later fields listed in `field_principles` (`rows`, `validation_receipts`, `summary`, `verdict_class`).

## THE CHECK A READER CANNOT DO
none

## experiment_9552_v809_victris_alternating_prm.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The visible `claim_scope.allowed_claims` and `acceptance_gates` specify comparative claims that alternating IR-PRM+ outperforms simultaneous IR-RM and PGD (`alt_ir_prm_ev > sim_ir_rm_ev > pgd_baseline_ev`), satisfies OCEA/CompCRC risk budgets, reduces CRC threshold variance, and preserves 10-generation Conformal Elo ordering on `synthetic_tactical_fixture_not_arena_sim`, but the artifact's actual headline outcome is cut off by truncation.

## WHAT IS MISSING
The JSON payload is truncated mid-string inside `field_principles.site_rules_checks`, so every top-level key alphabetically after `field_principles` is missing from the artifact. Present fields examined include `MODEL_SPECS`, `acceptance_gates`, `adaptation_round_rows`, `archive_versions`, `arena_sim_installed`, `cfr_convergence_rows`, `claim_scope`, `code_config_hashes`, `conformal_shadow_summary`, `ensemble_calibration_rows`, `experiment_id`, and the partial `field_principles`. Because of truncation, the reader cannot inspect the top-level fields explicitly named in `field_principles` as part of the artifact, including `honest_verdict`, `gate_check_summary`, `scientific_effect_measured`, `heldout_summary`, `heldout_matches_played`, `required_checks_passed`, `per_unit_rows`, `rows`, `regime_comparison_rows`, `opponent_shift_rows`, and `replay_audit_rows` (nor any fields after `site_rules_checks`), and none of the comparative metrics named in `acceptance_gates` (`alt_ir_prm_ev`, `sim_ir_rm_ev`, `pgd_baseline_ev`, `ocea_episodic_cost`, `comp_crc_stage_risk_sum`, `rand_boot_crc_var`, `det_crc_var`) appear in the visible portion.

## THE CHECK A READER CANNOT DO
Because the artifact ends mid-`field_principles`, a reader cannot determine what verdict `honest_verdict` and `gate_check_summary` actually recorded (pass, null, or blocked with/without diagnostics) or whether the truncated `per_unit_rows`, `rows`, `regime_comparison_rows`, `opponent_shift_rows`, and `replay_audit_rows` fields contain per-unit data backing the comparative claims in `acceptance_gates` and `claim_scope`.

## experiment_9553_logit_runtime.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9553 was blocked at `conductor_pre_gate` (`honest_verdict`: `blocked_gate_check_failed`) because 1 of 2 evaluated upstream gates failed: `exp9551-forward-qualification.forward_validation_ready_score` observed `0` when `== 1` was expected, while `exp9549-contract.static_methods_ready_score` passed (`1 == 1`).

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9562_v809_capstone.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact is truncated mid-JSON before any top-level verdict or headline summary appears, leaving only partial sub-claims visible: `G1`–`G4` pass for the FoVer AUROC and `learning_contribution` reproducer, `activation_authorized` is `false`, and `arc_summary` reports `after_mismatches: 0` down from `before_mismatches: 22` across `completed: 124` units with `required_checks_passed: false`.

## WHAT IS MISSING
The entire remainder of the JSON document after the 21st entry of `arc_summary.rows` (cut off mid-array inside `before` after `"verifier_router_candidate_ranking_operator"`). Specifically, only top-level keys `G1`, `G2`, `G3`, `G4`, `MODEL_SPECS`, `acceptance_gates`, `activation_authorized`, and the beginning of `arc_summary` are present; missing are: (1) the remaining 104 of 124 rows in `arc_summary.rows` (only `unit_id` `"routing-000"` through `"routing-019"` are complete, leaving out the remaining 19 of 22 `before_mismatches` and all 72 `legacy_controls`), (2) any top-level `verdict`, `status`, `summary`, or `gate_check_summary` explaining why `activation_authorized` and `arc_summary.required_checks_passed` are `false`, and (3) any result sections or per-unit rows for the remaining domains listed in `acceptance_gates` (e.g., `CES`, `conformal`, `learning`, `victris`) or for the FoVer `condition_A` / `learning_contribution` comparison summarized in `G2.detail` (which only cites external `G1.source` `experiment_2850_fover_dual_condition_integrity_v4.json`).

## THE CHECK A READER CANNOT DO
Whether this artifact's overall verdict is blocked (with or without a diagnostic in `gate_check_summary`) or makes comparative claims backed by complete per-unit rows—including whether the 104 truncated rows of `arc_summary.rows` actually reconcile `arc_summary.equality_numerator: 124`, `before_mismatches: 22`, `after_mismatches: 0`, and `legacy_controls: 72`.
