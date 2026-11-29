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

## experiment_9521_v807_contract.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim is visible because the JSON artifact is truncated mid-object before any verdict, summary, or results fields appear.

## WHAT IS MISSING
The entire remainder of the JSON document after the truncation point inside `ca_ocrc_protocol_reference.proxy_delay_seeds` (which lists `proxy_delay_seed_count: 150` but cuts off mid-entry at `{ "qid"`). Because the top-level keys are alphabetically ordered, only `MODEL_SPECS`, `acceptance_gates`, `activation_authorized`, `ambiguity_masks_reference`, `archive_lag`, `attempted_count`, and the partial `ca_ocrc_protocol_reference` are present; all subsequent keys—such as any verdict/status field, `gate_check_summary` or blocker diagnostics, comparative metrics, or per-unit outcome rows—are missing due to truncation.

## THE CHECK A READER CANNOT DO
Whether this run actually made a comparative claim or ended in a blocked/gated state (beyond `activation_authorized: false`), and whether the omitted tail of the artifact contains per-unit outcome rows or a diagnostic field like `gate_check_summary` recording which check failed and what value it observed.

## experiment_9522_validation_closure.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9522 was blocked at `conductor_pre_gate` (`status: "blocked"`, `honest_verdict: "blocked_gate_check_failed"`) because both upstream gates on `exp9521-contract` (`contract_ready_score` and `replay_authority_ready_score`) returned `actual=0` instead of `expected=1`, as fully documented in `gate_check_summary`, `blocked_diagnostic_contract`, and `gates_evaluated`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9524_v807_victris_depth_limited_counter.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's `claim_scope.allowed_claims` and `acceptance_gates` state comparative claims for experiment 9524 on a synthetic tactical fixture—including strictly positive matrix-valued leaf counter-strategy gain over Nash-leaf CFR+ with zero Nash regression, GLCP with corrupted-feedback OCP maintaining >=0.80 coverage and lower calibration error than global ACI across 0%/10%/25% corruption, StratFormer/CPC/Safe-Subgame compliance with <=1e-12 matrix CFR+ parity and <5 ms tick latency, and 8-generation replay/Conformal Elo continuity—but the JSON is truncated before its actual verdict and primary result fields appear.

## WHAT IS MISSING
The artifact is cut off mid-string inside `field_principles.validation_receipts` (`"Bound by authenticated Exp9258, Exp9272, Exp9286, E"`), omitting every top-level field alphabetically after `field_principles`. Although `acceptance_gates`, `adaptation_round_rows`, `archive_versions`, `cfr_convergence_rows`, `claim_scope`, `conformal_shadow_summary`, `ensemble_calibration_rows`, and `field_principles` are present, the truncation removes the fields listed in `field_principles` that are needed to evaluate the claim: `honest_verdict`, `gate_check_summary`, `scientific_effect_measured`, `required_checks_passed`, `owned_statement_coverage`, `heldout_summary`, `per_unit_rows`, `regime_comparison_rows`, `opponent_shift_rows`, `replay_audit_rows`, `rows`, `tick_latency_rows`, and `validation_receipts`.

## THE CHECK A READER CANNOT DO
A reader cannot determine what verdict the experiment actually reached (pass, fail, or blocked—and if blocked, what failed) or verify whether per-unit rows in `per_unit_rows`, `regime_comparison_rows`, `opponent_shift_rows`, `replay_audit_rows`, and `rows` actually support the comparative gates (such as `matrix_leaf_ev > nash_leaf_ev` across regimes and GLCP achieving >=0.80 coverage with lower calibration error than global ACI at 0%, 10%, and 25% corruption).

## experiment_9534_v807_capstone.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Cannot be determined because the JSON artifact is truncated mid-array inside `arc_summary.rows`, cutting off before any top-level headline claim, verdict, or summary section appears (the visible prefix shows `G1`–`G4` passing for an external FoVer AUROC reproducer, `activation_authorized: false`, and `arc_summary` reporting 124/124 routing equality with `required_checks_passed: false`).

## WHAT IS MISSING
The entire remainder of the truncated JSON document after the 21st element of `arc_summary.rows` (cut off mid-list inside `before` right after `"energy_fitness_qd_generator_operator",`). Specifically missing: (1) all top-level keys alphabetically after `arc_summary`—such as the artifact's `verdict`, headline claim/summary, `gate_check_summary`, and result objects corresponding to the 15 gate definitions present in `acceptance_gates` (`CES`, `conformal`, `learning`, `static`, `victris`, etc.); (2) the remaining 104 per-unit rows of `arc_summary.rows` beyond the 20 complete rows (`routing-000` through `routing-019`) needed to verify `arc_summary.equality_numerator` (124), `arc_summary.denominator` (124), and `arc_summary.regression_result` (`before_mismatches: 22`, `after_mismatches: 0`); and (3) any diagnostic explaining why `activation_authorized` and `arc_summary.required_checks_passed` are `false`, as well as any per-unit rows underlying the aggregate AUROC / `learning_contribution` intervals cited in `G1`–`G4` (which only point to external `experiment_2850_fover_dual_condition_integrity_v4.json`).

## THE CHECK A READER CANNOT DO
What is this artifact's actual top-level verdict/headline claim—and, given `activation_authorized: false` and `arc_summary.required_checks_passed: false`, whether it records a blocking diagnostic or complete per-unit rows for all 124 `arc_summary` units and the other gates in `acceptance_gates`?

## experiment_9535_v808_contract.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim or final verdict is visible because the JSON artifact is truncated mid-array inside `ca_ocrc_protocol_reference.proxy_delay_seeds`, leaving only gate definitions, metadata, and partial protocol references.

## WHAT IS MISSING
The entire remainder of the alphabetically sorted JSON object after item 123 of 150 in `ca_ocrc_protocol_reference.proxy_delay_seeds` (the only top-level keys present are `MODEL_SPECS`, `acceptance_gates`, `activation_authorized`, `ambiguity_masks_reference`, `archive_lag`, `attempted_count`, and the truncated `ca_ocrc_protocol_reference`), so any top-level verdict/status, `gate_check_summary` or blocker diagnostic (e.g., explaining `activation_authorized: false`), comparative metrics, and per-unit outcome rows are missing.

## THE CHECK A READER CANNOT DO
Did the completed artifact report a comparative outcome (and include per-unit rows to verify it), report a blocked status (and record which check in `acceptance_gates` failed and what value it saw), or serve purely as a non-claiming protocol/scaffolding receipt?

## experiment_9536_validation_closure.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9536 was blocked at `conductor_pre_gate` (`honest_verdict`: `blocked_gate_check_failed`) because both upstream gates in `gates_evaluated` (`exp9535-contract.contract_ready_score` and `exp9535-contract.replay_authority_ready_score`) failed with `actual=0` against `expected=1`, as summarized in `gate_check_summary` and `blocked_diagnostic_contract`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9538_v808_victris_imperfect_recall_rm.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact defines comparative claims in `claim_scope.allowed_claims` and `acceptance_gates`—that Imperfect-Recall Regret Matching beats a first-order PGD baseline (`ir_rm_ev > pgd_baseline_ev`), Randomized/Bootstrapped CRC reduces threshold variance below deterministic CRC (`0 < rand_boot_crc_var < det_crc_var`), CompCRC stays within its additive stage-wise risk budget (`comp_crc_stage_risk_sum <= comp_crc_budget_alpha`), and GLCP/corrupted-OCP maintain >= 0.80 coverage with 9-generation replay/Conformal-Elo continuity—but the JSON is truncated before its actual verdict or comparative results appear.

## WHAT IS MISSING
The artifact is truncated mid-string inside `field_principles.verdict_class`, cutting off every top-level field alphabetically after `field_principles`. While `acceptance_gates`, `adaptation_round_rows`, `archive_versions`, `cfr_convergence_rows`, `claim_scope`, `conformal_shadow_summary`, `ensemble_calibration_rows`, and `field_principles` are present, none of those visible sections contain the actual verdict or the comparative measurements (`ir_rm_ev`, `pgd_baseline_ev`, `rand_boot_crc_var`, `det_crc_var`, `comp_crc_stage_risk_sum`, `comp_crc_budget_alpha`, or GLCP/corrupted-OCP coverage). Every verdict, gate, and row table indexed by `field_principles` is missing due to truncation: `gate_check_summary`, `honest_verdict`, `verdict_class`, `scientific_effect_measured`, `per_unit_rows`, `rows`, `regime_comparison_rows`, `opponent_shift_rows`, `replay_audit_rows`, `tick_latency_rows`, `heldout_summary`, and `required_checks_passed`.

## THE CHECK A READER CANNOT DO
A reader cannot even determine what verdict the experiment reached (pass, fail, or blocked—and if blocked, whether `gate_check_summary` recorded a diagnostic) or whether the cut-off `per_unit_rows`, `rows`, and `regime_comparison_rows` fields actually contain per-unit data supporting `ir_rm_ev > pgd_baseline_ev` and `0 < rand_boot_crc_var < det_crc_var` without outliers or degenerate controls.

## experiment_9548_v808_capstone.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact is truncated mid-JSON before any top-level headline claim or overall verdict appears, leaving only partial sub-claims that FoVer headline gates `G1`–`G4` passed (including `G2` asserting `condition_A` AUROC in `[0.9027, 0.9235]` and `learning_contribution` in `[0.0125, 0.0245]`), `activation_authorized` is `false`, and `arc_summary` achieved `124/124` operator-list equality with `before_mismatches` reduced from `22` to `0` while `required_checks_passed` is `false`.

## WHAT IS MISSING
The JSON payload is truncated mid-array inside `arc_summary.rows` on the 21st row (immediately after `"persistent_action_effect_memory_operator",` in `before`), so the entire remainder of the alphabetically sorted document is absent. Specifically missing:
- Any top-level headline, `verdict`, `status`, `summary`, or `gate_check_summary` fields that would appear alphabetically after `G1`, `G2`, `G3`, `G4`, `MODEL_SPECS`, `acceptance_gates`, `activation_authorized`, and `arc_summary`, making it impossible to know what the overall claim is or whether `activation_authorized: false` and `arc_summary.required_checks_passed: false` have a recorded blocker diagnostic later in the file.
- The remaining 104 of 124 per-unit rows in `arc_summary.rows` (only `routing-000` through `routing-019` are complete, covering 20 of the `52` `recognized_total`, 3 of the `22` `before_mismatches`, and 0 of the `72` `legacy_controls` reported in `arc_summary.regression_result`, `arc_summary.completed`, `arc_summary.denominator`, and `arc_summary.equality_numerator`).
- Actual pass/fail results, metrics, and per-unit rows for all 15 gates defined only as `condition`/`principle` text under `acceptance_gates` (`CES`, `ambiguity`, `compactness`, `conformal`, `contract`, `corpus`, `forwards`, `independence`, `learning`, `remediation`, `selective_deferral`, `spline_support`, `static`, `validation`, `victris`).
- Per-unit evaluation rows for the FoVer AUROC and `learning_contribution` CIs asserted in `G2` (which delegates to external artifact `experiment_2850_fover_dual_condition_integrity_v4.json` cited in `G1` and `G4`).

## THE CHECK A READER CANNOT DO
What is the artifact's actual top-level verdict, whether the 104 truncated rows of `arc_summary.rows` actually satisfy `equality_numerator: 124` and `after_mismatches: 0` across all 72 `legacy_controls` and remaining 19 `before_mismatches`, and whether a later `gate_check_summary` explains why `activation_authorized` and `arc_summary.required_checks_passed` are `false`?
