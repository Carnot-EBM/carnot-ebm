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

## experiment_9566_v810_victris_constrained_rm.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Based on `claim_scope.allowed_claims` and `acceptance_gates`, the experiment's scoped claims are that Constrained RM+ paired with Scale-Invariant IREG-PRM+ beats vanilla RM and a PGD baseline on KKT residual and expected value with zero worst-case Nash regression, while NP-OGD, OCPQ, Randomized/Bootstrapped CRC, GLCP/corrupted-OCP, and 11-generation Bradley-Terry/Conformal Elo checks meet their bounds on `synthetic_tactical_fixture_not_arena_sim`—though the artifact's actual headline outcome (`honest_verdict`) is cut off by truncation.

## WHAT IS MISSING
The artifact JSON is truncated mid-string inside `field_principles.regime_comparison_rows` (`"...sub-5ms GC-guarded tick laten"`), before `field_principles` even closes. While `acceptance_gates`, `adaptation_round_rows`, `archive_versions`, `cfr_convergence_rows`, `claim_scope`, `conformal_shadow_summary`, and `ensemble_calibration_rows` are present, none of the top-level fields alphabetically after `field_principles` appear in the text—specifically `honest_verdict`, `gate_check_summary`, `heldout_matches_played`, `heldout_summary`, `opponent_shift_rows`, `owned_statement_coverage`, `per_unit_rows`, `preconditions_checked`, `regime_comparison_rows`, and any subsequent keys. Because `per_unit_rows`, `regime_comparison_rows`, `opponent_shift_rows`, `gate_check_summary`, and `honest_verdict` are referenced in `field_principles` as keys of the full artifact but truncated away, it is impossible to tell whether the full artifact is blocked, whether a diagnostic was recorded, or whether per-unit comparative metrics were logged.

## THE CHECK A READER CANNOT DO
Whether the run actually passed or was blocked in `honest_verdict` / `gate_check_summary`, and whether `per_unit_rows` and `regime_comparison_rows` contain per-seed/per-regime comparisons of `rm_plus_kkt_residual` vs `vanilla_rm_kkt_residual`, `constrained_rm_ev` vs `vanilla_rm_ev` and `pgd_baseline_ev`, `rand_boot_crc_var` vs `det_crc_var`, and `np_ogd_ccv` / `ocpq_query_rate` rather than only aggregates or empty tables.

## experiment_9576_v810_capstone.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact is truncated before any top-level verdict or headline claim appears, though the visible prefix asserts passing FoVer reproduction gates (`G1`–`G4`, `condition_A` AUROC `0.9131` in `[0.9027, 0.9235]` and `learning_contribution` in `[0.0125, 0.0245]`), `activation_authorized: false`, and an ARC routing regression drop from `before_mismatches: 22` to `after_mismatches: 0` across `124` units with `required_checks_passed: false`.

## WHAT IS MISSING
The JSON is truncated mid-token (`"llm_propo`) inside `arc_summary.rows` at the 21st entry (immediately after `unit_id: "routing-019"`), cutting off:
1. The remaining 104 per-unit rows of `arc_summary.rows` needed to check `arc_summary.completed` (`124`), `arc_summary.denominator` (`124`), `arc_summary.equality_numerator` (`124`), and `arc_summary.regression_result` (`before_mismatches: 22`, `after_mismatches: 0`, `legacy_controls: 72`, `recognized_total: 52`).
2. Every top-level key alphabetically after `arc_summary` (only `G1`, `G2`, `G3`, `G4`, `MODEL_SPECS`, `acceptance_gates`, `activation_authorized`, and the start of `arc_summary` are present), so there is no top-level `verdict`, no headline claim field, no `gate_check_summary` or failure diagnostic explaining `activation_authorized: false` and `arc_summary.required_checks_passed: false`, and no evaluation results or per-unit rows for the 15 gates defined in `acceptance_gates` (`CES`, `ambiguity`, `compactness`, `conformal`, `contract`, `corpus`, `forwards`, `independence`, `learning`, `remediation`, `selective_deferral`, `spline_support`, `static`, `validation`, `victris`).
3. Per-unit rows or scores backing the aggregate AUROC and `learning_contribution` intervals summarized in `G1`, `G2`, and `G4` (which only cite the external file `experiment_2850_fover_dual_condition_integrity_v4.json`).

## THE CHECK A READER CANNOT DO
Whether the artifact's unseen top-level verdict declares a pass, an honest null, or a blocked gate (with or without a diagnostic in `gate_check_summary`), and whether the 104 truncated rows of `arc_summary.rows` actually match `after_mismatches: 0` and `before_mismatches: 22` across all 124 units.

## experiment_9577_v811_contract.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim is visible because the JSON artifact is truncated mid-object inside `ca_ocrc_protocol_reference.proxy_delay_seeds` before any verdict, gate outcome, or results section appears.

## WHAT IS MISSING
The artifact contains only the first seven alphabetically ordered top-level keys (`MODEL_SPECS`, `acceptance_gates`, `activation_authorized`, `ambiguity_masks_reference`, `archive_lag`, `attempted_count`, and an incomplete `ca_ocrc_protocol_reference`), breaking off inside `proxy_delay_seeds` (at `"qid": "hotpotqa_s00382"`, `"sibling": "mistral-7b"`, `"stream_id": "stream_08"`, after `"track_c5_d3": false,`, short of the declared `proxy_delay_seed_count` of 150). Because the file is truncated there, all top-level fields alphabetically after `ca_ocrc_protocol_reference` are missing—including any overall verdict/status field, `gate_check_summary` or blocker diagnostics, evaluation metrics, comparative claims, and per-unit outcome rows.

## THE CHECK A READER CANNOT DO
Did the 14 attempted items (`attempted_count`: 14, with `activation_authorized`: false) result in a comparative claim (with or without per-unit rows), a blocked status (with or without a failing-check diagnostic in `gate_check_summary`), or a non-comparative scaffolding receipt?

## experiment_9578_union_remediation.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Exp9578 was blocked at the `conductor_pre_gate` layer because both upstream gates on `exp9577-contract` (`contract_ready_score` and `replay_authority_ready_score`) observed `0` instead of the expected `1`, as documented in `gate_check_summary`, `blocked_diagnostic_contract`, and `gates_evaluated`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9580_v811_victris_optimal_alt_regret.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
No headline claim or verdict is present because the JSON artifact is truncated mid-entry inside `conformal_elo_rows`, leaving only `claim_scope` (describing a synthetic qualification covering alternating regret, bounded convex losses, surrogate Elo, PCP coverage, and ACR routing) and partial tables.

## WHAT IS MISSING
The artifact contains alphabetically ordered keys `MODEL_SPECS`, `acr_routing_rows`, `alternating_regret_rows`, `archive_versions` (listing `v1_exp9258` through `v12_exp9580`), `arena_sim_installed`, `bounded_convex_rows`, `claim_scope`, `code_config_hashes`, and a truncated `conformal_elo_rows` that cuts off mid-array at `"conformal_elo_interval": [` on the 11th entry (`"bradley_terry_rating": 1526.003`, immediately after `"version_id": "v10_exp9552"`). While `acr_routing_rows`, `alternating_regret_rows`, and `bounded_convex_rows` do include per-unit rows, everything after the truncation point is missing:
- The rest of `conformal_elo_rows` (the remainder of the 11th entry and the entire `v12_exp9580` entry), plus any per-match or pairwise game rows backing `"games_played": 264`.
- Any PCP coverage metrics or per-unit rows referenced by `claim_scope` ("PCP coverage assumes exchangeability").
- Any top-level verdict, headline claim, summary, or `gate_check_summary` fields that would normally appear alphabetically after `conformal_elo_rows`.

## THE CHECK A READER CANNOT DO
What headline verdict or comparative/gate claim did this experiment actually make for `v12_exp9580` (pass, Elo/PCP improvement, or blocked), and do the truncated sections after `conformal_elo_rows` provide the missing `v12_exp9580` rating, per-unit Elo/PCP rows, or `gate_check_summary` diagnostic needed to verify it?

## experiment_9590_v811_capstone.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's top-level headline claim and verdict are unreadable because the JSON is truncated mid-string inside `arc_summary.rows`, though the visible prefix records passing FoVer reproduction gates (`G1`–`G4`), `activation_authorized: false`, and an ARC routing regression summary (`before_mismatches: 22` to `after_mismatches: 0` across 124 units, with `arc_summary.required_checks_passed: false`).

## WHAT IS MISSING
The artifact is cut off mid-value inside the 21st item of `arc_summary.rows` (`"programmatic_expert_trust_weigh`), so the file is incomplete:
- Because the top-level keys present are alphabetically ordered (`G1`, `G2`, `G3`, `G4`, `MODEL_SPECS`, `acceptance_gates`, `activation_authorized`, `arc_summary`), every top-level key after `arc_summary` is missing—including any `verdict`, `status`, `headline`, `summary`, `gate_check_summary`, and any result or per-unit tables for the 15 gates defined in `acceptance_gates` (`CES`, `ambiguity`, `compactness`, `conformal`, `contract`, `corpus`, `forwards`, `independence`, `learning`, `remediation`, `selective_deferral`, `spline_support`, `static`, `validation`, `victris`).
- Within `arc_summary.rows`, only 20 complete rows (`routing-000` through `routing-019`, containing only 3 of the 22 `before_mismatch: true` cases) appear before truncation, leaving the remaining 104 of the 124 units reported in `arc_summary.completed` / `arc_summary.denominator` (`124`) and `arc_summary.regression_result` (`legacy_controls: 72`, `recognized_total: 52`) missing.
- For the FoVer comparative intervals cited in `G2` (`condition_A (production) AUROC in [0.9027, 0.9235]` and `learning_contribution in [0.0125, 0.0245]`), only pointers to `experiment_2850_fover_dual_condition_integrity_v4.json` (`G1`, `G4`) and a CI run URL (`G2`) appear in the visible prefix, with no FoVer per-unit rows visible.

## THE CHECK A READER CANNOT DO
What is the artifact's actual top-level verdict (including whether a `gate_check_summary` explains `activation_authorized: false` and `arc_summary.required_checks_passed: false`), and do the missing 104 rows of `arc_summary.rows` plus the truncated post-`arc_summary` sections substantiate the 22-to-0 mismatch reduction and any comparative claims made for the 15 `acceptance_gates`?

## experiment_9622_v814_victris_coupled_conformal_shield.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
The artifact reports an honest null (`honest_verdict: "complete_null_victris_v15_coupled_conformal_shield"`, `scientific_effect_measured: false`) in which all 16 deterministic synthetic qualification checks in `gate_check_summary` passed (`required_checks_passed: true`) with explicit per-unit/per-step/per-version rows (`per_unit_rows`, `coupled_shield_rows`, `two_sided_ces_rows`, `caelum_epistemic_rows`, `carm_risk_mask_rows`, `trace_eviction_rows`, `stability_threshold_rows`, `smoothed_small_set_rows`, `false_abstention_rows`, `ca_ocrc_delayed_rows`, `universal_delayed_oco_rows`, `blackwell_aci_rows`, `semi_bandit_ocp_rows`, `conformal_regret_rows`, `tick_latency_rows`, and `conformal_elo_rows`) and an explicit disclosure in `claim_scope` and `preconditions_checked.simulator` that `arena_sim` is absent and no real heldout matches were played.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9632_v814_capstone.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's overall headline claim cannot be identified because the JSON is truncated mid-token inside `arc_summary.rows`, though the visible prefix asserts passing Phase-1 ship gates (`G1`–`G4`, including FoVer AUROC in `[0.9027, 0.9235]` and `learning_contribution` in `[0.0125, 0.0245]`), `activation_authorized: false`, and an ARC routing regression result (`before_mismatches: 22` reduced to `after_mismatches: 0` with `equality_numerator: 124` out of `denominator: 124` and `required_checks_passed: false`).

## WHAT IS MISSING
Because the alphabetically sorted JSON cuts off abruptly at `"energy_` inside the 21st entry of `arc_summary.rows`, the reader is missing:
- All top-level fields alphabetically after `arc_summary` (only `G1`, `G2`, `G3`, `G4`, `MODEL_SPECS`, `acceptance_gates`, `activation_authorized`, and the start of `arc_summary` are present), including any overall verdict/headline claim field, any `gate_check_summary` or blocking diagnostic explaining why `activation_authorized` is `false` and `arc_summary.required_checks_passed` is `false`, and any outcomes or per-unit rows for the 15 gate specifications listed in `acceptance_gates`.
- The remaining 104 entries of `arc_summary.rows` (only 20 complete rows, `routing-000` through `routing-019`, and one truncated row are visible out of `arc_summary.denominator: 124`, covering only 3 of the claimed `arc_summary.regression_result.before_mismatches: 22`).
- Any per-unit rows or scores underlying the FoVer AUROC and `learning_contribution` claims in `G1`/`G2` (which only cite external file `experiment_2850_fover_dual_condition_integrity_v4.json` and a GitHub Actions run URL).

## THE CHECK A READER CANNOT DO
What is this artifact's actual headline verdict and blocking diagnostic (if blocked) in the truncated keys after `arc_summary`, and do the missing 104 rows of `arc_summary.rows` and any omitted per-unit tables actually verify the claimed 124/124 equality, 22-to-0 mismatch reduction, and gate results?
