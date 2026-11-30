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

## experiment_9564_v810_union_remediation.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Experiment 9564 (`honest_verdict`: `complete_disqualified_v810_union_remediation`) reports that the four Exp9551 union defect controls and upstream preconditions passed while `owned_validation_and_coverage` and `remediated_shards` failed (8 of 11 completed, 3 failed), disqualifying v810 union remediation readiness.

## WHAT IS MISSING
The JSON artifact is truncated mid-value inside `owned_statement_coverage.files[0].statements` (cutting off after `2002, 20`), so every alphabetically subsequent field declared in `field_principles` is absent from the provided text: specifically `verdict_class`, `union_remediation_ready_score`, `required_checks_passed`, `remediated_shard_rows`, `validation_receipts`, `rows`, `per_unit_rows`, and the rest of `owned_statement_coverage` (including other owned/modified files and their `missing` statement counts). Because `gate_check_summary` (18 entries, all `passed: true`) only covers upstream and host preconditions, `acceptance_gates` only gives boolean `passed: false` for `owned_validation_and_coverage` and `remediated_shards`, and `defect_remediation_rows` only gives 4 defect-level summaries (three with `passed: false` and `defect_1_non_owning_cov_rcfile_leak` with `after_failures: 1`, yet `remediated_passed: true` and `acceptance_gates.four_union_defect_controls.passed: true`), a reader cannot determine whether the untruncated artifact actually included per-unit/per-shard rows and failure diagnostics or omitted them.

## THE CHECK A READER CANNOT DO
Which 3 of the 11 attempted units failed to cause `acceptance_gates.owned_validation_and_coverage` and `acceptance_gates.remediated_shards` to be `false`, what exit codes or missing coverage lines they observed, and whether the full artifact recorded those per-shard `remediated_shard_rows`, `validation_receipts`, `per_unit_rows`, and `verdict_class` values at all?

## experiment_9565_forward_qualification.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9565 was blocked at `conductor_pre_gate` (`honest_verdict`: `blocked_gate_check_failed`) because the upstream gate `exp9564-union-remediation.union_remediation_ready_score` observed `0` instead of the expected `1`, as recorded in `gate_check_summary`, `gates_evaluated`, and `blocked_diagnostic_contract` alongside `failed_evidence_path` and `failed_evidence_sha256`.

## WHAT IS MISSING
nothing

## THE CHECK A READER CANNOT DO
none

## experiment_9566_v810_victris_constrained_rm.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's `acceptance_gates` and `claim_scope.allowed_claims` define comparative claims that Constrained RM+ with Scale-Invariant IREG-PRM+ outperforms vanilla RM and PGD on KKT residual and expected value while satisfying NP-OGD, OCPQ, Randomized/Bootstrapped CRC, GLCP/corrupted-OCP, and 11-generation Conformal Elo gates, but the JSON is truncated mid-object before its actual headline verdict is reported.

## WHAT IS MISSING
The artifact is truncated mid-string inside `field_principles["regime_comparison_rows"]`, cutting off every top-level field alphabetically after `field_principles`. Although `acceptance_gates`, `adaptation_round_rows`, `archive_versions`, `cfr_convergence_rows`, `claim_scope`, `conformal_shadow_summary`, `ensemble_calibration_rows`, and `field_principles` are present, none of them contain the experiment's verdict or the metrics needed to evaluate the gates in `acceptance_gates` (`rm_plus_kkt_residual`, `vanilla_rm_kkt_residual`, `constrained_rm_ev`, `vanilla_rm_ev`, `pgd_baseline_ev`, `np_ogd_ccv`, `ocpq_query_rate`, `ocpq_empirical_coverage`, `rand_boot_crc_var`, `det_crc_var`). Specifically missing due to truncation are the top-level fields named in `field_principles`: `honest_verdict`, `gate_check_summary`, `heldout_summary`, `per_unit_rows`, `opponent_shift_rows`, `regime_comparison_rows`, `preconditions_checked`, and any remaining top-level result fields after `"r"`.

## THE CHECK A READER CANNOT DO
Did this run actually report passing or blocked gates in `honest_verdict` and `gate_check_summary`, and do the truncated `per_unit_rows`, `regime_comparison_rows`, and `opponent_shift_rows` fields contain per-unit evidence (or blocker diagnostics) rather than aggregate-only numbers?

## experiment_9576_v810_capstone.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's top-level headline claim and verdict cannot be determined because the JSON is truncated mid-file inside `arc_summary.rows`, though the visible prefix reports `G1`–`G4` passing (citing FoVer `condition_A` AUROC in `[0.9027, 0.9235]` and `learning_contribution` in `[0.0125, 0.0245]`), `activation_authorized: false`, `arc_summary.required_checks_passed: false`, and an ARC routing regression of `124/124` equality (`before_mismatches: 22` reduced to `after_mismatches: 0`).

## WHAT IS MISSING
The artifact is truncated mid-string (`"llm_propo`) inside the 21st entry of `arc_summary.rows`, cutting off both the rest of that table and every top-level key alphabetically after `arc_summary`. Present top-level keys are only `G1`, `G2`, `G3`, `G4`, `MODEL_SPECS`, `acceptance_gates`, `activation_authorized`, and the incomplete `arc_summary` (which contains `completed`, `denominator`, `equality_numerator`, `regression_result`, `required_checks_passed`, `live_path_observed`, `consumer_reachability`, and 20 complete entries `routing-000` through `routing-019` of `arc_summary.rows`). Because of this truncation, a reader is missing:
- Any top-level `verdict`, `status`, or headline summary field establishing what the artifact as a whole claims.
- Any `gate_check_summary` or blocking-reason field explaining why `activation_authorized` is `false` and `arc_summary.required_checks_passed` is `false`.
- The remaining 104 per-unit rows of `arc_summary.rows` (out of `arc_summary.denominator: 124`, including 19 of the 22 `regression_result.before_mismatches` and all 72 `regression_result.legacy_controls`).
- Any per-unit rows or result sections for the FoVer AUROC / `learning_contribution` figures quoted in `G2` or the 15 policy blocks listed under `acceptance_gates`.

## THE CHECK A READER CANNOT DO
Because the file cuts off inside `arc_summary.rows` before the remaining 104 rows and all post-`arc_summary` keys appear, can a reader verify what this artifact's actual headline verdict is, whether `gate_check_summary` explains `activation_authorized: false`, or whether the truncated 104 ARC rows genuinely achieve `after_mismatches: 0` across all 22 `before_mismatches` and 72 `legacy_controls`?

## experiment_9577_v811_contract.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
Cannot be determined because the JSON artifact is truncated mid-object inside `ca_ocrc_protocol_reference.proxy_delay_seeds` before any verdict, status, or headline claim appears.

## WHAT IS MISSING
The entire remainder of the alphabetically sorted JSON after `ca_ocrc_protocol_reference` is missing—including any top-level verdict, run status, `gate_check_summary` (or gate pass/fail outcomes), comparative metrics, and per-unit evaluation rows—as well as the rest of `ca_ocrc_protocol_reference.proxy_delay_seeds` (which declares `proxy_delay_seed_count: 150` but cuts off abruptly mid-entry in `stream_08` right after `"track_c5_d3": false,`). The only top-level fields present in the visible text are `MODEL_SPECS` (`[]`), `acceptance_gates` (gate definitions/principles only, not outcomes), `activation_authorized` (`false`), `ambiguity_masks_reference`, `archive_lag`, `attempted_count` (`14`), and the truncated `ca_ocrc_protocol_reference`.

## THE CHECK A READER CANNOT DO
Did this run report a comparative claim (with or without per-unit rows), a blocked verdict (with or without a diagnostic explaining why `activation_authorized` is `false`), or a non-comparative receipt in the truncated portion of the artifact?

## experiment_9578_union_remediation.json

**CHECKABLE**

## VERDICT
CHECKABLE

## WHAT THE CLAIM IS
Experiment 9578 was blocked at the `conductor_pre_gate` layer before execution because both required `exp9577-contract` gates (`contract_ready_score` and `replay_authority_ready_score`) failed with observed value `0` against expected value `1`.

## WHAT IS MISSING
nothing (all diagnostic fields needed to check the block are present: `status`, `honest_verdict`, `blocked_at_layer`, `blocked_reason`, `gate_check_summary`, `blocked_diagnostic_contract`, `failed_upstream`, `failed_field`, `failed_operator`, `failed_expected`, `failed_observed`, `failed_evidence_path`, `failed_evidence_sha256`, and the per-gate array `gates_evaluated`).

## THE CHECK A READER CANNOT DO
none

## experiment_9580_v811_victris_optimal_alt_regret.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact's headline claim cannot be read because the alphabetically sorted JSON is truncated mid-array inside `conformal_elo_rows` before any verdict, summary, or gate-result fields appear, leaving only `claim_scope` describing a deterministic synthetic method qualification covering alternating regret, bounded convex losses, fixture Elo, PCP coverage, and ACR.

## WHAT IS MISSING
The artifact contains `MODEL_SPECS`, `acr_routing_rows`, `alternating_regret_rows`, `archive_versions`, `arena_sim_installed`, `bounded_convex_rows`, `claim_scope`, `code_config_hashes`, and the first ten entries of `conformal_elo_rows`, then cuts off inside the eleventh `conformal_elo_rows` entry right after `"conformal_elo_interval": [`. Missing fields are: the rest of the eleventh `conformal_elo_rows` row (`conformal_elo_interval`, `evidence_scope`, `games_played`, `version_id`), the entire twelfth `conformal_elo_rows` row for `v12_exp9580` (listed in `archive_versions`), and every top-level key alphabetically after `conformal_elo_rows`—including the verdict/status/headline claim field, `gate_check_summary` (or equivalent gate/blocker diagnostic), and any PCP coverage rows or summary fields referenced by `claim_scope` ("PCP coverage assumes exchangeability").

## THE CHECK A READER CANNOT DO
What headline verdict or gate outcome did this experiment claim (e.g., whether `v12_exp9580` beat earlier versions in `conformal_elo_rows`, whether PCP coverage passed, or whether a gate blocked the run), and is that unobserved claim backed by per-unit rows or a concrete blocker diagnostic?

## experiment_9590_v811_capstone.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## WHAT THE CLAIM IS
The artifact is truncated mid-JSON inside `arc_summary.rows`, so its overall headline claim and verdict cannot be determined—only partial sub-claims are visible (`G1`–`G4` reporting `pass: true` on FoVer AUROC `[0.9027, 0.9235]` and `learning_contribution` `[0.0125, 0.0245]`, `activation_authorized: false`, and `arc_summary.regression_result` claiming `before_mismatches: 22` reduced to `after_mismatches: 0` across `denominator: 124` while `required_checks_passed: false`).

## WHAT IS MISSING
Because the JSON is sorted alphabetically and cut off mid-string inside the 21st element of `arc_summary.rows` (`"programmatic_expert_trust_weigh`), everything after `arc_summary` is missing: any top-level verdict, status, headline summary, `gate_check_summary`, and actual pass/fail results or per-unit rows for the 15 gate specs defined in `acceptance_gates` (`CES`, `ambiguity`, `compactness`, `conformal`, `contract`, `corpus`, `forwards`, `independence`, `learning`, `remediation`, `selective_deferral`, `spline_support`, `static`, `validation`, `victris`). Within the visible keys (`G1`, `G2`, `G3`, `G4`, `MODEL_SPECS`, `acceptance_gates`, `activation_authorized`, `arc_summary`), 104 of the 124 per-unit entries in `arc_summary.rows` (everything after `routing-019`) are cut off, and no per-unit data is present for the FoVer `G1`/`G2` metrics (which only reference external `experiment_2850_fover_dual_condition_integrity_v4.json`).

## THE CHECK A READER CANNOT DO
A reader cannot verify what this artifact's final verdict and headline claim actually are, whether the unprinted 104 rows of `arc_summary.rows` really yield `equality_numerator: 124` and `before_mismatches: 22` / `after_mismatches: 0`, or whether `activation_authorized: false` and `arc_summary.required_checks_passed: false` correspond to a blocked verdict with a diagnostic in a truncated `gate_check_summary` field.
