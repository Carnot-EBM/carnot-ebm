# Experiment claim-refutation audit

One question per artifact: what would REFUTE the headline claim, and was that
checked? Fabrication is out of scope (adversarial_verify covers it); this audit
targets claims that are true by construction, circular, in-sample, baseline-weak,
or contradicted by their own rows.

This audit never edits an artifact and never blocks anything. It surfaces; the
operator decides. Verdicts downgraded to CANNOT_DETERMINE by the audit-integrity
guard rest on evidence the reviewer could not have read -- do NOT act on them.

| verdict | count |
|---|---|
| CLAIM_SUPPORTED | 2 |
| NO_CLAIM | 6 |

## experiment_9552_v809_victris_alternating_prm.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
Without the external Arena simulator installed, Victris v10 (`experiment_9552`) records an honest null on held-out simulator generalization (`independent_generalization_score = 0`, `heldout_matches_played = 0`) while qualifying its alternating scale-invariant predictive regret matching+, conformal budget/variance controls, and 10-generation replay continuity on the offline synthetic tactical fixture (`synthetic_tactical_fixture_not_arena_sim`).

## WHAT WOULD REFUTE IT
Either of the following in the artifact's own rows would refute the claim: (1) claiming positive held-out generalization, non-zero arena match wins, or uncensored simulator outcomes despite `arena_sim_installed = false` and `censor_reason = "arena_sim_wheel_missing"`; or (2) on the synthetic tactical fixture rows, any regime failing `alt_ir_prm_ev > sim_ir_rm_ev > pgd_baseline_ev`, showing higher regret or duality gap than simultaneous IR-RM, exhibiting `nash_worst_case_regression > 0`, violating `ocea_episodic_cost <= ocea_cost_budget` or `comp_crc_stage_risk_sum <= comp_crc_budget_alpha`, failing `0 < rand_boot_crc_var < det_crc_var`, dropping `glcp_coverage` or `corrupted_ocp_coverage` below `0.80`, exceeding 5.0 ms tick latency, or failing replay determinism, tamper rejection, or 100% owned statement coverage. Live simulator performance against `ts-starter` and `random` cannot be established because the `arena_sim` wheel is missing, and 6 of 9 `regime_comparison_rows`, 21 of 24 `per_unit_rows`, and 7 of 10 `archive_versions`/`replay_audit_rows` are elided in the provided excerpt.

## WAS THAT CHECKED
Yes, across the artifact's precondition checks, held-out summary, and synthetic fixture rows. Preconditions verified `arena_sim_simulator` is absent (`arena_sim_installed = false`, `wheel_observed = "missing_file"`), and the artifact faithfully propagates that censoring to a null verdict (`complete_null_..._no_arena_sim`), `heldout_matches_played = 0`, `independent_generalization_score = 0`, `win_rate = null` in `heldout_summary`, and `dev_win_rate = null` in `archive_versions` rather than fabricating matches or treating synthetic rows as held-out generalization. On the synthetic fixture itself, refutation was genuinely possible against non-trivial algorithmic comparators (`sim_ir_rm`, `pgd_baseline`, `det_crc_var`, `uncompensated_ocp_coverage`, `fixed_prior_regret`)—evidenced by `uncompensated_ocp_coverage` actually failing the 0.80 floor under corruption (`0.5` at 10% and `0.333333` at 25%) and `matrix_leaf_ev` (`1.41234`) remaining above `alt_ir_prm_ev` (no ceiling saturation)—and all visible rows in `regime_comparison_rows`, `per_unit_rows`, `cfr_convergence_rows`, `opponent_shift_rows`, `replay_audit_rows`, and `owned_statement_coverage` satisfy the stated gates (`required_checks_passed = true`, `verifier_is_oracle = false`). The artifact lacks live `arena_sim` evaluation against external opponents (properly reflected by the null verdict), and the elided subset of rows cannot be individually inspected from this truncated JSON alone.

## EVIDENCE
- `"honest_verdict": "complete_null_victris_v10_alternating_prm_qualified_no_arena_sim"`
- `"arena_sim_installed": false`, `"available": false`, `"wheel_observed": "missing_file"`
- `"heldout_matches_played": 0`, `"independent_generalization_score": 0`, `"n": 0`, `"win_rate": null`
- `"exposure_scope": "synthetic_tactical_fixture_not_arena_sim"`, `"censor_reason": "arena_sim_wheel_missing"`
- `"honest method qualification on synthetic_tactical_fixture_not_arena_sim with zero fabricated simulator matches"`
- `"alt_ir_prm_ev": 1.395608`, `"sim_ir_rm_ev": 1.371108`, `"pgd_baseline_ev": 1.259596`, `"alt_ir_prm_regret": 0.010472`, `"sim_ir_rm_regret": 0.041285`, `"alt_ir_prm_duality_gap": 0.005664`, `"sim_ir_rm_duality_gap": 0.0134`, `"nash_worst_case_regression": 0.0`
- `"ocea_episodic_cost": 0.65315`, `"ocea_cost_budget": 0.85`, `"ocea_budget_met": true`, `"comp_crc_stage_risk_sum": 0.0037`, `"comp_crc_budget_alpha": 0.1`, `"comp_crc_budget_met": true`
- `"rand_boot_crc_var": 6.5e-05`, `"det_crc_var": 0.001026`, `"glcp_coverage": 0.875`, `"corrupted_ocp_coverage": 1.0`, `"uncompensated_ocp_coverage": 0.333333`
- `"adaptive_mixture_regret": 0.192524`, `"fixed_prior_regret": 0.24`
- `"within_5ms_target": true`, `"deterministic_match": true`, `"tamper_rejected": true`, `"percent": 100.0`, `"required_checks_passed": true`

## RECOMMENDATION
KEEP

## experiment_9553_logit_runtime.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
There is no experimental or comparative claim to refute because this is a pre-gate diagnostic receipt recording that the experiment was never executed. The receipt's own blocked status would only be refuted if the evaluated gates had all passed (e.g., `forward_validation_ready_score` observing `1` instead of `0` with `passed: true` on every entry in `gates_evaluated`) while still reporting a blocked gate failure.

## WAS THAT CHECKED
Yes, at the level of receipt consistency: `gates_evaluated` lists both upstream gates and shows 1 failure (`exp9551-forward-qualification` with `actual` `0` against `expected` `1`, `passed` `false`) and 1 pass (`exp9549-contract` with `actual` `1` against `expected` `1`, `passed` `true`), matching `gate_check_summary`, `blocked_reason`, `status`, and `honest_verdict`. No model forward pass or shard-budget measurement was run (`duration_s` is `0.0` and execution stopped at `conductor_pre_gate`).

## EVIDENCE
- `schema`: `"blocked_gate_check_v1"`
- `status`: `"blocked"`
- `honest_verdict`: `"blocked_gate_check_failed"`
- `blocked_at_layer`: `"conductor_pre_gate"`
- `duration_s`: `0.0`
- `gate_check_summary`: `"gate-unsat(final): 1 of 2 gate(s) failed; first failure: exp9551-forward-qualification.forward_validation_ready_score (actual=0 == expected=1)"`
- `gates_evaluated`: `upstream` `"exp9551-forward-qualification"`, `artifact_field` `"forward_validation_ready_score"`, `op` `"=="`, `expected` `1`, `actual` `0`, `passed` `false`
- `gates_evaluated`: `upstream` `"exp9549-contract"`, `artifact_field` `"static_methods_ready_score"`, `op` `"=="`, `expected` `1`, `actual` `1`, `passed` `true`

## RECOMMENDATION
KEEP

## experiment_9562_v809_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
Because this artifact is an aggregation and accounting receipt (`complete_blocked_declared_gate`) rather than a comparative experiment, there is no comparative scientific or method-value claim to refute. Its honest blocked-receipt status would be contradicted only if the artifact asserted authorized activation, positive generalization, or a scientific/comparator win despite having zero executed scientific predictions, missing simulator dependencies (`arena_sim`), and disqualified offline ARC controls—or if any comparative scientific branch actually produced measured rows contradicting a blocked/unmeasured status.

## WAS THAT CHECKED
Yes, across the artifact's gating, scope, and branch summaries (and confirmed by the mechanical pre-pass: `honest_verdict = "complete_blocked_declared_gate"`, `verifier_is_oracle = false`, `inference_substrate = "aggregation_from_upstream_artifacts"`). The artifact explicitly blocks activation, sets independent generalization to zero, records zero attempted scientific answers, marks all CES/CA-OCRC/conformal branches as `unmeasured` or `blocked` with `denominator: 0` and `primary_gate_rescue: false`, marks the offline ARC deterministic routing rows as `disqualified` with `value_added: false` and `required_checks_passed: false`, and records Victris v10 as null due to a missing `arena_sim` wheel. The only `"positive"` upstream branch (`exp9549-contract`) is explicitly scoped to `"infrastructure"` contract/test-shard qualification, and every acceptance gate specifies that frozen conditions establish accounting only and never rescue primary science. The artifact lacks executed scientific predictions, held-out evaluation runs, and live comparator outcomes (which is the declared reason it is blocked), and keys alphabetically after `conformal_risk_summary` are truncated in the provided excerpt and covered only via the pre-pass notes.

## EVIDENCE
- `"MODEL_SPECS": []`
- `"activation_authorized": false`
- `"independent_generalization_score": 0`
- `"exposure_scope": "Original exposed LPHB900/300 development panel"`
- `"attempted_scientific_answers": 0`
- `"execution_deficit_answers": 900`
- `"execution_only": true`
- `"principle": "Frozen conditions establish accounting only; secondary evidence never rescues primary science"`
- `"unmeasured human science, secondary CES, descriptive ambiguity/deferral/spline-support/conformal/CRC-feasibility/SCoRE/CA-OCRC/partial-verification/stability-plasticity/rare-error branches, and blocked Victris simulator matches"`
- `"status": "unmeasured"`
- `"censor_reason": "missing_reference_and_scientific_predictions"`
- `"status": "blocked"`
- `"censor_reason": "missing_frozen_scientific_predictions"`
- `"primary_gate_rescue": false`
- `"scope": "Offline deterministic method controls; no independent solve evidence"`
- `"verdict_class": "disqualified"`
- `"required_checks_passed": false`
- `"value_added": false`
- `"honest_verdict": "complete_positive_v809_contract"`
- `"track": "infrastructure"`
- `"honest_verdict": "complete_null_victris_v10_alternating_prm_qualified_no_arena_sim"`

## RECOMMENDATION
KEEP

## experiment_9563_v810_contract.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is an administrative infrastructure contract and receipt artifact, not an empirical or comparative evaluation, so there is no comparative scientific claim to refute. For its purely operational readiness receipt (`complete_positive_v810_contract` / `contract_ready_score` = 1), refutation would consist of any of the 37 consumer test shards failing (`passed: false` or nonzero `exit_code`), owned statement coverage falling below 100% or using exclusions, any mismatch across the 14 ordered V810 task objects, a failed cold replay, or primary JSON/sidecar authentication failing the <10 MB compactness gate.

## WAS THAT CHECKED
No comparative method evaluation was run or claimed (no models loaded, zero LLM invocations, zero independent groups, scientific benefit explicitly marked unmeasured, and no publication or activation authorized). Operational contract failure was genuinely possible and actually occurred on prior milestones (`exp9535-contract`, `exp9521-contract`, and `exp9507-contract` all disqualified on coverage or consumer shard failures). In this excerpt, task completion counts (14 attempted, 14 completed, 0 failed), `contract_ready_score = 1`, and the first 3 of 37 `consumer_shard_rows` (`passed: true`, `exit_code: 0`) are shown; the remaining 34 `consumer_shard_rows`, the six hashed sidecar files, and trailing top-level summary fields (`gate_check_summary`, `owned_statement_coverage`, `replay_authority_ready_score`, `required_checks_passed`, `validation_receipts`) are elided or truncated from the provided text.

## EVIDENCE
- `"track": "infrastructure"`
- `"inference_substrate_class": "no_model_load"`
- `"MODEL_SPECS": []`
- `"current_llm_invocations": 0`
- `"effective_independent_groups": 0`
- `"independent_generalization_score": 0`
- `"activation_authorized": false`
- `"current_science_paper_ready": false`
- `"external_publication_authorized": false`
- `"exposure_scope": "exposed_development"`
- `"allowed_claims"`: `"administrative task binding"`, `"authenticated original human and method authority"`, `"frozen secondary label sensitivity protocol"`
- `"scope": "Administrative contract and original methods only; no measured human benefit or ARC solve. Cannot close GAP-ORACLE-DISTINCT or GAP-DETECTOR-AUROC-4208."`
- `"condition": "unmeasured; fixtures and historical receipts grant no independent benefit"`
- `"contract_ready_score": "Exact task equality is independent of scientific availability."`
- `"sample_size_budget": "Administrative slots and repeated siblings provide zero independent scientific groups."`
- `"contract_ready_score": 1`, `"attempted_count": 14`, `"completed_count": 14`, `"failed_count": 0`
- `"verdict": "complete_disqualified_v808_contract"`, `"verdict": "complete_disqualified_v807_contract"`, `"verdict": "complete_disqualified_v806_contract"`

## RECOMMENDATION
KEEP

## experiment_9564_v810_union_remediation.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a validation-infrastructure remediation and receipt artifact making no comparative, model, or scientific generalization claim (`MODEL_SPECS` is empty, `inference_substrate_class` is `no_model_load`, `effective_independent_groups` is 0, and `claim_scope.scope` explicitly limits the run to validation infrastructure remediation only). Treated strictly as an operational gate receipt, its terminal status is disqualified (`complete_disqualified_v810_union_remediation`, `union_remediation_ready_score` = 0, `required_checks_passed` = false); that disqualification would be refuted only if all four conjunctive acceptance gates, all 7 targeted shards, and all 14 validation checks had actually passed. Conversely, any downstream reading that treats `four_union_defect_controls` (`passed` = true) or the `rows` entries (`union_defect_closed` = 1.0) as full closure of defects 1–3 would be refuted by the failing target shards and `defect_remediation_rows` (`passed` = false for defects 1–3, with `after_failures` = 1 on defect 1). The artifact lacks comparative rival arms or held-out evaluation benchmarks because none are in scope, and the sidecar logs detailing why `historical_module_2` and `shard_consumers_v809_contract_b` failed despite `exit_code` = 0 and `failed` = 0 are referenced externally rather than inlined.

## WAS THAT CHECKED
Yes, at the operational gate level. The conjunctive `acceptance_gates` checked upstream preconditions, defect controls, targeted remediated shards (`remediated_shard_rows`), and owned/modified validation checks (`validation_receipts`). Refutation of remediation readiness genuinely occurred and was honored: 3 of 7 shards (`shard_consumers_v788_capstone_and_prefilter`, `historical_module_2`, `shard_consumers_v809_contract_b`) and 3 of 14 validation checks failed, causing `remediated_shards` and `owned_validation_and_coverage` to fail and setting `honest_verdict` to `complete_disqualified_v810_union_remediation`, `verdict_class` to `disqualified`, `union_remediation_ready_score` to 0, and `required_checks_passed` to false. Because no scientific or comparative claim is made, no rival-arm comparison or generalization check is present or required. Note one minor internal labeling tension: `rows` and `per_unit_rows` score defects 1–3 as `union_defect_closed` = 1.0 (reflecting unit-level `negative_control_observed` and `remediated_passed` controls) while `defect_remediation_rows` marks `passed` = false on those same three defects due to their failing target shards; however, this does not inflate the top-level disqualified verdict.

## EVIDENCE
- `claim_scope`: `"Validation infrastructure remediation only; no model load, LLM generation, or independent scientific generalization claim."`
- `MODEL_SPECS`: `[]`
- `inference_substrate`: `"cpu_deterministic_validation_remediation"`
- `inference_substrate_class`: `"no_model_load"`
- `current_llm_invocations`: `0`
- `effective_independent_groups`: `0`
- `independent_generalization_score`: `0`
- `honest_verdict`: `"complete_disqualified_v810_union_remediation"`
- `verdict_class`: `"disqualified"`
- `union_remediation_ready_score`: `0`
- `required_checks_passed`: `false`
- `acceptance_gates` -> `remediated_shards` -> `passed`: `false`; `owned_validation_and_coverage` -> `passed`: `false`; `four_union_defect_controls` -> `passed`: `true`
- `remediated_shard_rows`: `passed_count` `4`, `shard_count` `7`; failed shards `shard_consumers_v788_capstone_and_prefilter` (`exit_code` `1`, `failed` `1`, `passed` `false`), `historical_module_2` (`exit_code` `0`, `failed` `0`, `passed` `false`), `shard_consumers_v809_contract_b` (`exit_code` `0`, `failed` `0`, `passed` `false`)
- `validation_receipts`: `passed_count` `11`, `check_count` `14`
- `sample_size_budget`: `intended` `11`, `attempted` `11`, `completed` `8`, `failed` `3`, `censored` `0`
- `defect_remediation_rows`: `defect_1_non_owning_cov_rcfile_leak` (`after_failures` `1`, `negative_control_observed` `true`, `remediated_passed` `true`, `passed` `false`), `defect_2_two_worker_pool_starvation` (`passed` `false`, `remediated_passed` `true`), `defect_3_monolithic_contract_shard_timeout` (`passed` `false`, `remediated_passed` `true`), `defect_4_target_corpus_scan_throughput` (`passed` `true`, `remediated_passed` `true`)
- `rows`: `arm` `"v810_union_defect_closure"`, `condition` `"negative_control_and_remediated_fix"`, `metric` `"union_defect_closed"`, `absolute_metric` `1.0`

## RECOMMENDATION
KEEP

## experiment_9565_forward_qualification.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
There is no experimental or comparative claim to refute: this is a pre-execution scaffolding receipt recording that Experiment 9565 was blocked before running. The operational record itself would only be contradicted if the evaluated gate in `gates_evaluated` had actually satisfied its predicate (`actual` equal to `expected`, `passed` true) while still reporting a blocked status, or if the artifact claimed experimental results from the V810 validation union despite failing its pre-gate check.

## WAS THAT CHECKED
Yes, for the gate-receipt consistency check: `gates_evaluated` logs the single evaluated upstream predicate (`exp9564-union-remediation`, `union_remediation_ready_score`, `actual` 0 vs `expected` 1, `passed` false), which matches `blocked_diagnostic_contract`, `gate_check_summary`, `status`, and `honest_verdict`. No experimental, baseline, or held-out evaluation was performed because execution halted at `conductor_pre_gate` with `duration_s` equal to 0.0.

## EVIDENCE
- `"schema": "blocked_gate_check_v1"`
- `"status": "blocked"`
- `"duration_s": 0.0`
- `"honest_verdict": "blocked_gate_check_failed"`
- `"blocked_at_layer": "conductor_pre_gate"`
- `"gate_check_summary": "gate-unsat(final): 1 of 1 gate(s) failed; first failure: exp9564-union-remediation.union_remediation_ready_score (actual=0 == expected=1)"`
- `"actual": 0`
- `"expected": 1`
- `"passed": false`

## RECOMMENDATION
KEEP

## experiment_9566_v810_victris_constrained_rm.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
The artifact records an honest null on real simulator generalization (`complete_null_victris_v11_constrained_rm_qualified_no_arena_sim`, zero held-out matches) while claiming that the Victris v11 Constrained RM+ / IREG-PRM+ / NP-OGD / OCPQ / randomized-CRC / GLCP / corrupted-OCP stack passes its offline method-qualification inequalities, budget bounds, replay audits, and latency targets on `synthetic_tactical_fixture_not_arena_sim`.

## WHAT WOULD REFUTE IT
Two concrete classes of observations would falsify the claim:
1. For the honest-null scope: observing a positive generalization verdict or nonzero generalization/held-out score despite `arena_sim` being absent, or finding `arena_sim` actually installed and run with losing match results hidden.
2. For the offline synthetic-fixture qualification: observing in the rows any failure against the non-trivial baselines or quantitative gates — specifically `rm_plus_kkt_residual >= vanilla_rm_kkt_residual`, `constrained_rm_ev <= vanilla_rm_ev`, `vanilla_rm_ev <= pgd_baseline_ev`, `ireg_prm_duality_gap >= vanilla_rm_duality_gap`, `nash_worst_case_regression > 0`, `np_ogd_ccv > np_ogd_ccv_budget`, `ocpq_query_rate > ocpq_query_budget`, `ocpq_empirical_coverage < 0.85`, `ocea_episodic_cost > ocea_cost_budget`, `comp_crc_stage_risk_sum > comp_crc_budget_alpha`, `rand_boot_crc_var <= 0` or `rand_boot_crc_var >= det_crc_var`, `glcp_coverage < 0.80`, `corrupted_ocp_coverage < 0.80`, `adaptive_mixture_regret >= fixed_prior_regret`, `max_tick_ms >= 5.0`, `deterministic_match` or `tamper_rejected` false, or owned statement coverage below 100%.

Note that the artifact lacks real `arena_sim` held-out matches (`arena_sim-0.83.0.whl` is missing), so transfer from the synthetic fixture to real simulator gameplay is not tested; however, the headline verdict explicitly encodes this absence as a `complete_null` rather than claiming real-simulator generalization.

## WAS THAT CHECKED
Yes, across all five review dimensions:
1. Precondition and held-out checks (`preconditions_checked`, `heldout_summary`, `archive_versions`, `per_unit_rows`) verified the missing `arena_sim` wheel and recorded zero held-out matches, `null` win rates, `independent_generalization_score: 0`, and a `complete_null` verdict token rather than an overstated positive verdict.
2. Offline comparative and budget gates were checked in `regime_comparison_rows`, `per_unit_rows`, `cfr_convergence_rows`, `opponent_shift_rows`, `adaptation_round_rows`, `replay_audit_rows`, and `owned_statement_coverage` against genuine algorithmic baselines (vanilla RM, PGD, unrandomized deterministic CRC, uncompensated OCP, global ACI, heuristic EMA, and fixed prior) rather than trivial sanity-check arms, with `verifier_is_oracle` false and no circularity or comparator ties on the claimed metrics (the only tie is `corrupted_ocp_coverage` matching `uncompensated_ocp_coverage` at zero corruption, before separating cleanly under 10% and 25% corruption).
3. As a scope note on visibility, this truncated view elides some trailing rows of `regime_comparison_rows`, `per_unit_rows`, `replay_audit_rows`, `archive_versions`, and `rows`, and real `arena_sim` match play could not be checked because the simulator wheel is absent; within all visible rows and summary gates (`required_checks_passed`), no refutation occurs.

## EVIDENCE
- Honest-null and exposure-scope fields: `honest_verdict` is `"complete_null_victris_v11_constrained_rm_qualified_no_arena_sim"`, `arena_sim_installed` is `false`, `wheel_observed` is `"missing_file"`, `heldout_matches_played` is `0`, `independent_generalization_score` is `0`, `exposure_scope` is `"synthetic_tactical_fixture_not_arena_sim"`, and `per_unit_rows` tag `censor_reason` as `"arena_sim_wheel_missing"`.
- Held-out summary rows: `opponent` `"ts-starter"` and `"random"` both record `n` `0` and `win_rate` `null`.
- Optimizer and duality-gap comparisons (`regime_comparison_rows` and `per_unit_rows`): `rm_plus_kkt_residual` `0.006751` vs `vanilla_rm_kkt_residual` `0.054268`, `0.059542`, `0.064817`; `constrained_rm_ev` `1.415305`, `1.421305`, `1.427305` vs `vanilla_rm_ev` `1.388505` vs `pgd_baseline_ev` `1.272327`; `ireg_prm_duality_gap` `0.00472` vs `vanilla_rm_duality_gap` `0.013863`; `nash_worst_case_regression` `0.0`.
- Online constraint, query, and risk budgets: `np_ogd_ccv` `0.046003` vs `np_ogd_ccv_budget` `0.45` (`np_ogd_ccv_budget_met` `true`); `ocpq_query_rate` `0.375` vs `ocpq_query_budget` `0.38` (`ocpq_query_budget_met` `true`) with `ocpq_empirical_coverage` `1.0`; `ocea_episodic_cost` `0.65315` vs `ocea_cost_budget` `0.85` (`ocea_budget_met` `true`); `comp_crc_stage_risk_sum` `0.0037` vs `comp_crc_budget_alpha` `0.1` (`comp_crc_budget_met` `true`).
- Conformal variance, corruption, and shift comparisons: `rand_boot_crc_var` `7.1e-05`, `7.2e-05` vs `det_crc_var` `0.001026`; `corrupted_ocp_coverage` `0.875`, `1.0` vs `uncompensated_ocp_coverage` `0.875`, `0.5`, `0.333333`; `glcp_coverage` `0.875`, `1.0` and `glcp_calibration_error` `0.047698` vs `global_aci_calibration_error` `0.173035`; `adaptive_mixture_regret` `0.192524`, `0.226831`, `0.233679` vs `fixed_prior_regret` `0.24`.
- Replay, latency, and coverage gates: `deterministic_match` `true`, `tamper_rejected` `true`, `within_5ms_target` `true`, `required_checks_passed` `true`, and `owned_statement_coverage` with `complete` `true` and `percent` `100.0`.

## RECOMMENDATION
KEEP

## experiment_9576_v810_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is an upstream-aggregation accounting receipt (`honest_verdict = "complete_blocked_declared_gate"`), not a comparative scientific claim. Its accounting posture would be refuted if the artifact claimed scientific improvement, authorized activation, reported non-zero generalization on the exposed panel, used method-readiness/infrastructure checks to rescue blocked primary gates, or silently turned missing scientific predictions into positive or zero-loss measurements. Because the artifact lacks frozen scientific predictions, runtime primaries, CES reference files, and the `arena_sim` wheel, no empirical method-vs-baseline comparison was run at all.

## WAS THAT CHECKED
Yes, across the visible top-level sections (`activation_authorized`, `MODEL_SPECS`, `acceptance_gates`, `claim_scope`, `collection_partition`, `ces_summary`, `conformal_risk_summary`, `ca_ocrc_summary`, `arc_summary`, `confirmed_branch_results`, and `continuation_decisions`), corroborated by the mechanical pre-pass notes (`honest_verdict = "complete_blocked_declared_gate"`, `verifier_is_oracle = false`, `inference_substrate = "aggregation_from_upstream_artifacts"`). Every scientific and comparative branch is explicitly reported as blocked or unmeasured with zero denominator; `arc_summary` explicitly reports `value_added: false` and `verdict_class: "disqualified"`; `exp9566` honestly reports missing `arena_sim`; and the lone upstream positive (`exp9563-contract`) is scoped strictly to infrastructure test-shard and coverage accounting without authorizing activation or rescuing primary gates. (Keys alphabetically after `corpus_scan_summary` are truncated in the provided excerpt, so the top-level `honest_verdict` field itself is confirmed via the mechanical pre-pass.)

## EVIDENCE
- `"MODEL_SPECS": []`
- `"activation_authorized": false`
- `"principle": "Frozen conditions establish accounting only; secondary evidence never rescues primary science"`
- `"exposure_scope": "Original exposed LPHB900/300 development panel"`
- `"independent_generalization_score": 0`
- `"unmeasured human science, secondary CES, descriptive ambiguity/deferral/spline-support/conformal/CRC-feasibility/SCoRE/CA-OCRC/partial-verification/stability-plasticity/rare-error branches, and blocked Victris simulator matches"`
- `"attempted_scientific_answers": 0`
- `"execution_deficit_answers": 900`
- `"execution_only": true`
- `"complete_score": 0`
- `"secondary_signal_score": 0`
- `"reference_status": "missing_file"`
- `"status": "unmeasured"`
- `"status": "blocked"`
- `"censor_reason": "missing_frozen_scientific_predictions"`
- `"primary_gate_rescue": false`
- `"verdict_class": "disqualified"`
- `"required_checks_passed": false`
- `"value_added": false`
- `"scope": "Offline deterministic method controls; no independent solve evidence"`
- `"honest_verdict": "complete_null_victris_v11_constrained_rm_qualified_no_arena_sim"`
- `"observed": "missing_file"`
- `"disposition": "union_remediation_disqualified_on_3_of_7_union_shards_forward_qualification_pre_gate_blocked"`
- `"disposition": "terminal_blocked"`
- `"evidence": "All three scientific shards and runtime primaries are absent"`

## RECOMMENDATION
KEEP
