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
| CLAIM_SUPPORTED | 3 |
| NO_CLAIM | 5 |

## experiment_9566_v810_victris_constrained_rm.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
Without the `arena_sim` simulator installed, this run reports a complete null on held-out simulator evaluation (`complete_null_victris_v11_constrained_rm_qualified_no_arena_sim`) while qualifying the v11 constrained RM+ / IREG-PRM+ and online conformal/projection mechanisms against non-trivial baselines strictly on a deterministic synthetic tactical fixture.

## WHAT WOULD REFUTE IT
Two classes of observations in the artifact's own rows would refute the claim:
1. Against the honest-null simulator claim: `arena_sim_installed` being `true` with `heldout_matches_played > 0` while claiming no arena evaluation, or conversely claiming positive held-out generalization (`independent_generalization_score > 0`, non-null `win_rate` in `heldout_summary`, or a `complete_positive` verdict) when `arena_sim` is missing and `n == 0`.
2. Against the scoped synthetic-fixture qualification claims in `claim_scope.allowed_claims` and `acceptance_gates`: any regime or unit row where `rm_plus_kkt_residual >= vanilla_rm_kkt_residual`, `constrained_rm_ev <= vanilla_rm_ev`, `vanilla_rm_ev <= pgd_baseline_ev`, `ireg_prm_duality_gap >= vanilla_rm_duality_gap`, `nash_worst_case_regression > 0`, `np_ogd_ccv > np_ogd_ccv_budget`, `ocpq_query_rate > ocpq_query_budget`, `ocpq_empirical_coverage < 0.85`, `ocea_episodic_cost > ocea_cost_budget`, `comp_crc_stage_risk_sum > comp_crc_budget_alpha`, `rand_boot_crc_var >= det_crc_var` (or `<= 0`), `glcp_coverage < 0.80`, `corrupted_ocp_coverage < 0.80`, `max_tick_ms >= 5.0`, or `tamper_rejected` / `deterministic_match` is `false`. Note that real `arena_sim` gameplay performance against `ts-starter` or other opponents is untested because the simulator wheel is absent, which is why the headline verdict is a null rather than a positive arena claim.

## WAS THAT CHECKED
Yes, across the preconditions, held-out summary, and synthetic qualification tables:
1. Simulator absence and null generalization are checked in `preconditions_checked` (`arena_sim_simulator` unavailable, wheel missing), `heldout_matches_played` (`0`), `heldout_summary` (both `ts-starter` and `random` have `n: 0` and `win_rate: null`), `archive_versions` (`dev_win_rate: null`), `per_unit_rows` (`censor_reason: "arena_sim_wheel_missing"`, `condition: "synthetic_tactical_fixture_not_arena_sim"`), and `independent_generalization_score` (`0`).
2. Within the declared synthetic fixture scope, all comparative claims and budget/coverage/latency gates are checked in `regime_comparison_rows`, `per_unit_rows`, `cfr_convergence_rows`, `opponent_shift_rows`, and `replay_audit_rows` against real baselines (`vanilla_rm`, `pgd_baseline`, `det_crc_var`, `uncompensated_ocp`, `global_aci`, `heuristic_ema`, `fixed_prior`), with `verifier_is_oracle` false and no LLM/in-sample generalization claim (`MODEL_SPECS` is empty). Refutation was genuinely possible on the synthetic fixture: `uncompensated_ocp_coverage` fails the 0.80 threshold at `0.5` and `0.333333` under corruption while `corrupted_ocp_coverage` stays at `1.0`, `vanilla_rm_kkt_residual` degrades across `payoff_scale_shift` (`0.054268` to `0.064817`) while `rm_plus_kkt_residual` stays at `0.006751`, and `ocpq_query_rate` (`0.375`) sits close to `ocpq_query_budget` (`0.38`).
3. Caveat on visibility: the artifact view elides 6 of 9 `regime_comparison_rows`, 21 of 24 `per_unit_rows`, and 8 of 11 `archive_versions` and `replay_audit_rows` (so later generations `v4`–`v11` are not individually displayed, though `required_checks_passed` is `true` and all visible rows pass). Real `arena_sim` evaluation itself is missing, consistent with the `complete_null` verdict.

## EVIDENCE
- `honest_verdict`: `"complete_null_victris_v11_constrained_rm_qualified_no_arena_sim"`
- `arena_sim_installed`: `false`; `wheel_observed`: `"missing_file"`; `heldout_matches_played`: `0`; `independent_generalization_score`: `0`
- `exposure_scope`: `"synthetic_tactical_fixture_not_arena_sim"`; `"honest method qualification on synthetic_tactical_fixture_not_arena_sim with zero fabricated simulator matches"`
- `censor_reason`: `"arena_sim_wheel_missing"`; `heldout_summary` opponents `"ts-starter"` and `"random"` both have `n`: `0` and `win_rate`: `null`
- `regime_comparison_rows`: `rm_plus_kkt_residual` `0.006751` vs `vanilla_rm_kkt_residual` `0.054268`, `0.059542`, `0.064817`; `constrained_rm_ev` `1.415305`, `1.421305`, `1.427305` vs `vanilla_rm_ev` `1.388505` vs `pgd_baseline_ev` `1.272327`; `ireg_prm_duality_gap` `0.00472` vs `vanilla_rm_duality_gap` `0.013863`; `nash_worst_case_regression`: `0.0`
- Budget and variance gates: `np_ogd_ccv` `0.046003` vs `np_ogd_ccv_budget` `0.45` (`np_ogd_ccv_budget_met`: `true`); `ocpq_query_rate` `0.375` vs `ocpq_query_budget` `0.38` with `ocpq_empirical_coverage`: `1.0`; `ocea_episodic_cost` `0.65315` vs `ocea_cost_budget` `0.85`; `comp_crc_stage_risk_sum` `0.0037` vs `comp_crc_budget_alpha` `0.1`; `rand_boot_crc_var` `7.1e-05` and `7.2e-05` vs `det_crc_var` `0.001026`
- Coverage and calibration comparators: `corrupted_ocp_coverage` `0.875` and `1.0` vs `uncompensated_ocp_coverage` `0.875`, `0.5`, `0.333333`; `glcp_coverage` `0.875` and `1.0`; `glcp_calibration_error` `0.047698` vs `global_aci_calibration_error` `0.173035`
- Replay and latency gates: `max_tick_ms` up to `1.8635`, `within_5ms_target`: `true`, `tamper_rejected`: `true`, `deterministic_match`: `true`, `required_checks_passed`: `true`

## RECOMMENDATION
KEEP

## experiment_9576_v810_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
Because this artifact is an upstream-aggregation capstone and accounting receipt (reported in the pre-pass as `honest_verdict = "complete_blocked_declared_gate"` over `aggregation_from_upstream_artifacts`) that makes no comparative scientific performance claim, there is no scientific effect claim to refute. Its administrative blocked-gate accounting would only be refuted or overstated if the artifact claimed scientific activation, generalization, or method value despite unexecuted scientific predictions (`missing_frozen_scientific_predictions`, `missing_reference_and_scientific_predictions`), missing `arena_sim` simulator artifacts, failed Exp9564 union shards, or disqualified ARC controls—or if any omitted post-truncation field (the artifact JSON is truncated inside `corpus_scan_summary`) asserted a positive scientific verdict.

## WAS THAT CHECKED
Yes, at the gate-accounting level. Every comparative and scientific branch in the artifact is explicitly marked blocked, unmeasured, null, or disqualified with zero scientific answers attempted: `collection_partition` records `attempted_scientific_answers: 0` and `execution_only: true`; `ces_summary` records all three comparator rows (`mean_entropy`, `max_entropy`, `probability_length_error_probability`) as `unmeasured` with `passed: false` and `denominator: 0`; `ca_ocrc_summary` and `conformal_risk_summary` record every branch as `blocked` with `denominator: 0` and `primary_gate_rescue: false`; `arc_summary` records `verdict_class: "disqualified"`, `required_checks_passed: false`, `value_added: false`, and `win_reached: false`; `confirmed_branch_results` restricts the sole positive upstream item (`exp9563-contract`) to infrastructure contract/test-shard qualification while marking `exp9566-victris-constrained-rm` as `null` with failed `arena_sim` gate checks; and `continuation_decisions` explicitly records Exp9564's disqualification on 3 of 7 union shards, Exp9565's pre-gate refusal, and `collection` as `terminal_blocked`. No scientific evaluation on held-out or independent data was run (the artifact lacks executed scientific predictions and the `arena_sim` wheel), and none is claimed (`independent_generalization_score: 0`, `activation_authorized: false`).

## EVIDENCE
- `"MODEL_SPECS": []`
- `"activation_authorized": false`
- `"principle": "Frozen conditions establish accounting only; secondary evidence never rescues primary science"`
- `"exposure_scope": "Original exposed LPHB900/300 development panel"`
- `"independent_generalization_score": 0`
- `"attempted_scientific_answers": 0`
- `"execution_deficit_answers": 900`
- `"execution_only": true`
- `"primary_gate_rescue": false`
- `"complete_score": 0`
- `"secondary_signal_score": 0`
- `"status": "unmeasured"`
- `"censor_reason": "missing_reference_and_scientific_predictions"`
- `"status": "blocked"`
- `"censor_reason": "missing_frozen_scientific_predictions"`
- `"scope": "Offline deterministic method controls; no independent solve evidence"`
- `"verdict_class": "disqualified"`
- `"required_checks_passed": false`
- `"value_added": false`
- `"win_reached": false`
- `"honest_verdict": "complete_positive_v810_contract"`
- `"honest_verdict": "complete_null_victris_v11_constrained_rm_qualified_no_arena_sim"`
- `"disposition": "union_remediation_disqualified_on_3_of_7_union_shards_forward_qualification_pre_gate_blocked"`
- `"disposition": "terminal_blocked"`

## RECOMMENDATION
KEEP

## experiment_9577_v811_contract.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
There is no comparative or scientific headline claim to refute: this is an administrative infrastructure contract and receipt-binding artifact (`exp9577-contract`) that runs no models, evaluates no method against a baseline, explicitly disclaims scientific benefit or generalization, and reports a disqualified contract status (`honest_verdict = "complete_disqualified_v811_contract"`, `contract_ready_score = 0`). The only checkable administrative assertion is whether the contract was legitimately disqualified rather than passing, which would be refuted if all 41 consumer shards, all gate checks, cold replay, and owned coverage checks passed while the artifact still reported disqualification—or conversely if it authorized activation or publication despite failing gates.

## WAS THAT CHECKED
Not applicable for a comparative scientific claim, since none is made and no model execution or arm comparison occurred (`MODEL_SPECS` is empty, `current_llm_invocations` is 0, `verifier_is_oracle` is false, and all referenced protocols are frozen descriptive/shadow specifications). For the administrative disqualification itself, `contract_ready_score` (0), `activation_authorized` (false), `current_science_paper_ready` (false), and `external_publication_authorized` (false) are consistent with the pre-pass `honest_verdict` (`complete_disqualified_v811_contract`); however, the specific failing shard or gate row cannot be verified from this excerpt because 38 of 41 `consumer_shard_rows` are elided and the artifact is truncated before `gate_check_summary`, `owned_statement_coverage`, `replay_authority_ready_score`, and `required_checks_passed`.

## EVIDENCE
- `"track": "infrastructure"`
- `"inference_substrate_class": "no_model_load"`
- `"MODEL_SPECS": []`
- `"current_llm_invocations": 0`
- `"effective_independent_groups": 0`
- `"independent_generalization_score": 0`
- `"scope": "Administrative contract and original methods only; no measured human benefit or ARC solve. Cannot close GAP-ORACLE-DISTINCT or GAP-DETECTOR-AUROC-4208."`
- `"allowed_claims"`: `"administrative task binding"`, `"authenticated original human and method authority"`, `"frozen secondary label sensitivity protocol"`
- `"scientific_benefit"`: `"condition": "unmeasured; fixtures and historical receipts grant no independent benefit"`
- `"contract_ready_score": 0`
- `"activation_authorized": false`
- `"current_science_paper_ready": false`
- `"external_publication_authorized": false`
- `"current_qualification_credit": 0`

## RECOMMENDATION
KEEP

## experiment_9578_union_remediation.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a pre-gate receipt recording that Exp9578 was blocked before execution due to two failed upstream precondition gates on `exp9577-contract`; it makes no experimental or comparative claim about closing the Exp9564 residuals described in its title. The receipt's administrative record itself would only be refuted if `gates_evaluated` showed `actual == expected` or `passed: true` while still reporting `blocked_gate_check_failed`, or if the upstream artifact `experiment_9577_v811_contract.json` actually contained `contract_ready_score == 1` and `replay_authority_ready_score == 1`.

## WAS THAT CHECKED
Internal consistency of the gate receipt is present and verified in `gates_evaluated`: both checked fields (`contract_ready_score` and `replay_authority_ready_score`) record `expected: 1`, `actual: 0`, and `passed: false`, matching `gate_check_summary`, `blocked_diagnostic_contract`, and the top-level `failed_*` fields. Independent inspection of the upstream file `experiment_9577_v811_contract.json` is not included in this artifact (only its path and sha256 are logged), and no experimental arm, baseline, or outcome metric was evaluated because the run halted at `conductor_pre_gate`.

## EVIDENCE
- `"schema": "blocked_gate_check_v1"`
- `"duration_s": 0.0`
- `"status": "blocked"`
- `"honest_verdict": "blocked_gate_check_failed"`
- `"blocked_at_layer": "conductor_pre_gate"`
- `"gate_check_summary": "gate-unsat(final): 2 of 2 gate(s) failed; first failure: exp9577-contract.contract_ready_score (actual=0 == expected=1)"`
- `"artifact_field": "contract_ready_score"`
- `"artifact_field": "replay_authority_ready_score"`
- `"expected": 1`
- `"actual": 0`
- `"passed": false`

## RECOMMENDATION
KEEP

## experiment_9580_v811_victris_optimal_alt_regret.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
The Victris v12 optimal alternating regret run is disqualified (`complete_disqualified_victris_v12_optimal_alt_regret`, ready score `0`), having failed required validation checks and measured no arena scientific effect despite passing its deterministic synthetic qualification gates.

## WHAT WOULD REFUTE IT
The disqualification claim would be refuted if every required check listed in `validation_scope_manifest.required_check_names` had passed (`exit_code` 0 and `passed` true) and if the arena simulator precondition were satisfied with executed held-out arena matches demonstrating an actual scientific effect (rather than synthetic fixtures alone). Conversely, if the artifact had emitted a positive readiness or generalization verdict without `arena_sim` installed, without held-out matches, and with a failing `direct_consumers` test suite, that positive claim would be refuted; here, the artifact honestly disqualifies itself instead.

## WAS THAT CHECKED
Yes. In `validation_receipts`, all six checks listed in `validation_scope_manifest.required_check_names` were executed: five passed (`owned_tests`, `ruff_check`, `ruff_format`, `strict_mypy`, `spec_coverage`), and `direct_consumers` (`tests/python/test_victris_constrained_rm_9566.py`) ran to normal exit and failed with exit code 1 (`passed: false`), directly supporting `required_checks_passed: false` and the `disqualified` verdict. In `preconditions_checked.simulator`, the runner also checked for `arena_sim` and its wheel checksum and recorded both missing, matching `heldout_matches_played: 0`, `heldout_rows: []`, `scientific_effect_measured: false`, and `claim_scope`'s explicit disclosure that the passing `gate_check_summary` rows are synthetic surrogates rather than arena evaluations. Note that the artifact lacks the inline stdout failure trace of `direct_consumers` (referenced only by log path and SHA-256) and lacks an installed `arena_sim` environment to run held-out matches, which are themselves part of why the run is disqualified.

## EVIDENCE
- `"honest_verdict": "complete_disqualified_victris_v12_optimal_alt_regret"`
- `"verdict_class": "disqualified"`
- `"required_checks_passed": false`
- `"scientific_effect_measured": false`
- `"victris_v12_ready_score": 0`
- `"name": "direct_consumers"`, `"actual_exit": 1`, `"expected_exit": 0`, `"passed": false`, `"command": "/home/ianblenke/github.com/ianblenke/carnot/.venv/bin/python -m pytest -n 0 -o addopts= --no-cov -q tests/python/test_victris_constrained_rm_9566.py"`
- `"arena_sim_installed": false`, `"arena_sim_origin": "missing_module"`, `"wheel_observed": "missing_file"`, `"wheel_sha256_matched": false`
- `"heldout_matches_played": 0`, `"heldout_rows": []`
- `"evidence_scope": "synthetic_tactical_fixture_not_arena_sim"`
- `"claim_scope": "Deterministic synthetic method qualification; Elo is a fixture surrogate, finite horizons do not prove asymptotic rates; bounded convex losses are linear on a box. PCP coverage assumes exchangeability. ACR certifies surrogate reward, not arena safety."`
- `"verifier_is_oracle": false`

## RECOMMENDATION
KEEP

## experiment_9590_v811_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
Because this artifact is an administrative capstone aggregation and gate-block receipt (`honest_verdict = "complete_blocked_declared_gate"` per the mechanical pre-pass) making no comparative or scientific performance claim, there is no scientific headline claim to falsify. What would refute its accounting record is evidence that the reported upstream gate disqualification (`exp9577-contract` 3300s deadline failure) did not occur, that scientific predictions were actually generated and contradicted the reported blocked status, or that any upstream readiness receipt (`*_ready_score = 1` or `G1`–`G4`) was promoted to authorize activation or assert primary scientific gain. Note also that the provided JSON excerpt is truncated mid-`cost_summary`, so fields occurring alphabetically after `cost_summary` are absent from the excerpt and rely on the mechanical pre-pass notes.

## WAS THAT CHECKED
Yes, at the accounting and gate-status level, and no scientific evaluation was executed. Across every comparative and scientific branch in the artifact, execution was blocked at declared upstream gates rather than run: `collection_partition` records zero attempted scientific answers out of 900; `ca_ocrc_summary` and `conformal_risk_summary` mark every branch blocked with `denominator: 0`; `ces_summary` marks all three comparator contrasts (`mean_entropy`, `max_entropy`, `probability_length_error_probability`) unmeasured with `denominator: 0` and `secondary_signal_score: 0`; `arc_summary` reports `verifier_is_oracle: false`, `value_added: false`, `win_reached: false`, and `verdict_class: "disqualified"`; `claim_scope` sets `independent_generalization_score: 0` and restricts `allowed_claims` to administrative outcomes, historical records, and unmeasured/blocked branches; and every entry in `acceptance_gates` states that frozen conditions establish accounting only and never rescue primary science.

## EVIDENCE
- `"MODEL_SPECS": []`
- `"activation_authorized": false`
- `"confirmed_branch_results": []`
- `"attempted_scientific_answers": 0`
- `"execution_deficit_answers": 900`
- `"execution_only": true`
- `"independent_generalization_score": 0`
- `"principle": "Frozen conditions establish accounting only; secondary evidence never rescues primary science"`
- `"status": "blocked"`
- `"censor_reason": "missing_frozen_scientific_predictions"`
- `"status": "unmeasured"`
- `"secondary_signal_score": 0`
- `"verdict_class": "disqualified"`
- `"required_checks_passed": false`
- `"value_added": false`
- `"scope": "Offline deterministic method controls; no independent solve evidence"`
- `"disposition": "terminal_blocked"`
- `"evidence": "All three scientific shards and runtime primaries are absent"`
- `"physical_probe_performed": false`

## RECOMMENDATION
KEEP

## experiment_9622_v814_victris_coupled_conformal_shield.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
The artifact claims an honest null on empirical scientific effect (`complete_null_victris_v15_coupled_conformal_shield`, `scientific_effect_measured: false`) because `arena_sim` is absent and zero held-out matches or LLM calls were run, while claiming only that deterministic synthetic conformal qualification and clean-environment engineering, coverage, and sub-5ms latency gates passed (`victris_v15_ready_score: 1`).

## WHAT WOULD REFUTE IT
The scoped qualification and honest-null claim would be refuted by any of the following in the artifact's own data: (1) any required validation subprocess (`owned_tests`, `direct_consumers`, `ruff_check`, `ruff_format`, `strict_mypy`, `spec_coverage`) exiting non-zero or timing out; (2) leaked coverage environment variables remaining during clean-environment consumer execution (as occurred in `exp9580_recorded`); (3) owned statement coverage falling below 100% on the owned files; (4) measured tick latency exceeding the 5ms target in `clean_env_regression` or `tick_latency_rows`; (5) any row in the deterministic synthetic qualification tables reporting `passed: false`; or (6) claiming a positive scientific verdict or real-arena Elo gain despite missing `arena_sim` and zero held-out matches. Note that real-world empirical superiority over a serious rival baseline (e.g., static risk thresholding or standard uncoupled ACI on held-out `arena_sim` matches) is absent from this artifact, which would refute a positive scientific claim if one had been made, but does not refute this honest null.

## WAS THAT CHECKED
Yes, for every element of the scoped null and qualification claim: `preconditions_checked.simulator` verified that `arena_sim` and its wheel are absent (`arena_sim_installed: false`, `wheel_observed: "missing_file"`), and the artifact accordingly recorded `heldout_matches_played: 0`, `heldout_rows: []`, `current_llm_invocations: 0`, `scientific_effect_measured: false`, and `verdict_class: "null"` rather than overclaiming `complete_positive`. All six engineering gates were executed and logged in `validation_receipts` (all `exit_code: 0`, `passed: true`, `timed_out: false`); `clean_env_regression` verified `scrubbed_vars_remaining: []` and `max_tick_ms: 2.251722` (`within_5ms_target: true`); `owned_statement_coverage` verified `100.0` percent with `missing: []` across both owned files (the unexecuted rows listed belong to non-owned `v755_branch_runner.py`); and all synthetic qualification row tables reported `passed: true` with Elo rows explicitly scoped as `synthetic_tactical_fixture_not_arena_sim`. Held-out `arena_sim` matches against serious rival shielding baselines were not run because the simulator is uninstalled, and the artifact explicitly withholds any scientific effect claim because of that.

## EVIDENCE
- `honest_verdict`: `"complete_null_victris_v15_coupled_conformal_shield"`
- `verdict_class`: `"null"`
- `scientific_effect_measured`: `false`
- `claim_scope`: `"Deterministic synthetic conformal self-learning qualification; Elo is a fixture surrogate when arena_sim is absent; zero fabricated matches and zero LLM loads."`
- `arena_sim_installed`: `false`
- `wheel_observed`: `"missing_file"`
- `heldout_matches_played`: `0`
- `heldout_rows`: `[]`
- `current_llm_invocations`: `0`
- `inference_substrate_class`: `"no_model_load"`
- `evidence_scope`: `"synthetic_tactical_fixture_not_arena_sim"`
- `verifier_is_oracle`: `false`
- `victris_v15_ready_score`: `1`
- `required_checks_passed`: `true`
- `clean_env_direct_consumers_passed`: `true`
- `clean_env_regression`: `max_tick_ms`: `2.251722`, `passed`: `true`, `scrubbed_vars_remaining`: `[]`, `within_5ms_target`: `true`
- `owned_statement_coverage`: `complete`: `true`, `percent`: `100.0`, `missing`: `[]`
- `validation_receipts`: `"owned_tests"`, `"direct_consumers"`, `"ruff_check"`, `"ruff_format"`, `"strict_mypy"`, `"spec_coverage"`, `exit_code`: `0`, `passed`: `true`, `timed_out`: `false`
- `exp9580_recorded`: `disqualification_cause`: `"direct_consumers_inherited_coverage_env_vars"`, `victris_v12_ready_score`: `0`
- `sample_size_budget`: `attempted`: `6`, `completed`: `6`, `failed`: `0`

## RECOMMENDATION
KEEP

## experiment_9632_v814_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
Because this artifact is a milestone capstone aggregation and accounting receipt (with pre-pass verdict `complete_blocked_declared_gate` and no comparative scientific claim), its status would be contradicted if it asserted a positive scientific verdict, authorized activation, reported positive held-out generalization, or claimed comparative improvements over baselines despite zero attempted scientific answers and skipped upstream gates—or if any referenced upstream receipt in the artifact contradicted its recorded blocked, null, or disqualified disposition. Note also that the provided JSON excerpt is truncated mid-key inside `corpus_scan_summary.evidence`, so the artifact lacks the trailing keys beyond that point in this view.

## WAS THAT CHECKED
Yes, across all visible sections and the mechanical pre-pass notes. The artifact explicitly records that no scientific predictions were executed (`collection_partition`), sets `activation_authorized` to `false` and `independent_generalization_score` to `0`, marks every scientific/comparative branch in `ca_ocrc_summary`, `conformal_risk_summary`, and `ces_summary` as `blocked` or `unmeasured` with `denominator: 0`, explicitly disqualifies the historical `arc_summary` control (`required_checks_passed: false`, `value_added: false`, `win_reached: false`), records only null/readiness upstream receipts (`Exp9622`, `Exp9244`, `Exp9270`), and bounds every gate in `acceptance_gates` and `claim_scope` to administrative accounting only. The truncated tail of the JSON after `corpus_scan_summary.evidence` was not present in the provided text to inspect directly, though its headline verdict and substrate were supplied by the mechanical pre-pass.

## EVIDENCE
- `"MODEL_SPECS": []`
- `"activation_authorized": false`
- `"independent_generalization_score": 0`
- `"exposure_scope": "Original exposed LPHB900/300 development panel"`
- `"principle": "Frozen conditions establish accounting only; secondary evidence never rescues primary science"`
- `"attempted_scientific_answers": 0`
- `"execution_deficit_answers": 900`
- `"execution_only": true`
- `"complete_score": 0`
- `"secondary_signal_score": 0`
- `"status": "unmeasured"`
- `"censor_reason": "missing_reference_and_scientific_predictions"`
- `"status": "blocked"`
- `"censor_reason": "missing_frozen_scientific_predictions"`
- `"primary_gate_rescue": false`
- `"disposition": "terminal_blocked"`
- `"verdict_class": "disqualified"`
- `"required_checks_passed": false`
- `"value_added": false`
- `"win_reached": false`
- `"scope": "Offline deterministic method controls; no independent solve evidence"`
- `"honest_verdict": "complete_null_victris_v15_coupled_conformal_shield"`
- `"verdict_class": "null"`
- `"unmeasured human science, secondary CES, descriptive ambiguity/deferral/spline-support/conformal/CRC-feasibility/SCoRE/CA-OCRC/partial-verification/stability-plasticity/rare-error branches, and blocked Victris simulator matches"`

## RECOMMENDATION
KEEP
