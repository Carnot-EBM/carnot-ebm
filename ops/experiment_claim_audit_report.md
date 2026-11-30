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

## experiment_9564_v810_union_remediation.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a validation-infrastructure remediation receipt gating a subsequent test-union run (Exp9565), not a comparative or scientific claim: it runs no model, tests no comparator arm, has zero independent groups, and explicitly disclaims any scientific generalization claim while reporting an operational disqualification (`union_remediation_ready_score = 0`, `required_checks_passed = false`). If its operational disqualification were treated as a claim, it would be refuted by all four conjunctive acceptance gates passing—specifically all 7 targeted remediated shards passing cleanly and all 14 validation checks passing. Conversely, any attempt to read its sub-gate `four_union_defect_controls` (`passed = true`) or `rows` (`union_defect_closed = 1.0`) as claiming full defect closure would be refuted by `defect_remediation_rows` showing `passed = false` on three of four defects (including `after_failures = 1` on `defect_1_non_owning_cov_rcfile_leak`) and 3 of 7 targeted shards failing; however, the artifact lacks any positive headline claim and disqualifies the run instead.

## WAS THAT CHECKED
Yes, for the operational remediation gates. The artifact executed all 7 targeted shards (`remediated_shard_rows`: 4 passed, 3 failed—`shard_consumers_v788_capstone_and_prefilter`, `historical_module_2`, and `shard_consumers_v809_contract_b`) and all 14 validation checks (`validation_receipts`: 11 passed, 3 failed), and propagated those failures to `acceptance_gates.remediated_shards` (`passed = false`), `acceptance_gates.owned_validation_and_coverage` (`passed = false`), `required_checks_passed = false`, `union_remediation_ready_score = 0`, `verdict_class = "disqualified"`, and `honest_verdict = "complete_disqualified_v810_union_remediation"`. Note that the artifact lacks a comparative model/baseline arm, held-out evaluation, and sidecar details for the 3 failed validation checks and elided rows, which is consistent with its declared scope as a disqualified validation-infrastructure receipt. One internal sub-field tension exists—`four_union_defect_controls` is `passed = true` and `rows` marks `defect_1`/`defect_2`/`defect_3` with `union_defect_closed = 1.0` even though `defect_remediation_rows` marks those same three defects `passed = false` (and `after_failures = 1` on `defect_1`)—but it does not inflate the headline verdict.

## EVIDENCE
- `"honest_verdict": "complete_disqualified_v810_union_remediation"`
- `"verdict_class": "disqualified"`
- `"union_remediation_ready_score": 0`
- `"required_checks_passed": false`
- `"scope": "Validation infrastructure remediation only; no model load, LLM generation, or independent scientific generalization claim."`
- `"MODEL_SPECS": []`
- `"inference_substrate": "cpu_deterministic_validation_remediation"`
- `"inference_substrate_class": "no_model_load"`
- `"model_invocation_status": "not_requested"`
- `"effective_independent_groups": 0`
- `"independent_generalization_score": 0`
- `"remediated_shards"` / `"passed": false`
- `"owned_validation_and_coverage"` / `"passed": false`
- `"passed_count": 4`, `"shard_count": 7`
- `"passed_count": 11`, `"check_count": 14`
- `"attempted_count": 11`, `"completed_count": 8`, `"failed_count": 3`
- `"four_union_defect_controls"` / `"passed": true`
- `"defect_id": "defect_1_non_owning_cov_rcfile_leak"`, `"after_failures": 1`, `"passed": false`, `"remediated_passed": true`

## RECOMMENDATION
KEEP

## experiment_9565_forward_qualification.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a pre-gate receipt recording that experiment 9565 did not execute because an upstream readiness gate failed, so there is no empirical or comparative claim to refute. The receipt's own operational record would be falsified if the evaluated gate entry showed `passed` as `true` (or `actual` equal to `1`) while still reporting a blocked gate failure, or if the referenced upstream file (`experiment_9564_v810_union_remediation.json`, not included in this artifact) actually contained `union_remediation_ready_score` equal to `1` or lacked that key altogether.

## WAS THAT CHECKED
Internal consistency of the gate receipt was checked within `gates_evaluated`, where the single evaluated gate records `actual` as `0` (`int`), `expected` as `1` (`int`), `op` as `"=="`, and `passed` as `false`, matching `honest_verdict`, `status`, `blocked_reason`, `blocked_diagnostic_contract`, and `gate_check_summary`. Whether the external upstream artifact itself contains that key and value cannot be verified from this artifact alone, and no experimental hypotheses or baselines were evaluated because the run stopped at `conductor_pre_gate` before execution.

## EVIDENCE
- `schema`: `"blocked_gate_check_v1"`
- `status`: `"blocked"`
- `honest_verdict`: `"blocked_gate_check_failed"`
- `blocked_at_layer`: `"conductor_pre_gate"`
- `duration_s`: `0.0`
- `blocked_reason`: `"actual=0 == expected=1"`
- `gate_check_summary`: `"gate-unsat(final): 1 of 1 gate(s) failed; first failure: exp9564-union-remediation.union_remediation_ready_score (actual=0 == expected=1)"`
- `gates_evaluated`: `upstream`: `"exp9564-union-remediation"`, `artifact_field`: `"union_remediation_ready_score"`, `op`: `"=="`, `expected`: `1`, `expected_type`: `"int"`, `actual`: `0`, `actual_type`: `"int"`, `passed`: `false`
- `failed_evidence_sha256`: `"sha256:626bd1eb597a0d8d931c7eeb157092c09fe8cb84cd1a6a05a3aedaaa4b2d18e4"`

## RECOMMENDATION
KEEP

## experiment_9566_v810_victris_constrained_rm.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
Experiment 9566 records an honest null on arena evaluation (`complete_null_victris_v11_constrained_rm_qualified_no_arena_sim`, zero held-out matches, zero independent generalization score) due to the missing `arena_sim` wheel, while qualifying the v11 Constrained RM+, Scale-Invariant IREG-PRM+, NP-OGD/OCPQ/OCEA/CompCRC, bootstrapped CRC, corrupted-OCP/GLCP, and 11-generation replay/Elo mechanisms strictly on a synthetic tactical fixture.

## WHAT WOULD REFUTE IT
Two classes of observations would refute the claim:
1. For the null-arena headline: observing that `arena_sim` was actually installed or that held-out matches were played, or observing a positive generalization/win-rate verdict emitted despite zero simulator matches.
2. For the scoped synthetic-fixture qualification: observing any acceptance-gate violation on the synthetic rows — specifically `rm_plus_kkt_residual >= vanilla_rm_kkt_residual`, `constrained_rm_ev <= vanilla_rm_ev`, `vanilla_rm_ev <= pgd_baseline_ev`, `ireg_prm_duality_gap >= vanilla_rm_duality_gap`, `nash_worst_case_regression > 0`, `np_ogd_ccv > np_ogd_ccv_budget`, `ocpq_query_rate > ocpq_query_budget`, `ocpq_empirical_coverage < 0.85`, `rand_boot_crc_var >= det_crc_var` (or `<= 0`), `glcp_coverage < 0.80`, `corrupted_ocp_coverage < 0.80`, `tamper_rejected == false`, `deterministic_match == false`, `max_tick_ms >= 5.0`, or `< 100%` owned statement coverage.
Note that real-simulator arena play against `"ts-starter"` or `"random"` (and independent out-of-fixture generalization) is absent because `arena_sim-0.83.0.whl` is missing, and the truncated artifact excerpt elides 6 of 9 `regime_comparison_rows`, 21 of 24 `per_unit_rows`, and 8 of 11 `archive_versions`/`replay_audit_rows`.

## WAS THAT CHECKED
Yes, across the artifact's precondition receipts, held-out summary, and synthetic-fixture comparison tables:
1. Simulator absence and null generalization were directly checked in `preconditions_checked` (`arena_sim_simulator` missing file), `heldout_summary` (both `"ts-starter"` and `"random"` have `n: 0` and `win_rate: null`), `heldout_matches_played` (`0`), `independent_generalization_score` (`0`), and `per_unit_rows` (`censor_reason: "arena_sim_wheel_missing"`). The headline token is correspondingly `complete_null_...`, not `complete_positive`, and `claim_scope.exposure_scope` restricts claims to `"synthetic_tactical_fixture_not_arena_sim"`.
2. Offline algorithmic claims were checked in `regime_comparison_rows` and `per_unit_rows` against substantive baselines (`vanilla_rm`, `pgd_baseline`, deterministic CRC `det_crc_var`, `uncompensated_ocp_coverage`, `global_aci_calibration_error`, `heuristic_ema_l1_error`, and `fixed_prior_regret` in `opponent_shift_rows`), where baselines visibly degrade under scale shift and corruption (`vanilla_rm_kkt_residual` rises and `uncompensated_ocp_coverage` falls to `0.5` and `0.333333`) while v11 stays within gates. Replay determinism, tamper rejection, latency, and coverage were checked in `replay_audit_rows` and `owned_statement_coverage`, and `verifier_is_oracle` is `false`.
3. What the artifact lacks (and honestly withholds from its claim) is any real `arena_sim` match evaluation or independent generalization test; additionally, the elided rows in the JSON excerpt cannot be individually audited beyond `required_checks_passed: true`.

## EVIDENCE
- `honest_verdict`: `"complete_null_victris_v11_constrained_rm_qualified_no_arena_sim"`
- `arena_sim_installed`: `false`; `wheel_observed`: `"missing_file"`
- `heldout_matches_played`: `0`; `independent_generalization_score`: `0`
- `exposure_scope`: `"synthetic_tactical_fixture_not_arena_sim"`; `"honest method qualification on synthetic_tactical_fixture_not_arena_sim with zero fabricated simulator matches"`
- `heldout_summary`: `"opponent": "ts-starter"` and `"opponent": "random"`, both with `"n": 0` and `"win_rate": null`
- `per_unit_rows`: `censor_reason`: `"arena_sim_wheel_missing"`; `condition`: `"synthetic_tactical_fixture_not_arena_sim"`
- `regime_comparison_rows` (visible cells 0–2): `rm_plus_kkt_residual` `0.006751` vs `vanilla_rm_kkt_residual` `0.054268`, `0.059542`, `0.064817`; `constrained_rm_ev` `1.415305`, `1.421305`, `1.427305` vs `vanilla_rm_ev` `1.388505` vs `pgd_baseline_ev` `1.272327`; `ireg_prm_duality_gap` `0.00472` vs `vanilla_rm_duality_gap` `0.013863`; `nash_worst_case_regression`: `0.0`
- Budget and conformal gates (visible cells 0–2): `np_ogd_ccv` `0.046003` vs `np_ogd_ccv_budget` `0.45`; `ocpq_query_rate` `0.375` vs `ocpq_query_budget` `0.38` with `ocpq_empirical_coverage` `1.0`; `rand_boot_crc_var` `7.1e-05` / `7.2e-05` vs `det_crc_var` `0.001026`; `glcp_coverage` `0.875` / `1.0`; `corrupted_ocp_coverage` `0.875` / `1.0` vs `uncompensated_ocp_coverage` `0.875` / `0.5` / `0.333333`
- `replay_audit_rows`: `deterministic_match`: `true`; `tamper_rejected`: `true`; `max_tick_ms`: `1.8635` (max shown)
- `owned_statement_coverage`: `percent`: `100.0`; `required_checks_passed`: `true`

## RECOMMENDATION
KEEP

## experiment_9576_v810_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
Because this artifact is an upstream-aggregation capstone receipt reporting a blocked gate (`honest_verdict = "complete_blocked_declared_gate"`) rather than a comparative scientific result, there is no comparative headline claim to refute. Its non-claim accounting status would be contradicted only if the artifact asserted scientific activation, independent generalization, or primary-gate rescue from secondary/infrastructure checks despite zero attempted scientific answers, missing frozen predictions, disqualified forward-validation union shards, and an absent simulator wheel.

## WAS THAT CHECKED
Yes, across the mechanical pre-pass (`honest_verdict = "complete_blocked_declared_gate"`, `verifier_is_oracle = false`, `inference_substrate = "aggregation_from_upstream_artifacts"`) and the artifact's `claim_scope`, `acceptance_gates`, `collection_partition`, `continuation_decisions`, `ces_summary`, `ca_ocrc_summary`, `conformal_risk_summary`, `arc_summary`, and `confirmed_branch_results` sections. No comparative scientific claim is smuggled in: activation is withheld, independent generalization is zero on an explicitly exposed development panel, scientific collection has zero attempted answers and is terminally blocked, every CES/CA-OCRC/conformal evaluation branch is marked blocked or unmeasured with zero denominator and no primary-gate rescue, the historical offline ARC routing control is explicitly marked disqualified with no value added or win reached, and the Victris v11 branch reports a null verdict due to the missing `arena_sim` wheel. The only upstream positive verdict cited (`exp9563-contract`) is an infrastructure/test-shard contract check rather than a comparative model or verifier claim. Note that the provided JSON excerpt is truncated inside `corpus_scan_summary`, so fields alphabetically after it are absent from the excerpt, though the pre-pass verdict and visible `claim_scope` and gate records already establish the non-claim receipt status.

## EVIDENCE
- `"activation_authorized": false`
- `"MODEL_SPECS": []`
- `"principle": "Frozen conditions establish accounting only; secondary evidence never rescues primary science"`
- `"independent_generalization_score": 0`
- `"exposure_scope": "Original exposed LPHB900/300 development panel"`
- `"attempted_scientific_answers": 0`, `"execution_deficit_answers": 900`, `"execution_only": true`
- `"disposition": "terminal_blocked"`, `"evidence": "All three scientific shards and runtime primaries are absent"`
- `"disposition": "union_remediation_disqualified_on_3_of_7_union_shards_forward_qualification_pre_gate_blocked"`
- `"primary_gate_rescue": false`, `"complete_score": 0`, `"secondary_signal_score": 0`, `"status": "unmeasured"`, `"censor_reason": "missing_reference_and_scientific_predictions"`
- `"status": "blocked"`, `"censor_reason": "missing_frozen_scientific_predictions"`
- `"verdict_class": "disqualified"`, `"required_checks_passed": false`, `"scope": "Offline deterministic method controls; no independent solve evidence"`, `"value_added": false`, `"win_reached": false`
- `"honest_verdict": "complete_null_victris_v11_constrained_rm_qualified_no_arena_sim"`, `"observed": "missing_file"`
- `"honest_verdict": "complete_positive_v810_contract"`

## RECOMMENDATION
KEEP

## experiment_9577_v811_contract.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
There is no comparative or scientific headline claim to refute: this is an administrative infrastructure contract and receipt artifact (`no_model_load`, zero LLM invocations, zero independent groups) that binds protocol references, SHA-256 hashes, sidecar manifests, and test-shard receipts, and furthermore records a disqualified administrative status (`contract_ready_score = 0`, `activation_authorized = false`, pre-pass `honest_verdict = "complete_disqualified_v811_contract"`). What would refute its non-claim posture would be any positive comparative assertion, claimed scientific benefit, claimed independent generalization, or authorization of activation/publication. (If read strictly as an administrative receipt of contract failure, refutation of the disqualification would be all 41 consumer shards, all 3,203 gate checks, 100% owned coverage, and cold replay passing.)

## WAS THAT CHECKED
Yes, for the absence of a comparative/scientific claim: the artifact explicitly checks and pins its non-scientific administrative scope in `claim_scope`, `acceptance_gates.scientific_benefit`, `field_principles`, `contract_ready_score`, `activation_authorized`, `current_science_paper_ready`, and `external_publication_authorized`, and the mechanical pre-pass confirms `honest_verdict = "complete_disqualified_v811_contract"`, `verifier_is_oracle = false`, `inference_substrate = "cpu_deterministic_contract"`, and no circular or false-negative flags. As to the specific administrative check that caused contract disqualification, the provided excerpt lacks the truncated tail of the JSON after `full_task_objects` (including top-level `honest_verdict`, `gate_check_summary`, `owned_statement_coverage`, `per_unit_rows`, `replay_authority_ready_score`, and `required_checks_passed`), elides 38 of 41 entries in `consumer_shard_rows`, and delegates the 3,203 `gate_check_details` rows to an external sidecar file.

## EVIDENCE
- `"MODEL_SPECS": []`
- `"current_llm_invocations": 0`
- `"effective_independent_groups": 0`
- `"contract_ready_score": 0`
- `"activation_authorized": false`
- `"current_science_paper_ready": false`
- `"external_publication_authorized": false`
- `"independent_generalization_score": 0`
- `"scope": "Administrative contract and original methods only; no measured human benefit or ARC solve. Cannot close GAP-ORACLE-DISTINCT or GAP-DETECTOR-AUROC-4208."`
- `"allowed_claims"` containing `"administrative task binding"`, `"authenticated original human and method authority"`, and `"frozen secondary label sensitivity protocol"`
- `"scientific_benefit"` with `"condition": "unmeasured; fixtures and historical receipts grant no independent benefit"`
- `"field_principles"` repeating `"Immutable operands and executed checks bind this administrative field; no scientific benefit is inferred."`
- `"current_qualification_credit": 0` across `"compact_table_references"`
- `"track": "infrastructure"` and `"inference_substrate_class": "no_model_load"`

## RECOMMENDATION
KEEP

## experiment_9578_union_remediation.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
No experimental or comparative claim is made because the experiment did not execute. The pre-gate block receipt itself would only be contradicted if one or both entries in `gates_evaluated` had `actual` equal to `expected` (`passed: true`), or if the referenced upstream artifact at `failed_evidence_path` did not actually contain those values.

## WAS THAT CHECKED
Yes for the pre-gate receipt itself: `gates_evaluated` records both checks on `exp9577-contract` (`contract_ready_score` and `replay_authority_ready_score`), each with `actual: 0`, `expected: 1`, and `passed: false`, matching `gate_check_summary` and `blocked_diagnostic_contract`. No experimental arms, baselines, or outcome metrics were evaluated because the run was halted before execution at `conductor_pre_gate`.

## EVIDENCE
`"schema": "blocked_gate_check_v1"`, `"status": "blocked"`, `"honest_verdict": "blocked_gate_check_failed"`, `"duration_s": 0.0`, `"blocked_at_layer": "conductor_pre_gate"`, `"gate_check_summary": "gate-unsat(final): 2 of 2 gate(s) failed; first failure: exp9577-contract.contract_ready_score (actual=0 == expected=1)"`, `"artifact_field": "contract_ready_score"`, `"artifact_field": "replay_authority_ready_score"`, `"expected": 1`, `"actual": 0`, `"passed": false`

## RECOMMENDATION
KEEP

## experiment_9580_v811_victris_optimal_alt_regret.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
Experiment 9580 (`exp9580-victris-optimal-alt-regret`) is disqualified for Victris v12 readiness (`verdict_class`: `disqualified`, `victris_v12_ready_score`: `0`, `scientific_effect_measured`: `false`) despite passing its synthetic method gates, because a required downstream validation check failed and no arena simulator or held-out matches were available.

## WHAT WOULD REFUTE IT
The disqualification claim would be refuted if the artifact's own rows showed that all required validation checks in `validation_scope_manifest.required_check_names` actually passed (`passed: true`, `actual_exit: 0`) and that the arena simulator precondition was satisfied (`arena_sim_installed: true`, `wheel_sha256_matched: true`) with non-empty `heldout_rows` and `heldout_matches_played > 0`, which would contradict `required_checks_passed: false`, `scientific_effect_measured: false`, and `verdict_class: "disqualified"`. Conversely, if the artifact had promoted its synthetic gate passes (`gate_check_summary`) into a positive readiness verdict despite the failing consumer test and missing simulator, the headline would be overstated or refuted.

## WAS THAT CHECKED
Yes. Both conditions were directly checked and recorded in the artifact:
1. All six required checks listed in `validation_scope_manifest.required_check_names` have execution receipts in `validation_receipts`; the `direct_consumers` pytest run against `tests/python/test_victris_constrained_rm_9566.py` failed (`actual_exit: 1`, `passed: false`), directly supporting `required_checks_passed: false` and disqualification.
2. Simulator availability was checked in `preconditions_checked.simulator` (`arena_sim_installed: false`, `wheel_observed: "missing_file"`, `wheel_sha256_matched: false`) and held-out execution is explicitly logged as empty (`heldout_matches_played: 0`, `heldout_rows: []`), directly supporting `scientific_effect_measured: false` and the explicit caveats in `claim_scope`.
3. `verifier_is_oracle` is `false`, `current_llm_invocations` is `0`, and no in-sample synthetic results are mislabeled as held-out generalization or arena readiness.

## EVIDENCE
- `"honest_verdict": "complete_disqualified_victris_v12_optimal_alt_regret"`
- `"verdict_class": "disqualified"`
- `"victris_v12_ready_score": 0`
- `"required_checks_passed": false`
- `"scientific_effect_measured": false`
- `"verifier_is_oracle": false`
- `"name": "direct_consumers"`
- `"command": "/home/ianblenke/github.com/ianblenke/carnot/.venv/bin/python -m pytest -n 0 -o addopts= --no-cov -q tests/python/test_victris_constrained_rm_9566.py"`
- `"actual_exit": 1`
- `"expected_exit": 0`
- `"passed": false`
- `"arena_sim_installed": false`
- `"wheel_observed": "missing_file"`
- `"wheel_sha256_matched": false`
- `"heldout_matches_played": 0`
- `"heldout_rows": []`
- `"claim_scope": "Deterministic synthetic method qualification; Elo is a fixture surrogate, finite horizons do not prove asymptotic rates; bounded convex losses are linear on a box. PCP coverage assumes exchangeability. ACR certifies surrogate reward, not arena safety."`

## RECOMMENDATION
KEEP

## experiment_9590_v811_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
Because this artifact is an upstream-aggregation capstone receipt reporting a declared-gate block rather than a comparative scientific or empirical efficacy claim, there is no comparative claim to refute. Its non-claim / blocked-gate posture would be contradicted if the artifact nonetheless authorized activation, recorded confirmed scientific branch wins, claimed independent generalization, or treated historical accounting/protocol readiness as rescuing primary science. Note that the artifact lacks executed scientific predictions across the 900 answers, live ARC solver trajectories, physical hardware probes, completed 41-shard contract passage (Exp9577 timed out at 3300s), and the tail of the JSON after `cost_summary` is truncated in the provided excerpt.

## WAS THAT CHECKED
Yes, with respect to verifying that no scientific or comparative claim is smuggled through: `activation_authorized`, `confirmed_branch_results`, `claim_scope`, `collection_partition`, `ces_summary`, `conformal_risk_summary`, `ca_ocrc_summary`, `arc_summary`, `continuation_decisions`, and `cost_summary` all consistently record blocked, unmeasured, or disqualified status alongside the pre-pass `honest_verdict = "complete_blocked_declared_gate"` and `inference_substrate = "aggregation_from_upstream_artifacts"`. No empirical hypothesis or comparator test was executed because the upstream contract and forward-validation gates blocked execution and frozen scientific predictions are absent.

## EVIDENCE
- `"MODEL_SPECS": []`
- `"activation_authorized": false`
- `"confirmed_branch_results": []`
- `"independent_generalization_score": 0`
- `"exposure_scope": "Original exposed LPHB900/300 development panel"`
- `"unmeasured human science, secondary CES, descriptive ambiguity/deferral/spline-support/conformal/CRC-feasibility/SCoRE/CA-OCRC/partial-verification/stability-plasticity/rare-error branches, and blocked Victris simulator matches"`
- `"principle": "Frozen conditions establish accounting only; secondary evidence never rescues primary science"`
- `"attempted_scientific_answers": 0`, `"execution_deficit_answers": 900`, `"execution_only": true`
- `"complete_score": 0`, `"secondary_signal_score": 0`, `"status": "unmeasured"`, `"censor_reason": "missing_reference_and_scientific_predictions"`
- `"status": "blocked"`, `"censor_reason": "missing_frozen_scientific_predictions"`, `"primary_gate_rescue": false`
- `"verdict_class": "disqualified"`, `"required_checks_passed": false`, `"value_added": false`, `"win_reached": false`, `"scope": "Offline deterministic method controls; no independent solve evidence"`
- `"disposition": "terminal_blocked"`
- `"complete_adaptation_rows": []`, `"physical_probe_performed": false`

## RECOMMENDATION
KEEP
