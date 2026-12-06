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
| CLAIM_SUPPORTED | 1 |
| NO_CLAIM | 7 |

## experiment_9847_v831_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a synthesis/receipt artifact making no comparative or scientific claim; it explicitly scopes itself to administrative reconciliation of thirteen milestone slots while leaving upstream scientific nulls, disqualifications, and blocks unchanged. Its administrative reconciliation status would be falsified if any of the twelve upstream artifacts were missing or failed hash authentication, if owned-code validation gates or the live historical G1–G4 publication gate check failed, or if upstream null/disqualified/blocked outcomes were promoted to scientific wins. Note that the artifact lacks any model evaluation, comparator arm, or independent scientific sample (and 10 of 13 outcome rows plus 7 of 10 gate checks are elided in this excerpt), because it is a bookkeeping receipt rather than an empirical study.

## WAS THAT CHECKED
Yes for the administrative receipt scope, with elisions noted: input authentication and absence of missing slots are checked in `preconditions_checked`; owned-code tests, linter, importer checks, and 100% owned statement coverage are recorded in `gate_check_summary` (3 of 10 entries visible, 7 elided) and `owned_statement_coverage`; live historical G1–G4 gates are checked in `publication_gate_snapshot`; and upstream nulls, disqualifications, and blocks are explicitly preserved across `continuation_decisions`, `prmbench_cohort_and_shards_summary`, `fever_science_summary`, `shifted_learning_summary`, `victris_summary`, and `outcome_rows` (3 of 13 entries visible, 10 elided). Repository-wide `health_run` checks (`historical_e2e` and `repository_health`) were run and both failed via timeout (`exit_code: -9`), but are explicitly designated non-gating (`affects_gate: false`) under `gate_scope: "current_owned_code_only"`. No model-based or comparative checks exist because no model was loaded or evaluated.

## EVIDENCE
- `claim_scope`: `"Administrative reconciliation only; upstream nulls, blocks and missing measurements remain unchanged."`
- `task_classification`: `"synthesis_only"`
- `honest_verdict`: `"complete_positive_v831_reconciliation"` and `verdict_class`: `"positive"`
- `current_science_paper_ready`: `false`
- `inference_substrate`: `"no_model_load_v831_capstone"`, `target_model`: `"not_applicable_no_model_load"`, `MODEL_SPECS`: `[]`
- `current_work_receipts`: `forward_calls`: `0`, `generated_tokens`: `0`, `model_loads`: `0`, `operation`: `"authenticate_and_reconcile_twelve_upstream_slots"`
- `sample_size_budget`: `effective_independent_groups`: `0`, `intended`: `13`, `completed`: `13`, `failed`: `0`, `unit`: `"administrative outcome slots"`
- `science_operands`: `independent_generalization_score`: `null`, `service_cost_ready_score`: `1`
- `preconditions_checked`: `authenticated_inputs`: `true`, `gate_scope`: `"current_owned_code_only"`, `missing_upstream_slots`: `[]`
- `fever_science_summary`, `shifted_learning_summary`, `victris_summary`: `current_measurement`: `false`, `disposition`: `"null"`
- `prmbench_cohort_and_shards_summary`: `current_measurement`: `false`, `disposition`: `"disqualified"`, `direct_retention_ready`: `false`, `zero_gpu_audit_ready`: `false`; `shards` entries `9844`, `9845`, `9846`: `disposition`: `"blocked"`, `scientific_success_inferred`: `false`
- `outcome_rows`: `scientific_success_inferred`: `false`
- `health_run`: `affects_gate`: `false`, `passed`: `[]`, `failed` entries `"historical_e2e"` and `"repository_health"` with `passed`: `false`, `timed_out`: `true`, `exit_code`: `-9`

## RECOMMENDATION
KEEP

## experiment_9848_v832_contract.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a milestone contract, scaffolding, and receipt artifact that makes no comparative or empirical method claim (it lacks loaded models, inference outputs, comparator baselines, and held-out evaluations). Its only operational attestation—that the v832 milestone contract preconditions, SHA256 retained-asset hashes, byte-exact queue parity, and owned code gates pass—would be refuted by any failed required gating check, nonzero exit in `gating_checks`, hash or byte-parity mismatch in `preconditions_checked`/`per_unit_rows`, modified shared modules, incomplete `owned_statement_coverage`, or a policy requiring the non-gating `health_run` suites (`historical_e2e`, `repository_suite`) or `diagnostic_only` experiment 9843 to pass.

## WAS THAT CHECKED
Yes, for the contract-receipt checks: `gate_check_summary` reports 10 of 10 required checks checked and passed (with `owned_tests`, `ast_importers`, and `ruff_check` shown passing and 7 elided), `owned_statement_coverage` reports 100.0% across the 3 owned files, the 5 `retained_assets` SHA256 digests match their top-level `retained_exp*_reference` hashes, and the visible `preconditions_checked`/`per_unit_rows` entries (`gate_policy`, `shared_modules_unmodified`, `embedded_yaml_byte_parity`) all passed (with the remaining entries elided in the provided excerpt). The non-gating `health_run` (`affects_gate: false` under `current_milestone_only_v1`) timed out on `historical_e2e` and `repository_suite`, and `diagnostic_only` (experiment 9843) is explicitly marked false rather than claimed ready. No comparative or model-evaluation controls were checked because none are claimed.

## EVIDENCE
- `"task_id": "exp9848-contract"`
- `"methodology": "SHA256 authority authentication, byte-exact queue parity, direct retained assets and deterministic cold reduction; no model inference."`
- `"inference_substrate": "no_model_load_v832_contract"`
- `"inference_substrate_class": "no_model_load"`
- `"target_model": "not_applicable_no_model_load"`
- `"MODEL_SPECS": []`
- `"generated_tokens": 0`
- `"label_access_count": 0`
- `"runner": "v832_read_only_contract_cpu"`
- `"honest_verdict": "complete_positive_v832_contract"`
- `"verdict_class": "positive"`
- `"gate_policy": "current_milestone_only_v1"`
- `"gate_check_summary"` with `"checked": 10`, `"complete": true`, `"passed": 10`
- `"owned_statement_coverage"` with `"complete": true`, `"percent": 100.0`
- `"health_run"` with `"affects_gate": false`, `"timeouts"`, `"historical_e2e"`, `"repository_suite"`
- `"diagnostic_only"` with `"direct_retention_ready": false`, `"zero_gpu_audit_ready": false`

## RECOMMENDATION
KEEP

## experiment_9849_v832_prmbench_cohort_authority.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a cohort-admission and protocol pre-registration receipt artifact making no comparative or efficacy claim; the primary hypothesis inside `preregistered_protocol` is explicitly unmeasured here. The artifact's sole operational status—disqualification for failing to assemble 600 unexposed PRMBench questions—would be contradicted if `eligible_candidate_count` met or exceeded the 600-question budget while still marking `admission_complete` false, or if it emitted a positive readiness score, sealed cohort, or efficacy result despite zero admitted items and no model inference.

## WAS THAT CHECKED
Yes, within the artifact's own admission accounting and work receipts. Exposure scanning checked 8 files and rejected 610 previously exposed questions (with 3,996 exposure exclusions, 436 duplicates, and 61 token-limit exclusions), leaving 88 eligible candidates against the 600-question requirement. Because admission failed, the artifact sets `prmbench_cohort_authority_ready_score` to 0, records `verdict_class` as `disqualified`, keeps `rows` and `per_unit_rows` empty, leaves roster/shard/label references null and unopened, and performs no model weight loading or inference. Efficacy metrics, baseline comparators, and hypothesis tests are absent by design because the cohort was disqualified prior to evaluation.

## EVIDENCE
- `honest_verdict`: `"complete_disqualified_v832_prmbench_cohort_authority"`
- `verdict_class`: `"disqualified"`
- `task_classification`: `"synthesis_only"`
- `inference_substrate_class`: `"no_model_load"`
- `scientific_scores`: `"pre-registered only; no efficacy score measured by this authority"`
- `admission_complete`: `false`
- `admission_failure`: `"fewer than 600 unique questions after prior-public-corpus exposure rejection"`
- `eligible_candidate_count`: `88`
- `independent_queries`: `600`
- `exposure_rejected_question_count`: `610`
- `exposure_scan_files_checked`: `8`
- `prmbench_cohort_authority_ready_score`: `0`
- `item_count`: `0`
- `rows`: `[]`
- `per_unit_rows`: `[]`
- `inference_invoked`: `false`
- `inference_weights_loaded`: `false`
- `generated_tokens`: `0`
- `verifier_is_oracle`: `false`

## RECOMMENDATION
KEEP

## experiment_9850_v832_victris_eclosure_caea_crt.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
The artifact reports a null overall verdict (`complete_null_victris_v33_eclosure_caea_crt`, `verdict_class` = `null`) claiming only that offline finite-law calibration qualification checks pass under finite-support/toy-model controls, with no arena strength, model-backed inference, or clinical/neural replication established.

## WHAT WOULD REFUTE IT
Any of the following observations in the artifact's own data would refute the claim: (1) a positive or arena-strength verdict emitted despite zero held-out matches and no arena simulator or loaded model; (2) any finite-law qualification check failing its bound—such as `fwer_exact` exceeding `delta_exact` (`1/10`), `probability_mass_exact` differing from `1`, `crt_fresh_crc` having `max_expected_risk` above `alpha`, `eclosure` recertified slack violating exact CRC bounds, `caea` failing `prefix_preserved`, `conformal_elo` failing on its independent evaluation seed, or `max_tick_ms` exceeding the 1000 ms budget; (3) data leakage in `crt_oof_training` where `heldout_ids` overlap `fit_ids`, `calibration_ids`, or `prediction_ids`, or identical seeds for calibration and evaluation in `conformal_elo_summary`; or (4) owned validation gates failing. Any stronger claim of real-world model generalization or arena strength would additionally require loaded-model inference, live arena matches, and real rival baselines, all of which this artifact lacks and explicitly disclaims.

## WAS THAT CHECKED
Yes, for every claim the artifact actually makes. Refutation was genuinely possible on the finite-law and engineering checks and was checked across:
- `care_crt_summary`: exact rational FWER enumeration (`455` histograms, `fwer_exact` ~0.0850 <= `1/10`, `probability_mass_exact` = `1`), `zero_empty_set_cliff` (`empty_sets_n` = `0`), 4-fold `crt_oof_training` (each fold's `heldout_ids` are disjoint from its `calibration_ids`, `prediction_ids`, and `fit_ids`, and `objective_after` < `objective_before` on all 4 folds), and `crt_fresh_crc` (`max_expected_risk` = `0.1` <= `alpha` = `0.1`).
- `eclosure_summary_2610_35821` and `per_unit_rows`/`rows`: exact rational slack checks pass on the shown states (with `recertified_slack_exact` <= `baseline_slack_exact`).
- `caea_summary_2605_06788`: `prefix_preserved` and `passed` are true on the shown trajectories, while honestly recording `covered` = `false` on trajectories 0 and 1.
- `conformal_elo_summary`: distinct `calibration_seed` (`838850`) and `evaluation_seed` (`839850`) across `33` generations, explicitly scoped as `offline_synthetic_elo_not_arena_strength`.
- `validation`: owned pytest, ruff, strict mypy, spec coverage, cold replay, `adversarial` (`0` criticals, `0` warnings), and strict `row_lint` all exited `0`, and `max_tick_ms` (`6.082807`) passed the 1000 ms budget.
- Honest null scoping: `verifier_is_oracle` is `false`; no model was loaded and `heldout_matches_played` is `0`, matching the `null` verdict class rather than claiming positive arena strength.
- Limitations/gaps noted in the artifact: the broader repo `health_run` suites (`health_victris`, `health_python`) timed out (`exit_code` = `-9`) and are marked `affects_gate` = `false` under `current_milestone_only_v1`; real arena matches, loaded models, and competitive baselines are not run; and portions of the row arrays are elided in this view (screened mechanically by `row_lint` and `adversarial`).

## EVIDENCE
- `honest_verdict`: `"complete_null_victris_v33_eclosure_caea_crt"`
- `verdict_class`: `"null"`
- `claim_scope`: `"offline finite-law calibration qualification; no arena strength established"`
- `limitations`: `"Finite-support theorems and toy-model controls only; no arbitrary-state, clinical, neural-training or arena-strength claim"`
- `arena_sim_installed`: `false`, `arena_strength_established`: `false`, `heldout_matches_played`: `0`, `heldout_rows`: `[]`, `generated_tokens`: `0`, `MODEL_SPECS`: `[]`
- `inference_substrate`: `"no_model_load_victris_v33"`, `target_model`: `"not_applicable_no_model_load"`, `task_classification`: `"synthesis_only"`, `verifier_is_oracle`: `false`
- `care_crt_summary` `scope`: `"CARE-inspired Bernoulli LTT-FST and analytic scalar CRT; no neural or clinical replication"`, `delta_exact`: `"1/10"`, `fwer_exact`: `"85025049949/1000000000000"`, `probability_mass_exact`: `"1"`, `enumerated_histograms`: `455`, `empty_sets_n`: `0`, `alpha`: `0.1`, `max_expected_risk`: `0.1`, `passed`: `true`
- `crt_oof_training` fold 0: `objective_before`: `0.6907069701280226`, `objective_after`: `0.6858671807035595`, `oof_score`: `0.142530161543169`, `heldout_ids`, `calibration_ids`, `prediction_ids`, `fit_ids`
- `eclosure_summary_2610_35821` `scope`: `"exact two-type CRC; exact finite e-value law; every null subset"`, `baseline_slack_exact`: `"3/8"`, `recertified_slack_exact`: `"3/10"`, `baseline_slack_exact`: `"3/20"`, `recertified_slack_exact`: `"1/12"`, `baseline_slack_exact`: `"1/20"`, `recertified_slack_exact`: `"1/60"`, `passed`: `true`
- `caea_summary_2605_06788` `algorithm`: `"two_way_filtration"`, `scorer`: `"observed synthetic transition-consistency mass"`, `prefix_preserved`: `true`, `covered`: `false`, `covered`: `true`, `passed`: `true`
- `conformal_elo_summary` `evidence_scope`: `"offline_synthetic_elo_not_arena_strength"`, `calibration_seed`: `838850`, `evaluation_seed`: `839850`, `calibration_n`: `1023`, `evaluation_n`: `2112`, `passed`: `true`
- `external_1000ms_budget_passed`: `true`, `max_tick_ms`: `6.082807`, `gate_policy`: `"current_milestone_only_v1"`, `criticals`: `0`, `warnings`: `0`, `exit_code`: `0`
- `health_run`: `affects_gate`: `false`, `"health_victris_nonzero_exit"`, `"health_python_nonzero_exit"`, `timed_out`: `true`, `exit_code`: `-9`

## RECOMMENDATION
KEEP

## experiment_9851_prmbench_logits_a.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This artifact is a pre-execution gate-failure receipt (`blocked_gate_check_v1`) recording that Exp9851 did not run; it makes no empirical or comparative claim. The receipt's sole operational assertion—that the run was blocked at the pre-gate layer because 1 of 2 upstream gates failed—would be refuted if all rows in `gates_evaluated` had `passed: true`, if the cited failed gate's observed value actually satisfied its `==` check against `expected`, or if the receipt reported experimental results or a positive verdict despite `status: "blocked"` and `duration_s: 0.0`.

## WAS THAT CHECKED
Yes, at the level of the receipt's own gate evaluation records: `gates_evaluated` lists both upstream checks with their operator, expected value, observed value, and `passed` flag, and the failure on `exp9849-prmbench-cohort-authority` (`actual` 0 vs `expected` 1, `passed` false) matches `failed_upstream`, `failed_field`, `failed_observed`, `gate_check_summary`, and `honest_verdict`. The artifact does not embed the referenced upstream JSON files themselves, so independent re-reading of those upstream files against their recorded SHA-256 digests is not contained in this artifact.

## EVIDENCE
- `"schema": "blocked_gate_check_v1"`
- `"status": "blocked"`
- `"duration_s": 0.0`
- `"honest_verdict": "blocked_gate_check_failed"`
- `"blocked_at_layer": "conductor_pre_gate"`
- `"gate_check_summary": "gate-unsat(final): 1 of 2 gate(s) failed; first failure: exp9849-prmbench-cohort-authority.prmbench_cohort_authority_ready_score (actual=0 == expected=1)"`
- `"failed_upstream": "exp9849-prmbench-cohort-authority"`
- `"failed_field": "prmbench_cohort_authority_ready_score"`
- `"failed_expected": 1`
- `"failed_observed": 0`
- `"expected": 1`
- `"actual": 0`
- `"passed": false`

## RECOMMENDATION
KEEP

## experiment_9852_prmbench_logits_b.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a pre-execution gate-check receipt, not an empirical or comparative claim. Its only factual assertion—that execution was blocked because an upstream prerequisite gate failed—would be refuted if every entry in `gates_evaluated` had `passed: true` (specifically if `exp9849-prmbench-cohort-authority.prmbench_cohort_authority_ready_score` had `actual: 1` instead of `0`), or if the artifact reported completed run outputs contradicting `status: "blocked"`.

## WAS THAT CHECKED
Yes, for internal consistency within the receipt: `gates_evaluated` records both upstream checks (`exp9848-contract.v826_runtime_retained_score` passing `1 == 1` and `exp9849-prmbench-cohort-authority.prmbench_cohort_authority_ready_score` failing `0 == 1`), matching `gate_check_summary`, `blocked_diagnostic_contract`, `honest_verdict`, and `duration_s: 0.0` at `blocked_at_layer: "conductor_pre_gate"`. The artifact does not embed the contents of the referenced upstream JSON files themselves (only their paths and SHA-256 digests), so independent re-reading of upstream files is outside this receipt.

## EVIDENCE
- `"schema": "blocked_gate_check_v1"`
- `"status": "blocked"`
- `"duration_s": 0.0`
- `"honest_verdict": "blocked_gate_check_failed"`
- `"blocked_at_layer": "conductor_pre_gate"`
- `"gate_check_summary": "gate-unsat(final): 1 of 2 gate(s) failed; first failure: exp9849-prmbench-cohort-authority.prmbench_cohort_authority_ready_score (actual=0 == expected=1)"`
- `"upstream": "exp9848-contract"`, `"artifact_field": "v826_runtime_retained_score"`, `"expected": 1`, `"actual": 1`, `"passed": true`
- `"upstream": "exp9849-prmbench-cohort-authority"`, `"artifact_field": "prmbench_cohort_authority_ready_score"`, `"op": "=="`, `"expected": 1`, `"actual": 0`, `"passed": false`

## RECOMMENDATION
KEEP

## experiment_9853_prmbench_logits_c.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
No empirical or comparative claim is made; this is a pre-execution gate-failure receipt. The operational receipt itself would only be contradicted if every entry in `gates_evaluated` showed `"passed": true`, if `failed_observed` matched `failed_expected`, or if the artifact reported completed experimental outputs despite `status` being `"blocked"`.

## WAS THAT CHECKED
Yes, in `gates_evaluated`, where both upstream prerequisite checks are logged and consistent with the summary fields (`exp9848-contract` passed with `actual` 1 vs `expected` 1; `exp9849-prmbench-cohort-authority` failed with `actual` 0 vs `expected` 1). No experimental rows, baselines, or evaluation metrics are present because the run was halted before execution.

## EVIDENCE
- `"schema": "blocked_gate_check_v1"`
- `"status": "blocked"`
- `"duration_s": 0.0`
- `"honest_verdict": "blocked_gate_check_failed"`
- `"blocked_at_layer": "conductor_pre_gate"`
- `"gate_check_summary": "gate-unsat(final): 1 of 2 gate(s) failed; first failure: exp9849-prmbench-cohort-authority.prmbench_cohort_authority_ready_score (actual=0 == expected=1)"`
- `"passed": true` (for `"upstream": "exp9848-contract"`, `"reason": "actual=1 == expected=1"`)
- `"passed": false` (for `"upstream": "exp9849-prmbench-cohort-authority"`, `"reason": "actual=0 == expected=1"`)

## RECOMMENDATION
KEEP

## experiment_9860_v832_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
There is no comparative or scientific claim to refute: the artifact is an administrative milestone-reconciliation receipt with no models, no inference, no comparators, and no science measurements. Treated strictly as an administrative receipt (`complete_positive_v832_reconciliation`, `reconciliation_ready_score: 1`), it would be refuted if input authentication, owned code checks (`owned_tests`, `ast_importer_check`, `ruff`, coverage), or historical `G1`–`G4` publication gates had failed, or if it had promoted any upstream `disqualified`, `null`, `blocked`, or `missing` V832 slot into a scientific win. It lacks any live scientific/comparative evaluation (upstream slots `9854`–`9859` are absent) and lacks passing repository-wide health checks (`historical_e2e` and `repository_health` timed out, though marked non-gating). Note that downstream aggregation reading only `honest_verdict` or `verdict_class` without filtering on `task_classification` / `inference_substrate_class` would need to exclude synthesis-only receipts so administrative completion is not counted as an experimental positive.

## WAS THAT CHECKED
Yes, for its administrative scope, and no scientific evaluation was claimed or attempted. Owned validation (`owned_tests`, `ast_importer_check`, `ruff`, 100% statement coverage in `gate_check_summary` and `owned_statement_coverage`), input authentication (`preconditions_checked`), and live historical `G1`–`G4` gates (`publication_gate_snapshot`) were run and passed. Every upstream non-win was explicitly recorded without promotion across `outcome_rows`, `continuation_decisions`, and the domain summaries (`9849` disqualified, `9850` null, `9851`–`9853` blocked, `9854`–`9859` missing), with `current_science_paper_ready` set to `false` and `science_operands` left `null`. Repository-wide checks (`historical_e2e` and `repository_health`) were executed in `health_run`, where both failed by timeout, and were explicitly excluded from the gate under `gate_policy: "current_milestone_only_v1"` (`affects_gate: false`). Ten of thirteen entries in `outcome_rows` / `per_unit_rows` / `rows` and seven entries in `gate_check_summary` are elided in this view.

## EVIDENCE
- `"claim_scope": "Administrative reconciliation only; upstream nulls, blocks and missing measurements remain unchanged."`
- `"task_classification": "synthesis_only"`
- `"MODEL_SPECS": []`, `"target_model": "not_applicable_no_model_load"`, `"inference_substrate": "no_model_load_v832_capstone"`
- `"forward_calls": 0`, `"generated_tokens": 0`, `"model_loads": 0`, `"operation": "authenticate_and_reconcile_twelve_upstream_slots"`
- `"effective_independent_groups": 0`, `"unit": "administrative outcome slots"`
- `"current_science_paper_ready": false`, `"independent_generalization_score": null`, `"service_cost_ready_score": null`
- `"honest_verdict": "complete_positive_v832_reconciliation"`, `"verdict_class": "positive"`, `"reconciliation_ready_score": 1`
- `"scientific_success_inferred": false`, `"retry_honest_null_as_win": false`
- `"disposition": "disqualified"`, `"disposition": "null"`, `"disposition": "blocked"`, `"disposition": "missing"`
- `"name": "owned_tests"`, `"passed": true`, `"percent": 100.0`, `"unmet_gates": []`
- `"affects_gate": false`, `"name": "historical_e2e"`, `"name": "repository_health"`, `"passed": false`, `"timed_out": true`

## RECOMMENDATION
KEEP
