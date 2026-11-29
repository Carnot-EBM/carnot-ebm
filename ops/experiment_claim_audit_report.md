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
| NO_CLAIM | 6 |
| CANNOT_DETERMINE | 1 |

## experiment_9538_v808_victris_imperfect_recall_rm.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
Because the `arena_sim` simulator wheel is absent, Experiment 9538 records an honest complete null on held-out simulator performance (`scientific_effect_measured: false`, `independent_generalization_score: 0`) while qualifying the Victris v9 mechanisms (IR-RM, CompCRC, randomized/bootstrapped CRC, GLCP/corrupted-OCP, replay integrity, and sub-5ms tick latency) strictly on synthetic tactical fixtures with zero fabricated simulator matches.

## WHAT WOULD REFUTE IT
For the headline null, refutation would occur if `arena_sim_installed` were true, if held-out simulator matches were fabricated or reported non-null win rates despite the missing wheel, or if the verdict token or summary flags claimed a positive scientific effect or independent generalization from synthetic fixtures. For the synthetic-fixture qualification sub-claims, refutation would occur if IR-RM failed to beat the first-order PGD baseline (`ir_rm_ev <= pgd_baseline_ev`, `ir_rm_gain <= 0`) or incurred `nash_worst_case_regression > 0`; if `comp_crc_stage_risk_sum > comp_crc_budget_alpha`; if `rand_boot_crc_var >= det_crc_var` or `glcp_coverage < 0.80` or `corrupted_ocp_coverage < 0.80`; if replay determinism or tamper rejection failed (`deterministic_match: false` or `tamper_rejected: false`); or if `max_tick_ms >= 5.0`. Note that real simulator evaluation against `ts-starter` and `random` is absent because `arena_sim` is missing, and 6 of 9 `regime_comparison_rows`, 21 of 24 `per_unit_rows`, and 6 of 9 `replay_audit_rows` are elided in the provided excerpt.

## WAS THAT CHECKED
Yes, across `preconditions_checked`, `heldout_summary`, `sample_size_budget`, `regime_comparison_rows`, `per_unit_rows`, `opponent_shift_rows`, `cfr_convergence_rows`, and `replay_audit_rows`. The missing simulator is verified in `preconditions_checked` and reflected honestly in `heldout_matches_played`, `heldout_summary`, `sample_size_budget`, `scientific_effect_measured`, `independent_generalization_score`, and `honest_verdict` without treating in-sample/synthetic rows as generalization. On the visible synthetic-fixture rows, each method is tested against a non-trivial algorithmic comparator (`pgd_baseline_ev`, `nash_leaf_ev`, `det_crc_var`, `uncompensated_ocp_coverage`, `global_aci_calibration_error`, `heuristic_ema_l1_error`, `fixed_prior_regret`), and failure was empirically possible (for instance, `uncompensated_ocp_coverage` drops to `0.5` and `0.333333` under corruption while `corrupted_ocp_coverage` holds at `1.0`). No verifier-is-oracle circularity is present (`verifier_is_oracle = false`), and all cited fields exist on the rows with censored simulator units cleanly separated from completed synthetic units.

## EVIDENCE
- `"honest_verdict": "complete_null_victris_v9_imperfect_recall_rm_qualified_no_arena_sim"`
- `"scientific_effect_measured": false`, `"independent_generalization_score": 0`, `"arena_sim_installed": false`, `"heldout_matches_played": 0`
- `"exposure_scope": "synthetic_tactical_fixture_not_arena_sim"`
- `"wheel_observed": "missing_file"`, `"censored": 200`, `"completed": 24`, `"censor_reason": "arena_sim_wheel_missing"`
- `"opponent": "ts-starter"`, `"opponent": "random"`, `"n": 0`, `"win_rate": null`
- `"ir_rm_ev": 1.383188`, `"pgd_baseline_ev": 1.270287`, `"ir_rm_gain": 0.112901`, `"nash_worst_case_regression": 0.0`
- `"matrix_leaf_ev": 1.422411`, `"nash_leaf_ev": 1.297621`, `"counter_strategy_gain": 0.12479`
- `"comp_crc_stage_risk_sum": 0.0037`, `"comp_crc_budget_alpha": 0.1`, `"comp_crc_budget_met": true`
- `"rand_boot_crc_var": 7.2e-05`, `"det_crc_var": 0.001026`, `"glcp_coverage": 0.875`, `"corrupted_ocp_coverage": 1.0`, `"uncompensated_ocp_coverage": 0.333333`
- `"deterministic_match": true`, `"tamper_rejected": true`, `"max_tick_ms": 1.8638`, `"required_checks_passed": true`

## RECOMMENDATION
KEEP

## experiment_9548_v808_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
Because this capstone artifact is an administrative aggregation and gate-blocked receipt rather than a comparative scientific claim, there is no comparative performance or generalization claim to refute. What would falsify its blocked accounting status is evidence in the artifact that it claimed scientific credit, generalization, activation authorization, or primary-gate rescue despite zero executed scientific predictions and failed upstream gates (e.g., `activation_authorized` set to true, `independent_generalization_score > 0`, `primary_gate_rescue` set to true, or passing comparative rows with `denominator > 0`). Any future comparative claim would require unblocking the contract/validation gates, generating frozen scientific predictions for the 900-answer panel (and an importable `arena_sim` wheel for Victris matches), and testing against real baselines rather than offline deterministic controls.

## WAS THAT CHECKED
Yes, for accounting consistency across all visible sections: the artifact records failed upstream gate operands (`exp9535-contract` coverage disqualification blocking forward validation and collection; `arena_sim_importable` false and `arena_sim_wheel_sha256` missing for Exp9538), marks all CES, CA-OCRC, and conformal risk evaluation branches as `unmeasured` or `blocked` with `denominator: 0` and `primary_gate_rescue: false`, disqualifies the offline ARC routing rows (`required_checks_passed: false`, `value_added: false`), and keeps `activation_authorized: false` and `independent_generalization_score: 0`. No comparative scientific hypothesis was checked because the artifact lacks frozen scientific predictions, a CES reference file, and an importable `arena_sim` simulator; the provided JSON excerpt is also truncated inside `corpus_scan_summary.evidence.reference`, though the visible `claim_scope`, `acceptance_gates`, branch summaries, and mechanical pre-pass verdict (`complete_blocked_declared_gate`) confirm no comparative claim is asserted.

## EVIDENCE
- `"activation_authorized": false`
- `"MODEL_SPECS": []`
- `"Frozen conditions establish accounting only; secondary evidence never rescues primary science"`
- `"independent_generalization_score": 0`
- `"unmeasured human science, secondary CES, descriptive ambiguity/deferral/spline-support/conformal/CRC-feasibility/SCoRE/CA-OCRC/partial-verification/stability-plasticity/rare-error branches, and blocked Victris simulator matches"`
- `"attempted_scientific_answers": 0`
- `"execution_deficit_answers": 900`
- `"execution_only": true`
- `"complete_score": 0`
- `"secondary_signal_score": 0`
- `"primary_gate_rescue": false`
- `"status": "unmeasured"`
- `"censor_reason": "missing_reference_and_scientific_predictions"`
- `"status": "blocked"`
- `"censor_reason": "missing_frozen_scientific_predictions"`
- `"denominator": 0`
- `"verdict_class": "disqualified"`
- `"required_checks_passed": false`
- `"value_added": false`
- `"scope": "Offline deterministic method controls; no independent solve evidence"`
- `"honest_verdict": "complete_null_victris_v9_imperfect_recall_rm_qualified_no_arena_sim"`
- `"verdict_class": "null"`
- `"disposition": "pre_gate_blocked_on_v808_contract_disqualification"`
- `"disposition": "terminal_blocked"`

## RECOMMENDATION
KEEP

## experiment_9549_v809_contract.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is an administrative infrastructure contract and validation-receipt artifact rather than an empirical evaluation; it loads no models, runs no comparative arms, and explicitly disclaims any scientific, generalization, or human-benefit claim, so there is no comparative claim to refute. Treated strictly as an operational contract receipt (`complete_positive_v809_contract` / `contract_ready_score` = 1), its administrative readiness would be falsified by any failing consumer test shard (`passed` false or non-zero `exit_code`), owned statement coverage below 100%, a task-binding digest mismatch across the 14 V809 task objects, a primary JSON exceeding 10 MB, or a sidecar/cold-replay verification failure.

## WAS THAT CHECKED
No comparative empirical claim was tested or made (zero model specs, zero LLM invocations, zero independent groups, and scientific benefit explicitly unmeasured; frozen protocols and references to prior experiments are recorded only as hashed administrative bindings). On the administrative contract gates themselves, failure was genuinely possible—prior lineage versions V806, V807, and V808 disqualified on shard failures or missed CLI coverage lines—and the visible excerpt records 14/14 completed contract slots, 0 failures, `contract_ready_score` = 1, and 3 passing `consumer_shard_rows`. The artifact excerpt lacks the remaining 30 elided `consumer_shard_rows` and is truncated before the downstream summary fields (`gate_check_summary`, `honest_verdict`, `owned_statement_coverage`, `per_unit_rows`, `replay_authority_ready_score`, `required_checks_passed`, and `validation_receipts`), though `honest_verdict = "complete_positive_v809_contract"` is supplied in the mechanical pre-pass notes.

## EVIDENCE
- `MODEL_SPECS`: `[]`; `current_llm_invocations`: `0`; `effective_independent_groups`: `0`
- `current_science_paper_ready`: `false`; `activation_authorized`: `false`; `external_publication_authorized`: `false`
- `claim_scope` -> `allowed_claims`: `administrative task binding`, `authenticated original human and method authority`, `frozen secondary label sensitivity protocol`
- `claim_scope` -> `independent_generalization_score`: `0`
- `claim_scope` -> `scope`: `Administrative contract and original methods only; no measured human benefit or ARC solve. Cannot close GAP-ORACLE-DISTINCT or GAP-DETECTOR-AUROC-4208.`
- `acceptance_gates` -> `scientific_benefit` -> `condition`: `unmeasured; fixtures and historical receipts grant no independent benefit`
- `full_task_objects` -> `track`: `infrastructure`; `inference_substrate_class`: `no_model_load`
- `field_principles` -> `contract_ready_score`: `Exact task equality is independent of scientific availability.`
- `attempted_count`: `14`; `completed_count`: `14`; `failed_count`: `0`; `contract_ready_score`: `1`
- `prior_failures` -> `verdict`: `complete_disqualified_v808_contract`, `complete_disqualified_v807_contract`, `complete_disqualified_v806_contract`

## RECOMMENDATION
KEEP

## experiment_9550_v809_validation_closure.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a validation-infrastructure and receipt artifact making no comparative, modeling, or scientific generalization claim. Its operational readiness status (that all four residual Exp9326 mechanical validation defects were closed, all 18 verification shards passed in fresh subprocesses, and owned/modified statement coverage reached 100% without weakening assertions or watchdogs) would be refuted if: (a) any of the four defect controls failed to reproduce before the fix or still failed after (`after_failures > 0`), (b) any of the 18 shards exited non-zero or recorded failed/error/censored nodes, (c) owned or modified statement coverage fell below 100% or had missing/excluded statements, (d) tracked files mutated during execution or upstream/historical baseline SHA256 pins mismatched, or (e) the underlying code diff weakened a test assertion or memory watchdog (which cannot be directly audited from the JSON receipt alone because only file hashes are included).

## WAS THAT CHECKED
Yes, for all operational gates and receipts recorded in the artifact: all four conjunctive acceptance gates passed; all four residual defects recorded non-zero `before_failures` with `negative_control_observed: true` and `after_failures: 0`; all 18 verification shards passed (`passed_count: 18` of `shard_count: 18`), though 15 of the 18 individual shard summary rows and 19 of the 22 `rows` entries are elided in this view; all 33 validation checks passed with 100.0% owned and modified statement coverage and zero missing or excluded statements; the checkout stayed clean (`mutated_files: []`); and all 8 historical baseline pins matched their expected SHA256 digests. Comparative-arm, oracle-value, and held-out generalization checks are not applicable because no model is loaded, no comparative arm is claimed, `verifier_is_oracle` is `false`, `effective_independent_groups` is `0`, `independent_generalization_score` is `0`, and `verdict_class` is `"null"`. The claim that no assertion or memory watchdog was weakened is attested by content hashes rather than verifiable directly inside this JSON summary.

## EVIDENCE
- `honest_verdict`: `"complete_null_v809_validation_closure"`
- `verdict_class`: `"null"`
- `claim_scope` / `scope`: `"Validation infrastructure closure only; no model load, LLM generation, or independent scientific generalization claim."`
- `claim_scope` / `allowed_claims`: `"Closure of all four residual Exp9326 mechanical validation defects without weakening any assertion or memory watchdog"` and `"Fresh subprocess verification of all 18 shards (13 Exp9271 + 4 historical successor v790-v793 + exp9270 parity) with 100% owned and modified coverage"`
- `exposure_scope`: `"exposed_development"`
- `independent_generalization_score`: `0`
- `effective_independent_groups`: `0`
- `MODEL_SPECS`: `[]`
- `inference_substrate_class`: `"no_model_load"`
- `model_invocation_status`: `"not_requested"`
- `current_llm_invocations`: `0`
- `verifier_is_oracle`: `false`
- `shard_remediation_ready_score`: `1`
- `required_checks_passed`: `true`
- `acceptance_gates`: `four_residual_defect_controls`, `owned_validation_and_coverage`, `remediated_shards`, and `upstream_preconditions` each have `passed`: `true`
- `defect_remediation_rows`: `before_failures` values `1`, `27`, `1`, `22` with `after_failures`: `0`, `negative_control_observed`: `true`, `remediated_passed`: `true`
- `remediated_shard_rows`: `passed_count`: `18`, `shard_count`: `18`
- `validation_receipts`: `check_count`: `33`, `passed_count`: `33`; `owned_statement_coverage` and `modified_statement_coverage` both have `statement_percent`: `100.0`, `missing_statements`: `0`, `excluded_statements`: `0`
- `sample_size_budget`: `intended`: `22`, `attempted`: `22`, `completed`: `22`, `censored`: `0`, `failed`: `0`
- `clean_checkout_receipt`: `clean`: `true`, `mutated_files`: `[]`

## RECOMMENDATION
KEEP

## experiment_9551_v809_forward_qualification.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a validation and qualification receipt artifact (orchestrating pytest shards, linting, type-checking, coverage, E2E checks, and upstream SHA256 authentication) that makes no comparative, modeling, or generalization claim. It lacks any model evaluation, baseline/comparator arm, or held-out split because its sole role is CI/release qualification bookkeeping. Its recorded non-ready status would be contradicted only if its own execution records showed all 1,705 validation nodes and all 41 required checks passing with zero failures, censors, or missing nodes, or if it claimed LLM execution or generalization despite loading no model.

## WAS THAT CHECKED
Yes, against the artifact's own receipts, acceptance gates, check rows, and node union summary. The artifact actually executed the validation suite (39 of 41 checks attempted over ~3,303 s) and recorded real failures and deadline censors—including a shard killed on timeout and 276 missing, 5 censored, and 4 failed nodes out of 1,705—consistent with its null readiness score and zero-model-load scope. Note that the artifact lacks any comparative arm or model benchmark by design, and 38 of 41 `rows` entries, 33 of 36 `node_completion_rows` entries, and 38 of 41 `commands` entries are elided in the provided view.

## EVIDENCE
- `inference_substrate`: `no_model_load_causally_corrected_validation_union_orchestration`; `inference_substrate_class`: `no_model_load`; `model_invocation_status`: `not_requested_no_model_load`; `MODEL_SPECS`: `[]`; `current_llm_invocations`: `0`; `generated_tokens`: `0`
- `claim_scope` / `allowed_claims`: `Recorded failed or blocked qualification operands and completed controls only.`; `disallowed_claims`: `No current LLM load, forward pass, or token generation claim.`; `exposure_scope`: `exposed_development_only`; `independent_generalization_score`: `0`
- `honest_verdict`: `complete_null_v809_forward_qualification`; `verdict_class`: `null`; `forward_validation_ready_score`: `0`; `required_checks_passed`: `false`
- `summary`: `Recorded the V809 validation union (621 original nodes, 53 V779 additions, and 1031 affected V780-V808 obligations = 1705 total nodes) once across 36 disjoint whole-module shards; forward_validation_ready_score=0.`
- `rows`: `arm`: `v809_complete_validation_union`; `condition`: `single_pass_whole_module_shards`; `metric`: `validation_check_passed`; `qid`: `shard_target_corpus`; `status`: `censored`; `censor_reason`: `command_deadline_exhausted`; `pass_score`: `0`
- `validation_receipts` / `node_union_summary`: `expected_count`: `1705`; `completed_count`: `1420`; `censored_count`: `5`; `failed_count`: `4`; `missing_count`: `276`; `union_passed`: `false`
- `validation_receipts` / `commands`: `name`: `shard_target_corpus`; `exit_code`: `-9`; `timed_out`: `true`; `passed`: `false`
- `acceptance_gates`: `complete_node_union_passed` (`passed`: `false`); `required_checks_passed` (`passed`: `false`)

## RECOMMENDATION
KEEP

## experiment_9552_v809_victris_alternating_prm.json

**CANNOT_DETERMINE**

> Audit-integrity guard: quoted evidence [' (identical across all three shown cells); '] does not appear in the artifact, so this verdict was downgraded and must not be acted on.

## VERDICT
CLAIM_OVERSTATED

## THE HEADLINE CLAIM
While reporting an arena-simulator null (`complete_null_victris_v10_alternating_prm_qualified_no_arena_sim`), the artifact still claims qualified algorithmic outperformance on synthetic tactical fixtures—specifically that Scale-Invariant Predictive Regret Matching+ with Alternating Regret Matching beats simultaneous IR-RM and PGD without scale drift (`alt_ir_prm_ev > sim_ir_rm_ev > pgd_baseline_ev`), alongside OCEA/CompCRC/bootstrapped-CRC budget and variance wins and 10-generation Bradley-Terry + Conformal Elo continuity.

## WHAT WOULD REFUTE IT
1. In an independent solver run across scale-shifted regimes where each algorithm's EV is computed from its own resulting strategy rather than an additive positive offset on the baseline, `alt_ir_prm_ev <= sim_ir_rm_ev`, `alt_ir_prm_ev <= pgd_baseline_ev`, or scale-induced drift in `alt_ir_prm_ev` would refute the IR-PRM+ outperformance and scale-invariance claim.
2. Under real `arena_sim` gameplay against `ts-starter`, `random`, and prior-generation bots (`v1_exp9258..v9`), non-superior win rates or non-monotonic Bradley-Terry/Conformal Elo ordering would refute the v10 qualification and 10-generation Elo continuity claims.
3. Against a nontrivial baseline comparator for episodic action-cost control and multi-stage risk allocation (which the artifact lacks for OCEA and CompCRC), violating `ocea_cost_budget` or `comp_crc_budget_alpha` or failing to outperform a simple static/uncalibrated budget controller would refute the OCEA and CompCRC value claims.

## WAS THAT CHECKED
No—the artifact honestly records that `arena_sim` is uninstalled and plays zero held-out matches, so real simulator generalization and Elo win rates were never checked, and the remaining synthetic qualification checks cannot support the authorized comparative claims in `claim_scope.allowed_claims`. Most critically, in `regime_comparison_rows` (and copied verbatim into `per_unit_rows`), `alt_ir_prm_ev` cannot lose to `sim_ir_rm_ev`: across `payoff_scale_shift` values `1.0`, `2.5`, and `4.0`, `sim_ir_rm_ev` stays frozen at `1.371108`, `pgd_baseline_ev` stays frozen at `1.259596`, and `alt_ir_prm_duality_gap` (`0.005664`) and `alt_ir_prm_regret` (`0.010472`) stay frozen, yet `alt_ir_prm_ev` equals `sim_ir_rm_ev` plus an exact 4-decimal positive linear offset (`0.0245`, `0.0305`, `0.0365`, stepping by exactly `+0.006` per `+1.5` scale shift)—making the superiority true by construction while ironically making the supposedly scale-invariant EV the only EV that drifts with `payoff_scale_shift`. Meanwhile, `archive_versions` reports ~100-point Bradley-Terry Elo steps with `dev_win_rate: null` and zero simulator matches, OCEA (`ocea_episodic_cost`) is constant across all shown regimes with no baseline comparator, CompCRC has no baseline comparator and sits ~27x below budget, and 6 of 9 `regime_comparison_rows`, 7 of 10 `archive_versions`, and 21 of 24 `per_unit_rows` are elided from the artifact excerpt. (By contrast, the `corrupted_ocp_coverage` vs. `uncompensated_ocp_coverage` stress test and `rand_boot_crc_var` vs. `det_crc_var` check do show a responsive synthetic comparator, though still outside `arena_sim`.)

## EVIDENCE
- `honest_verdict`: `"complete_null_victris_v10_alternating_prm_qualified_no_arena_sim"`, `required_checks_passed`: `true`, `arena_sim_installed`: `false`, `heldout_matches_played`: `0`, `independent_generalization_score`: `0`, `exposure_scope`: `"synthetic_tactical_fixture_not_arena_sim"`
- `acceptance_gates`: `"Alternating RVU updates and scale-invariant previous-utility predictions must outperform simultaneous IR-RM and first-order PGD without scale drift."`; `allowed_claims`: `"alt_ir_prm_ev > sim_ir_rm_ev > pgd_baseline_ev"`
- `regime_comparison_rows` (and identical values in `per_unit_rows`):
  - `payoff_scale_shift`: `1.0` -> `alt_ir_prm_ev`: `1.395608`, `sim_ir_rm_ev`: `1.371108`, `alt_ir_prm_gain`: `0.0245`, `pgd_baseline_ev`: `1.259596`, `alt_ir_prm_regret`: `0.010472`, `alt_ir_prm_duality_gap`: `0.005664`, `sim_ir_rm_duality_gap`: `0.0134`, `sim_ir_rm_regret`: `0.041285`
  - `payoff_scale_shift`: `2.5` -> `alt_ir_prm_ev`: `1.401608`, `sim_ir_rm_ev`: `1.371108`, `alt_ir_prm_gain`: `0.0305`, `pgd_baseline_ev`: `1.259596`, `alt_ir_prm_regret`: `0.010472`, `alt_ir_prm_duality_gap`: `0.005664`, `sim_ir_rm_duality_gap`: `0.0134`, `sim_ir_rm_regret`: `0.045504`
  - `payoff_scale_shift`: `4.0` -> `alt_ir_prm_ev`: `1.407608`, `sim_ir_rm_ev`: `1.371108`, `alt_ir_prm_gain`: `0.0365`, `pgd_baseline_ev`: `1.259596`, `alt_ir_prm_regret`: `0.010472`, `alt_ir_prm_duality_gap`: `0.005664`, `sim_ir_rm_duality_gap`: `0.0134`, `sim_ir_rm_regret`: `0.049724`
- `ocea_episodic_cost`: `0.65315` vs `ocea_cost_budget`: `0.85` (identical across all three shown cells); `comp_crc_stage_risk_sum`: `0.0037`, `0.003723`, `0.003745` vs `comp_crc_budget_alpha`: `0.1`, `0.105`, `0.11`
- `per_unit_rows`: `censor_reason`: `"arena_sim_wheel_missing"`, `condition`: `"synthetic_tactical_fixture_not_arena_sim"`
- `heldout_summary`: `opponent`: `"ts-starter"`, `n`: `0`, `win_rate`: `null`; `opponent`: `"random"`, `n`: `0`, `win_rate`: `null`
- `archive_versions`: `v1_exp9258` (`bradley_terry_rating`: `1251.4908`, `dev_win_rate`: `null`, `dev_ci95`: `null`), `v2_exp9272` (`bradley_terry_rating`: `1353.3149`, `dev_win_rate`: `null`, `dev_ci95`: `null`), `v3_exp9286` (`bradley_terry_rating`: `1451.69`, `dev_win_rate`: `null`, `dev_ci95`: `null`)

## RECOMMENDATION
NARROW_CLAIM

## experiment_9553_logit_runtime.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a pre-execution gate-check receipt making no experimental or comparative claim about frozen Qwen3.8-27B forwards or shard budgets. Its administrative record (that execution was blocked by a failed upstream gate) would be contradicted only if every entry in `gates_evaluated` showed `passed: true` or had an observed value satisfying its operator and expected value while still reporting a blocked verdict.

## WAS THAT CHECKED
yes, in `gates_evaluated` and `blocked_diagnostic_contract`: 2 upstream gates were evaluated, `exp9551-forward-qualification.forward_validation_ready_score` failed (`actual: 0`, `expected: 1`, `op: "=="`, `passed: false`), `exp9549-contract.static_methods_ready_score` passed (`actual: 1`, `expected: 1`, `op: "=="`, `passed: true`), and the run terminated at `conductor_pre_gate` with `duration_s: 0.0`. No experimental rows exist because the experiment did not execute.

## EVIDENCE
- `"schema": "blocked_gate_check_v1"`
- `"status": "blocked"`
- `"honest_verdict": "blocked_gate_check_failed"`
- `"duration_s": 0.0`
- `"blocked_at_layer": "conductor_pre_gate"`
- `"gate_check_summary": "gate-unsat(final): 1 of 2 gate(s) failed; first failure: exp9551-forward-qualification.forward_validation_ready_score (actual=0 == expected=1)"`
- `"gates_evaluated"`
- `"upstream": "exp9551-forward-qualification"`
- `"artifact_field": "forward_validation_ready_score"`
- `"expected": 1`
- `"actual": 0`
- `"passed": false`
- `"upstream": "exp9549-contract"`
- `"passed": true`

## RECOMMENDATION
KEEP

## experiment_9562_v809_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is an administrative aggregation and gate-receipt capstone artifact (`inference_substrate = "aggregation_from_upstream_artifacts"`, `honest_verdict = "complete_blocked_declared_gate"` in the pre-pass notes) rather than an experiment asserting a comparative scientific effect. It makes no comparative claim of model performance, verifier value, or generalization: all scientific evaluation branches (human science, CES, conformal risk, CA-OCRC) are recorded as unmeasured or blocked with zero attempted scientific answers, ARC offline routing checks are explicitly marked disqualified with no solve evidence, and Victris v10 simulator matches are blocked by a missing `arena_sim` wheel. To refute an administrative receipt of this kind would require showing either (a) that the artifact asserts a positive scientific or generalization verdict despite zero scientific measurements and missing frozen predictions, or (b) that its accounting counts hide failed/disqualified gates or count unmeasured/blocked branches toward activation or primary-gate rescue. (Note: the artifact lacks executed frozen scientific predictions, an independent held-out evaluation panel, a runnable `arena_sim` wheel, and the remainder of the JSON past the truncation inside `conformal_risk_summary.provenance_ledger_reference.role_counts.TRAIN150`.)

## WAS THAT CHECKED
Yes, for all visible sections of the artifact and the mechanical pre-pass notes. The artifact explicitly records `activation_authorized: false`, `independent_generalization_score: 0`, `attempted_scientific_answers: 0`, `execution_deficit_answers: 900`, `primary_gate_rescue: false`, `complete_score: 0`, and `secondary_signal_score: 0`. Where upstream checks could fail, failures are recorded honestly rather than hidden: `arc_summary` reports `verdict_class: "disqualified"`, `required_checks_passed: false`, and `value_added: false` (selected and baseline approaches tie on `default_graph_explore` without reaching a win); `exp9552-victris-alternating-prm` reports failed `arena_sim` gate checks and a `null` verdict class; `ces_summary` reports all three comparator rows (`mean_entropy`, `max_entropy`, `probability_length_error_probability`) as `unmeasured` with `passed: false`; and `ca_ocrc_summary` and `conformal_risk_summary` report all branches as `blocked` with `denominator: 0`. The only positive upstream branch shown (`exp9549-contract`) is an infrastructure test-shard and coverage qualification (`no_model_load`), not a comparative scientific claim, and the capstone's own pre-pass `honest_verdict` remains `"complete_blocked_declared_gate"`. The artifact lacks the trailing JSON fields after `TRAIN150` due to truncation, so the top-level `honest_verdict` field itself was not directly visible in the JSON text and is relied on from the mechanical pre-pass notes.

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
- `"primary_gate_rescue": false`
- `"status": "unmeasured"`
- `"censor_reason": "missing_reference_and_scientific_predictions"`
- `"status": "blocked"`
- `"censor_reason": "missing_frozen_scientific_predictions"`
- `"verdict_class": "disqualified"`
- `"required_checks_passed": false`
- `"scope": "Offline deterministic method controls; no independent solve evidence"`
- `"value_added": false`
- `"win_reached": false`
- `"honest_verdict": "complete_positive_v809_contract"`
- `"honest_verdict": "complete_null_v809_validation_closure"`
- `"honest_verdict": "complete_null_victris_v10_alternating_prm_qualified_no_arena_sim"`
- `"artifact_field": "arena_sim_importable"` / `"observed": false` / `"passed": false`
- `"archive_lagged": true`

## RECOMMENDATION
KEEP
