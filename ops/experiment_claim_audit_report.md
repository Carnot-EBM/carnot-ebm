# Experiment claim-refutation audit

One question per artifact: what would REFUTE the headline claim, and was that
checked? Fabrication is out of scope (adversarial_verify covers it); this audit
targets claims that are true by construction, circular, in-sample, baseline-weak,
or contradicted by their own rows.

This audit never edits an artifact and never blocks anything. It surfaces; the
operator decides. Verdicts downgraded to CANNOT_DETERMINE by the audit-integrity
guard rest on evidence the reviewer could not have read -- do NOT act on them.

**PARTIAL RUN** -- wall-clock budget 750s exhausted after 6 of 8 artifact(s).

| verdict | count |
|---|---|
| CLAIM_SUPPORTED | 2 |
| CLAIM_OVERSTATED | 1 |
| NO_CLAIM | 3 |

## experiment_9879_v834_gsmplus_logits_c.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This artifact is a sealed data-collection and readiness receipt for GSMPlus shard C (`600:900`), not a comparative or evaluative study: it opens no ground-truth labels, lacks any comparator arms, baselines, or downstream accuracy/verification metrics, and makes no empirical claim about method quality or generalization. There is therefore no comparative headline claim to refute. Treated strictly as an operational collection receipt, it would be falsified by incomplete shard items, missing or failed forward passes against the 600-collection / 8-validation budget, a non-zero `spot_check_max_abs_logit_error`, or any label access / opened evaluator vault.

## WAS THAT CHECKED
Not applicable for a comparative claim, because the artifact lacks labels, evaluation metrics, and comparator arms by design (sealed feature collection prior to vault evaluation). For its operational receipt checks, yes: `per_unit_rows` and `rows` record 300 completed items (`item_count` 300), `current_work_receipts` records 608 completed forward calls (`600` collection plus `8` validation) with `0` failures and `0` generated tokens, `spot_check_max_abs_logit_error` is `0.0`, `label_access_count` is `0`, `evaluator_vault_opened` is `false`, `label_files_unopened` is `true`, and owned checks (`ast_importers`, `owned_pytest`, `ruff`) passed with `100.0`% `owned_statement_coverage` (the separate repo-wide `health_run` timed out with `affects_gate` set to `false`).

## EVIDENCE
- `"shard_id": "C"`, `"item_range": "600:900"`, `"item_count": 300`, `"forward_count": 600`
- `"evaluator_vault_opened": false`, `"label_access_count": 0`, `"label_files_unopened": true`
- `"generated_tokens": 0`, `"forward_calls_completed": 608`, `"forward_calls_failed": 0`
- `"gsmplus_logits_c_ready_score": 1`, `"spot_check_forward_count": 8`, `"spot_check_max_abs_logit_error": 0.0`
- `"delta_prm_diagnostics"` with `"scope": "diagnostic only"`
- `"per_unit_rows"` and `"rows"` entries containing `"status": "completed"` and `"absolute_metric": 1.0`
- `"shard_features_reference"`, `"raw_pairs_manifest_reference"`, `"work_reference"`
- `"honest_verdict": "complete_positive_v834_gsmplus_logits_c"`, `"verdict_class": "positive"`

## RECOMMENDATION
KEEP

## experiment_9880_v834_gsmplus_admission.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a scaffolding and data-admission receipt artifact making no comparative, modeling, or empirical performance claim (no model inference, no training, no evaluator labels, and no comparator arms are evaluated). For the narrow operational admission receipt it records, readiness would be falsified by non-zero float64 cold-reduction drift (`max_abs_recompute_diff > 0`), failed upstream shard/cohort authentication, evaluator label access (`evaluator_vault_opened: true` or `label_access_count > 0`), incomplete or duplicate item coverage outside 900 balanced items across the five perturbation types, or a failing gating check.

## WAS THAT CHECKED
Yes, for the admission-receipt invariants: upstream authentication, 900-item coverage across all five perturbation types (180 each), unopened evaluator labels, zero model loads/tokens, no training started, schema verification, zero recomputation diff (`0.0` overall and on the three visible rows), and owned pytest/ruff/format gates are recorded in `preconditions_checked`, `perturbation_type_counts`, `current_work_receipts`, `per_unit_rows`/`rows`, and `gate_check_summary` (note that 90 additional rows and 7 gate checks are elided in the excerpt, and the separate non-gating `health_run` `repository_health` check timed out at 120s with `affects_gate: false`). No comparative method-versus-baseline hypothesis was tested because none is claimed.

## EVIDENCE
- `"task_classification": "synthesis_only"`
- `"task_id": "exp9880-gsmplus-admission"`
- `"honest_verdict": "complete_positive_v834_gsmplus_admission"`
- `"gsmplus_admission_ready_score": 1`
- `"inference_substrate_class": "no_model_load"`
- `"operation": "authenticated_archived_tensor_reduction"`
- `"model_invoked": false`
- `"generated_tokens": 0`
- `"performed": false`
- `"training_started": false`
- `"evaluator_vault_opened": false`
- `"label_access_count": 0`
- `"evaluator_labels_unopened": true`
- `"archived_raw_pairs_authenticated": true`
- `"exact_900_item_coverage": true`
- `"max_abs_recompute_diff": 0.0`
- `"pacr_cold_schema_verified": true`
- `"CoLD": "answer/conditional and answer/unconditional length ratios; residualization deferred"`
- `"scope": "conditional-versus-unconditional step likelihood-gain diagnostic only; not the paper's reference-answer prefix reward"`

## RECOMMENDATION
KEEP

## experiment_9881_v834_gsmplus_prospective_energy.json

**CLAIM_OVERSTATED**

## VERDICT
CLAIM_OVERSTATED

## THE HEADLINE CLAIM
The artifact emits a `complete_positive` headline verdict (`complete_positive_v834_gsmplus_prospective_static`) for a 14-arm GSM-Plus prospective static energy experiment whose primary arm is `localized_contrastive_energy`.

## WHAT WOULD REFUTE IT
A prospective positive claim would be refuted if, on the held-out prospective `TEST300` split, `localized_contrastive_energy` failed to beat cheaper non-energy or rival baselines (`length_only`, `probability_length_rich`, `legacy_raw_energy`, `combined_rich`, `kan_tsl_energy`) on discrimination, calibration, or certified accepted-coverage at controlled risk, or violated its certified risk target. Even on `CAL150`, a value claim for `localized_contrastive_energy` or e-closure recertification would be refuted if e-closure failed to strictly enlarge any action set beyond baseline CRC, if trivial comparators (`length_only`, `energy_donor`) also passed certification by construction, or if `localized_contrastive_energy` tied or lost to rival arms such as `combined_rich`, `kan_tsl_energy`, or `probability_length_rich`. The artifact lacks any `TEST300` evaluation entirely, lacks any predictive-merit failure gate (only a readiness/sealing check is scored), and is truncated before the `probability_length_rich` and `svgp_kan_energy` e-closure entries and any keys alphabetically after `pure_cal150_eclosure_summary_2610_35821`.

## WAS THAT CHECKED
No for prospective generalization: `TEST300` labels were never accessed (`test300_labels_accessed` is `false`; only 600 labels across `TRAIN450` and `CAL150` out of 900 independent seed questions were read), and the run only executed head fitting, OOF calibration, `CAL150` diagnostics/certification, and prediction sealing (`gsmplus_static_predictions_ready_score` = `1`). That readiness/sealing procedure cannot fail on empirical prospective merit, yet downstream aggregation reads the `complete_positive` verdict token rather than the buried hedges. On `CAL150`, the checks that were run do not support a positive comparative claim either: in `pure_cal150_eclosure_summary_2610_35821`, `certified` is `true` by construction for every visible arm at every target—including `length_only` and `energy_donor` at `alpha` = `0.1`, which trivially certify by returning `safe_endpoint` = `-1.0` (`accepted_count` = `0`)—while `strictly_enlarged_action` is `false` across all visible arms and targets. In the visible `CAL150` comparisons, `localized_contrastive_energy` (`primary_arm`) ties `kan_tsl_energy` (`68` vs `68`) and trails `combined_rich` (`68` vs `74`) at `alpha` = `0.1`, and in `conformal_thinking_dual_threshold_summary_2602_03814` (explicitly marked diagnostic-only, with adaptive reasoning and compute savings unmeasured) it decides fewer items (`15` accept, `21` reject, `2` premature reject) than both `combined_rich` (`21` accept, `33` reject) and `kan_tsl_energy` (`27` accept, `40` reject). Although the artifact text is truncated mid-way through `pure_cal150_eclosure_summary_2610_35821`, the visible `test300_labels_accessed` and `label_access_count` fields already establish that no prospective `TEST300` evaluation occurred.

## EVIDENCE
- `"honest_verdict": "complete_positive_v834_gsmplus_prospective_static"`
- `"gsmplus_static_predictions_ready_score": 1`
- `"operation": "cpu_gsmplus_head_fit_oof_calibrate_seal"`
- `"test300_labels_accessed": false`
- `"label_access_count": 600`
- `"label_access_roles"`, `"TRAIN450"`, `"CAL150"`
- `"independent_seed_question_count": 900`
- `"prediction_seal_reference"`
- `"model_loaded": false`
- `"generated_tokens": 0`
- `"primary_arm": "localized_contrastive_energy"`
- `"arm_count": 14`
- `"conformal_thinking_dual_threshold_summary_2602_03814"`: `"diagnostic_only": true`, `"adaptive_reasoning_measured": false`, `"compute_savings_measured": false`, `"calibration_role": "CAL150 diagnostic only"`
- Under `"conformal_thinking_dual_threshold_summary_2602_03814"`: `"localized_contrastive_energy"` has `"accept_count": 15`, `"reject_count": 21`, `"continue_count": 114`, `"premature_reject_count": 2`, `"wrong_accept_count": 0`; `"combined_rich"` has `"accept_count": 21`, `"reject_count": 33`, `"continue_count": 96`, `"premature_reject_count": 3`, `"wrong_accept_count": 0`; `"kan_tsl_energy"` has `"accept_count": 27`, `"reject_count": 40`, `"continue_count": 83`, `"premature_reject_count": 2`, `"wrong_accept_count": 1`; `"probability_length_rich"` has `"accept_count": 7`, `"reject_count": 20`, `"continue_count": 123`, `"premature_reject_count": 0`, `"wrong_accept_count": 0`
- Under `"pure_cal150_eclosure_summary_2610_35821"`: `"safe_endpoint": -1.0`, `"conditional_accepted_risk_certificate": false`, `"strict_improvement_guaranteed": false`, `"certified": true`, `"strictly_enlarged_action": false`
- Under `"pure_cal150_eclosure_summary_2610_35821"` at `"alpha": 0.1`: `"length_only"` and `"energy_donor"` have `"accepted_count": 0`, `"baseline_threshold": -1.0`, `"certified": true`, `"threshold": -1.0`; `"localized_contrastive_energy"` has `"accepted_count": 68`; `"kan_tsl_energy"` has `"accepted_count": 68`; `"combined_rich"` has `"accepted_count": 74`

## RECOMMENDATION
NARROW_CLAIM

## experiment_9882_v834_gsmplus_shifted_self_learning.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
Because this is a pre-unblinding online-fitting, prediction-sealing, and diagnostic receipt artifact making no comparative efficacy claim (setting `honest_verdict` to null while `TEST300` remains blinded), there is no comparative headline claim to refute. Its receipt and blinding invariants would be refuted by any access to `TEST300` labels, non-zero crash-recovery divergence, shadow tracks altering learner state hashes or predictions, missing stream blocks, or a positive verdict claiming that descriptive `STREAM450` Brier differences establish held-out generalization. The artifact lacks unblinded `TEST300` efficacy evaluation, statistical uncertainty/significance comparisons against serious rivals (such as `adaptive_probability_length_rich`), and live model inference, which would be required before any comparative efficacy claim could be evaluated.

## WAS THAT CHECKED
yes, for the blinding, sealing, non-interference, and determinism receipts: `preconditions_checked`, `test300_labels_accessed`, and `test300_label_access_count` verify `TEST300` remained blinded; `crash_recovery_exit_73_verified` and `crash_recovery_max_abs_diff` verify deterministic crash/resume; `carried_shadow_summaries` verifies identical `learner_state_hash_before` and `learner_state_hash_after` with `non_interfering` true; and `gate_check_summary` plus `owned_statement_coverage` verify owned tests and coverage (`health_run` timed out on `repository_health` with `affects_gate` false). Held-out `TEST300` comparative efficacy was not checked here because `TEST300` is intentionally kept blinded for downstream evaluation.

## EVIDENCE
- `honest_verdict`: `"complete_null_v834_gsmplus_shifted_learning"`
- `claim_scope`: `"descriptive prequential STREAM450 shift adaptation only; TEST300 remains blinded"`
- `task_classification`: `"synthesis_only"`
- `inference_substrate`: `"no_model_load_v834_gsmplus_shifted_self_learning"`, `model_invoked`: `false`, `generated_tokens`: `0`
- `test300_labels_accessed`: `false`, `test300_label_access_count`: `0`, `label_access_roles`: `"TRAIN450"`, `"CAL150"`
- `preconditions_checked`: `no_model_load`: `true`, `no_test_labels`: `true`, `roles_validated`: `true`, `upstream_authenticated`: `true`
- `gsmplus_online_predictions_ready_score`: `1`, `online_prediction_seal_reference`, `online_test_prediction_reference`, `fitted_online_heads_reference`
- `crash_recovery_exit_73_verified`: `true`, `crash_recovery_max_abs_diff`: `0.0`, `completed_blocks`: `15`, `stream_item_count`: `450`
- `comparable_blocks_2_through_15_brier`: `"adaptive_localized_energy": 0.15964885313541674`, `"adaptive_probability_length_rich": 0.16468327582180634`, `"frozen_prmbench_prior": 0.24036233578764848`
- `carried_shadow_summaries`: `affects_predictions`: `false`, `affects_updates`: `false`, `non_interfering`: `true`, `target_certificate_claimed`: `false`, `"HONEST_HEURISTIC: descriptive paper-inspired proxies; no paper reproduction or distribution-free coverage guarantee"`
- `learner_state_hash_before`: `"sha256:3adf0ab15394ce38a7099ed9035c4dd2efebb467670371ed5ab279419ff71378"`, `learner_state_hash_after`: `"sha256:3adf0ab15394ce38a7099ed9035c4dd2efebb467670371ed5ab279419ff71378"`
- `health_run`: `affects_gate`: `false`, `"repository_health"`, `timed_out`: `true`

## RECOMMENDATION
KEEP

## experiment_9883_v834_gsmplus_decision_audit.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
The GSM-Plus TEST300 decision audit yields a complete null (`complete_null_v834_gsmplus_decision_audit`, `independent_generalization_score: 0`), finding no independent generalization win for the candidate localized contrastive energy / adaptive energy methods over the `probability_length_rich` control.

## WHAT WOULD REFUTE IT
This null claim would be refuted if the artifact's own TEST300 rows showed the primary energy arm (`localized_contrastive_energy`, or its adaptive/transfer variants) outperforming the strong `probability_length_rich` baseline on held-out discrimination, calibration, or selective acceptance (higher AUROC, lower Brier, and higher coverage at equal or lower accepted error) or achieving certified tight risk control (e.g., alpha 0.1 or 0.2); or if the null were an artifact of a broken/degenerate evaluation where the primary arm could not possibly have won (such as degenerate class balance, zero valid predictions, or a missing/broken pipeline).

## WAS THAT CHECKED
Yes, on the full 300-item TEST300 split (`sample_size: 300`, `error_count: 150`, exact 50/50 balance, `verifier_is_oracle = false`, and no pre-pass `FALSE_NEGATIVE_RISK` or circularity flags). In `cold_length_tertile_slices.raw_arm_metrics` and `residual_arm_metrics` (with `TRAIN450` residualization frozen before `TEST300` label access and `authentication_monotonic_timestamp_ns` preceding `label_open_monotonic_timestamp_ns`), the primary arm `localized_contrastive_energy` produces real, non-degenerate predictions (AUROC 0.854, 37 accepts, 42 rejects) but strictly loses to the serious baseline `probability_length_rich` on every metric: raw AUROC (0.854 vs 0.8883), raw Brier (0.1554 vs 0.1373), accepted count (37 vs 87), accepted error (0.1081 vs 0.1034), and length-residualized AUROC (0.8539 vs 0.8862) and Brier (0.1555 vs 0.1382). Across all three 100-item length tertiles (`short`, `medium`, `long`, covering all 300 TEST300 items), the online energy arms (`adaptive_localized_energy`, `adaptive_kan_tsl_refit`) likewise lose to `adaptive_probability_length_rich` on aggregate Brier and accepted error, all six frozen transfer arms accept 0–1 items total, all shown `crc_feasibility_2606_29054` cells fail feasibility, and `lane_a_certification_test300.safer_clopper_pearson_cal150` shows `combined_rich` failing certification at alpha 0.1 and 0.2. Note that this artifact excerpt is truncated mid-key inside `lane_a_certification_test300`, so the gated (`affects_gate: true`) paired-bootstrap block (`authenticated_independent_claim_paired_bootstrap`, 10000 draws) and formal gate criteria are not present in the truncated tail (all shown diagnostic blocks carry `affects_gate: false`), and `combined_rich` does show lower mean Brier than `probability_length_rich` across the three tertiles while accepting fewer items (54 vs 87). Even so, the full-TEST300 primary-vs-control rows are present and decisively substantiate the honest null verdict.

## EVIDENCE
- `"honest_verdict": "complete_null_v834_gsmplus_decision_audit"`
- `"independent_generalization_score": 0`
- `"gsmplus_audit_complete_score": 1`
- `"authentication_monotonic_timestamp_ns": 1862113737330544`
- `"label_open_monotonic_timestamp_ns": 1862113755261878`
- `"residualizer_fit_role": "TRAIN450 scores/length only; frozen before TEST300 label access"`
- `"sample_size": 300`, `"error_count": 150`
- `raw_arm_metrics` for `localized_contrastive_energy`: `"auroc": 0.854`, `"brier": 0.1554221622965837`, `"accepted_count": 37`, `"accepted_error": 0.10810810810810811`
- `raw_arm_metrics` for `probability_length_rich`: `"auroc": 0.8882666666666666`, `"brier": 0.13725590248413566`, `"accepted_count": 87`, `"accepted_error": 0.10344827586206896`
- `residual_arm_metrics` for `localized_contrastive_energy`: `"auroc": 0.8539111111111111`, `"brier": 0.1555377879461011`, `"probability_cut_accepted_error": 0.1111111111111111`
- `residual_arm_metrics` for `probability_length_rich`: `"auroc": 0.8862222222222222`, `"brier": 0.13822679691205414`, `"probability_cut_accepted_error": 0.03225806451612903`
- `crc_feasibility_2606_29054`: `"certification_claimed": false`, `"betting_e_crc_feasible": false`, `"empirical_bernstein_feasible": false`, `"hoeffding_feasible": false`
- `lane_a_certification_test300`: `"calibration_certified": false` (for `combined_rich` at `"0.1"` and `"0.2"`)

## RECOMMENDATION
KEEP

## experiment_9884_v834_gsmplus_complete_cost.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
Across three fresh sequential GPU1 processes on the first 100 sealed GSM-Plus TEST300 requests, the native pad512 Qwen3.8-27B runtime achieves exact cross-process probability determinism and exact probability/decision parity with frozen Exp9881 expectations and native CAL150 policies while completing end-to-end service-cost, adaptation-guard-overhead, and Amdahl-ceiling accounting with zero TEST300 label access.

## WHAT WOULD REFUTE IT
Any of the following in the artifact's own data would falsify the claim: (1) non-zero cross-process probability drift (`cross_process_max_abs_diff > 0` or `max_cross_process_prob_diff > 0`) across the three fresh GPU1 processes; (2) any mismatch against frozen Exp9881 probabilities or native CAL150 decisions (`exact_expected_match_rate < 1.0` or `native_decision_parity_rate < 1.0`); (3) failed, cancelled, or missing live forward passes (`completed_forwards < intended_forwards`, `forward_calls_failed > 0`, or unmeasured GPU telemetry); (4) diagnostic guard interference or serialization drift (`noninterference == false` or `readback_exact == false`); (5) test-set leakage (`evaluator_vault_opened == true` or `test300_label_access_count > 0`); or (6) an unsupported efficacy or local speedup claim smuggling beyond the stated scope. (Note: the artifact does not test TEST300 predictive efficacy, per-paper individual timings for the five bundled diagnostic tracks, or local external-hardware speedups, and explicitly excludes them from its claim scope.)

## WAS THAT CHECKED
Yes. All falsification paths for the stated scope were directly tested and reported:
- Cross-process determinism and parity against authenticated Exp9881/CAL150 references were checked across 3 separate OS processes (`process-0`, `process-1`, `process-2`), 600 live GPU1 teacher-forced forwards (zero generated tokens, 100% GPU utilization logged), and 16,800 probability comparisons, yielding `0.0` max diff and `1.0` match/decision parity.
- Service cost and adaptation guard overhead were measured with disjoint monotonic clocks across all 300 `warm_uncached` and 300 `cached_head_only` unit rows, 15 adaptation blocks (75 updates), and separate `eclosure`/`fst_cp` calls, with `noninterference` and `readback_exact` verified true.
- Leakage controls (`evaluator_vault_opened`, `test300_label_access_count`, `test_label_access_count`, `cal150_access_for_sequence`) were checked and verified clean (`false` / `0`), and `verifier_is_oracle` is `false`.
- Scope discipline holds throughout: `local_speedup_claim` is `false` for every Amdahl component and external hardware lead (`external_estimate_only`), `eclosure` candidly reports `strictly_enlarged_action: false`, and `fst_cp` candidly reports `certified: false` at `alpha = 0.1`.
- Milestone gates (`owned_pytest`, `coverage_combine`, `ruff`, 100% owned statement coverage) passed; non-gating `health_run` failures (`historical_fever_e2e` and a `repository_health` pytest timeout, with `affects_gate: false` under `current_milestone_only_v1`) are unrelated to GSM-Plus 9884 and do not contradict its parity or cost claim.

## EVIDENCE
- `honest_verdict`: `"complete_positive_v834_gsmplus_complete_cost"`, `verdict_class`: `"positive"`
- `claim_scope`: `"Native probability parity and measured service cost; no TEST efficacy or local external-hardware acceleration claim."`
- `cross_process_max_abs_diff`: `0.0`, `max_cross_process_prob_diff`: `0.0`, `exact_expected_match_rate`: `1.0`, `native_decision_parity_rate`: `1.0`
- `sample_size_budget`: `completed_forwards`: `600`, `intended_forwards`: `600`, `fresh_processes`: `3`, `independent_questions`: `100`, `probability_comparisons`: `16800`
- `current_work_receipts`: `forward_calls_completed`: `200`, `forward_calls_failed`: `0`, `model_loads_completed`: `1`, `model_invoked`: `true` (for `process-0`, `process-1`, `process-2`)
- `rows`: `boundary`: `"warm_uncached"` (`n`: `300`, `mean_wall_time_s`: `1.8234940207975656`, `wall_time_s`: `547.0482062392697`) and `boundary`: `"cached_head_only"` (`n`: `300`, `mean_wall_time_s`: `0.0006595744569119081`, `wall_time_s`: `0.1978723370735724`)
- `adaptation_guard_overhead`: `complete_clock_s`: `5.647989492`, `guard_bundle`: `0.015372898`, `eclosure`: `0.001817875`, `minimum_support_oof_quantile_fst_cp`: `0.000639872`, `noninterference`: `true`, `readback_exact`: `true`
- `service_cost_ready_score`: `1`, `adaptation_cost_ready_score`: `1`, `cost_inventory_ready_score`: `1`
- `evaluator_vault_opened`: `false`, `test300_label_access_count`: `0`, `test_label_access_count`: `0`, `verifier_is_oracle`: `false`
- `local_speedup_claim`: `false`, `evidence_class`: `"external_estimate_only"`, `strictly_enlarged_action`: `false`, `percent_covered`: `100.0`, `gate_policy`: `"current_milestone_only_v1"`, `affects_gate`: `false`

## RECOMMENDATION
KEEP

## experiment_9885_v834_gsmplus_rust_parity.json

**NOT_REVIEWED_BUDGET**

## experiment_9886_v834_capstone.json

**NOT_REVIEWED_BUDGET**
