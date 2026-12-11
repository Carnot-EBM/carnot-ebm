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
| NO_CLAIM | 5 |
| CANNOT_DETERMINE | 2 |

## experiment_10082_v849_ragtruth_data2txt_logits_c.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
There is no comparative or scientific efficacy claim to refute: this is a data-collection and archival receipt for shard C (items 400–599) of RAGTruth data2txt teacher-forced logits, with no evaluation labels, no generation, no training, no model-vs-baseline comparison, and no scientific hypothesis under test. If downstream aggregation were to misread `"honest_verdict": "complete_positive_v849_ragtruth_data2txt_logits_c"` or `"verdict_class": "positive"` as an empirical efficacy win, the artifact lacks evaluation labels, baselines/rivals, and any held-out scoring metric to support one. For the operational collection receipt itself, refutation would be a nonzero `spot_check_max_abs_logit_error`, a nonzero `checkpoint_resume_max_abs_diff`, failed or missing forward calls (`forward_calls_completed` < 402 or `forward_calls_failed` > 0), any row with `status` other than `"completed"`, or a failed owned gate.

## WAS THAT CHECKED
Yes for the operational receipt checks: the artifact records 402 completed live forwards with 0 failures (`invocation_counts` and `total_live_forwards`), 0.0 `spot_check_max_abs_logit_error`, 0.0 `checkpoint_resume_max_abs_diff`, 100.0% `owned_statement_coverage`, and passing `ast_importers`, `owned_pytest`, and `coverage_combine` gates (`gate_check_summary`), while noting that 197 of 200 `per_unit_rows` and 8 of 11 `gate_check_summary` entries are elided in this view and the repo-wide `health_run` (`repository_health`) timed out (`affects_gate: false`). No scientific or comparative evaluation was checked, because none is attempted (`label_access_count: 0`, no comparator arms, no evaluation metrics).

## EVIDENCE
- `"methodology": "Authenticated public prompts; C2 memory clear and 1024 padded inputs in 512 token batches. Two teacher-forced passes per answer. Exact fresh forwards, float32 archives and atomic checkpoint replay. No evaluation labels, generation, training or scientific efficacy claim."`
- `"honest_verdict": "complete_positive_v849_ragtruth_data2txt_logits_c"`
- `"verdict_class": "positive"`
- `"ragtruth_data2txt_logits_c_ready_score": 1.0`
- `"label_access_count": 0`
- `"generated_tokens": 0`
- `"inference_substrate_class": "model_load_no_generation"`
- `"small_ebm_training"` / `"performed": false`
- `"shard_item_count": 200`, `"slice_start": 400`, `"slice_end": 600`, `"collection_forwards": 400`, `"spot_check_forwards": 2`, `"total_live_forwards": 402`
- `"forward_calls_completed": 402`, `"forward_calls_failed": 0`
- `"spot_check_max_abs_logit_error": 0.0`
- `"checkpoint_resume_max_abs_diff": 0.0`
- `"absolute_metric": 1.0`, `"status": "completed"`
- `"affects_gate": false`, `"name": "repository_health"`, `"passed": false`, `"timed_out": true`

## RECOMMENDATION
KEEP

## experiment_10083_v849_ragtruth_data2txt_admission.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a dataset-synthesis and admission receipt artifact (`synthesis_only`), not a comparative scientific experiment; it makes no claim of method efficacy, generalization, or improvement over any baseline, and it lacks labels, model runs, comparator arms, and efficacy metrics. What would falsify its operational admission receipt (`ragtruth_data2txt_admission_ready_score` = 1) would be any missing or duplicate items/sources in the 600-item cohort, any NaN or Inf values in the synthesized diagnostics, any non-zero recomputation error on the 60 raw conditional/unconditional logit pairs, any unauthorized label access (`label_access_count` > 0 or `evaluator_vault_opened` = true), or any failed milestone gate check.

## WAS THAT CHECKED
Yes, for the operational admission receipt. Item and source integrity across the 600 admitted items (`TRAIN240` = 240, `CAL180` = 180, `TEST180` = 180) was checked with zero missing items, zero duplicate item or source IDs, and zero NaN/Inf values. Sixty raw logit pairs were verified and cold-replayed with `max_abs_recompute_diff` = 0.0, label isolation was recorded (`evaluator_vault_unopened` = true, `label_access_count` = 0), and milestone gates (`ast_importers`, `owned_pytest`, `ruff`, plus 7 elided gate entries; 100.0% owned statement coverage) passed. A non-gating full-repo test run (`repository_health`) timed out (`exit_code` = -9), which does not gate admission under `gate_policy` = `current_milestone_only_v1` (`affects_gate` = false). No comparative, efficacy, configuration-perturbation, or conformal-coverage checks were run—and the artifact explicitly flags all three as unmeasured and lacks labels, baselines, and live model inference. (Note that 60 of the entries in `rows`/`per_unit_rows` and 7 entries in `gate_check_summary` are elided in the provided excerpt and could not be individually inspected.)

## EVIDENCE
- `"task_classification": "synthesis_only"`
- `"scientific_efficacy_measured": false`
- `"configuration_perturbation_measured": false`
- `"conformal_coverage_measured": false`
- `"evaluator_vault_opened": false`
- `"evaluator_vault_unopened": true`
- `"label_access_count": 0`
- `"MODEL_SPECS": []`
- `"inference_substrate_class": "no_model_load"`
- `"inference_invoked": false`
- `"weights_loaded_for_inference": false`
- `"generated_tokens": 0`
- `"Label-free frozen-logit diagnostics only."`
- `"honest_verdict": "complete_positive_v849_ragtruth_data2txt_admission"`
- `"verdict_class": "positive"`
- `"ragtruth_data2txt_admission_ready_score": 1`
- `"admitted_item_count": 600`
- `"unique_source_count": 600`
- `"duplicate_item_id_count": 0`
- `"duplicate_source_id_count": 0`
- `"missing_item_count": 0`
- `"nan_count": 0`
- `"inf_count": 0`
- `"raw_pair_count": 60`
- `"recomputed_raw_pair_count": 60`
- `"verified_raw_pair_count": 60`
- `"max_abs_recompute_diff": 0.0`
- `"verifier_is_oracle": false`
- `"runtime_configuration_count": 1`
- `"gate_policy": "current_milestone_only_v1"`
- `"affects_gate": false`
- `"repository_health"`
- `"timed_out": true`

## RECOMMENDATION
KEEP

## experiment_10084_v849_ragtruth_data2txt_prospective_energy.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This artifact is a pre-vault prospective static prediction-sealing receipt, not a comparative scientific efficacy claim: it explicitly disclaims efficacy, certificates, sampling assumptions, and held-out evaluation, and its sole score records that static predictions are sealed and ready. For a receipt of prospective prediction readiness, refutation would be an integrity or leakage breach—such as opening the evaluator vault, accessing held-out test labels, touching calibration labels before parameter freeze, failing to emit sealed prediction artifacts, or failing owned code/test gates. For any downstream comparative efficacy claim about the primary arm (`localized_contrastive_energy`), refutation would require held-out test-set evaluation showing failure to control risk at `alpha = 0.1` or failure to outperform cheaper baselines such as `probability_length_rich` or `cgm_semantic_energy`; this artifact intentionally lacks that held-out test evaluation because the vault remains unopened.

## WAS THAT CHECKED
Yes for the procedural sealing receipt, and no (by design) for held-out scientific efficacy. The artifact checks and logs label-access isolation in `access_audit` (`TRAIN240` accessed, then `parameters_frozen` with `cal180_accessed` false, then `CAL180` accessed, with zero test-label accesses and an unopened evaluator vault), emits SHA-256 references for fitted heads and sealed predictions, and passes owned gates (`ast_importers`, `owned_pytest`, `ruff`, 100% owned statement coverage; the non-gating `repository_health` check timed out). Held-out efficacy on `TEST180` was not checked and is explicitly marked unevaluated on every arm row (`heldout_efficacy_evaluated` false, `calibration_role` `CAL180`, where `CAL180` is in-sample for setting risk cuts). On those diagnostic `CAL180` rows, `localized_contrastive_energy` does not beat `probability_length_rich` on AUROC, Brier, or log-loss and ties `cgm_semantic_energy` on accepted count, coverage, and risk, confirming those rows support no comparative win claim. Note that the artifact still carries `verdict_class` `"positive"` and `honest_verdict` `"complete_positive_v849_ragtruth_data2txt_prospective_static"`, so downstream aggregation should filter on `scientific_efficacy_measured` / `heldout_efficacy_evaluated` rather than counting this sealing receipt as an efficacy positive.

## EVIDENCE
- `"honest_verdict": "complete_positive_v849_ragtruth_data2txt_prospective_static"`
- `"verdict_class": "positive"`
- `"ragtruth_data2txt_static_predictions_ready_score": 1`
- `"scientific_efficacy_measured": false`
- `"target_certificate_claimed": false`
- `"sampling_assumptions_established": false`
- `"secondary_targets_diagnostic_only": true`
- `"evaluator_vault_opened": false`
- `"evaluator_vault_unopened": true`
- `"test_label_access_count": 0`
- `"label_access_count": 420`
- `"label_access_roles"`, `"TRAIN240"`, `"CAL180"`
- `"phase": "parameters_frozen"`, `"cal180_accessed": false`
- `"Pure-CAL180 sets all risk cuts."`
- `"calibration_role": "CAL180"`, `"heldout_efficacy_evaluated": false`
- `"primary_confirmatory_arm": "localized_contrastive_energy"`
- `"arm": "localized_contrastive_energy"`, `"auroc": 0.8648148148148148`, `"brier": 0.15097539886131098`, `"logloss": 0.46899487400997325`, `"accepted_count": 11`, `"accepted_coverage": 0.06111111111111111`, `"accepted_risk": 0.0`
- `"arm": "probability_length_rich"`, `"auroc": 0.888641975308642`, `"brier": 0.1380618495097804`, `"logloss": 0.4586313729990225`
- `"arm": "cgm_semantic_energy"`, `"accepted_count": 11`, `"accepted_coverage": 0.06111111111111111`, `"accepted_risk": 0.0`
- `"prediction_seal_reference"`, `"static_predictions_reference"`, `"fitted_heads_reference"`
- `"verifier_is_oracle": false`

## RECOMMENDATION
KEEP

## experiment_10085_v849_ragtruth_data2txt_shifted_self_learning.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
Because this is a prospective sealing and engineering-receipt artifact making no comparative performance claim, there is no comparative headline to refute. Its procedural readiness receipts would be refuted if the held-out test or calibration labels had been opened or accessed (`test_label_access_count > 0`, `calibration_label_access_count > 0`, or `evaluator_vault_opened: true`), if crash-and-resume replay diverged from a full run (`e2e_020_recovery_max_abs_diff > 0` or `checkpoint_bytes_identical: false`), or if shadow diagnostics perturbed predictions (`shadow_interference_max_abs_diff > 0`). Any substantive comparative claim (for example, that KAN-CL beats frozen priors or unregularized spline refits on held-out data) is not made here and cannot be tested until the sealed 180-item test vault is opened in experiment 10086 (and all 10 comparator arms, 7 of which are elided in `prior_comparison_summary`, are evaluated there).

## WAS THAT CHECKED
Yes for the procedural sealing receipts; no for held-out comparative performance, because no comparative claim is made and the test vault is intentionally unopened. Vault isolation is checked in `evaluator_vault_opened`, `evaluator_vault_unopened`, `test_label_access_count`, and `calibration_label_access_count`. Crash-recovery determinism and shadow non-interference are checked in `crash_recovery_receipts`, `recovery_evidence`, `e2e_020_recovery_max_abs_diff`, and `shadow_interference_max_abs_diff`. Milestone code checks (`owned_pytest`, `coverage_combine`, `ruff`) pass in `gate_check_summary` and `owned_statement_coverage`, whereas the non-gating `repository_health` check timed out. Held-out evaluation on the 180 test items is deferred to `next_experiment_id` 10086, and 7 of 10 entries in `prior_comparison_summary`, 77 of 80 entries in `rows`, and 2397 of 2400 entries in `per_unit_rows` are elided.

## EVIDENCE
- `honest_verdict`: `"null_prospective_online_predictions_sealed_test180_unopened"`
- `verdict_class`: `"null"`
- `ragtruth_data2txt_online_predictions_ready_score`: `1`
- `evaluator_vault_opened`: `false`, `evaluator_vault_unopened`: `true`
- `test_item_count`: `180`, `test_label_access_count`: `0`, `calibration_label_access_count`: `0`
- `stream_item_count`: `240`, `training_label_access_count`: `240`, `next_experiment_id`: `10086`
- `online_heads_reference`, `online_predictions_reference`, `online_seal_reference`
- `recovery_evidence` (`checkpoint_bytes_identical`: `true`, `max_abs_diff`: `0.0`, `passed`: `true`, `shadow_interference_max_abs_diff`: `0.0`), `e2e_020_recovery_exit_code`: `73`, `e2e_020_recovery_max_abs_diff`: `0.0`
- `shadow_summaries` (`affects_predictions`: `false`, `affects_updates`: `false`, `formal_guarantee_claimed`: `false`, `non_interfering`: `true`)
- `inference_substrate_class`: `"no_model_load"`, `weights_loaded_for_inference`: `false`, `verifier_is_oracle`: `false`

## RECOMMENDATION
KEEP

## experiment_10086_v849_ragtruth_data2txt_decision_audit.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
On the sealed TEST180 RAGTruth data2txt decision audit, the prespecified primary treatment (`localized_contrastive_energy`) fails to beat the `probability_length_rich` control on the joint 95% paired bootstrap interval gate for AUROC and Brier score, yielding an honest null verdict (`honest_verdict = "null"`) with no conformal certificate claimed and no rescue by secondary tests.

## WHAT WOULD REFUTE IT
The null claim would be refuted if either: (1) the primary contrast (`localized_contrastive_energy` vs `probability_length_rich`) cleared the prespecified joint unadjusted 95% paired bootstrap intervals (lower bounds > 0 on both AUROC gain and Brier reduction) or showed a positive acceptance/wrong-submission-loss improvement; or (2) the null were forced by a degenerate evaluation (e.g., identical predictions across arms, ceiling/floor saturation, or a scoring bug that prevents any arm from winning on these TEST180 draws); or (3) a secondary arm cleared Holm-Bonferroni correction against `probability_length_rich` while the headline suppressed it. Note that the primary acceptance contrast itself has zero accepted items in both arms (`control_accepted_count: 0`, `treatment_accepted_count: 0`), so the artifact lacks non-empty decision-level acceptance contrast power on the primary pair, and 177 of 180 per-unit rows plus 32 of 35 bootstrap contrasts are elided in the provided excerpt.

## WAS THAT CHECKED
Yes. In `primary_gap_oracle_distinct_summary` (and `paired_bootstrap_contrasts[0]`), 10,000 paired question-level bootstrap draws on sealed TEST180 labels (authenticated before vault opening) directly test `localized_contrastive_energy` against the strong baseline `probability_length_rich`: both AUROC (`-0.0121`, 95% CI `[-0.0470, 0.0207]`, `p = 0.7499`) and Brier (`-0.0058`, 95% CI `[-0.0210, 0.0094]`, `p = 0.7640`) slightly favor the control and straddle zero, and both `Evident` and `Subtle` strata in `severity_evident_vs_subtle_summary` are likewise null. Non-degeneracy and headroom are directly verified: `per_unit_rows` show genuine positive and negative per-item deltas, stratum AUROCs sit around `0.83`–`0.87` with Brier `~0.16`, and `combined_rich_fusion_summary` registers an unadjusted `"win"` on the exact same shared bootstrap draws—confirming the joint CI gate could fire positively—while still failing Holm-Bonferroni correction (`holm_reject: false`, `holm_adjusted_p` of `1.0` and `0.2028`) and properly remaining subordinate to the prespecified primary gate. Secondary online adaptation (`shifted_self_learning_audit_summary`) beats only frozen out-of-domain priors (`frozen_from_summ`, `frozen_from_wiki`), where the simple `probability_from_summ` / `probability_from_wiki` controls match or beat `kan_cl` and `spline_refit` on AUROC and Brier, and `sixteen_source_transfer_summary` is null and explicitly marked confounded. Row-to-verdict consistency was checked by `row_lint` (passed), though the full repository health test suite timed out (`affects_gate: false`) and the full unelided `per_unit_rows` array is not printed in this excerpt.

## EVIDENCE
- `"honest_verdict": "null"`
- `"methodology": "One sealed TEST180 audit. No fits or threshold changes follow opening. Draw 10000 paired question samples with seed 10076. Artifact seed is 10086. Only the primary joint interval gate supports positive. Holm-adjusted secondary tests cannot rescue primary. All certificates remain calibration diagnostics."`
- `"seals_authenticated_before_label_open": true`, `"authentication_monotonic_timestamp_ns": 2274536777308130`, `"label_open_monotonic_timestamp_ns": 2274536804698241`
- `"primary_gap_oracle_distinct_summary"`: `"treatment": "localized_contrastive_energy"`, `"control": "probability_length_rich"`, `"direction": "positive favors treatment"`, `"result": "null"`
- Primary AUROC contrast: `"point": -0.012098765432098757`, `"lower": -0.04696757850702618`, `"upper": 0.02074349380468083`, `"p_value": 0.7499250074992501`, `"result": "null"`
- Primary Brier contrast: `"point": -0.005792383448850302`, `"lower": -0.021035996230725752`, `"upper": 0.009411629728063812`, `"p_value": 0.764023597640236`, `"result": "null"`
- Primary acceptance contrast: `"control_accepted_count": 0`, `"treatment_accepted_count": 0`, `"paired_nonempty_risk_draws": 0`
- Non-degenerate per-unit variation in `"per_unit_rows"`: `"auroc_contribution_gain": 0.2222222222222222`, `"brier_reduction": 0.18808637483000934`, `"auroc_contribution_gain": -0.06666666666666665`, `"brier_reduction": -0.07217768158523376`
- Secondary fusion contrast in `"combined_rich_fusion_summary"`: `"treatment": "combined_rich"`, `"control": "probability_length_rich"`, `"result": "win"`, `"holm_adjusted_p": 1.0`, `"holm_adjusted_p": 0.2027797220277972`, `"holm_reject": false`
- `"conformal_certification_summary"`: `"target_certificate_claimed": false`
- `"name": "row_lint"`, `"passed": true`

## RECOMMENDATION
KEEP

## experiment_10087_v849_seventeen_benchmark_regime_synthesis.evidence.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
No headline claim or verdict is present in the provided excerpt of experiment_10087_v849_seventeen_benchmark_regime_synthesis.evidence.json because the JSON is truncated mid-object inside the online results before any synthesis or summary fields appear.

## WHAT WOULD REFUTE IT
Because the excerpt lacks any headline claim, verdict token, or regime-synthesis section (cut off mid-JSON before top-level keys sorting alphabetically after "online"), as well as 14 of 17 certification entries and most of the 17 online benchmarks, no single claim can be definitively falsified from this text alone. If the unseen headline claims uniform superiority of energy-based arms (such as adaptive_localized_energy or adaptive_kan_tsl_refit) over the strong baseline adaptive_probability_length_rich, the visible rows already contradict it: adaptive_probability_length_rich beats adaptive_localized_energy on readme (both AUROC and Brier 95% CIs strictly favoring control), beats it on qa Brier (95% CI strictly favoring control while AUROC CI crosses zero), and leads on AUROC and Brier in the fourth (truncated) benchmark, whereas adaptive_localized_energy beats adaptive_probability_length_rich only on fever Brier (with AUROC CI crossing zero and only 7 accepted items). Conversely, if the unseen headline is a nuanced regime-synthesis claim stating that winners are regime-dependent and certification panels are descriptive only, refutation would require the elided certification entries or truncated online benchmarks to contradict that regime map, or evidence of test-set leakage in the online adaptive refits.

## WAS THAT CHECKED
No. The excerpt lacks the headline claim and verdict/summary fields (truncating mid-entry inside the fourth online benchmark), elides 14 of 17 certification entries, omits the remaining online benchmarks and any other regime buckets, and does not document the online update/evaluation protocol needed to verify out-of-sample separation on TEST300 queries. Within what is visible, paired bootstrap 95% CIs against a serious comparator (adaptive_probability_length_rich) and weaker frozen/legacy baselines were checked on qa, fever, and readme, and the visible certification panels explicitly disclaim certification and flag CAL reuse.

## EVIDENCE
- Top-level keys present in the artifact text are `"certification"` and `"online"`.
- Under `"certification"`, three benchmarks appear followed by `"... 14 more entries elided ..."`.
- Visible certification panels explicitly mark `"affects_gate": false`, `"descriptive_only": true`, `"certification_claimed": false`, `"target_certificate_claimed": false`, `"methodology": "HONEST_HEURISTIC: fixed-cut TEST diagnostics, no calibration or threshold selection; constant kappa=.5 betting illustration; not Kelly e-CRC reproduction"`, and `"scope": "Descriptive CAL150 comparisons: temperature selection reuses CAL; no independent TEST, joint-arm or source-to-target certificate. Single-cut CP is not grid-valid."`.
- Under `"online"` -> `"grounded QA/fact/contradiction"`, paired contrasts use `"draws": 10000`, `"sampling_unit": "independent TEST300 query"`, and `"direction": "positive favors treatment"` comparing `"treatment": "adaptive_localized_energy"` against `"control": "adaptive_probability_length_rich"`:
  - `"benchmark": "qa"` Brier contrast: `"point": -0.010220934665470312`, `"lower": -0.018667119201069483`, `"upper": -0.002658156673444296`.
  - `"benchmark": "fever"` Brier contrast: `"point": 0.04211320379799696`, `"lower": 0.011921012897475618`, `"upper": 0.07272270005346765`.
  - `"benchmark": "readme"` AUROC and Brier contrasts: `"point": -0.049244444444444424` and `"point": -0.04122977264545373`.
- The artifact text terminates inside the fourth `"grounded QA/fact/contradiction"` entry under `"legacy_1d_adaptive_kan_tsl"` at `"abstain": 288,`.

## RECOMMENDATION
KEEP

## experiment_10087_v849_seventeen_benchmark_regime_synthesis.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
An aggregation-only synthesis across 17 authenticated benchmark audits yields a complete null (`complete_null_v849_seventeen_benchmark_regime_synthesis`) for the primary method against the probability-length baseline, without establishing causal cross-benchmark padding effects or a C2-vs-C3 accuracy ordering.

## WHAT WOULD REFUTE IT
The complete-null headline would be refuted if the artifact's own 17-benchmark rows showed: (1) a statistically positive primary fair comparison (`localized_contrastive_energy` vs `probability_length_rich`) in the full 17-benchmark pooled meta-analysis, in any pre-specified regime stratum, or on the newly added 17th benchmark (`ragtruth_data2txt`), or superior sealed calibration acceptance over `probability_length_rich`; (2) that the already-visible positive pooled result in `combined_rich_fusion_meta_summary` (strictly positive 95% CIs on both AUROC and Brier across `k = 15`) actually met primary gate criteria or was improperly excluded from the verdict; (3) row-level validity flags or missing/wrong-key reads that suppressed valid positive benchmark rows; or (4) a statistically positive Holm-adjusted `c0_vs_c3_contrast` or a consistent C2-vs-C3 accuracy advantage against the CPU fp32 reference.

## WAS THAT CHECKED
No for the headline 17-benchmark regime synthesis as a whole, because the provided artifact JSON is truncated mid-string inside `cross_runtime_c0_c2_c3_summary` (`ragtruth_prior_runtime_transfer.zero_shot_heads.nlifever_localized_transfer`), cutting off all top-level keys alphabetically after `c`. In the visible portion, the null is checked and backed for the prior 16-benchmark padding-grouped summary (`prior_v848_padding_groups`: `k = 13` at `512` is null and `k = 3` at `1024` favors `probability_length_rich` on AUROC and accepted coverage), for `ragtruth_prior_runtime_transfer.c0_vs_c3_contrast` (`result: "null"`, `holm_adjusted_p: 1.0`, `refitting_performed: false`), and for the runtime/factorial/CPU-fp32 caveats (`domain_runtime_confounded: true`, `causal_padding_effect_identified: false`, `c2_more_accurate_than_c3_claimed: false`). However, the artifact excerpt lacks the full 17-benchmark primary pooled meta-analysis, the regime-stratified synthesis across the regimes tagged in `authenticated_audit_references`, the 17th benchmark's primary audit contrast and calibration certification rows, the remainder of `zero_shot_heads`, any row-level validity flags, and the `honest_verdict` / gate-definition fields needed to verify how `complete_null` was computed and why the positive `combined_rich_fusion_meta_summary` (`fair_primary: false` on `qa`) is excluded from the headline gate.

## EVIDENCE
- `"aggregation_only": true`
- `"benchmark_count": 17`
- `"combined_rich_fusion_meta_summary"`
- `"available_k": 15`
- `"treatment": "combined_rich"`
- `"control": "probability_length_rich"`
- `"fair_primary": false`
- `"point": 0.01379940776427395`
- `0.004271467818517605`
- `0.023327347710030293`
- `"point": 0.007463365605971404`
- `0.002983130776038183`
- `0.011943600435904624`
- `"prior_v848_padding_groups"`
- `"k": 3`
- `"point": -0.028177335534302246`
- `-0.04988582046022803`
- `-0.0064688506083764655`
- `"k": 13`
- `"point": -0.003615595753079074`
- `-0.01880220046180646`
- `0.011571008955648311`
- `"c0_vs_c3_contrast"`
- `"result": "null"`
- `"holm_adjusted_p": 1.0`
- `"domain_runtime_confounded": true`
- `"causal_padding_effect_identified": false`
- `"c2_more_accurate_than_c3_claimed": false`
- `"prediction_set_coverage_drop_identified": false`
- `"refitting_performed": false`

## RECOMMENDATION
KEEP

## experiment_10088_v849_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is an administrative reconciliation and receipt artifact making no comparative or scientific efficacy claim (`no_model_load_v849_capstone`, zero tokens generated, no model specs, no baseline/method comparison). Even treating its administrative readiness token (`complete_positive_v849_reconciliation`, `reconciliation_ready_score: 1`, `paper_ready: true`) as an operational assertion, it would be refuted by: (a) non-empty `authentication_issues`, `identity_issues`, or `unmet_gates`; (b) any failing owned check (`owned_tests`, `ast_importer_check`, `ruff`, or incomplete `owned_statement_coverage`); or (c) any silent promotion of the underlying scientific nulls (RAGTruth Data2txt, 17-benchmark synthesis, or Victris) into a scientific efficacy claim. A broader claim of full repository test health would be refuted by the two timed-out suites in `health_run` (`historical_e2e` and `repository_health`), which the artifact explicitly excludes from gating (`affects_gate: false`) and does not claim passed.

## WAS THAT CHECKED
Yes for the administrative reconciliation checks, and not applicable for comparative scientific claims (none are made; the artifact lacks model runs, comparator arms, and new scientific measurements by design). Specifically:
- Top-level `authentication_issues`, `identity_issues`, `gate_check_summary.upstream_blockers`, and `unmet_gates` are all empty; `owned_tests`, `ast_importer_check`, `ruff`, `owned_statement_coverage` (100.0%), and `publication_gate_snapshot` (`G1`–`G4` via `scripts/publication_gate.py`) ran and passed. (Note: 11 of 14 entries in `outcome_rows`/`per_unit_rows`/`rows` and 7 of 10 entries in `gate_check_summary.checks` are elided in the provided excerpt, and `victris_summary` is truncated at the end.)
- All embedded scientific summaries (`ragtruth_data2txt_science_summary`, `seventeen_benchmark_synthesis_summary`, `victris_summary`) and shown null outcome rows (`10077`, `10085`, `10086`) preserve `disposition: "null"` / `verdict_class: "null"` with `current_measurement: false` and `scientific_success_inferred: false`, and all `continuation_decisions` preserve source nulls (`retry_honest_null_as_win: false`).
- `health_run` ran `historical_e2e` and `repository_health`; both timed out (`exit_code: -9`, `passed: false`, `timed_out: true`) and are transparently logged under `health_run.failed` and `health_run.timeouts` with `affects_gate: false`.

## EVIDENCE
- `"claim_scope": "Administrative reconciliation only; no scientific success inferred."`
- `"methodology": "Authenticate all fourteen outcomes. Measure no new science. Owned checks determine readiness. Missing outcomes stay unknown. External blocks stay blocked."`
- `"task_classification": "synthesis_only"`
- `"inference_substrate": "no_model_load_v849_capstone"`
- `"inference_substrate_class": "no_model_load"`
- `"target_model": "not_applicable_no_model_load"`
- `"MODEL_SPECS": []`
- `"generated_tokens": 0`
- `"honest_verdict": "complete_positive_v849_reconciliation"`
- `"verdict_class": "positive"`
- `"reconciliation_ready_score": 1`
- `"authentication_issues": []`
- `"identity_issues": []`
- `"unmet_gates": []`
- `"paper_ready": true`
- `"owned_statement_coverage"` -> `"complete": true`, `"percent": 100.0`
- `"Require stable G1-G4 and independent replication. Administrative readiness does not establish scientific efficacy."`
- `"preserve_source_nulls_limitations_and_claim_boundaries": true`
- `"retry_honest_null_as_win": false`
- `"current_measurement": false`
- `"scientific_success_inferred": false`
- `"ragtruth_data2txt_science_summary"` -> `"disposition": "null"`, `"verdict_class": "null"`, `"honest_verdict": "null"`
- `"seventeen_benchmark_synthesis_summary"` -> `"disposition": "null"`, `"verdict_class": "null"`, `"honest_verdict": "complete_null_v849_seventeen_benchmark_regime_synthesis"`
- `"victris_summary"` -> `"arena_strength_established": false`, `"disposition": "null"`
- `"health_run"` -> `"affects_gate": false`, `"name": "historical_e2e"`, `"name": "repository_health"`, `"exit_code": -9`, `"passed": false`, `"timed_out": true`

## RECOMMENDATION
KEEP
