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
| NO_CLAIM | 4 |
| CANNOT_DETERMINE | 3 |

## experiment_10110_v851_ragtruth_qa_logits_c.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a scaffolding and data-collection receipt artifact (collecting teacher-forced logits for RAGTruth QA shard C, items 400–600) that explicitly makes no scientific efficacy or comparative claim; it lacks evaluation labels, generation, training, and comparator baselines by design. For the operational readiness and numerical-integrity receipt itself, refutation would be any failed or missing forward pass (`forward_calls_failed > 0` or fewer than 402 completed forwards), a non-zero fresh-forward logit discrepancy (`spot_check_max_abs_logit_error > 0.0`), a non-zero checkpoint replay discrepancy (`checkpoint_resume_max_abs_diff > 0.0`), incomplete shard rows (`status != "completed"`), or unintended evaluator/label access (`label_access_count > 0` or `evaluator_vault_opened == true`).

## WAS THAT CHECKED
Yes for the operational receipt; no (intentionally absent) for scientific efficacy. The artifact checks forward completion (`402/402`, `0` failed), fresh-forward numerical agreement (`spot_check_max_abs_logit_error: 0.0` across 2 spot-check forwards), checkpoint replay determinism (`checkpoint_resume_max_abs_diff: 0.0`), zero label/vault access (`label_access_count: 0`, `evaluator_vault_opened: false`), per-item completion status (3 of 200 rows shown; 197 elided), and milestone gates (`owned_pytest`, `ast_importers`, `coverage_combine`, `100.0%` owned statement coverage; the separate non-gating `repository_health` run timed out at 300s with `affects_gate: false`). Comparative performance and generalization were not checked because the artifact lacks evaluation labels, predictions, and comparator arms.

## EVIDENCE
- `"methodology": "Authenticated public prompts; C2 memory clear and 1024 padded inputs in 512 token batches. Two teacher-forced passes per answer. Exact fresh forwards, float32 archives and atomic checkpoint replay. No evaluation labels, generation, training or scientific efficacy claim."`
- `"honest_verdict": "complete_positive_v851_ragtruth_qa_logits_c"` and `"verdict_class": "positive"`
- `"ragtruth_qa_logits_c_ready_score": 1.0`
- `"label_access_count": 0`, `"evaluator_vault_opened": false`, `"generated_tokens": 0`, `"inference_substrate_class": "model_load_no_generation"`, `"small_ebm_training"` with `"performed": false`
- `"shard_spec"` with `"item_count": 200`, `"slice_start": 400`, `"slice_end": 600`, `"collection_forwards": 400`, `"spot_check_forwards": 2`, `"planned_forwards": 402`
- `"total_live_forwards": 402`, `"forward_calls_completed": 402`, `"forward_calls_failed": 0`
- `"spot_check_max_abs_logit_error": 0.0`, `"checkpoint_resume_max_abs_diff": 0.0`
- `"per_unit_rows"` entries showing `"status": "completed"` and `"absolute_metric": 1.0`
- `"owned_statement_coverage"` with `"percent_covered": 100.0`
- `"health_run"` with `"affects_gate": false`, `"name": "repository_health"`, `"timed_out": true`, `"passed": false`

## RECOMMENDATION
KEEP

## experiment_10111_v851_ragtruth_qa_admission.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a dataset-admission and label-free feature-synthesis receipt making no comparative or scientific efficacy claim (it evaluates no detector, baseline, or ground-truth labels, and explicitly flags scientific efficacy, configuration perturbation, conformal coverage, trained attribution, and factual support as unmeasured). Insofar as it emits an operational admission-ready receipt, that receipt would be refuted by missing or duplicate items, NaN or Inf values, nonzero cold-recompute error on sampled raw `.npy` logit pairs, label access or evaluator-vault opening, or a failing owned gate check. (The artifact lacks full-corpus cold recomputation beyond 60 of 600 pairs and lacks ground-truth/comparative evaluation because those belong to downstream evaluation stages.)

## WAS THAT CHECKED
Yes for the operational admission receipt; no for any comparative or scientific claim (none is made). Dataset completeness, uniqueness, finiteness, label/vault isolation, 60-pair cold recomputation parity, owned gate checks (`ast_importers`, `owned_pytest`, `ruff`, plus 7 elided entries), and statement coverage were checked directly in the artifact and passed. The non-gating `health_run` check `repository_health` timed out (`exit_code: -9`), which is explicitly marked `affects_gate: false` under `current_milestone_only_v1` and does not contradict admission of this milestone's dataset.

## EVIDENCE
- `"task_id": "exp10111-ragtruth-qa-admission"`
- `"task_classification": "synthesis_only"`
- `"honest_verdict": "complete_positive_v851_ragtruth_qa_admission"`
- `"verdict_class": "positive"`
- `"ragtruth_qa_admission_ready_score": 1`
- `"scientific_efficacy_measured": false`
- `"label_access_count": 0`
- `"evaluator_vault_opened": false`
- `"evaluator_vault_unopened": true`
- `"inference_substrate_class": "no_model_load"`
- `"inference_invoked": false`
- `"configuration_perturbation_measured": false`
- `"conformal_coverage_measured": false`
- `"trained_attribution_measured": false`
- `"factual_support_measured": false`
- `"admitted_item_count": 600`
- `"missing_item_count": 0`
- `"duplicate_item_id_count": 0`
- `"duplicate_source_id_count": 0`
- `"nan_count": 0`
- `"inf_count": 0`
- `"cold_recompute_pair_count": 60`
- `"cold_recompute_max_abs_diff": 0.0`
- `"percent_covered": 100.0`
- `"affects_gate": false`
- `"name": "repository_health"`
- `"timed_out": true`

## RECOMMENDATION
KEEP

## experiment_10112_v851_ragtruth_qa_prospective_energy.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
The artifact carries the headline verdict `complete_positive_v851_ragtruth_qa_prospective_static` for CPU-fitted static selectors on authenticated frozen logits in RAGTruth QA, though the exact positive criteria and evaluation metrics are absent because the JSON is truncated.

## WHAT WOULD REFUTE IT
Any of the following observations on the full artifact would falsify the `complete_positive_v851_ragtruth_qa_prospective_static` claim:
1. On the held-out evaluation split (implied to have 600 items by the 600-entry `accepts` arrays), the primary method (`cgm_semantic_energy`, `combined_rich`, or a localized transfer selector) failing to beat or merely tying the cheapest serious comparator (`cgm_prob_control`), or failing any pre-registered gate required for the `complete_positive` verdict.
2. Evaluation metrics computed in-sample or with test-split leakage (the artifact lacks a test-split entry in `access_audit` and lacks the metric/gate definitions that map scores to `honest_verdict`).
3. Invalid rows included in headline aggregates, missing keys silently read as zero, or a selection/scoring bug like the degenerate behavior visible in `compcrc_calibration_summary` (where `selection_correct_accept_rate` is `0.0` across all shown candidates, `cost_efficiency_index` blows up to `~1e12`, `selection_stage_error_sum` is 50–59 out of 60, and every visible arm fails Stage-1 certification with `certified: false` across `alpha` = `0.1`, `0.2`, `0.4`) affecting the headline evaluation pipeline.

## WAS THAT CHECKED
No. The artifact is truncated mid-string inside `compcrc_calibration_summary.combined_rich`, cutting off the rest of `compcrc_calibration_summary` and every top-level key alphabetically after it. What IS visible only checks: (a) `access_audit` separating `TRAIN240`, `parameters_frozen` (`cal180_accessed: false`), and `CAL180`, and (b) `compcrc_calibration_summary` for six complete arms (`acl_localized_transfer`, `acl_touckan_transfer`, `ai2science_localized_transfer`, `cgm_prob_control`, `cgm_semantic_energy`, `codeagent_localized_transfer`), all of which fail certification (`certified: false`) while explicitly disclaiming any target certificate (`target_certificate_claimed: false`, `sampling_assumptions_established: false`). The excerpt lacks the `honest_verdict` field and its gate definitions, all held-out evaluation metrics and comparator outcomes (including whether any method beats `cgm_prob_control`), the remainder of `combined_rich` and any later arms, any held-out test-split access audit, per-row validity flags, and populated `MODEL_SPECS`. Without the evaluation results and decision criteria, it cannot be determined whether refutation was genuinely possible, checked, or triggered.

## EVIDENCE
`"MODEL_SPECS": []`
`"phase": "TRAIN240"`
`"cal180_accessed": false`
`"phase": "parameters_frozen"`
`"phase": "CAL180"`
`"compcrc_calibration_summary"`
`"acl_localized_transfer"`
`"acl_touckan_transfer"`
`"ai2science_localized_transfer"`
`"cgm_prob_control"`
`"cgm_semantic_energy"`
`"codeagent_localized_transfer"`
`"combined_rich"`
`"target_certificate_claimed": false`
`"sampling_assumptions_established": false`
`"certified": false`
`"selection_correct_accept_rate": 0.0`
`"cost_efficiency_index": 1058333333333.3334`
`"selection_stage_error_sum": 50`
`"selection_stage_error_sum": 52`
`"selection_stage_error_sum": 53`
`"selection_stage_error_sum": 59`
`"passed": false`
`"certification_failure_fallback": "abstai`

## RECOMMENDATION
CORRECT_THE_RECORD

## experiment_10113_v851_ragtruth_qa_shifted_self_learning.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
No comparative or efficacy claim is made; this is a prospective prediction-sealing and readiness receipt artifact that leaves held-out `TEST180` evaluation unopened and unmeasured, and asserts no winner among the logged `STREAM240` arms (nor any formal shadow guarantee or fresh runtime-equivalence test). Treated strictly as an operational sealing receipt, it would be refuted if the held-out vault had been accessed (`evaluator_vault_opened` true, `test_label_access_count` > 0, or `calibration_label_access_count` > 0), if future labels leaked into pre-feedback predictions (for example, block-0 online arms diverging from their corresponding frozen priors), if crash recovery failed to reproduce checkpoints identically (`checkpoint_bytes_identical` false or nonzero `max_abs_diff`), if shadow diagnostics interfered with predictions or updates (nonzero `shadow_non_interference_max_abs_diff`), or if the sealed prediction references were missing. The artifact intentionally lacks any `TEST180` efficacy evaluation, statistical hypothesis test across arms, or live LLM inference.

## WAS THAT CHECKED
Yes, for the sealing and integrity invariants; no comparative efficacy evaluation on `TEST180` was performed because the vault remains sealed by design. Specifically:
- Vault and label isolation were checked (`evaluator_vault_opened` is false, `evaluator_vault_unopened` is true, and `test_label_access_count` and `calibration_label_access_count` are both 0, with only the 240 `STREAM240` training labels accessed).
- Prospective ordering before feedback is consistent with the shown block-0 `rows` (where `spline_refit_from_summary` matches `frozen_from_summary` exactly on `brier` and `logloss`, and shadow traces show `fit_blocks: []` at block 0, `[0]` at block 1, and `[0, 1]` at block 2), though 61 of 64 block rows and 1917 of 1920 `per_unit_rows` are elided in this view.
- Crash-and-resume determinism and shadow non-interference were checked via `crash_recovery_receipts` and `recovery_evidence` (`checkpoint_bytes_identical` true, `max_abs_diff` 0.0, `shadow_non_interference_max_abs_diff` 0.0, forced crash `exit_code` 73 followed by clean resume `exit_code` 0).
- On `STREAM240`, `prior_comparison_summary` logs frozen and matched online controls across both priors (`probability_from_summary` achieves lower Brier and logloss than `spline_refit_from_summary` and `kan_cl_from_summary`), and no claim is made that `kan_cl` or spline refit wins.
- Owned checks (`owned_pytest`, `coverage_combine`, `ruff`) passed with 100.0% owned statement coverage, while the non-gating `repository_health` run timed out at 120s (`affects_gate` false under `current_milestone_only_v1`).

## EVIDENCE
- `"honest_verdict": "null_prospective_online_predictions_sealed_test180_unopened"`
- `"verdict_class": "null"`
- `"methodology": "Fit residual heads from released TRAIN240 only. Compare both frozen priors and matched online controls. KAN-CL anchors spline knots using Fisher and activation importance. Prediction seals precede feedback. TEST180 efficacy stays unmeasured."`
- `"ragtruth_qa_online_predictions_ready_score": 1`
- `"evaluator_vault_opened": false`
- `"evaluator_vault_unopened": true`
- `"test_item_count": 180`
- `"test_label_access_count": 0`
- `"calibration_label_access_count": 0`
- `"training_label_access_count": 240`
- `"stream_item_count": 240`
- `"inference_substrate_class": "no_model_load"`
- `"inference_invoked": false`
- `"shadow_limitations": "Paper-inspired proxies only. No formal risk, FDR, or deployment guarantee applies."`
- `"formal_guarantee_claimed": false`
- `"affects_predictions": false`
- `"affects_updates": false`
- `"non_interfering": true`
- `"shadow_non_interference_max_abs_diff": 0.0`
- `"checkpoint_bytes_identical": true`
- `"max_abs_diff": 0.0`
- `"zero_shift_context": "Exp10064 reports exact C2 versus C0 logit shift 0.0. This run uses cached C2 features. No fresh equivalence test runs."`

## RECOMMENDATION
KEEP

## experiment_10114_v851_ragtruth_qa_decision_audit.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
On the sealed 180-question RAGTruth QA audit, none of the evaluated treatment arms (`localized_contrastive_energy`, `combined_rich`, or secondary CGM arms) beat the `probability_length_rich` control under the pre-registered joint-interval and Holm-Bonferroni gate, yielding a null verdict.

## WHAT WOULD REFUTE IT
Two observations would refute this null verdict: (1) a primary contrast (`localized_contrastive_energy` vs `probability_length_rich`) showing strictly positive 95% paired-bootstrap confidence intervals and Holm-adjusted rejection (`holm_reject: true`) on both AUROC and Brier against external ground-truth labels, or (2) a degenerate evaluation design in which the primary AUROC/Brier contrasts could never have rejected the null (for instance, identical arm predictions, zero label variance, or a multiple-testing gate mathematically incapable of rejecting at `family_size = 108`). Separately, the artifact lacks non-empty frozen-policy acceptance sets in the primary contrast (both arms abstain on all 180 items) and elides 177 of 180 per-unit rows plus 32 of 35 bootstrap contrasts, meaning acceptance-level risk reduction is untestable under the frozen thresholds and full-table verification depends on the referenced sidecars.

## WAS THAT CHECKED
Yes, for the primary AUROC and Brier estimands that drive the verdict. In `primary_gap_oracle_distinct_summary`, `combined_rich_fusion_summary`, `paired_bootstrap_contrasts`, and `retrieval_coverage_tertile_summary`, the two arms produce distinct per-question probabilities and non-zero item-level AUROC and Brier differences on a balanced 180-question set (90 errors, 90 non-errors across tertiles of sizes 67, 46, and 67), evaluated against external RAGTruth labels sealed prior to opening (`authentication_monotonic_timestamp_ns` precedes `label_open_monotonic_timestamp_ns`, `verifier_is_oracle = false`). The primary treatment (`localized_contrastive_energy`) and fusion treatment (`combined_rich`) both have negative point estimates relative to the strong `probability_length_rich` rival on both AUROC and Brier, while `cgm_semantic_energy` and `cgm_prob_control` show 95% CIs strictly below zero (`result: "loss"`). The 108-test Holm-Bonferroni gate was demonstrably capable of rejecting the null when a real effect was present, as shown by the secondary `C2` vs `C0` transfer contrast rejecting at `holm_adjusted_p = 0.0108`, and `multiplicity.primary_gate` explicitly prevents that domain-and-runtime-confounded secondary contrast from rescuing the primary null. However, the frozen-policy `acceptance_contrast` was not meaningfully testable because both arms abstained on all 180 items (`control_accepted_count: 0`, `treatment_accepted_count: 0`), and `per_unit_rows` carries `"source_split": "train"` from the upstream RAGTruth dataset without an inline proof of split separation beyond the sealed-vault opening timestamps.

## EVIDENCE
- `"honest_verdict": "null"`
- `"methodology": "One sealed TEST180 audit. No fits or threshold changes follow opening. Draw 10000 paired question samples with seed 10104. Artifact seed is 10114. Only positive primary intervals with Holm rejection support positive. Holm-adjusted secondary tests cannot rescue primary. All certificates remain calibration diagnostics."`
- `"primary_gate": "Require positive joint intervals and Holm rejection. Secondary tests cannot rescue primary."`
- `"seals_authenticated_before_label_open": true`, `"evaluator_vault_opened": true`, `"authentication_monotonic_timestamp_ns": 2334307009611402`, `"label_open_monotonic_timestamp_ns": 2334307055503410`
- `"primary_gap_oracle_distinct_summary"`: `"treatment": "localized_contrastive_energy"`, `"control": "probability_length_rich"`, `"direction": "positive favors treatment"`, `"result": "null"`, `"point": -0.022098765432098766`, `"lower": -0.05771087666290641`, `"upper": 0.011765107084500528`, `"p_value": 0.8916108389161084`, `"holm_adjusted_p": 1.0`, `"holm_reject": false`, `"point": -0.017116938055967312`, `"lower": -0.03625516980273062`, `"upper": 0.0019831614393943024`, `"p_value": 0.9568043195680432`
- `"combined_rich_fusion_summary"`: `"treatment": "combined_rich"`, `"control": "probability_length_rich"`, `"point": -0.008271604938271615`, `"point": -0.005247759031919846`, `"holm_reject": false`, `"result": "null"`
- `"paired_bootstrap_contrasts"`: `"treatment": "cgm_semantic_energy"`, `"point": -0.03777777777777769`, `"point": -0.025468619597083797`, `"result": "loss"`, `"treatment": "cgm_prob_control"`, `"point": -0.04901234567901225`, `"point": -0.03195916307986019`
- `"secondary_cgm_summary"`: `"point": 0.01123456790123456`, `"lower": -0.009457441513190612`, `"upper": 0.03327388403406253`, `"holm_reject": false`, `"result": "null"`
- `"control_accepted_count": 0`, `"treatment_accepted_count": 0`, `"accepted_risk_reduction": null`, `"target_certificate_claimed": false`
- `"per_unit_rows"`: `"auroc_contribution_gain": 0.011111111111111183`, `"auroc_contribution_gain": 0.2777777777777778`, `"auroc_contribution_gain": -0.41111111111111115`, `"brier_reduction": -0.013721289470361973`, `"brier_reduction": 0.41127826455141725`, `"brier_reduction": -0.24877606761882579`, `"source_split": "train"`
- `"eighteen_source_transfer_summary"`: `"domain_runtime_confounded": true`, `"treatment": "C2"`, `"control": "C0"`, `"holm_family_size": 108`, `"holm_adjusted_p": 0.010798920107989201`, `"holm_reject": true`, `"result": "win"`
- `"retrieval_coverage_tertile_summary"`: `"sample_size": 67`, `"error_count": 15`, `"sample_size": 46`, `"error_count": 35`, `"error_count": 40`

## RECOMMENDATION
KEEP

## experiment_10115_v851_nineteen_benchmark_regime_synthesis.evidence.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
No headline claim, verdict token, or regime synthesis conclusion appears in the provided excerpt because the JSON artifact is truncated mid-object inside `"online"`.

## WHAT WOULD REFUTE IT
Because the artifact's headline claim and overall verdict are absent from the truncated excerpt, falsification depends on what the omitted synthesis claims:
- If the omitted synthesis claims an overall positive gain for the pooled treatment over its comparator across the 19 benchmarks, it would be refuted by the pooled/leave-one-out DerSimonian-Laird estimates being negative with 95% CIs straddling zero (as already seen in the three visible `leave_one_out` entries) and by high heterogeneity (`I2` around 64%–78%).
- If it claims `"adaptive_localized_energy"` beats the cheapest serious adaptive baseline (`"adaptive_probability_length_rich"`) across `"grounded QA/fact/contradiction"`, it would be refuted by negative Brier/AUROC contrasts on `"qa"` (Brier) and `"readme"` (both AUROC and Brier) and CIs straddling zero on `"qa"` and `"fever"` AUROC.
- If it claims valid out-of-sample risk certification, it would be refuted by the `certification` panels explicitly marking `"affects_gate": false`, `"certification_claimed": false`, `"target_certificate_claimed": false`, and noting that temperature selection reuses `CAL` with no independent `TEST` certificate.
- If the omitted synthesis instead reports an honest null or regime-conditional mixed result, it would be refuted if the remaining 16 benchmarks, unshown regimes, arm definitions for `leave_one_out`, or row-validity/provenance checks contradicted that summary.

## WAS THAT CHECKED
No. The artifact cannot be audited end-to-end as supplied because:
1. The JSON terminates abruptly inside `"online"` -> `"grounded QA/fact/contradiction"` -> `"readme"` -> `"contrasts"` right after `"direction": "positive favors treatment",`, omitting all subsequent top-level sections (where any headline claim, verdict token, full 19-benchmark pooled estimate, and regime synthesis would reside).
2. Large portions of the visible sections are elided (`14` certification entries, `16` leave-one-out entries, and all remaining online benchmarks and regimes beyond `"qa"`, `"fever"`, and `"readme"`).
3. The `"leave_one_out"` entries do not identify which treatment and control arms are being pooled, and the excerpt omits split/leakage provenance, oracle definitions, and row-validity flags for the online arms (only `"sampling_unit"` is shown in the contrasts).
4. Within the visible slice, serious rivals (`"adaptive_probability_length_rich"`, `"adaptive_highdim_spline"`, `"adaptive_kan_tsl_refit"`) ARE present alongside weaker frozen priors, and `"adaptive_localized_energy"` loses to `"adaptive_probability_length_rich"` on `"readme"` and on `"qa"` Brier, while the `"certification"` panels are explicitly flagged descriptive-only.

## EVIDENCE
- Top-level keys present in excerpt: `"certification"`, `"leave_one_out"`, `"online"`
- Elision markers present in excerpt: `"... 17 more entries elided ..."`, `"... 14 more entries elided ..."`, `"... 15 more entries elided ..."`, `"... 16 more entries elided ..."`
- Final line of excerpt: `"direction": "positive favors treatment",`
- Certification disclaimers: `"affects_gate": false`, `"certification_claimed": false`, `"descriptive_only": true`, `"target_certificate_claimed": false`, `"methodology": "HONEST_HEURISTIC: fixed-cut TEST diagnostics, no calibration or threshold selection; constant kappa=.5 betting illustration; not Kelly e-CRC reproduction"`, `"scope": "Descriptive CAL150 comparisons: temperature selection reuses CAL; no independent TEST, joint-arm or source-to-target certificate. Single-cut CP is not grid-valid."`
- Visible `"leave_one_out"` pooled results (`"method": "DerSimonian-Laird"`, `"k": 18`):
  - `"omitted": "general"`: `"auroc"` `"point": -0.008102380310654076`, `"ci95"` `[-0.019967974302646654, 0.003763213681338501]`, `"I2": 67.74232118074426`; `"brier"` `"point": -0.002840635804341131`, `"ci95"` `[-0.008867687147399068, 0.0031864155387168066]`, `"I2": 77.73962378067432`
  - `"omitted": "dialogue"`: `"auroc"` `"point": -0.009559152606604527`, `"ci95"` `[-0.02194046338402015, 0.0028221581708110944]`, `"I2": 68.53540868903603`; `"brier"` `"point": -0.002992889844371501`, `"ci95"` `[-0.008721406463802366, 0.0027356267750593636]`, `"I2": 77.63453715646476`
  - `"omitted": "qa"`: `"auroc"` `"point": -0.008465965207846973`, `"ci95"` `[-0.023158411886417454, 0.006226481470723508]`, `"I2": 64.07639533329309`; `"brier"` `"point": -0.0029578020768856058`, `"ci95"` `[-0.009185504241627118, 0.003269900087855907]`, `"I2": 77.702596083582`
- Visible `"online"` `"grounded QA/fact/contradiction"` contrasts for `"treatment": "adaptive_localized_energy"` vs `"control": "adaptive_probability_length_rich"` (`"direction": "positive favors treatment"`):
  - `"benchmark": "qa"`: `"auroc"` `"point": 0.003466666666666729`, `"lower": -0.002451463836798129`, `"upper": 0.01230096603524339`; `"brier"` `"point": -0.010220934665470312`, `"lower": -0.018667119201069483`, `"upper": -0.002658156673444296`
  - `"benchmark": "fever"`: `"auroc"` `"point": 0.022088888888888936`, `"lower": -0.03031411642723711`, `"upper": 0.07524781089586206`; `"brier"` `"point": 0.04211320379799696`, `"lower": 0.011921012897475618`, `"upper": 0.07272270005346765`
  - `"benchmark": "readme"`: `"auroc"` `"point": -0.049244444444444424`, `"lower": -0.07716071334492389`, `"upper": -0.02417877913882467`; `"brier"` `"point": -0.04122977264545373`, `"lower": -0.05971972905879919`, `"upper": -0.023500149023635307`

## RECOMMENDATION
CORRECT_THE_RECORD

## experiment_10115_v851_nineteen_benchmark_regime_synthesis.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
The pre-pass verdict token (`complete_null_v851_nineteen_benchmark_regime_synthesis`) asserts a complete null outcome for the 19-benchmark regime synthesis, though the artifact's own verdict block and primary synthesis statement are cut off before they appear.

## WHAT WOULD REFUTE IT
The null claim would be refuted by any of the following in the full artifact: (1) the primary arm (`localized_contrastive_energy` vs `probability_length_rich`) meeting the synthesis decision gate across the 19 benchmarks or within a pre-specified regime; (2) the already-visible positive pooled meta-analyses (`cgm_meta_summary` at k=8, AUROC +0.0428 [0.0187, 0.0670], Brier +0.0078 [0.0027, 0.0129]; `combined_rich_meta_summary` at k=17, AUROC +0.0121 [0.0033, 0.0208], Brier +0.0064 [0.0023, 0.0106]) actually feeding the primary gate rather than being excluded secondary/unfair arms; or (3) a gate design that could not pass by construction, misread missing keys as zero, or misapplied row-level validity/disqualification flags across the 19 benchmarks. The provided excerpt lacks the entire remainder of the JSON after `cross_runtime_c0_c2_c3_summary.prior_v848_padding_groups.regimes.1024.pooled.brier.tau2`, including the primary 19-benchmark meta-analysis, the per-regime synthesis tables, the `512` padding subgroup (16 benchmarks), the gate definition and pass/fail calculation, the artifact's own `honest_verdict` section, and 16 of 19 per-benchmark cells/references.

## WAS THAT CHECKED
No, it cannot be verified from the provided excerpt. The visible prefix shows only partial/subsidiary pieces: `c2_vs_c3_cost_integration_summary` and `native_codeagent_cost` are marked non-gating (`affects_gate: false`) and preserve experiment 10107's `disqualified` status; `combined_rich_meta_summary` flags the visible `qa` cell as `fair_primary: false`; `cgm_meta_summary` spans only 8 of 19 benchmarks; `cross_runtime_c0_c2_c3_summary` separates confounded cross-benchmark groups from the matched 100-item 2x2 factorial (`factorial`); and `prior_v848_padding_groups.regimes.1024` shows only 3 of 19 benchmarks (`acl`, `wiki`, `codeagent`), where `localized_contrastive_energy` has 0 accepted items at alpha=0.1 and a negative pooled AUROC (-0.0282, 95% CI [-0.0499, -0.0065]). Because the JSON is truncated mid-object before all alphabetically later keys (where the primary 19-benchmark synthesis, regime breakdown, gate logic, row-validity accounting, and verdict rationale would live) and elides 16 of 19 benchmark rows in earlier arrays, neither whether refutation was possible nor whether the 19-benchmark primary rows back the null can be checked here.

## EVIDENCE
- `"aggregation_only": true`
- `"benchmark_count": 19`
- `"... 16 more entries elided ..."`
- `"source_verdict": "disqualified"`
- `"affects_gate": false`
- `"cgm_meta_summary"` with `"available_k": 8`, `"point": 0.042806771303294744`, `0.018652393231409478`, `0.06696114937518001`
- `"combined_rich_meta_summary"` with `"available_k": 17`, `"fair_primary": false`, `"control": "probability_length_rich"`, `"treatment": "combined_rich"`, `"point": 0.012076002060592278`, `0.003339653992187403`, `0.020812350128997154`
- `"cross_runtime_c0_c2_c3_summary"` with `"domain_runtime_confounded": true`, `"causal_padding_effect_identified": false`
- `"prior_v848_padding_groups"` with `"primary_arm": "localized_contrastive_energy"`, `"k": 3`, `"accepted_count": 0`, `"point": -0.028177335534302246`, `-0.04988582046022803`, `-0.0064688506083764655`
- `"tau2": 0.0002207778811152089`

## RECOMMENDATION
ADD_MISSING_CONTROL

## experiment_10116_v851_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
There is no comparative or scientific efficacy claim to refute: this artifact is an administrative reconciliation receipt for milestone 2026.12.851 that loads no models, runs no experimental arms, explicitly disclaims scientific inference, and terminates in a blocked verdict. The only receipt-level assertions it makes—that reconciliation is blocked by an upstream failure while owned checks and the separate FoVer G1-G4 publication-gate snapshot pass—would be falsified if no upstream blocker were present, if owned gate checks or upstream authentication/identity checks had failed, or if the artifact promoted upstream null/disqualified results into a positive headline verdict. Note that the artifact does not run any scientific evaluation or comparative baseline, and its non-gating repository health checks timed out rather than completing.

## WAS THAT CHECKED
Yes for the administrative receipt checks visible in the artifact. `gate_check_summary.upstream_blockers` records the blocking upstream failure (experiment 10107 disqualified after `row_lint` failed with exit code 1), top-level `authentication_issues` and `identity_issues` are empty, owned validation checks (`owned_tests`, `ast_importer_check`, `ruff`) and `owned_statement_coverage` (100.0%) passed, `publication_gate_snapshot` captures the passing `scripts/publication_gate.py --json` receipt for the separate FoVer G1-G4 gates, and upstream nulls (experiments 10105, 10113, 10114, 10115) are preserved as nulls with `scientific_success_inferred` set to false. Seven additional entries in `gate_check_summary.checks` and eleven of the fourteen entries in `outcome_rows`/`per_unit_rows` are elided in the provided excerpt, and `health_run` (`historical_e2e` and `repository_health`) timed out (`affects_gate` is false), but none of those are used to claim scientific or comparative success.

## EVIDENCE
- `"honest_verdict": "blocked_v851_upstream_reconciliation"`
- `"claim_scope": "Administrative reconciliation only; no scientific success inferred."`
- `"methodology": "Authenticate all fourteen outcomes. Measure no new science. Owned checks determine readiness. Missing outcomes stay unknown. External blocks stay blocked."`
- `"inference_substrate": "no_model_load_v851_capstone"`
- `"inference_substrate_class": "no_model_load"`
- `"MODEL_SPECS": []`
- `"generated_tokens": 0`
- `"authentication_issues": []`
- `"identity_issues": []`
- `"upstream_affects_owned_readiness": false`
- `"reconciliation_ready_score": 1`
- `"paper_ready": true`
- `"Require stable G1-G4 and independent replication. Administrative readiness does not establish scientific efficacy."`
- `"preserve_source_nulls_limitations_and_claim_boundaries": true`
- `"retry_honest_null_as_win": false`
- `"current_measurement": false`
- `"scientific_success_inferred": false`
- `"experiment_id": 10107`
- `"disposition": "blocked"`
- `"reported_verdict_class": "disqualified"`
- `"name": "row_lint"`
- `"exit_code": 1`
- `"passed": false`
- `"affects_gate": false`
- `"timed_out": true`

## RECOMMENDATION
KEEP
