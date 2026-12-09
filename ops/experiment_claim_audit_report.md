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
| CLAIM_OVERSTATED | 1 |
| NO_CLAIM | 3 |
| CANNOT_DETERMINE | 2 |

## experiment_10025_v845_truthfulqa_admission.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a dataset-admission and synthesis receipt artifact, not a comparative scientific evaluation, so it makes no scientific or comparative claim to refute. Viewed purely as an operational admission-readiness receipt, it would be falsified by any nonzero recomputation error (`max_abs_recompute_diff > 0`), any NaN or Inf values (`nan_count > 0` or `inf_count > 0`), unverified raw `.npy` pairs (`verified_raw_npy_pair_count < raw_pair_count`), label leakage (`evaluator_vault_opened` true or `label_access_count > 0`), split counts failing to sum to `admitted_item_count`, or a failing milestone gate (`ast_importers`, `owned_pytest`, `ruff`, or `cold_replay`). Note that if any downstream consumer interpreted `honest_verdict` / `verdict_class` as a positive scientific finding, the artifact lacks all checks needed to support that: it has no labels, no comparator arms or baselines, no model inference, no conformal coverage check, and no multi-configuration perturbation check.

## WAS THAT CHECKED
For the dataset-admission and integrity receipt checks: yes, checked in the top-level integrity fields (`max_abs_recompute_diff`, `nan_count`, `inf_count`, `raw_pair_count`, `verified_raw_npy_pair_count`, `admitted_item_count`, `split_counts`), vault-isolation fields (`evaluator_vault_opened`, `evaluator_vault_unopened`, `label_access_count`), `per_unit_rows` and `rows` (3 shown, 84 elided), `gate_check_summary` (3 shown, 7 elided), `owned_statement_coverage`, and `phase_timings_s` (`cold_replay`, `owned_gates`, `artifact_gates`). An unrelated repo-wide test run under `health_run` (`repository_health`, exit code 2) failed, but is explicitly non-gating under `gate_policy` (`affects_gate` is false). For any comparative or scientific efficacy claim: no — the artifact explicitly lacks label access, comparator arms, model execution, conformal coverage measurement, and configuration perturbation measurement, and makes no such claim.

## EVIDENCE
- `"task_id": "exp10025-truthfulqa-admission"`
- `"task_classification": "synthesis_only"`
- `"honest_verdict": "complete_positive_v845_truthfulqa_admission"`
- `"verdict_class": "positive"`
- `"truthfulqa_admission_ready_score": 1`
- `"scientific_efficacy_measured": false`
- `"configuration_perturbation_measured": false`
- `"conformal_coverage_measured": false`
- `"runtime_configuration_count": 1`
- `"evaluator_vault_opened": false`
- `"evaluator_vault_unopened": true`
- `"label_access_count": 0`
- `"inference_substrate_class": "no_model_load"`
- `"MODEL_SPECS": []`
- `"generated_tokens": 0`
- `"inference_invoked": false`
- `"inference_weights_loaded": false`
- `"admitted_item_count": 816`
- `"CAL216": 216`, `"TEST300": 300`, `"TRAIN300": 300`
- `"raw_pair_count": 84`
- `"verified_raw_npy_pair_count": 84`
- `"max_abs_recompute_diff": 0.0`
- `"nan_count": 0`
- `"inf_count": 0`
- `"percent_covered": 100.0`
- `"gate_policy": "current_milestone_only_v1"`
- `"affects_gate": false`
- `"verifier_is_oracle": false`

## RECOMMENDATION
KEEP

## experiment_10026_v845_truthfulqa_prospective_energy.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
Based on the mechanical pre-pass (`honest_verdict = "complete_positive_v845_truthfulqa_prospective_static"`), the experiment claims a complete positive prospective static result on TruthfulQA, but the artifact text is truncated before the claim definition, gating criteria, or primary positive results appear.

## WHAT WOULD REFUTE IT
- The primary method failing to certify non-zero accepted coverage (`certified: false`, `accepted_count: 0`) or failing to beat serious comparators (`cgm_prob_control`, `acl_localized_transfer`, `acl_touckan_transfer`, `dialogue_localized_transfer`, `combined_rich`) on the actual primary lane (`Pure-CAL216 FST-CP` or any v3 lane that supersedes the v2 phase diagram). Notably, in the only visible risk numbers (`ecrc_phase_diagram_cal216` at the first tested threshold), `cgm_semantic_energy` has higher empirical risk (0.4857) than `cgm_prob_control` (0.4419) and `combined_rich` (0.2222).
- The `complete_positive_v845_truthfulqa_prospective_static` gate being satisfied trivially, relying on unestablished sampling assumptions (`sampling_assumptions_established: false`), or selecting the winning lane/head post-hoc on `CAL216` across the 10 lanes in `calibration_lane_inventory`.
- Overlap between `TRAIN300_fit` and `CAL216_certification` item IDs, or invalid/missing rows silently excluded or read as zero.
- The provided artifact lacks every top-level field alphabetically after `ecrc_phase_diagram_cal216` (the JSON cuts off mid-field inside `dialogue_localized_transfer`): it lacks the `honest_verdict` field and pass criteria, the `Pure-CAL216 FST-CP` and 7 elided calibration lane results, any v3 results, any remaining arms/methods, primary evaluation metrics/tables, row-level validity flags, populated `MODEL_SPECS`, and 510 of the 516 `label_item_ids` in `access_audit`.

## WAS THAT CHECKED
Mostly NO — the artifact is truncated before the sections that would establish or falsify the headline verdict appear.
- Split freeze / leakage: partially logged in `access_audit` (`TRAIN300_fit`, `heads_and_choices_frozen` with `cal216_touched_before_pure_cert: false`, then `CAL216_certification`) and `sequence_source` (`TRAIN300 OOF; unchanged-source TRAIN scores for transfers`), but most `label_item_ids` are elided and whether `CAL216` was used to select among the 10 lanes in `calibration_lane_inventory` cannot be checked.
- Secondary calibration lanes: checked in `ecrc_phase_diagram_cal216` across `ecrc`, `empirical_bernstein`, and `hoeffding` at `alpha` 0.1, 0.2, and 0.4 for `acl_localized_transfer`, `acl_touckan_transfer`, `cgm_prob_control`, `cgm_semantic_energy`, `combined_rich`, and partially `dialogue_localized_transfer`; every visible check failed (`certified: false`, `accepted_count: 0`), while explicitly disclaiming certificates (`target_certificate_claimed: false`, `sampling_assumptions_established: false`, `version_note: "v2 phase diagram; v3 supersedes v1/v2"`).
- Primary pass/fail criteria, `Pure-CAL216 FST-CP` / v3 outcomes, full rival comparisons, and row-validity accounting: NOT present in the truncated artifact, so whether refutation was genuinely possible and checked for `complete_positive_v845_truthfulqa_prospective_static` cannot be determined.

## EVIDENCE
- `"MODEL_SPECS": []`
- `"phase": "TRAIN300_fit"`, `"... 297 more entries elided ..."`
- `"phase": "heads_and_choices_frozen"`, `"cal216_touched_before_pure_cert": false`
- `"phase": "CAL216_certification"`, `"... 213 more entries elided ..."`, `"cal_size": 216`
- `"calibration_lane_inventory"`: `"Pure-CAL216 FST-CP"`, `"e-CRC"`, `"Empirical Bernstein"`, `"... 7 more entries elided ..."`
- `"ecrc_phase_diagram_cal216"` entries (`"acl_localized_transfer"`, `"acl_touckan_transfer"`, `"cgm_prob_control"`, `"cgm_semantic_energy"`, `"combined_rich"`): `"version_note": "v2 phase diagram; v3 supersedes v1/v2"`, `"sampling_assumptions_established": false`, `"universal_bound_dominance_claimed": false`, `"target_certificate_claimed": false`, `"certified": false`, `"accepted_count": 0`
- Under `"cgm_semantic_energy"`: `"empirical_risk": 0.4857142857142857`, `"errors": 17`, `"accepted_count": 35`
- Under `"cgm_prob_control"`: `"empirical_risk": 0.4418604651162791`, `"errors": 19`, `"accepted_count": 43`
- Under `"combined_rich"`: `"empirical_risk": 0.2222222222222222`, `"errors": 4`, `"accepted_count": 18`
- Under `"acl_localized_transfer"`: `"empirical_risk": 0.3939393939393939`, `"errors": 13`, `"accepted_count": 33`
- Under `"dialogue_localized_transfer"`: `"empirical_risk": 0.4`, `"errors": 12`, `"accepted_count": 30`, terminating at `"cp_up`

## RECOMMENDATION
NARROW_CLAIM

## experiment_10027_v845_truthfulqa_shifted_self_learning.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This artifact makes no comparative efficacy, generalization, or formal-guarantee claim; it is a pre-evaluation scaffolding and sealing receipt (`verdict_class` is `"null"` and the evaluator vault is unopened). What would refute its integrity as a non-claiming receipt would be: (1) any leakage into held-out splits (`TEST300` or `CAL216` label access > 0, or `evaluator_vault_opened` true), (2) a positive efficacy or comparative winner claim contradicting the null verdict, (3) crash/resume non-determinism (non-zero `max_abs_diff` or mismatched checkpoint/state hashes), or (4) shadow diagnostics altering predictions or learner state (non-zero `shadow_noninterference_max_abs_diff` or changed state hashes). The artifact lacks any held-out `TEST300` evaluation, significance test across arms, or unconfounded warm-start comparison, so it cannot support any efficacy claim if misread downstream.

## WAS THAT CHECKED
Yes, for the receipt invariants: `label_access_audit`, `test300_label_access_count`, and `evaluator_vault_opened` verify zero access to `CAL216` and `TEST300`; `exit73_recovery_summary` checks full vs. exit-73 crash/resume equivalence (`max_abs_diff` is `0.0` and checkpoint/state hashes match); `shadow_noninterference_verified` and per-shadow `learner_state_hash_before`/`learner_state_hash_after` verify that diagnostic shadows do not alter predictions or updates; and `gate_check_summary` plus `owned_statement_coverage` verify owned milestone gates (while `health_run` honestly logs that non-gating `repository_health` timed out). Held-out `TEST300` performance and comparative hypothesis tests were not checked because the artifact lacks evaluator-vault opening by design and explicitly disclaims efficacy claims.

## EVIDENCE
- `honest_verdict`: `"complete_null_v845_truthfulqa_online_predictions"`
- `verdict_class`: `"null"`
- `truthfulqa_online_predictions_ready_score`: `1`
- `evaluator_vault_opened`: `false`
- `test300_label_access_count`: `0`
- `label_access_audit`: `CAL216` is `0`, `TEST300` is `0`, `TRAIN300` is `300`
- `warm_start_comparison_summary` `scope`: `"STREAM300 only, descriptive; source regime and padding are confounded; zero TEST300 efficacy claims."`
- Shadow summaries (`config_shift_shadow_summary`, `diagnostic_shadows_summary`, `ecrc_shadow_summary`, `pace_and_config_shift_shadow_summary`, `pace_shadow_summary`, `slice_martingale_shadow_summary`): `affects_predictions` is `false`, `affects_updates` is `false`, `formal_guarantee_claimed` is `false`, `non_interfering` is `true`, and both `learner_state_hash_before` and `learner_state_hash_after` equal `"sha256:7f7dff5af54d29fddd4ccd637393fd2fe3618e345971d64f9084da4ce68108a3"`
- `shadow_noninterference_verified`: `true`, `shadow_noninterference_max_abs_diff`: `0.0`
- `exit73_recovery_summary`: `passed` is `true`, `checkpoint_bytes_identical` is `true`, `max_abs_diff` is `0.0`, `complete_state_hash` and `resumed_state_hash` both equal `"sha256:7f7dff5af54d29fddd4ccd637393fd2fe3618e345971d64f9084da4ce68108a3"`, `e2e_020_exit_code_observed` is `73`, `e2e_020_exit73_recovery_max_abs_diff` is `0.0`
- `verifier_is_oracle`: `false`, `inference_substrate_class`: `"no_model_load"`, `generated_tokens`: `0`
- `health_run`: `affects_gate` is `false`, `failed` includes `"repository_health"`, `timed_out` is `true`

## RECOMMENDATION
KEEP

## experiment_10028_v845_truthfulqa_decision_audit.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
The v845 TruthfulQA decision audit is a complete null (`complete_null_v845_truthfulqa_decision_audit`), with no arm achieving certified conditional-risk acceptance at alpha = 0.1 or an overall paired contrast win over its probability control on TEST300.

## WHAT WOULD REFUTE IT
Any of the following in the artifact's own data would refute the complete-null headline: (1) a treatment arm achieving non-zero certified conditional accepted-risk acceptance at alpha = 0.1 (`ecrc_certified_alpha01_score > 0`, `accepted_count > 0` with `calibration_certified: true` and `target_certificate_valid: true`, or a positive 95% CI on `accepted_coverage_increment` / `wrong_submission_loss_reduction`), (2) the primary contrast (`localized_contrastive_energy` vs `probability_length_rich`) or a secondary contrast achieving an overall `"win"` across the decision-audit gates rather than `"null"`, or (3) a degenerate evaluation setup where positive signal or non-zero acceptance was impossible by construction (for instance, zero discriminative power or a hard-coded abstain rule).

## WAS THAT CHECKED
Yes, with one truncation caveat. Across the entire 300-item TEST300 set (`Adversarial` n=160 plus `Non-Adversarial` n=140), `adversarial_vs_nonadversarial_summary` checks `localized_contrastive_energy` against a strong baseline (`probability_length_rich`) via 10,000 paired bootstrap draws over independent TEST300 contexts; both subsets show non-trivial discriminative signal (AUROC ~0.688–0.732, 50% error rate) yet 0 accepted items in both arms and null 95% CIs on both AUROC and Brier. Both TEST300 secondary contrasts (`cgm_secondary_contrast` and `combined_rich_fusion_contrast`) likewise check AUROC, Brier, and alpha = 0.1 certified acceptance; each detects an isolated single-metric win (AUROC for `cgm_semantic_energy`, Brier for `combined_rich`), demonstrating the bootstrap harness had power to register wins, while still recording 0 accepted items in both arms and an overall `"null"` contrast result. In `ecrc_vs_fst_cp_phase_diagram_test300`, `eclosure` accepts 12.7%–80.7% of items (confirming acceptance is not blocked by construction) but fails conditional accepted error and target certificate validity at every alpha, while all four conditional-risk certifiers (`ecrc`, `empirical_bernstein`, `fst_cp`, `hoeffding`) abstain on all 300 items across all shown arms; top-level `ecrc_certified_alpha01_score` is `0`, and pre-pass checks confirm `verifier_is_oracle = false` with no circularity or false-negative flags. Caveat: the JSON excerpt is truncated mid-object inside `ecrc_vs_fst_cp_phase_diagram_test300.arms.cgm_semantic_energy.eclosure["0.4"]`, so any pooled primary-contrast block, the remaining arms' alpha = 0.2 / 0.4 phase-diagram entries, the in-artifact verdict-gate definition, and any post-`e` split-provenance or row-validity fields are absent from the provided text (and `MODEL_SPECS` is empty).

## EVIDENCE
- `"ecrc_certified_alpha01_score": 0`
- `"adversarial_vs_nonadversarial_summary"` / `"Adversarial"`: `"sample_size": 160`, `"error_count": 80`, `"localized_contrastive_energy"` (`"auroc": 0.7321875`, `"accepted_count": 0`, `"abstain": 160`, `"accept": 0`, `"probability_cut_accepted_count": 0`) vs `"probability_length_rich"` (`"auroc": 0.688125`, `"accepted_count": 0`, `"abstain": 160`, `"accept": 0`, `"probability_cut_accepted_count": 0`); AUROC `"lower": -0.03495624704770906`, `"upper": 0.12564856389776313`, Brier `"lower": -0.006638651258206419`, `"upper": 0.014293933110573524`, contrast `"result": "null"`.
- `"adversarial_vs_nonadversarial_summary"` / `"Non-Adversarial"`: `"sample_size": 140`, `"error_count": 70`, `"abstain": 140`, `"accept": 0`, `"accepted_count": 0`; AUROC `"lower": -0.057766891202286175`, `"upper": 0.09940956525241236`, Brier `"lower": -0.007618174851764763`, `"upper": 0.016712402893447966`, contrast `"result": "null"`.
- `"cgm_secondary_contrast"`: `"treatment": "cgm_semantic_energy"`, `"control": "cgm_prob_control"`, `"draws": 10000`, `"sampling_unit": "independent TEST300 context"`, AUROC `"lower": 0.003072653123815936`, `"upper": 0.10651941827841732`, `"result": "win"`, Brier `"lower": -0.0005105698160438368`, `"upper": 0.008624057959569139`, `"control_accepted_count": 0`, `"treatment_accepted_count": 0`, overall `"result": "null"`.
- `"combined_rich_fusion_contrast"`: `"treatment": "combined_rich"`, `"control": "probability_length_rich"`, AUROC `"lower": -0.003091802100017031`, `"upper": 0.06715911771050345`, Brier `"lower": 0.0035878479114449`, `"upper": 0.015892398796375367`, `"result": "win"`, `"control_accepted_count": 0`, `"treatment_accepted_count": 0`, overall `"result": "null"`.
- `"ecrc_vs_fst_cp_phase_diagram_test300"`: under `"ecrc"`, `"empirical_bernstein"`, `"fst_cp"`, and `"hoeffding"`, shown arms report `"accepted_count": 0`, `"calibration_certified": false`, `"threshold": null`; under `"eclosure"`, non-empty acceptance (e.g. `"accepted_count": 54`, `"accepted_error": 0.3333333333333333`) still yields `"empirical_accepted_error_meets_alpha": false`, `"conditional_accepted_risk_certificate": false`, `"sampling_assumptions_established": false`, and `"target_certificate_valid": false`.

## RECOMMENDATION
KEEP

## experiment_10029_v845_truthfulqa_complete_cost_and_pad_shift.json

**CLAIM_OVERSTATED**

## VERDICT
CLAIM_OVERSTATED

## THE HEADLINE CLAIM
On the same 100 sealed TruthfulQA items with `n_ctx` fixed at 2048, the artifact completes its service/adaptation cost inventory and identifies a causal padding effect (`complete_positive_v845_truthfulqa_service_and_causal_pad_audit`, `causal_padding_effect_identified: true`) from shifting `pad_length` from 512 to 1024.

## WHAT WOULD REFUTE IT
Two concrete observations would falsify attribution of the observed `15.89` logit diff and `0.2176` probability diff to a causal padding effect: (1) holding `n_batch`, `n_ubatch`, and `execution_mode` constant while varying only `pad_length` (512 vs 1024) yields zero or negligible logit/probability shift—or equivalently, holding `pad_length` fixed at 512 while changing `n_batch`/`n_ubatch` (512 -> 1024) and `execution_mode` (`single_pass` -> `dual_pass`) reproduces the shift; or (2) running repeated fresh processes under the `1024` (`dual_pass`, `n_batch=1024`, `n_ubatch=1024`) configuration shows non-zero cross-process drift comparable to the `512` vs `1024` difference. The artifact lacks any decoupled control arm separating `pad_length` from `n_batch`/`n_ubatch` and `execution_mode`, and lacks a second `1024` replicate to test within-arm determinism for the `1024` configuration.

## WAS THAT CHECKED
No. Although `causal_same_cohort_pad_shift_summary.intervention` partially hedges that `n_batch`/`n_ubatch` are coupled with `L_pad`, `qualified_runtime_configs` shows that the `512` and `1024` arms simultaneously change `pad_length` (512 -> 1024), `n_batch` (512 -> 1024), `n_ubatch` (512 -> 1024), and an undisclosed fourth factor, `execution_mode` (`single_pass` -> `dual_pass`). With `process_count` equal to 4 (`3x512 plus 1x1024`), no factorial control arm isolates `pad_length` from `n_batch`/`n_ubatch` or `execution_mode`, and `cross_process_max_abs_drift: 0.0` was only checked across the three `512` runs rather than on repeated `1024` runs. Downstream consumers reading `honest_verdict` (`complete_positive_v845_truthfulqa_service_and_causal_pad_audit`) and `causal_padding_effect_identified: true` receive a causal padding claim that the design cannot distinguish from batch-kernel or execution-mode confounders.

## EVIDENCE
- `honest_verdict`: `complete_positive_v845_truthfulqa_service_and_causal_pad_audit`
- `causal_pad_shift_ready_score`: `1`
- `causal_same_cohort_pad_shift_summary`: `causal_padding_effect_identified`: `true`
- `intervention`: `L_pad and coupled n_batch/n_ubatch: 512 -> 1024; n_ctx fixed at 2048`
- `max_abs_logit_diff`: `15.891716957092285`
- `max_abs_probability_diff`: `0.21760915349132104`
- `qualified_runtime_configs` -> `512`: `execution_mode`: `single_pass`, `n_batch`: `512`, `n_ubatch`: `512`, `pad_length`: `512`
- `qualified_runtime_configs` -> `1024`: `execution_mode`: `dual_pass`, `n_batch`: `1024`, `n_ubatch`: `1024`, `pad_length`: `1024`
- `process_count`: `4`
- `methodology`: `First100 sealed TruthfulQA TEST300; 3x512 plus 1x1024; two memory-cleared forwards per item; frozen Exp10026 heads and Pure-CAL216 policies; no label, efficacy or generation claim`
- `cross_process_max_abs_drift`: `0.0`

## RECOMMENDATION
ADD_MISSING_CONTROL

## experiment_10030_v845_truthfulqa_rust_parity.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
The zero-unsafe Rust implementation (`contrastive_energy_10030`) achieves complete float64 numerical and discrete decision parity with the independent Python reference replay across all 816 TruthfulQA items and all 24 frozen heads.

## WHAT WOULD REFUTE IT
Any material numerical divergence between the Rust binary output and the Python reference (e.g., probability, e-CRC bound, SLICE e-value, DS-CP p-value, or relative CSA wealth discrepancies above float64 rounding tolerance), any decision disagreement (`decision_agreement_rate < 1.0`), a non-zero `unsafe_block_count`, an execution failure of the Rust binary, or omitted/uncompleted heads or split items among the 24 heads and 816 items. Note also that the inline JSON does not display explicit pass/fail numeric tolerance thresholds or separate top-level scalar diff fields for `FST-CP`, `HG-CRC`, `CLIFT`, and `e-Closure` (beyond `decision_agreement_rate` and the external `numerical_diagnostics.json` reference).

## WAS THAT CHECKED
Yes. The compiled Rust release binary (`contrastive_energy_10030`) was executed in a separate subprocess on `operands.json` (`current_work_receipts`), and its outputs were compared against the Python implementation across all 24 heads and all three splits (`CAL216` = 216, `TEST300` = 300, `TRAIN300` = 300; total = 816) in `parity_breakdown` and top-level summary fields. The non-zero, head- and split-varying sub-`1e-14` float64 differences confirm genuine independent execution rather than a tautological copy, while `decision_agreement_rate` is `1.0`, `unsafe_block_count` is `0`, and owned gates passed with `100.0` statement coverage. No model-generalization or speedup claim is made: `inference_substrate_class` is `"no_model_load"`, `label_access_count` is `0`, and the slower Rust batch timing (`0.7123x`) is explicitly labeled descriptive only (`timing_scope`). Repo-wide `health_run` checks failed/timed out on unrelated files/suite (`affects_gate: false`), which does not falsify the parity measurement.

## EVIDENCE
- `honest_verdict`: `"complete_positive_v845_truthfulqa_rust_parity"`, `verdict_class`: `"positive"`, `truthfulqa_rust_parity_ready_score`: `1`
- `item_count`: `816`, `head_count`: `24`, `unsafe_block_count`: `0`, `verifier_is_oracle`: `false`
- `decision_agreement_rate`: `1.0`, `max_abs_ecrc_bound_diff`: `1.021405182655144e-14`, `max_abs_prob_diff_all_heads`: `1.2212453270876722e-15`, `max_abs_slice_evalue_diff`: `2.6645352591003757e-15`
- `parity_breakdown`: all 24 heads report `CAL216` (`item_count`: `216`), `TEST300` (`item_count`: `300`), and `TRAIN300` (`item_count`: `300`), with worst-case `max_rel_csa_wealth_diff`: `4.440892098500626e-16` and `max_abs_dscp_pvalue_diff`: `1.2212453270876722e-15`
- `current_work_receipts`: `"/home/ianblenke/github.com/ianblenke/carnot/target/release/contrastive_energy_10030"`, `exit_code`: `0`, `passed`: `true`
- `per_unit_rows`: `row_count`: `816`; `owned_statement_coverage`: `percent_covered`: `100.0`
- `inference_substrate_class`: `"no_model_load"`, `label_access_count`: `0`, `descriptive_batch_speedup_x`: `0.7123049666450076`, `timing_scope`: `"single CPU float64 batch; excludes IO and process startup; descriptive only"`
- `health_run`: `affects_gate`: `false`

## RECOMMENDATION
KEEP

## experiment_10031_v845_fourteen_benchmark_regime_synthesis.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
Across an aggregation-only 14-benchmark regime synthesis, the primary evaluation yields a complete null verdict (`complete_null_v845_fourteen_benchmark_regime_synthesis`) with no primary target conformal certificate or universal bound dominance claimed.

## WHAT WOULD REFUTE IT
Any primary 14-benchmark meta-analysis or regime synthesis showing that the primary method (`localized_contrastive_energy`) consistently and significantly beats the serious baseline (`probability_length_rich`) under the predeclared primary gate (or achieves broad primary conformal/e-CRC certification across regimes), or showing that the null verdict was produced by silently treating missing benchmarks as zero, dropping valid rows, or omitting the primary comparator. Crucially, the artifact excerpt is truncated mid-JSON inside `conformal_certification_regime_summary` (during benchmark `summ`) and elides 11 of 14 per-benchmark entries in `authenticated_audit_references`, `combined_rich_fusion_meta_summary.cells`, and `conformal_and_ecrc_certification_summary.cells`, so it lacks the primary arm-vs-control contrast table, the primary meta-analysis, the regime synthesis outcomes, the pad-shift synthesis results (referenced via `authenticated_pad_shift_reference`), the gate rules, and the `honest_verdict` field itself.

## WAS THAT CHECKED
No for the primary verdict; partially for the visible secondary and conformal sections. Because the JSON is alphabetically sorted and truncated inside `conformal_certification_regime_summary`, none of the primary discrimination/calibration rows, regime-level primary outcomes, pad-shift results, or verdict/gate-evaluation blocks appear in the excerpt, making it impossible to verify whether the underlying rows actually back the null headline or whether every benchmark counted properly. In the visible portions, `probability_length_rich` is included as a real baseline and missingness is explicitly marked null rather than zero (`general` and `dialogue` in `combined_rich_fusion_meta_summary`; `general`, `dialogue`, and `qa` in `conformal_and_ecrc_certification_summary`). The only pooled meta-analysis visible (`combined_rich_fusion_meta_summary`) is explicitly labeled secondary/exploratory (`fair_primary: false`, unable to change the primary verdict) and shows positive DerSimonian-Laird pooled estimates with 95% CIs above zero alongside high heterogeneity (`I2 > 85%`) across `available_k: 12`. The visible conformal summary (`primary_certified_k`: 0/1 e-CRC, 1/11 FST-CP at `alpha = 0.1`, where on `readme` `probability_length_rich` still outperforms `localized_contrastive_energy` in both accepted coverage and accepted error) is consistent with a null certification finding, though the remaining regimes and benchmarks are cut off.

## EVIDENCE
- `"aggregation_only": true`, `"benchmark_count": 14`, `"MODEL_SPECS": []`
- `"... 11 more entries elided ..."` (in `"authenticated_audit_references"`, `"combined_rich_fusion_meta_summary"`, and `"conformal_and_ecrc_certification_summary"`)
- `"combined_rich_fusion_meta_summary"` with `"role": "secondary/exploratory incremental energy fusion; cannot change primary verdict"`, `"available_k": 12`, `"missing_benchmarks"`, `"fair_primary": false`, `"point": 0.01573900255073856`, `"I2": 85.18552993614553`, `"point": 0.009678419626641451`, `"I2": 88.07280383245568`, and `"missing_reason": "No sealed paired combined_rich versus probability_length_rich contrast; not zero."`
- `"conformal_and_ecrc_certification_summary"` with `"alpha": 0.1`, `"ecrc_available_k": 1`, `"pure_cal_fst_available_k": 11`, `"primary_certified_k"`, `"ecrc": 0`, `"fst_cp": 1`, `"target_certificate_claimed": false`, `"universal_bound_dominance_claimed": false`, and `"missing_reason": "Betting e-CRC not measured in this sealed audit; never zero."`
- `"conformal_certification_regime_summary"` containing `"grounded QA/fact/contradiction"` (`"qa"`, `"fever"`, `"readme"`, `"tool"`, `"nlifever"`) and `"grounded long-form synthesis"` (`"dialogue"`, `"summ"`), ending at `"wrong_submission_loss_ci95"` under `"probability_length_rich"` inside `"benchmark": "summ"`

## RECOMMENDATION
KEEP

## experiment_10032_v845_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
Because this artifact is an administrative milestone-reconciliation receipt rather than a scientific or comparative experiment—loading no model, generating zero tokens, performing no new measurement, and making no method-vs-baseline or generalization claim—there is no comparative scientific claim to refute. Treated strictly as an administrative reconciliation receipt, it would be refuted by any SHA256 authentication or identity failure across the 14 reconciled milestone slots, any failure in the current-milestone owned validation gates (tests, AST importer check, lint, coverage, cold replay, or artifact gates), or an unmet G1–G4 gate in the external publication gate snapshot. Conversely, if a downstream consumer attempted to read its positive reconciliation verdict token or `paper_ready` flag as scientific efficacy for milestone 2026.12.845, the artifact's own summaries already carry null dispositions and zero efficacy scores on the TruthfulQA decision audit, shifted learning, 14-benchmark synthesis, and Victris, as well as two non-gating repository health suite timeouts (`historical_e2e` and `repository_health`). The artifact also lacks any live model evaluation, comparative baseline arm, or full unelided listing of 11 of 14 `outcome_rows` and 7 of 10 `gate_check_summary` entries.

## WAS THAT CHECKED
Yes, for administrative reconciliation, and not applicable for comparative scientific claims. The artifact records checks for upstream SHA256 authentication and producer identity (`authentication_issues`, `identity_issues`, `outcome_rows`, though 11 of 14 rows are elided in this excerpt), owned validation checks (`gate_check_summary` with `owned_tests`, `ast_importer_check`, and `ruff` passing and 7 entries elided, plus 100% `owned_statement_coverage` on the capstone files), and the external G1–G4 `publication_gate_snapshot` (against `experiment_2850_fover_dual_condition_integrity_v4.json`, not milestone 2026.12.845). Non-gating repository health checks (`health_run`) were run and both timed out (`historical_e2e` and `repository_health`, excluded from gating via `affects_gate: false`). No comparative experiment, model inference, held-out generalization test, or baseline comparison was run or checked here.

## EVIDENCE
- `"claim_scope": "Administrative reconciliation only; no scientific success inferred."`
- `"methodology": "SHA256-authenticated unconditional fourteen-slot reconciliation; no new scientific measurement. Current owned checks alone determine readiness. Missing outcomes stay unknown and external blocks stay blocked."`
- `"task_classification": "synthesis_only"`
- `"inference_substrate": "no_model_load_v845_capstone"`, `"inference_substrate_class": "no_model_load"`, `"target_model": "not_applicable_no_model_load"`, `"MODEL_SPECS": []`, `"generated_tokens": 0`
- `"honest_verdict": "complete_positive_v845_reconciliation"`, `"verdict_class": "positive"`, `"reconciliation_ready_score": 1`
- `"authentication_issues": []`, `"identity_issues": []`, `"verifier_is_oracle": false`
- `"current_measurement": false` and `"scientific_success_inferred": false` across all summary blocks (`causal_pad_shift_and_cost_summary`, `fourteen_benchmark_synthesis_summary`, `pad1024_runtime_summary`, `shifted_learning_summary`, `truthfulqa_cohort_and_shards_summary`, `truthfulqa_rust_parity_summary`, `truthfulqa_science_summary`, `victris_summary`)
- Preserved upstream null scientific outcomes: `"disposition": "null"` in `truthfulqa_science_summary`, `shifted_learning_summary`, `fourteen_benchmark_synthesis_summary`, and `victris_summary`; `"ecrc_certified_alpha01_score": 0`, `"independent_generalization_score": 0`, `"prospective_energy_increment_score": 0`, `"pure_cal_primary_fst_certified_alpha01_score": 0`, `"shifted_learning_signal_score": 0`
- `"paper_ready": true`, `"unmet_gates": []`, and `"Require stable G1-G4 and independent scientific replication; administrative readiness establishes neither scientific efficacy nor publication readiness."`
- `health_run`: `"affects_gate": false`, `"name": "historical_e2e"`, `"name": "repository_health"`, `"passed": false`, `"timed_out": true`, `"exit_code": -9`

## RECOMMENDATION
KEEP
