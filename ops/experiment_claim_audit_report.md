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

## experiment_9892_v835_summ_logits_c.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
Because this artifact is a blind data-collection and feature-extraction receipt for shard C (items 600:900) rather than an evaluation of a method, it makes no comparative, predictive, or generalization claim. The only operational assertion it records (shard readiness) would be refuted by failed or missing forward passes, incomplete item rows, opened label files or nonzero label accesses, missing raw-pair or feature-table receipts, or a failed cold replay. Any downstream scientific claim about hallucination detection or method value is absent here—the artifact lacks ground-truth labels, predictive metrics, comparator arms, and in-run numerical spot-check forwards.

## WAS THAT CHECKED
Yes for the operational receipt checks: `current_work_receipts` records 600 attempted and 600 completed forward passes with 0 failures and 0 generated tokens; `per_unit_rows` and `rows` record completed item status for the 300-item shard; `label_access_count`, `evaluator_vault_opened`, and `preconditions_checked.label_files_unopened` confirm blind collection; and `outside_checkout_cold_replay`, `owned_pytest`, and `ruff` passed (though `health_run` timed out on `repository_health` with `affects_gate: false`). No for any comparative claim or in-shard logit-error check: the artifact lacks evaluated metrics, baseline arms, and validation forwards (`spot_check_forward_count` and `validation_forwards` are 0, making `spot_check_max_abs_logit_error: 0.0` unexercised in this run).

## EVIDENCE
- `"honest_verdict": "complete_positive_v835_summ_logits_c"`
- `"verdict_class": "positive"`
- `"summ_logits_c_ready_score": 1`
- `"shard_id": "C"`
- `"item_count": 300`
- `"item_range": "600:900"`
- `"forward_count": 600`
- `"total_live_forwards": 600`
- `"forward_calls_completed": 600`
- `"forward_calls_failed": 0`
- `"generated_tokens": 0`
- `"label_access_count": 0`
- `"evaluator_vault_opened": false`
- `"label_files_unopened": true`
- `"scope": "diagnostic only"`
- `"raw_npy_pair_count": 30`
- `"absolute_metric": 1.0`
- `"status": "completed"`
- `"spot_check_forward_count": 0`
- `"spot_check_max_abs_logit_error": 0.0`
- `"validation_forwards": 0`
- `"name": "cold_replay"`
- `"passed": true`

## RECOMMENDATION
KEEP

## experiment_9893_v835_summ_admission.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a data-admission and integrity-verification receipt artifact rather than a comparative empirical study: it loads no model, performs no training or inference, opens no evaluator labels, reports no predictive or detection metrics, and evaluates no comparator arms or baselines. Its operational receipt—that the pinned upstream artifacts (Exp9888 and Exp9890–Exp9892) and 90 raw float32 dual-pass NPY pairs authenticate and reduce deterministically in float64 to 900 unique, finite, label-free feature rows sealed into TRAIN450/CAL150/TEST300 and STREAM450—would be refuted by a failed SHA256 authentication, a non-zero float64 recomputation diff against the archived tensors, any duplicate document or non-finite feature, an item count other than 900, an opened evaluator label vault, or a failed cold replay. (Note that downstream consumers must not interpret `verdict_class` or `honest_verdict` here as a comparative performance claim, because the artifact lacks labels, evaluation scores, and rival baselines.)

## WAS THAT CHECKED
Yes for the data-admission and integrity receipt; not applicable for comparative scientific claims (no model evaluation, ground-truth labels, or rival baselines exist in this artifact). The artifact checked and passed upstream artifact and raw NPY pair authentication, independent float64 cold recomputation across 90 raw pairs (yielding `max_abs_recompute_diff` of 0.0, though 90 of the row entries in `per_unit_rows`/`rows` are elided in the excerpt), 900-item coverage and document uniqueness, feature finiteness, evaluator label isolation, outside-checkout cold replay, owned unit tests/lint/100% owned statement coverage, and `verifier_check`. The non-gating repository-wide `health_run` (`repository_health`) timed out at 120s (`affects_gate` is false), and `sentence_span_lift` was explicitly left unmeasured due to the absence of sealed token-to-sentence alignment.

## EVIDENCE
- `"task_classification": "synthesis_only"`
- `"task_id": "exp9893-summ-admission"`
- `"honest_verdict": "complete_positive_v835_summ_admission"`
- `"verdict_class": "positive"`
- `"summ_admission_ready_score": 1`
- `"inference_substrate": "no_model_load_v835_summ_admission"`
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
- `"public_seal_authenticated": true`
- `"exact_900_item_coverage": true`
- `"unique_documents": true`
- `"item_count": 900`
- `"unique_document_count": 900`
- `"duplicate_document_count": 0`
- `"nonfinite_feature_count": 0`
- `"raw_npy_pairs_verified": 90`
- `"max_abs_recompute_diff": 0.0`
- `"CAL150": 150`, `"TEST300": 300`, `"TRAIN450": 450`
- `"name": "cold_replay"`, `"passed": true`
- `"name": "verifier_check"`, `"flagged_count": 0`

## RECOMMENDATION
KEEP

## experiment_9894_v835_summ_prospective_energy.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
The mechanical pre-pass reports `honest_verdict = "complete_positive_v835_summ_prospective_static"`, asserting a complete positive prospective summarization energy result across a 15-arm evaluation, though the exact claim specification and pass/fail gates are not visible in the truncated artifact text.

## WHAT WOULD REFUTE IT
Any of the following observations on the primary evaluation split (`test300`) and full arm comparison would refute a `complete_positive` headline:
1. The candidate energy arm(s) (`combined_rich`, `kan_tsl_energy`, `localized_contrastive_energy`, `svgp_kan_energy`) tie or lose to cheap serious baselines already in the arm set (`probability_length_rich`, `length_only`, `legacy_raw_energy`, `energy_donor`, or `frozen_*_transfer` arms) on the primary held-out metrics or selective-prediction gates.
2. The `complete_positive` gate is satisfied trivially or by construction (e.g., passing only against weak/uncalibrated arms, or claiming generalization while `test300` influenced head, temperature, or threshold selection).
3. Invalid rows are included in the headline aggregate, or missing metric keys are silently defaulted to zero.
4. In `eclosure_cal150_summary`, the unobserved comparator arms (such as `probability_length_rich`, `length_only`, or `legacy_raw_energy`) match or beat `combined_rich` and the energy arms in certified accepted counts.

The provided artifact excerpt lacks all JSON fields after `eclosure_cal150_summary.arms.frozen_dialogue_localized_transfer.targets["0.1"]["baseline_crc_corrected_loss"]`—including the `honest_verdict` block, the gate definitions, the primary `test300` results, arm-by-arm metric comparisons, row-level validity flags, 13 of the 15 arms in `eclosure_cal150_summary`, and any `test300` phase entry in `access_audit`.

## WAS THAT CHECKED
No. The artifact JSON is truncated mid-object inside `eclosure_cal150_summary` (only `combined_rich` and `energy_donor` are complete; `frozen_dialogue_localized_transfer` is cut off mid-entry, and the remaining 12 arms—including `probability_length_rich`, `length_only`, `legacy_raw_energy`, `kan_tsl_energy`, `localized_contrastive_energy`, and `svgp_kan_energy`—are absent). Because every top-level key alphabetically after `eclosure_cal150_summary` is missing, neither the primary `test300` outcomes nor the `honest_verdict` decision criteria nor row-level validity flags can be inspected. The two complete sections present (`cfc_pac_cal150_summary` and `citeguard_fdr_cal150_summary`) are explicitly marked `diagnostic_only: true` and `target_certificate_claimed: false`, and both yield zero certified or BH-accepted items across all 15 arms. `access_audit` logs `train450_fit`, `pure_heads_temperatures_and_sequences_frozen` (`cal150_touched_before_cert: false`), and `cal150_certification`, but does not include a `test300` evaluation phase in the visible audit list.

## EVIDENCE
- `"MODEL_SPECS": []`
- `"arm_count": 15`
- `"cal150_touched_before_pure_cert": false`
- In `access_audit`: `"phase": "train450_fit"`, `"phase": "pure_heads_temperatures_and_sequences_frozen"`, `"cal150_touched_before_cert": false`, `"phase": "cal150_certification"`
- In `cfc_pac_cal150_summary`: `"diagnostic_only": true`, `"target_certificate_claimed": false`, `"certified": false`, `"accepted_count": 0`, `"nominal_alpha": 0.1`, `"pac_margin": 0.21880337618012308`, `"shrunken_alpha": 0.0`, `"threshold": null`, `"sampling_assumptions_established": false`
- In `citeguard_fdr_cal150_summary`: `"diagnostic_only": true`, `"sentence_level_fdr_claimed": false`, `"target_certificate_claimed": false`, `"family_size": 300`, `"guarantee_established": false`, `"q": 0.05`, `"threshold": null`
- In `eclosure_cal150_summary`: `"combined_rich"`, `"energy_donor"`, `"frozen_dialogue_localized_transfer"`, `"conditional_accepted_risk_certificate": false`, `"strict_improvement_guaranteed": false`, `"strictly_enlarged_action": false`, `"validity": "Requires finite exchangeability conditional on frozen TRAIN choices; corpus stratification does not prove it"`, `"baseline_crc_corrected_loss": 0.0,`

## RECOMMENDATION
NARROW_CLAIM

## experiment_9895_v835_summ_shifted_self_learning.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
The experiment reports a complete null (`complete_null_v835_summ_shifted_learning`) for shifted self-learning from `HaluEval/qa` to `HaluEval/summarization`, scoped strictly to descriptive prequential `STREAM450` shift adaptation with `TEST300` remaining blinded and no held-out efficacy or formal coverage certificates claimed.

## WHAT WOULD REFUTE IT
The null verdict would be refuted as a false negative if the artifact's own data showed that the target adaptive method (`adaptive_localized_energy`) decisively beat both the cheaper adaptive comparators (`adaptive_scale_bias`, `adaptive_kan_tsl_refit`) and a trivial constant-prevalence baseline (Brier `0.25` at `stream_prevalence` `0.5`) on `comparable_blocks_2_through_15_brier`, or if unblinded `TEST300` evaluation showed verified positive efficacy that the `complete_null` label suppressed. Conversely, the claim would be overstated if `STREAM450` adaptation were cited as held-out `TEST` generalization or if the shadow tracks claimed formal conformal/FDR certificates. The artifact does not include an explicit constant-prevalence comparator row in `comparable_blocks_2_through_15_brier`, leaves `TEST300` unmeasured by design, and has its JSON excerpt truncated after `phase_monotonic_spans` (plus elided entries in `per_unit_rows` and `block_acceptance_summary`).

## WAS THAT CHECKED
Yes, within the declared `STREAM450` scope. First, `block_acceptance_summary` confirms the adaptive arms actually ran, optimized successfully (`optimizer_success: true`), and accepted updates (`accepted: true`, dropping block-0 loss from `8.412` to `1.019–1.309`), so the null is not a dead-pipeline artifact—the target arm had a genuine chance to win. Second, `comparable_blocks_2_through_15_brier` evaluates all six arms against ground-truth labels (`verifier_is_oracle = false`) and directly supports the null: `adaptive_localized_energy` (`0.2986`) loses to simpler adaptive rivals `adaptive_kan_tsl_refit` (`0.2686`) and `adaptive_scale_bias` (`0.2869`), and all six arms score worse than the `0.25` Brier floor of a constant-`0.5` predictor given `stream_prevalence: 0.5`. Third, blinding and non-interference were checked: `label_access_roles` excludes `TEST`, shadow tracks are explicitly labeled non-interfering `HONEST_HEURISTIC` proxies with identical `learner_state_hash_before` and `learner_state_hash_after` and no certificate claims (`target_certificate_claimed: false`, `formal_fdr_claimed: false`), unmeasured proxies (`mig`, `paraphrase`) are flagged `measured: false`, and crash-resume determinism passed (`crash_recovery_max_abs_diff: 0.0`). An explicit constant-prevalence arm and unblinded `TEST300` efficacy are absent by design, and fields alphabetically after `phase_monotonic_spans` are absent from the truncated excerpt.

## EVIDENCE
- `honest_verdict`: `"complete_null_v835_summ_shifted_learning"`
- `claim_scope`: `"descriptive prequential STREAM450 shift adaptation only; TEST300 remains blinded"`
- `comparable_blocks_2_through_15_brier`: `adaptive_kan_tsl_refit` `0.2685594654184833`, `adaptive_scale_bias` `0.28686035642729163`, `adaptive_localized_energy` `0.29858734674294335`, `adaptive_probability_length_rich` `0.3790215637666762`, `legacy_1d_adaptive_kan_tsl` `0.39500009096847305`, `frozen_qa_prior` `0.5047606779559048`
- `stream_prevalence`: `0.5`
- `block_acceptance_summary`: `accepted` `true`, `optimizer_success` `true`, `before_loss` `8.412185776402902`, `after_loss` `1.0668661508828832` (`"adaptive_localized_energy"`), `1.0188162890404409` (`"adaptive_scale_bias"`), `1.30900426097449` (`"adaptive_kan_tsl_refit"`)
- `label_access_roles`: `"TRAIN450"`, `"CAL150"`
- `inference_substrate_class`: `"no_model_load"`, `model_invoked`: `false`, `operation`: `"delayed_cached_feature_logistic_updates"`
- `carried_shadow_summaries`: `non_interfering` `true`, `affects_predictions` `false`, `affects_updates` `false`, `learner_state_hash_before` and `learner_state_hash_after` both `"sha256:75a2d872ce7bbc37719b9c0b85ae1fa6b72f465cf2bbaca1a1f49eb61faa55a8"`, `target_certificate_claimed` `false`, `formal_fdr_claimed` `false`
- `crash_recovery_exit_73_verified`: `true`, `crash_recovery_max_abs_diff`: `0.0`

## RECOMMENDATION
KEEP

## experiment_9896_v835_summ_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
The v835 summarization decision audit achieves a `complete_positive_v835_summ_decision_audit` result (with `independent_generalization_score` equal to 1) via an authenticated document-paired bootstrap on document-grounded summary faithfulness against the named fair comparator `probability_length_rich`.

## WHAT WOULD REFUTE IT
- The named fair comparator (`probability_length_rich`) tying or outperforming the candidate arm(s) (such as `combined_rich`, `kan_tsl_energy`, or `localized_contrastive_energy`) on the gating decision-audit metrics or paired-bootstrap comparisons, or bootstrap 95% confidence intervals spanning zero/unfavorable deltas.
- The gating criteria being met only by construction or only against trivial/zero-coverage baselines (`length_only`, `legacy_raw_energy`, or frozen transfer arms) without beating `probability_length_rich`.
- Leakage between training/calibration splits (e.g., `sealed_cal150`) and the scored test set (`test300`), or invalid/missing-key rows being folded into the headline metrics.
- Primary gating rows or summary fields contradicting `honest_verdict = "complete_positive_v835_summ_decision_audit"` or `independent_generalization_score = 1`.

Because the provided JSON artifact is truncated mid-object at `"localized_contrastive_energy": {`, it lacks the `localized_contrastive_energy` and `probability_length_rich` arm entries in `lane_a_certification_test300` as well as all top-level keys alphabetically after `lane_a_certification_test300` (including the gating paired-bootstrap comparison results, primary decision-audit metrics, gate pass/fail criteria, input provenance / split definitions, and per-item validity rows).

## WAS THAT CHECKED
No — it cannot be verified from the provided artifact text. Every quantitative block visible before truncation is explicitly non-gating (`concor_grounding_margin_diagnostic` is marked `"diagnostic_only": true`; `crc_feasibility_2606_29054` is marked `"affects_gate": false` and `"descriptive_only": true`; `lane_a_certification_test300.safer_clopper_pearson_cal150` is marked `"affects_gate": false` and cuts off after `length_only` right at `"localized_contrastive_energy": {`). Consequently, the provided excerpt lacks the `probability_length_rich` comparator numbers, the `localized_contrastive_energy` numbers, the `authenticated_document_paired_bootstrap` outcome tables and CIs, the gating rules that produced `complete_positive_v835_summ_decision_audit`, the source-model / train-calibration-test provenance, and the per-item rows and validity flags. While mechanical checks (`cold_replay`, `verifier_check`, `row_lint`, `owned_pytest`) passed, `verifier_is_oracle` is `false`, and `authentication_monotonic_timestamp_ns` precedes `label_open_monotonic_timestamp_ns`, those receipts do not substitute for inspecting the truncated primary metrics and comparator results.

## EVIDENCE
- `"honest_verdict": "complete_positive_v835_summ_decision_audit"`
- `"independent_generalization_score": 1`
- `"domain": "Document-grounded summary faithfulness"`
- `"fair_comparator": "probability_length_rich"`
- `"verifier_is_oracle": false`
- `"operation": "authenticated_document_paired_bootstrap"`
- `"inference_substrate_class": "no_model_load"`
- `"concor_grounding_margin_diagnostic"` has `"diagnostic_only": true`
- `"crc_feasibility_2606_29054"` has `"affects_gate": false` and `"descriptive_only": true`
- `"lane_a_certification_test300"` / `"safer_clopper_pearson_cal150"` has `"affects_gate": false`
- `"authentication_monotonic_timestamp_ns": 1888195522910610` and `"label_open_monotonic_timestamp_ns": 1888195535424342`
- `"localized_contrastive_energy": {`

## RECOMMENDATION
ADD_MISSING_CONTROL

## experiment_9897_v835_summ_complete_cost.json

**CLAIM_OVERSTATED**

## VERDICT
CLAIM_OVERSTATED

## THE HEADLINE CLAIM
The experiment emits `honest_verdict = "complete_positive_v835_summ_complete_cost"` (with `adaptation_cost_ready_score = 1`), claiming a complete positive result for complete-cost accounting and adaptation-guard/certification readiness on summarization with `unsloth/Qwen3.8-27B-GGUF`.

## WHAT WOULD REFUTE IT
Three concrete observations would refute or undermine a `complete_positive` complete-cost claim: (1) primary selective-risk certification failing at the pre-specified primary alpha (`0.1`) so promotion is disallowed, or `eclosure` failing to improve over baseline CRC by tying `baseline_threshold`; (2) "complete cost" and guard-overhead accounting omitting actual runtime components—such as leaving a guard track unmeasured, timing only cached-score/no-training proxies instead of the named methods, omitting per-paper costs, or omitting generation cost on a summarization substrate (`no_generation`); and (3) the truncated portion of the artifact (`amdahl_ceiling_summary`, end-to-end cost accounting, held-out `TEST300` accuracy/risk comparisons against serious rivals like `pure/combined_rich` and `pure/probability_length_rich`, and the gate definitions behind `complete_positive_v835_summ_complete_cost`) failing to beat non-trivial baselines or showing unfavorable Amdahl ceilings.

## WAS THAT CHECKED
Partially—and the checks visible in `adaptation_guard_overhead` already show that an unqualified `complete_positive` / `complete_cost` verdict overstates the result, while the remainder of the artifact is truncated and uncheckable. First, in `adaptation_guard_overhead.pure_CAL_certification`, primary FST-CP at `primary_alpha = 0.1` was checked and failed (`primary_passed: false`, `promotion_allowed: false`, `certified: false`, `accepted_count: 0`, `upper_risk: 0.1784 > 0.1`), all 14 family arms also failed at `0.1` and `0.2`, and `eclosure` exactly tied `baseline_threshold` at `0.1`, `0.2`, and `0.4` (`strictly_enlarged_action: false`). Second, in `adaptation_guard_overhead`, guard-cost measurement is incomplete and proxy-only: `paraphrase_uq` was never measured (`measured: false`, `status: "unavailable"`, `pair_count: 0`), `individual_paper_cost_s` is `null`, `citeguard` lacked citation spans (`citation_alignment_measured: false`, `formal_fdr_claimed: false`), `hardnet` did no embedding training (`embedding_training_performed: false`), `cfc_pac` and `duet` ran cached-score/head proxies (with `cfc_pac` having `prior_accepted_support: 0` and `cp_upper: 1.0` across blocks 0–2), and the pre-pass inference substrate is `live_gpu1_llama_cpp_qwen38_27b_pad512_no_generation` (no generation cost). Third, although visible leakage controls are clean (`test300_label_access_count: 0`, `evaluator_vault_opened: false`, `cal150_access_for_sequence: false`, `sequence_source: "TRAIN450 OOF only"`), the artifact lacks everything from `amdahl_ceiling_summary` onward due to truncation, leaving the Amdahl ceiling numbers, full cost breakdown, held-out `TEST300` evaluation/comparator tables, and the `honest_verdict` gate criteria completely unchecked. Even with the caveats in `scope` and `gate_policy`, downstream aggregation reads the `complete_positive` verdict token, which the visible evidence does not support.

## EVIDENCE
- `"adaptation_cost_ready_score": 1`
- `"gate_policy": "current_milestone_only_v1"`
- `"complete_clock_s": 9.399883376`
- `"primary_alpha": 0.1`
- `"primary_passed": false`
- `"promotion_allowed": false`
- `"scope": "Family calculations are timed diagnostics; promotion requires primary alpha=.1 success."`
- `"accepted_count": 0`
- `"certified": false`
- `"upper_risk": 0.1783953555392591`
- `"strictly_enlarged_action": false`
- `"baseline_threshold": 0.44809886053401327` and `"threshold": 0.44809886053401327`
- `"baseline_threshold": 0.5874000793276676` and `"threshold": 0.5874000793276676`
- `"baseline_threshold": 0.8060400442486626` and `"threshold": 0.8060400442486626`
- `"paraphrase_uq"` / `"measured": false` / `"reason": "No independent paraphrase pairs in sealed views"` / `"status": "unavailable"` / `"pair_count": 0`
- `"individual_paper_cost_s": null`
- `"citation_alignment_measured": false` / `"formal_fdr_claimed": false` / `"formula": "BH q=.1 over conformal ranks against prior error scores; score-only proxy, citation spans absent"`
- `"embedding_training_performed": false` / `"formula": "prior feature-norm q90 screens current novelty, prior screened labeled nearest-distance gap; no embedding training"`
- `"formula": "prior residual q90 and exact CP upper bound on prior p<=.1 errors; cached-score proxy"` / `"prior_accepted_support": 0` / `"cp_upper": 1.0`
- `"formula": "absolute disagreement of pre-block energy and probability projections; cached head proxy"`
- `"scope": "Actual released-feedback five-arm durable adaptation; HONEST_HEURISTIC paper-inspired diagnostics, no paper reproduction or unconditional guarantee."`

## RECOMMENDATION
NARROW_CLAIM

## experiment_9898_v835_summ_rust_parity.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
The compiled Rust scorer (`contrastive_energy_9898`) achieves numerical parity within the 1e-12 float64 envelope and exact decision parity (1.0 agreement rate) against the Python reference and upstream sealed predictions across all 15 frozen heads, 2 calibration lanes, 900 items, and selective decision rules, with no efficacy, training, inference, or acceleration claim.

## WHAT WOULD REFUTE IT
The claim would be refuted by any of the following observations:
1. Any head or split producing a Rust-vs-Python or Rust-vs-sealed probability discrepancy exceeding the `1e-12` envelope, or a failed JSON float64 roundtrip.
2. Any selective decision rule (`primary`, `cfc_pac`, `citeguard_fdr`, `eclosure`, `fst_cp`, `fst_cp_family`, `safer_clopper_pearson`, `score_evalue`, `scrc`) at any tested alpha (`0.1`, `0.2`, `0.4`) showing an agreement rate below `1.0`, or tie-induced null-rank p-value shifts breaking final `citeguard_fdr` decisions.
3. Evidence that the Rust binary was not actually executed independently (e.g., failing exit code or copying Python outputs verbatim rather than recomputing), that `TEST300` labels were opened (`label_access_count > 0`), or that owned build/test/clippy/unsafe gates failed.
4. A hidden degenerate-decision check: the summary JSON does not report per-rule positive/acceptance rates to confirm that every rule produced non-constant decisions, though continuous probability parity across all 15 heads and 900 items is independently non-trivial.

## WAS THAT CHECKED
Yes, across `current_work_receipts`, top-level summary metrics, `parity_breakdown`, `gate_check_summary`, `owned_statement_coverage`, and `preconditions_checked`:
1. Independent Rust execution was verified in `current_work_receipts` (`rust_evaluation` ran the compiled binary `target/release/contrastive_energy_9898` with `exit_code: 0`, `passed: true`). Non-zero ULP-level differences against the upstream sealed predictions (`sealed_max_abs_prob_diff` up to `1.1102230246251565e-15`), `4.440892098500626e-16` on `svgp_kan_energy`, and tie-breaking rank diagnostics (`rounding_tie_items` up to `109` on `pure_cal150::length_only` with `max_abs_pvalue_diff` of `0.039473684210526355`, i.e., 3/76) confirm independent float64 recomputation rather than output copying; all probability diffs stayed well below `1e-12`, and `rust_json_float_roundtrip` passed.
2. Exact decision agreement (`1.0`) was checked across all 15 heads, both lanes, all 900 items (`TRAIN450`: 450, `CAL150`: 150, `TEST300`: 300), and every decision rule with consistent totals (`40500` = 15×3×900 for `eclosure`, `fst_cp`, `safer_clopper_pearson`, `score_evalue`, `scrc`; `37800` = 14×3×900 for `fst_cp_family`, matching the omission of `fst_cp_family_cal150` on `pure_cal150::localized_contrastive_energy`; `13500` = 15×900 for `cfc_pac`; `4500` = 15×300 for `citeguard_fdr`, including under the tie-induced p-value differences).
3. Owned gates (`cargo_clippy_passed`, `cargo_test_passed`, `rust_unsafe_blocks_count`, `owned_pytest`, `ruff`, `format`, 100% statement coverage) and zero-label-access preconditions (`label_access_count: 0`, `TEST300_labels_unopened`) all passed. Historical repo-wide checks in `health_run` failed or timed out, but are explicitly out of gate scope (`gate_policy: "current_milestone_only_v1"`, `affects_gate: false`). Speedup (`observed_speedup_ratio`) is explicitly disclaimed as non-claimed and `descriptive only`. Per-rule decision positive/acceptance rates are absent from the summary JSON.

## EVIDENCE
- `honest_verdict`: `"complete_positive_v835_summ_rust_parity"`, `verdict_class`: `"positive"`, `summ_rust_parity_ready_score`: `1`
- `methodology`: `"Deterministic CPU synthesis; frozen float64 head scoring and seal replay only. No evaluator-vault access, training, inference, efficacy or acceleration claim. Null-rank p-values can differ at float64 ties; all stay inside the rank bounds induced by the 1e-12 head-score envelope. These rank differences are reported diagnostics, while all final decisions must match exactly. Near-zero probability dif...(932 chars)"`
- `timing_scope`: `"single scoring batch; excludes JSON IO and process startup; descriptive only"`
- `operation`: `"f64_head_scoring_parity"`, `name`: `"rust_evaluation"`, `exit_code`: `0`, `passed`: `true`
- `head_count`: `15`, `calibration_lane_count`: `2`, `item_count`: `900`, `label_access_count`: `0`, `"TEST300_labels_unopened"`
- `max_abs_prob_diff_all_heads`: `1.1102230246251565e-15`, `decision_agreement_rate`: `1.0`, `rust_json_float_roundtrip`: `true`
- `sealed_max_abs_prob_diff`: `1.1102230246251565e-15`, `max_abs_prob_diff`: `4.440892098500626e-16`
- `max_abs_pvalue_diff`: `0.039473684210526355`, `rounding_tie_items`: `109`
- `agreement_rate`: `1.0`, `decision_count`: `40500`, `decision_count`: `37800`, `decision_count`: `13500`, `decision_count`: `4500`
- `cargo_clippy_passed`: `true`, `cargo_test_passed`: `true`, `rust_unsafe_blocks_count`: `0`, `percent_covered`: `100.0`
- `gate_policy`: `"current_milestone_only_v1"`, `affects_gate`: `false`

## RECOMMENDATION
KEEP

## experiment_9899_v835_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This artifact makes no comparative or empirical scientific claim; it is a synthesis-only administrative reconciliation receipt (`task_classification: "synthesis_only"`, `effective_independent_groups: 0`, zero model loads/forwards/generations, `savings_claim: null`). Treating its administrative reconciliation status (`complete_positive_v835_reconciliation`) as a receipt check rather than a scientific claim, that reconciliation receipt would be falsified if any of the 12 upstream V835 slots were missing or failed SHA-256 or identity validation, if live publication gates G1-G4 had unmet gates, if owned validation checks (`owned_tests`, `ast_importer_check`, `ruff`) failed, or if upstream scientific nulls (such as `victris_v36`, `shifted_learning`, or `pure_cal_primary_fst_certified_alpha01_score: 0`) were rewritten as wins. Note that the artifact excerpt elides 10 of 13 `outcome_rows` and 7 of 10 `gate_check_summary` entries, excludes timed-out repo-wide `health_run` suites (`historical_e2e`, `repository_health`) from gating (`affects_gate: false`), and surfaces two upstream scores in top-level `science_operands` without repeating `pure_cal_primary_fst_certified_alpha01_score: 0` at top level (though it is retained in `summ_science_summary` and `continuation_decisions`).

## WAS THAT CHECKED
Yes, for the administrative reconciliation checks shown: SHA-256 input authentication (`cached_manifest_profile`, `preconditions_checked.authenticated_inputs`), absence of missing slots (`missing_upstream_slots: []`), live G1-G4 execution (`publication_gate_snapshot` via `scripts/publication_gate.py --json`), owned code tests/lint/coverage (`gate_check_summary`, `owned_statement_coverage`), and explicit preservation of upstream nulls (`continuation_decisions`, `summ_science_summary`, `shifted_learning_summary`, `victris_summary`). No comparative baseline, model evaluation, or held-out generalization check was run or claimed (`inference_required: false`, `current_measurement: false` across all domain summaries). The 10 elided `outcome_rows` and 7 elided `gate_check_summary` entries cannot be individually inspected in this truncated view.

## EVIDENCE
- `"task_classification": "synthesis_only"`
- `"claim_scope": "Administrative reconciliation only; upstream nulls, blocks and missing measurements remain unchanged."`
- `"honest_verdict": "complete_positive_v835_reconciliation"`
- `"inference_substrate": "no_model_load_v835_capstone"`
- `"target_model": "not_applicable_no_model_load"`
- `"MODEL_SPECS": []`
- `"verifier_is_oracle": false`
- `"operation": "authenticate_and_reconcile_twelve_upstream_slots"`
- `"forward_calls": 0`, `"generated_tokens": 0`, `"model_loads": 0`
- `"effective_independent_groups": 0`, `"unit": "administrative outcome slots"`
- `"savings_claim": null`, `"timing_is_gate": false`
- `"current_measurement": false`
- `"scientific_success_inferred": false`
- `"authenticated_inputs": true`, `"missing_upstream_slots": []`
- `"unmet_gates": []`, `"paper_ready": true`
- `"pure_cal_primary_fst_certified_alpha01_score": 0`
- `"retry_honest_null_as_win": false`
- `"affects_gate": false`

## RECOMMENDATION
KEEP
