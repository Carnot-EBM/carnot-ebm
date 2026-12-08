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
| NO_CLAIM | 3 |
| CANNOT_DETERMINE | 3 |

## experiment_9957_v840_mmlupro_admission.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a scaffolding and data-admission receipt artifact (`synthesis_only`, `no_model_load`) making no comparative or empirical performance claim; it neither runs model inference nor opens evaluation labels, and it lacks any accuracy, calibration, or arm-to-arm comparison between `semantic_residual_energy` and `semantic_residual_prob_control`. Treating only its operational admission-readiness receipt as a checkable statement, it would be refuted by missing or duplicate items, NaN/Inf values, hash/provenance mismatch against upstream shards, float64 cold-recomputation discrepancy exceeding `1e-12` on the 90 checked logit pairs, unintended label access (`label_access_count > 0`), or failure of an owned gate check.

## WAS THAT CHECKED
No comparative claim is evaluated here because labels remain intentionally unopened and no evaluation metrics or baseline comparisons are present (those belong to downstream experiments consuming the admitted views). The receipt's own data-integrity and code-gate checks were run and reported in top-level counters, `rows` / `per_unit_rows`, `owned_statement_coverage`, and `gate_check_summary` (with zero missing/duplicate/NaN/Inf counts, zero recomputation diff across 90 sampled pairs, and passing owned checks; the separate full-repo `health_run` / `repository_health` timed out at 120s under `affects_gate: false`).

## EVIDENCE
- `"task_classification": "synthesis_only"`
- `"task_id": "exp9957-mmlupro-admission"`
- `"honest_verdict": "complete_positive_v840_mmlupro_admission"`
- `"verdict_class": "positive"`
- `"mmlupro_admission_ready_score": 1`
- `"inference_substrate": "no_model_load_v840_mmlupro_admission"`
- `"inference_substrate_class": "no_model_load"`
- `"MODEL_SPECS": []`
- `"inference_invoked": false`
- `"inference_weights_loaded": false`
- `"generated_tokens": 0`
- `"evaluator_labels_unopened": true`
- `"label_access_count": 0`
- `"item_count": 900`
- `"missing_item_count": 0`
- `"duplicate_item_count": 0`
- `"nan_count": 0`
- `"inf_count": 0`
- `"raw_pair_recompute_count": 90`
- `"max_abs_recompute_diff": 0.0`
- `"max_abs_token_recompute_diff": 0.0`
- `"verifier_is_oracle": false`
- `"gate_policy": "current_milestone_only_v1"`
- `"affects_gate": false`
- `"name": "repository_health"`
- `"timed_out": true`

## RECOMMENDATION
KEEP

## experiment_9958_v840_mmlupro_prospective_energy.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
Based on the mechanical pre-pass verdict `complete_positive_v840_mmlupro_prospective_static`, the artifact claims a complete positive static prospective evaluation outcome for the v840 MMLU-Pro energy experiment across its 21 arms, though the exact headline statement and primary gate definitions are absent from the truncated JSON.

## WHAT WOULD REFUTE IT
The `complete_positive_v840_mmlupro_prospective_static` claim would be refuted by any of the following in the primary evaluation section (which the artifact lacks due to mid-file truncation):
1. A non-energy rival arm—specifically `probability_length_rich`, `semantic_residual_prob_control`, `length_only`, or a transfer arm such as `nlifever_transfer`—tying or beating the proposed energy arms (`kan_tsl_energy`, `localized_contrastive_energy`, `semantic_residual_energy`, `svgp_kan_energy`, `touckan_energy`) and `combined_rich` on the primary prospective metric(s).
2. The primary success gates being satisfied by construction, evaluated in-sample on `train360_fit` rather than held-out `cal240_certification` (or a separate unseen split), or relying on threshold/arm choices tuned on `cal240` rather than frozen after `train360_fit`.
3. Invalid or excluded rows contaminating the headline aggregation, or missing keys silently reading as zero.
4. Any primary selective-risk or confidence-lift gate mirroring the diagnostic `clift_cal240_summary` pattern, where every energy arm and `combined_rich` fails to certify while `probability_length_rich` and `nlifever_transfer` succeed.

## WAS THAT CHECKED
No—almost none of the primary refutation checks can be verified because the artifact JSON is truncated mid-float inside `csa_cal240_summary.arms.legacy_raw_energy` (at `"threshold": 0.4605153799320`), omitting the remaining 14 arms of `csa_cal240_summary` and every top-level key alphabetically after `csa_cal240_summary` (including the primary evaluation metrics, arm-vs-rival comparisons, success/gate criteria, row validity flags, and the `honest_verdict` field itself).

What IS visible in the untruncated prefix:
- Split / freeze hygiene (Q3): `access_audit` records `train360_fit`, an `all_heads_and_choices_frozen` hash with `cal240_touched_before_pure_cert: false`, and `cal240_certification`. However, because primary metric fields are missing, it cannot be verified that the headline metric was scored strictly on frozen `cal240` (or another held-out split) without leakage or in-sample scoring.
- Oracle / circularity (Q2): Mechanical pre-pass reports `verifier_is_oracle = false`, but the primary scoring definition is absent due to truncation.
- Rival comparison (Q4): Serious non-energy rivals (`probability_length_rich`, `semantic_residual_prob_control`, `length_only`, and transfer arms) are included in the 21 arms. In the only complete evaluation block present (`clift_cal240_summary`, explicitly marked `diagnostic_only: true` and `target_certificate_claimed: false`), all six energy arms and `combined_rich` fail to certify (`chosen: null`, `signed_trust_weight: 0.0`), while the non-energy rival `probability_length_rich` and `nlifever_transfer` both achieve `certified: true`. In the truncated `csa_cal240_summary` (also `diagnostic_only: true`, `target_certificate_claimed: false`), every visible grid entry has `crossed: false`, with 13 of 16 grid points elided per arm. Because both visible summaries disclaim target certification and the primary evaluation table is truncated, it cannot be determined whether the headline `complete_positive` claim is supported, overstated, or refuted by the primary rows.
- Row validity (Q5): Not checkable; no row-level records, validity flags, or exclusion counts appear before truncation.

## EVIDENCE
- `"MODEL_SPECS": []`, `"arm_count": 21`, `"cal240_touched_before_pure_cert": false`
- `"phase": "train360_fit"`, `"phase": "all_heads_and_choices_frozen"`, `"phase": "cal240_certification"`
- Under `"clift_cal240_summary"`: `"diagnostic_only": true`, `"target_certificate_claimed": false`
- Under `"clift_cal240_summary"` for `"probability_length_rich"`: `"certified": true`, `"errors": 16`, `"lower_lift": 0.010773391353060102`, `"support": 56`, `"signed_trust_weight": 0.010773391353060102`
- Under `"clift_cal240_summary"` for `"nlifever_transfer"`: `"certified": true`, `"errors": 6`, `"lower_lift": 0.008643320336167215`, `"support": 29`, `"signed_trust_weight": 0.008643320336167215`
- Under `"clift_cal240_summary"` for `"combined_rich"`, `"kan_tsl_energy"`, `"legacy_raw_energy"`, `"localized_contrastive_energy"`, `"semantic_residual_energy"`, `"svgp_kan_energy"`, and `"touckan_energy"`: `"chosen": null`, `"signed_trust_weight": 0.0` (both `"polarity": 1` and `"polarity": -1`)
- Under `"csa_cal240_summary"`: `"diagnostic_only": true`, `"target_certificate_claimed": false`, `"crossed": false` across all visible grid entries up to `"legacy_raw_energy"` ending at `"threshold": 0.4605153799320`

## RECOMMENDATION
CORRECT_THE_RECORD

## experiment_9959_v840_mmlupro_shifted_self_learning.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
Cached-feature shifted self-learning across twelve causally sealed `TRAIN360` blocks yields an honest null (`complete_null_v840_mmlupro_shifted_learning`, `verdict_class: "null"`) with no positive shifted-learning claim, while sealing causal online predictions without touching `CAL240` or `TEST300` labels.

## WHAT WOULD REFUTE IT
This honest-null claim would be refuted by: (1) an adaptive shifted-learning arm decisively beating both frozen priors, the matched `adaptive_probability_length_rich` / `adaptive_nlifever_probability_length_rich` comparators, and a trivial constant-0.5 predictor (Brier = 0.25) on calibrated or held-out performance; (2) causal or split leakage showing nonzero label access on `CAL240`/`TEST300` or block-0 adaptive predictions diverging from the frozen prior before any labels are released; or (3) shadow diagnostics mutating learner state (`learner_state_hash_before` differing from `learner_state_hash_after`) or crash-resume recovery failing (`exit73_recovery_error > 0`). The artifact lacks an explicit constant/base-rate baseline arm and lacks held-out `TEST300` evaluation (intentionally sealed for downstream use).

## WAS THAT CHECKED
Yes, across `prequential_brier_by_arm`, `rows` (96 block-arm rows across 8 arms and 12 blocks, 93 elided), `per_unit_rows` (2,880 `STREAM360` item rows, 2,877 elided), `label_access_audit`, `preconditions_checked`, `exit73_recovery_summary`, and `shadows_summary`, and none of the refuting conditions occurred. Every arm's prequential Brier score exceeds 0.2698 (worse than a trivial constant-0.5 predictor's 0.25); under PRMBench warm-start, `adaptive_localized_energy` (0.2733) is beaten by `adaptive_probability_length_rich` (0.2722) and `adaptive_kan_cl_refit` (0.3006) is worse than `frozen_nlifever_prior` (0.3000); under NLI-FEVER warm-start, `adaptive_nlifever_warm_localized_energy` (0.2698) edges `adaptive_nlifever_probability_length_rich` (0.2719) by only 0.0021. Split and causal integrity checks hold (`CAL240` and `TEST300` accesses are 0, block-0 `adaptive_localized_energy` matches `frozen_prmbench_prior` identically, all shadow summaries report identical before/after learner state hashes, and crash recovery has `max_abs_diff` 0.0). Two non-headline caveats: the artifact lacks an explicit constant/base-rate baseline arm (which would only reinforce the null), and the secondary descriptive flag `nlifever_adapts_faster_descriptively` reflects lower total Brier driven by a better initial block-0/frozen prior (0.2815 vs 0.3052 at block 0; 0.3000 vs 0.3343 frozen) rather than a larger adaptation drop (-0.0302 vs -0.0610), which is explicitly marked descriptive and does not contradict the `null` headline verdict.

## EVIDENCE
- Headline verdict and substrate: `honest_verdict`: `complete_null_v840_mmlupro_shifted_learning`; `verdict_class`: `null`; `verifier_is_oracle`: `false`; `inference_substrate`: `no_model_load_v840_mmlupro_shifted_learning`; `generated_tokens`: `0`.
- Per-arm prequential Brier (`prequential_brier_by_arm`): `frozen_prmbench_prior`: `0.33426624359664686`; `frozen_nlifever_prior`: `0.3000483935199866`; `adaptive_kan_cl_refit`: `0.30059569989953844`; `adaptive_nlifever_kan_cl_refit`: `0.29634095514259245`; `adaptive_localized_energy`: `0.27327328853347516`; `adaptive_probability_length_rich`: `0.27222084307665095`; `adaptive_nlifever_probability_length_rich`: `0.27191962409479914`; `adaptive_nlifever_warm_localized_energy`: `0.2698271448172992`.
- Causal block-0 parity (`rows`): `frozen_prmbench_prior` and `adaptive_localized_energy` at `block`: `0` both have `brier`: `0.30520130588500505` and `logloss`: `1.0690122283397907`.
- Label and split isolation (`label_access_audit`, `preconditions_checked`, `stream_schedule`): `CAL240`: `0`; `TEST300`: `0`; `TRAIN360`: `360`; `test300_label_access_count`: `0`; `no_test_labels`: `true`; `block_count`: `12`; `block_size`: `30`; `label_delay_blocks`: `1`.
- Non-interference and recovery (`shadows_summary`, `corrupted_feedback_ocp_shadow_summary`, `exit73_recovery_summary`): `affects_predictions`: `false`; `affects_updates`: `false`; `non_interfering`: `true`; `learner_state_hash_before` and `learner_state_hash_after` both equal `sha256:4e238c3281c68a78eefa473a8c7c25543fde262e903a713dd644c25694afc9fd`; `exit73_recovery_error`: `0.0`; `max_abs_diff`: `0.0`; `passed`: `true`.
- Descriptive warm-start comparison (`warm_start_comparison_summary`): `nlifever_adapts_faster_descriptively`: `true`; `nlifever_brier`: `0.2698271448172992`; `prmbench_brier`: `0.27327328853347516`; block-0 `nlifever_brier`: `0.2814782089429844` vs `prmbench_brier`: `0.30520130588500505`.

## RECOMMENDATION
KEEP

## experiment_9960_v840_mmlupro_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
The v840 MMLU-Pro decision audit reports a complete null result (`honest_verdict = "complete_null_v840_mmlupro_decision_audit"`, `independent_generalization_score = 0`) with zero certified acceptance across the evaluated arms on TEST300.

## WHAT WOULD REFUTE IT
Any of the following observations in the artifact's own data would refute either the null headline or the claim that refutation was given a fair chance:
1. Any arm—especially in the truncated portion of `lane_a_certification_test300` after `legacy_raw_energy`—achieving certified acceptance (`certified: true`, `accepted_count > 0`) at risk tolerances `0.1`, `0.2`, or `0.4` under `SAFER_clopper_pearson`, `SCRC_hoeffding`, or `SCoRE_betting_evalues`.
2. Any statistically significant positive paired-bootstrap contrast in the truncated paired-bootstrap or non-Lane-A sections (e.g., `lane_b_*` or paired decision-audit comparisons implied by `operation = "authenticated_unique_cid_paired_bootstrap"`).
3. Evidence in the missing calibration statistics, base error rates, or row-level validity flags that `sealed_calibration` could not plausibly have certified any arm even at risk tolerance `0.4` (for example, an empty/invalid calibration split or a wrong-key zero-read forcing `threshold: null` by construction).
4. A stronger comparative or positive claim in truncated summary, verdict-rationale, or conclusion fields that conflicts with the `complete_null` verdict token.

## WAS THAT CHECKED
No—only partially, because the provided artifact JSON is truncated mid-key inside `lane_a_certification_test300.arms.legacy_raw_energy.SAFER_clopper_pearson["0.1"]`. In the visible prefix, `authentication_monotonic_timestamp_ns` precedes `label_open_monotonic_timestamp_ns`, automated checks (`cold_replay`, `verifier_check`, `row_lint`) passed on the full candidate file, and all six complete visible arms (`combined_rich`, `dialogue_transfer`, `fever_contradiction_transfer`, `general_transfer`, `gsmplus_transfer`, `kan_tsl_energy`) plus the start of `legacy_raw_energy` report `sealed_calibration.certified: false`, `threshold: null`, and `accepted_count: 0` over `sample_size: 300`. However, because top-level keys are alphabetically sorted and the JSON cuts off inside `lane_a_certification_test300`, the artifact excerpt lacks: (1) the remainder of `legacy_raw_energy` and any candidate or rival baseline arms alphabetically after `legacy_raw_energy`; (2) any `lane_b_*` or paired-bootstrap comparison results corresponding to `authenticated_unique_cid_paired_bootstrap`; (3) calibration-split sizes, base accuracies, and score distributions needed to check whether certification could genuinely have succeeded; (4) row-level validity flags or filtered-row counts; and (5) any top-level summary, decision-rule, or verdict-rationale fields.

## EVIDENCE
- `"honest_verdict": "complete_null_v840_mmlupro_decision_audit"`
- `"independent_generalization_score": 0`
- `"operation": "authenticated_unique_cid_paired_bootstrap"`
- `"bootstrap_draws": 10000`
- `"bootstrap_sampling_unit": "unique TEST300 cid"`
- `"authentication_monotonic_timestamp_ns": 2008120436438015`
- `"label_open_monotonic_timestamp_ns": 2008120502870296`
- `"lane_a_certification_test300"`
- `"combined_rich"`, `"dialogue_transfer"`, `"fever_contradiction_transfer"`, `"general_transfer"`, `"gsmplus_transfer"`, `"kan_tsl_energy"`, `"legacy_raw_energy"`
- `"SAFER_clopper_pearson"`, `"SCRC_hoeffding"`, `"SCoRE_betting_evalues"`
- `"accepted_count": 0`, `"accepted_coverage": 0.0`, `"sample_size": 300`, `"empty_bootstrap_draws": 10000`
- `"certified": false`, `"threshold": null`
- `"accepted_error": "undefined_no_accepted_items"`
- `"name": "verifier_check"`, `"passed": true`, `"flag_count": 0`, `"max_severity": -1`
- `"name": "row_lint"`, `"passed": true`

## RECOMMENDATION
KEEP

## experiment_9961_v840_mmlupro_complete_cost.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a service-cost inventory, runtime-telemetry receipt, and non-interfering diagnostic trace artifact that explicitly disqualifies itself (`complete_disqualified_v840_mmlupro_complete_cost`) with zero readiness scores and makes no comparative efficacy, generalization, speedup, theorem, or paper-reproduction claim. To turn this into a falsifiable claim (or to contradict its own receipt assertions), one would look for: (a) a positive verdict or nonzero readiness/qualification flag despite zero generated tokens, unopened evaluator vault, and `service_inventory_qualified: false`; (b) shadow diagnostics mutating learner state (`learner_state_hash_before != learner_state_hash_after` or `noninterference: false`), or accessing sealed TEST300 labels (`test300_label_access_count > 0`); or (c) parity failures across processes or between uncached and reused preparation tensors (`all_prep_tensors_equal: false`, `max_cross_process_prob_diff > 0`, `native_decision_parity_rate < 1.0`). Note that the artifact excerpt lacks 8 elided entries of `gate_check_summary` and is truncated mid-way through the third entry of `per_unit_rows` (omitting any summary or disqualification-reason fields that may follow alphabetically), so the specific trigger(s) behind the disqualification status cannot all be inspected from the excerpt alone.

## WAS THAT CHECKED
Yes for the operational receipt and non-claim guards, and not applicable for comparative efficacy/speedup claims because none are made. Non-interference and label isolation are checked in `adaptation_guard_overhead` (matching before/after learner state hashes across all shadow tracks, `noninterference: true`, `readback_exact: true`, `test300_label_access_count: 0`) and at top level (`evaluator_vault_opened: false`, `generated_tokens: 0`). Tensor and numerical parity are checked via `all_prep_tensors_equal`, `max_cross_process_prob_diff`, `native_decision_parity_rate`, `native_max_abs_prob_diff`, and per-item `prep_tensor_equal` in `per_unit_rows`. Explicit non-claim flags are recorded in `amdahl_ceiling_summary` (`local_speedup_claim: false`, `affects_gate: false`), `external_hardware_operation_map` (`local_speedup: null`, `local_speedup_claim: false`), and `adaptation_guard_overhead.guard_tracks` (`affects_predictions: false`, `affects_updates: false`, `non_interfering: true`). As noted above, 8 of 11 entries in `gate_check_summary`, 9 of 12 blocks in each shadow trace, and all remaining rows and top-level keys after row 3 of `per_unit_rows` are elided or truncated, so the full list of disqualification reasons is not present in the provided text.

## EVIDENCE
- `"honest_verdict": "complete_disqualified_v840_mmlupro_complete_cost"`
- `"adaptation_cost_ready_score": 0`
- `"cost_inventory_ready_score": 0`
- `"service_inventory_qualified": false`
- `"evaluator_vault_opened": false`
- `"test300_label_access_count": 0`
- `"generated_tokens": 0`
- `"inference_substrate_class": "model_load_no_generation"`
- `"scope": "Released TRAIN360 actual learning and V840 OCP / inherited causal proxy diagnostics; no TEST efficacy or paper reproduction claim"`
- `"methodology": "Descriptive cached-feature causal proxies only; no paper reproduction or target certificate. Thresholds use prior released TRAIN360; after-release outcomes are diagnostic."`
- `"methodology": "Block-delayed diagnostic of clean, flipped miscoverage-bit and boundary-filtered OCP; no active compensation reproduction or theorem claim."`
- `"local_speedup_claim": false`
- `"evidence_class": "external_operation_mapping_only"`
- `"local_speedup": null`
- `"non_interfering": true`
- `"affects_predictions": false`
- `"affects_updates": false`
- `"noninterference": true`
- `"readback_exact": true`
- `"all_prep_tensors_equal": true`
- `"max_cross_process_prob_diff": 0.0`
- `"native_decision_parity_rate": 1.0`

## RECOMMENDATION
KEEP

## experiment_9962_v840_mmlupro_rust_parity.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
A zero-unsafe native Rust float64 implementation reproduces the independent Python replay across all 900 admitted MMLU-Pro items (TRAIN360, CAL240, TEST300) and all 21 frozen heads with full decision parity and float64 numerical parity, without claiming runtime speedup or model-level generalization.

## WHAT WOULD REFUTE IT
Any of the following observations in this artifact's data would refute the parity claim: (1) `decision_agreement_rate < 1.0` on any of the 21 heads or 3 splits; (2) `max_abs_prob_diff` or `max_abs_dscp_pvalue_diff` exceeding float64 rounding tolerance on any head or split; (3) `max_abs_prob_diff` identically `0.0` everywhere with no independent Rust execution receipt (which would suggest comparing an implementation to itself); (4) `unsafe_block_count > 0`; (5) a failed or non-zero exit from the Rust evaluation binary or owned milestone gates; or (6) missing items or heads causing the headline to average over fewer than the claimed 900 items and 21 heads. Note that the top-level JSON omits per-sub-procedure parity breakdowns (for FST-CP, HG-CRC, CSA, e-Closure, SAFER, SCoRE, SCRC, CLIFT, and multi-alpha nesting individually) and decision-class balance counts, though `per_unit_rows` is referenced externally.

## WAS THAT CHECKED
Yes. Independent execution of the compiled Rust binary (`contrastive_energy_9962`) is recorded in `current_work_receipts` (`rust_evaluation`, exit code 0, `passed: true`), and genuinely separate float64 evaluation is evidenced by small non-zero head- and split-varying ULP differences (`1.11e-16` to `8.88e-16` for probabilities and `7.77e-16` to `1.44e-15` for DS-CP p-values) rather than trivial zero diffs. Every one of the 21 heads and all 3 splits (`CAL240`: 240, `TEST300`: 300, `TRAIN360`: 360; total 900) is checked in `parity_breakdown`, with `decision_agreement_rate: 1.0` throughout and `max_abs_prob_diff_all_heads` matching the exact per-head maximum (`gsmplus_transfer` `TEST300`). `unsafe_block_count` is checked and equals `0`; `label_access_count` is `0`; and `verifier_is_oracle` is `false`. Although `observed_speedup_ratio` is `0.912` (Rust slightly slower than Python), timing is explicitly qualified in `timing_scope` as descriptive only, so no speedup claim is made. Workspace-wide `health_run` failures and timeouts (`historical_workspace_fmt`, `historical_library_clippy`, `historical_cargo_test`, `repository_health`) are explicitly non-gating (`affects_gate: false` under `current_milestone_only_v1`) and do not contradict the measured Python-vs-Rust parity.

## EVIDENCE
- `"honest_verdict": "complete_positive_v840_mmlupro_rust_parity"`
- `"verdict_class": "positive"`
- `"mmlupro_rust_parity_ready_score": 1`
- `"head_count": 21`
- `"item_count": 900`
- `"decision_agreement_rate": 1.0`
- `"max_abs_prob_diff_all_heads": 8.881784197001252e-16`
- `"unsafe_block_count": 0`
- `"label_access_count": 0`
- `"verifier_is_oracle": false`
- `"operation": "f64_mmlupro_parity"`
- `"name": "rust_evaluation"`
- `"exit_code": 0`
- `"passed": true`
- `"max_abs_prob_diff": 1.1102230246251565e-16`
- `"max_abs_prob_diff": 8.881784197001252e-16`
- `"max_abs_dscp_pvalue_diff": 1.4432899320127035e-15`
- `"python_batch_ms": 993.5661309864372`
- `"rust_batch_ms": 1089.097764`
- `"observed_speedup_ratio": 0.912283693740498`
- `"timing_scope": "one CPU float64 batch; excludes operand IO and process startup; descriptive only"`

## RECOMMENDATION
KEEP

## experiment_9963_v840_eleven_benchmark_regime_synthesis.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
The artifact's actual headline claim cannot be read because the JSON is truncated mid-key before any synthesis or verdict fields appear, though the mechanical pre-pass indicates an aggregation-only null verdict (`complete_null_v840_eleven_benchmark_regime_synthesis`) over 11 benchmark audits.

## WHAT WOULD REFUTE IT
Depending on what the truncated headline asserts, refutation would be: (1) if the headline claims a complete null across all 11 benchmarks, primary gated rows showing a predeclared arm genuinely passing the decision gate and beating serious baselines (such as `probability_length_rich` or `combined_rich`) on valid benchmarks; or (2) if the headline claims any positive regime-specific or certification finding, showing that the result relies on non-gating (`affects_gate: false`) descriptive summaries, ties or loses to `probability_length_rich` (as already happens on `readme` and `tool` in the visible conformal data), violates unestablished iid/exchangeability assumptions, or depends on invalid/excluded benchmark rows. The artifact excerpt lacks the headline claim text, all top-level keys alphabetically after `conformal_certification_regime_summary`, the primary gated 11-benchmark synthesis metrics and aggregation rules, validity/exclusion flags across rows, 8 of 11 `authenticated_audit_references`, and the conformal entries for the remainder of `prmbench` and at least 3 other benchmarks (including `general` / `open-domain ungrounded`).

## WAS THAT CHECKED
No. The artifact text cuts off abruptly mid-field inside `conformal_certification_regime_summary` -> `math/step reasoning` -> `prmbench` -> `probability_length_rich` -> `0.2`, omitting the entire rest of the JSON where the primary gated decision-audit synthesis, comparator outcomes across all 11 benchmarks, row validity flags, and verdict/claim fields would reside. In the partial conformal section that is visible, the protocols explicitly state `affects_gate: false`, `dialogue` and `qa` are marked `available: false`, `localized_contrastive_energy` loses to or fails to certify where `probability_length_rich` certifies on `readme` and `tool` (while certifying at `0.2` on `summ` and `nlifever`), and `fever`'s comparison method `safer_clopper_pearson_cal150` sets `target_certificate_claimed: true` at `0.4` despite its own note that balanced fixed-stratum selection does not establish the sampling assumptions. Because the gated synthesis results, remaining benchmarks, and actual claim statement are absent from the truncated excerpt, neither refutation nor support of the headline claim can be verified.

## EVIDENCE
- `"aggregation_only": true`
- `"benchmark_count": 11`
- `"authenticated_audit_references"` contains `"... 8 more entries elided ..."`
- `"conformal_certification_regime_summary"` contains `"benchmark": "dialogue"` with `"available": false` and `"benchmark": "qa"` with `"available": false`
- `"affects_gate": false`
- `"target_certificate_claimed": false`
- `"method": "safer_clopper_pearson_cal150"`, `"target_certificate_claimed": true`, and `"sampling_assumptions": "Conditional on valid fixed-score iid/binomial accepted errors; balanced fixed-stratum selection does not establish these assumptions. No joint-arm/alpha guarantee."`
- `"validity": "Balanced stratum selection establishes neither iid binomial errors nor exchangeability; no unconditional target certificate; Lane A reuses CAL temperatures."`
- Final literal text of the artifact ends mid-key at `"expected_wrong_submission_lo`

## RECOMMENDATION
NARROW_CLAIM

## experiment_9964_v840_capstone.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is an administrative reconciliation receipt artifact making no comparative or scientific claim, so there is no scientific hypothesis to refute. Even if read strictly as an operational reconciliation receipt, it would be refuted by non-empty authentication or identity errors, missing upstream slots, failing owned-code gates, unacknowledged upstream adversarial flags, or upgrading upstream null/disqualified scientific results into positive claims. Because no model is loaded and no empirical comparator is evaluated, the artifact lacks (and does not claim) any generalization, efficacy, speedup, or comparative baseline evaluation.

## WAS THAT CHECKED
Yes, for the administrative receipt scope. Upstream file authentication (`authentication_issues`, `cached_manifest_profile`), slot identity checks (`identity_issues`, `preconditions_checked`), owned-code validation (`gate_check_summary`, `owned_statement_coverage`), and the external FoVer publication gate snapshot (`publication_gate_snapshot`) were all executed and passed, while non-gating historical/repository health runs (`health_run`) timed out and were recorded transparently without affecting the gate. All upstream scientific dispositions were preserved as `null` or `disqualified` with `current_science_paper_ready` set to `false` and `scientific_success_inferred` set to `false` across summaries and rows. Note that the provided excerpt elides 10 of 13 entries in `outcome_rows`/`per_unit_rows`/`rows`, 7 entries in `gate_check_summary`, and the tail of `runner_identity`, so those elided rows cannot be individually inspected here, and no empirical model or baseline evaluation was run.

## EVIDENCE
- `"claim_scope": "Administrative reconciliation only; no scientific success inferred."`
- `"honest_verdict": "complete_positive_v840_reconciliation"`
- `"reconciliation_ready_score": 1`
- `"inference_substrate": "no_model_load_v840_capstone"`
- `"MODEL_SPECS": []`
- `"generated_tokens": 0`
- `"operation": "authenticate_and_reconcile_twelve_upstream_slots"`
- `"current_measurement": false`
- `"scientific_success_inferred": false`
- `"current_science_paper_ready": false`
- `"paper_ready": true`
- `"unmet_gates": []`
- `"authentication_issues": []`
- `"identity_issues": []`
- `"missing_upstream_slots": []`
- `"savings_claim": null`
- `"disposition": "null"`
- `"disposition": "disqualified"`
- `"affects_gate": false`
- `"timed_out": true`

## RECOMMENDATION
KEEP
