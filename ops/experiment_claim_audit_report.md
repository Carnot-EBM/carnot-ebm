# Experiment claim-refutation audit

One question per artifact: what would REFUTE the headline claim, and was that
checked? Fabrication is out of scope (adversarial_verify covers it); this audit
targets claims that are true by construction, circular, in-sample, baseline-weak,
or contradicted by their own rows.

This audit never edits an artifact and never blocks anything. It surfaces; the
operator decides. Verdicts downgraded to CANNOT_DETERMINE by the audit-integrity
guard rest on evidence the reviewer could not have read -- do NOT act on them.

**PARTIAL RUN** -- wall-clock budget 750s exhausted after 7 of 8 artifact(s).

| verdict | count |
|---|---|
| CLAIM_SUPPORTED | 2 |
| NO_CLAIM | 3 |
| CANNOT_DETERMINE | 2 |

## experiment_9931_v838_nlifever_logits_c.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
There is no comparative or predictive scientific claim to refute: this is a blinded data-collection and feature-extraction receipt for shard C of NLI-FEVER (`300` items), with no label access, no model training, no comparator arms, and no downstream performance metric (e.g., accuracy or AUROC). Treated purely as an operational readiness receipt, it would be falsified by incomplete or failed forward passes, non-zero label access, non-zero deterministic re-forward logit error, or a non-null measurement error. Any claim about the predictive value of the extracted features would require a separate labeled evaluation against real baselines, which this artifact lacks.

## WAS THAT CHECKED
No for any comparative scientific claim, because the artifact lacks labels, baselines, and evaluation metrics by design. Yes for its operational collection-receipt checks: the artifact records `602` completed and `0` failed forward calls (`600` dual-pass collection forwards plus `2` deterministic re-forwards), `0` label accesses, `0.0` max absolute logit error on the first-pair determinism spot check, `null` measurement error, and passing owned unit/lint checks (`owned_pytest`, `ruff`, `ast_importers`). Note that determinism was spot-checked on only one pair (`2` re-forwards), 297 of 300 per-unit rows are elided in the excerpt, and `repository_health` timed out (recorded as non-gating).

## EVIDENCE
- `"honest_verdict": "complete_positive_v838_nlifever_logits_c"`
- `"verdict_class": "positive"`
- `"nlifever_logits_c_ready_score": 1`
- `"shard_id": "C"`
- `"item_count": 300`
- `"label_access_count": 0`
- `"generated_tokens": 0`
- `"small_ebm_training"` with `"performed": false`
- `"collection_forward_count": 600`
- `"spot_check_forward_count": 2`
- `"spot_check_max_abs_logit_error": 0.0`
- `"forward_calls_completed": 602`
- `"forward_calls_failed": 0`
- `"measurement_error": null`
- `"status": "completed"` and `"absolute_metric": 1.0`
- `"shard_features_reference"`, `"token_traces_reference"`, `"raw_pairs_manifest_reference"`
- `"verifier_is_oracle": false`

## RECOMMENDATION
KEEP

## experiment_9932_v838_nlifever_admission.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
This is a synthesis-only data-admission and feature-preparation receipt artifact, not a comparative evaluation: it loads no model, opens no evaluator labels, and lacks any arm-vs-arm performance metrics, accuracy/AUROC scores, or downstream generalization results comparing `temporal_bipartite_energy` against `temporal_bipartite_prob_control`. As an admission receipt, its operational readiness assertion (`nlifever_admission_ready_score: 1`) would be refuted if float64 cold-reduction of the 90 raw dual-pass NPY pairs exceeded the `1e-12` tolerance (`max_abs_recompute_diff` or `max_abs_token_recompute_diff` > `1e-12`), if `cross_shard_cid_overlap_count` were nonzero, if `admitted_item_count`, `unique_cid_count`, or `token_trace_verified_count` fell below 900, if `recomputed_raw_pair_count` fell below 90, if `evaluator_labels_unopened` were false (`label_access_count` > 0), or if a gating verification check failed.

## WAS THAT CHECKED
No comparative or predictive claim was checked because the artifact intentionally lacks opened labels, model inference, and comparator evaluation metrics (deferred to downstream experiments). The admission-receipt integrity checks were checked across all 90 raw NPY pairs and 900 items (`max_abs_recompute_diff`: 0.0, `max_abs_token_recompute_diff`: 0.0, `cross_shard_cid_overlap_count`: 0, `unique_cid_count`: 900, `admitted_item_count`: 900, `token_trace_verified_count`: 900, `evaluator_labels_unopened`: true, `label_access_count`: 0), alongside passing milestone-scoped gates (`ast_importers`, `owned_pytest` with 100.0% owned statement coverage, `ruff`, and `verifier_check`). The separate `health_run` (`repository_health`) timed out at 120.05s (`exit_code`: -9, `passed`: false), though it is explicitly configured as non-gating (`affects_gate`: false under `gate_policy`: `"current_milestone_only_v1"`). Note that 7 entries in `gate_check_summary`, 23 entries in `source_references`, and 90 entries in `per_unit_rows`/`rows` are elided in the summary view.

## EVIDENCE
- `"task_classification": "synthesis_only"`
- `"inference_substrate": "no_model_load_v838_nlifever_admission"`
- `"inference_substrate_class": "no_model_load"`
- `"MODEL_SPECS": []`
- `"generated_tokens": 0`
- `"evaluator_labels_unopened": true`
- `"label_access_count": 0`
- `"honest_verdict": "complete_positive_v838_nlifever_admission"`
- `"verdict_class": "positive"`
- `"nlifever_admission_ready_score": 1`
- `"admitted_item_count": 900`
- `"unique_cid_count": 900`
- `"cross_shard_cid_overlap_count": 0`
- `"raw_pair_count": 90`
- `"recomputed_raw_pair_count": 90`
- `"max_abs_recompute_diff": 0.0`
- `"max_abs_token_recompute_diff": 0.0`
- `"token_trace_verified_count": 900`
- `"CAL240": 240`, `"TEST300": 300`, `"TRAIN360": 360`
- `"temporal_addition_names"`, `"temporal_bipartite_energy"`, `"temporal_bipartite_prob_control"`
- `"verifier_is_oracle": false`
- `"gate_policy": "current_milestone_only_v1"`
- `"affects_gate": false`

## RECOMMENDATION
KEEP

## experiment_9933_v838_nlifever_prospective_energy.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
The artifact asserts a complete positive outcome (`complete_positive_v838_nlifever_prospective_static`) for the v838 NLI-FEVER prospective static energy experiment, though the exact claim specification and pass criteria are not present in the truncated excerpt.

## WHAT WOULD REFUTE IT
Any of the following observations in the untruncated artifact (all absent from this excerpt) would refute the positive verdict:
1. The proposed energy arm(s) fail to beat—or merely tie—serious non-energy comparators already in the 19-arm suite (such as `probability_length_rich`, `temporal_bipartite_prob_control`, `length_only`, `legacy_raw_energy`, or transfer baselines) on the primary prospective/held-out metric.
2. The success criterion is satisfied by construction, evaluated in-sample on `train360_fit` or `cal240_certification` items (whose visible IDs all carry `nli_fever:train:` prefixes) rather than a genuinely held-out prospective evaluation split, or depends on missing/invalid rows silently counted or read as zero.
3. The positive verdict relies on CSA or DSCP certification despite both visible summaries being explicitly flagged `diagnostic_only: true` and `target_certificate_claimed: false`, with all visible CSA grid points showing `crossed: false`.

## WAS THAT CHECKED
No. The provided JSON artifact is truncated mid-object inside `dscp_cal240_summary` (immediately after `temporal_bipartite_energy`), omitting every top-level key alphabetically after `dscp_cal240_summary`. As a result, the artifact excerpt lacks:
- the primary evaluation metrics, per-arm scores, and head-to-head comparisons against serious rivals (`probability_length_rich`, `temporal_bipartite_prob_control`, `length_only`, `legacy_raw_energy`);
- the gate/pass-criterion definitions and the `honest_verdict` justification block;
- any prospective/held-out test-split specification, row-level validity flags, or ground-truth label summary (while `dscp_cal240_summary` lists 900 entries per arm, `access_audit` only accounts for 360 train and 240 calibration items);
- the remaining 3 arms and 897 of 900 entries per arm of `dscp_cal240_summary`, as well as 13 of 16 grid points and 237 of 240 e-process steps per arm of `csa_cal240_summary`.

Only the `access_audit` freeze log (`cal240_touched_before_pure_cert: false`) and two diagnostic-only sections (`csa_cal240_summary` and partial `dscp_cal240_summary`) are visible, which is insufficient to verify whether refutation was possible, checked, or absent.

## EVIDENCE
- `"arm_count": 19`
- `"MODEL_SPECS": []`
- `"cal240_touched_before_pure_cert": false`
- `"phase": "train360_fit"`, `"nli_fever:train:816"`
- `"phase": "all_heads_and_choices_frozen"`
- `"phase": "cal240_certification"`, `"nli_fever:train:3240"`
- `"csa_cal240_summary"`, `"diagnostic_only": true`, `"target_certificate_claimed": false`, `"crossed": false`, `"assumptions": "Supermartingale requires conditional accepted error >=alpha under each risky null and predictable acceptance; no future selective-risk or RLVR-filtration guarantee established"`
- `"dscp_cal240_summary"`, `"diagnostic_only": true`, `"target_certificate_claimed": false`, `"assumptions": "Proximity weights are not known density ratios; no weighted exchangeability or coverage established"`
- `"probability_length_rich"`, `"temporal_bipartite_prob_control"`, `"length_only"`, `"legacy_raw_energy"`, `"combined_rich"`, `"kan_tsl_energy"`, `"localized_contrastive_energy"`, `"svgp_kan_energy"`, `"temporal_bipartite_energy"`
- `"test_point_mass": 1.0`

## RECOMMENDATION
NARROW_CLAIM

## experiment_9934_v838_nlifever_shifted_self_learning.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
Shifted online self-learning on the 12-block causally sealed `TRAIN360` NLI-FEVER stream yields a null result (`complete_null_v838_nlifever_shifted_learning`), with no focal adaptive method outperforming the rich probability-length baseline, no faster adaptation from the Summ warm start over the FEVER warm start, and no held-out `CAL240`/`TEST300` generalization claim.

## WHAT WOULD REFUTE IT
The null claim would be refuted if a focal shifted self-learning method (`adaptive_localized_energy`, `adaptive_summ_warm_localized_energy`, `adaptive_kan_tsl_refit`, or `adaptive_kan_cl_refit`) achieved lower prequential Brier than both the frozen FEVER prior (`frozen_fever_prior`) and the rich adaptive baseline comparator (`adaptive_probability_length_rich`), or if the Summ warm start achieved lower prequential Brier than the FEVER warm start (`summ_brier < fever_brier`), or if held-out `TEST300` evaluation (not performed in this pre-test sealing run) showed a statistically supported gain over those comparators.

## WAS THAT CHECKED
Yes, on the 12-block causally sealed `TRAIN360` (`STREAM360`) stream with 1-block label delay: all 8 arms (two frozen priors, a two-parameter Platt arm, a rich probability-length comparator, two localized-energy warm-start arms, and two spline/KAN-CL arms) are scored prequentially in `prequential_brier_by_arm`, `rows` (96 block-by-arm rows), and `per_unit_rows` (2,880 unit-by-arm rows), and FEVER vs. Summ warm starts are compared block-by-block and overall in `warm_start_comparison`. Refutation was genuinely possible—scores vary substantially across arms and blocks, and `summ_brier` beats `fever_brier` in block 1—yet overall `adaptive_probability_length_rich` beats every focal adaptive method, `adaptive_scale_bias`, `adaptive_kan_tsl_refit`, and `adaptive_kan_cl_refit` all underperform `frozen_fever_prior`, and `summ_brier` loses to `fever_brier`. Held-out `CAL240`/`TEST300` evaluation and uncertainty intervals/hypothesis tests on `TRAIN360` differences are absent, which is consistent with an honest pre-test null that seals predictions without claiming generalization.

## EVIDENCE
- `"honest_verdict": "complete_null_v838_nlifever_shifted_learning"`
- `"verdict_class": "null"`
- `"verifier_is_oracle": false`
- `"inference_substrate": "no_model_load_v838_nlifever_shifted_learning"`
- `"prequential_brier_by_arm"` values: `"adaptive_probability_length_rich": 0.19934587123019135`, `"adaptive_localized_energy": 0.2042126069644549`, `"adaptive_summ_warm_localized_energy": 0.20752245500367653`, `"frozen_fever_prior": 0.2138149187745042`, `"adaptive_scale_bias": 0.21666343957904863`, `"adaptive_kan_tsl_refit": 0.21801472615808135`, `"adaptive_kan_cl_refit": 0.21997527925375795`, `"frozen_summ_prior": 0.29408121077558175`
- `"warm_start_comparison"` values: `"fever_brier": 0.2042126069644549`, `"summ_brier": 0.20752245500367653`, `"summ_adapts_faster_descriptively": false`
- `"label_access_audit"` values: `"CAL240": 0`, `"TEST300": 0`, `"TRAIN360": 360`, and `"no_test_labels": true`
- `"stream_schedule"` values: `"block_count": 12`, `"block_size": 30`, `"label_delay_blocks": 1`
- Shadow diagnostics: `"non_interfering": true`, `"affects_predictions": false`, `"affects_updates": false`, `"diagnostic_certified": false`, `"null_assumption_verified": false`

## RECOMMENDATION
KEEP

## experiment_9935_v838_nlifever_decision_audit.json

**CANNOT_DETERMINE**

## VERDICT
CANNOT_DETERMINE

## THE HEADLINE CLAIM
The v838 NLI-FEVER decision audit (`experiment_id` 9935) reports a complete null result (`complete_null_v838_nlifever_decision_audit`) on the unique TEST300 CID paired bootstrap evaluation.

## WHAT WOULD REFUTE IT
Any primary treatment arm (energy/KAN, online adaptation, or extrinsic transfer) beating its pre-registered serious comparator on full TEST300 with a strictly positive 95% paired-bootstrap CI on AUROC or Brier, or achieving non-zero accepted decisions within the decision-audit error bound, would refute a complete-null claim. Conversely, showing that the decision-audit acceptance threshold made acceptance impossible by construction across all 27 arms (which all abstained 300/300) or that upstream predictions leaked test labels or depended on invalid rows would undermine the claim that the null was an honest, well-posed test. The artifact lacks every top-level JSON key alphabetically after `health_run`—including the explicit headline/summary text, formal verdict/promotion criteria, overall TEST300 arm metrics, primary paired bootstrap contrasts, decision-policy acceptance thresholds, upstream train/eval split provenance, and row-validity flags—because the JSON text is truncated mid-string.

## WAS THAT CHECKED
Partially, but full verification is blocked by truncation of the artifact JSON inside `health_run` (cutting off all top-level keys after `health_run`).
1. Could it have failed/succeeded: The one visible paired bootstrap contrast (`cross_regime_extrinsic_vs_contradiction_transfer_contrast`, 10,000 draws on `unique TEST300 cid`) gave `summ_transfer` a real chance to beat `fever_contradiction_transfer` and it lost (negative AUROC point estimate with CI crossing zero; strictly negative Brier CI). However, all primary paired contrasts for the energy/KAN and online arms are absent due to truncation, and across all three `descriptive_only` tertile slices (`long`, `medium`, `short`; 100 items each), all 8 online arms and all 19 static arms had `accept: 0`, `reject: 0`, `abstain: 100`; without the truncated decision-policy threshold definition, it cannot be verified whether non-zero acceptance was genuinely possible.
2. Oracle: Pre-pass notes confirm `verifier_is_oracle = false` and no circularity flags.
3. What did the model see: This run performed no model inference (`model_invoked: false`, `operation: "authenticated_unique_cid_paired_bootstrap"`), resampling cached TEST300 scores; however, upstream provenance and split-isolation/causal-update checks for the cached static and online arms are absent due to truncation.
4. Real rivals: In the visible `descriptive_only` tertile slices, serious probability/length controls (`adaptive_probability_length_rich`, `probability_length_rich`, `temporal_bipartite_prob_control`, `combined_rich`) are present and achieve lower equal-weight mean Brier (0.1986–0.2006) and generally higher slice AUROC than all energy/KAN arms (best energy/KAN mean Brier is `adaptive_kan_cl_refit` at 0.2035), which is consistent with a null result, though full-TEST300 paired bootstrap CIs against these rivals are absent due to truncation.
5. Which rows count: The three tertile slices sum to 300 items with 150 errors (`sample_size: 100`, `error_count: 50` each), consistent with `unique TEST300 cid`, and `final_artifact_checks` records `cold_replay`, `verifier_check` (`max_severity: 0`), and `row_lint` (`verdict_row_consistency_lint.py --strict`) as `passed: true`; however, row-level validity flags and the primary result tables are absent due to truncation.

## EVIDENCE
- `"honest_verdict": "complete_null_v838_nlifever_decision_audit"`
- `"title": ""`
- `"bootstrap_draws": 10000`
- `"bootstrap_sampling_unit": "unique TEST300 cid"`
- `"operation": "authenticated_unique_cid_paired_bootstrap"`
- `"model_invoked": false`
- `"cross_regime_extrinsic_vs_contradiction_transfer_contrast"`
- `"treatment": "summ_transfer"`
- `"control": "fever_contradiction_transfer"`
- `"direction": "positive favors treatment"`
- `"point": -0.028044444444444427`
- `"lower": -0.07478786094196785`
- `"upper": 0.01927938472339288`
- `"point": -0.0686621358675584`
- `"lower": -0.09994101336896216`
- `"upper": -0.03808046593485636`
- `"evidence_length_tertile_slices"`
- `"descriptive_only": true`
- `"sample_size": 100`
- `"error_count": 50`
- `"accepted_count": 0`
- `"accepted_error": "undefined_no_accepted_items"`
- `"abstain": 100`
- `"accept": 0`
- `"reject": 0`
- `"adaptive_probability_length_rich"`
- `"probability_length_rich"`
- `"temporal_bipartite_prob_control"`
- `"adaptive_kan_cl_refit"`
- `"name": "verifier_check"`
- `"max_severity": 0`
- `"name": "row_lint"`
- `"passed": true`
- `"stderr_sha256": "sha256:e3b0c44298fc1c149afb`

## RECOMMENDATION
KEEP

## experiment_9936_v838_nlifever_complete_cost.json

**NO_CLAIM**

## VERDICT
NO_CLAIM

## THE HEADLINE CLAIM
no claim

## WHAT WOULD REFUTE IT
Because this is a service-cost, telemetry, and execution-receipt artifact carrying a disqualified verdict (`complete_disqualified_v838_nlifever_complete_cost`) with zero readiness scores, it makes no comparative efficacy, generalization, or speedup claim to refute. Its checkable accounting and engineering invariants would be refuted by nonzero TEST300 label access or an opened evaluator vault, nonzero cross-process probability drift or native parity loss, mismatched cached vs. uncached preparation tensors, shadow tracks mutating learner state hashes, or failed live forward calls. Refuting the disqualification status itself would require showing that all readiness criteria and gating checks passed, which cannot be audited here because the artifact excerpt elides 8 entries in `gate_check_summary`, truncates `methodology`, and is cut off inside `phase_timings_s` before any later summary or disqualification-reason keys.

## WAS THAT CHECKED
Yes for the non-comparative receipt and integrity invariants: verified in `current_work_receipts` (3 processes with 200 completed forwards and 0 failures each), `adaptation_guard_overhead` (zero TEST300 label access, identical before/after learner state hashes across shadow tracks, exact readback), and top-level parity/determinism fields (`all_prep_tensors_equal`, `max_cross_process_prob_diff`, `native_decision_parity_rate`, `evaluator_vault_opened`). No efficacy or rival-method baseline check is present because no efficacy or speedup claim is made and no TEST300 labels are accessed. The specific cause of the disqualified verdict and zero readiness scores cannot be checked in this truncated excerpt (the only visible failure is `repository_health` timing out in `health_run`, which is marked `affects_gate: false`, while 8 `gate_check_summary` entries and all fields after `phase_timings_s` are omitted).

## EVIDENCE
- `honest_verdict`: `"complete_disqualified_v838_nlifever_complete_cost"`
- `adaptation_cost_ready_score`: `0`
- `cost_inventory_ready_score`: `0`
- `evaluator_vault_opened`: `false`
- `test300_label_access_count`: `0`
- `generated_tokens`: `0`
- `inference_substrate_class`: `"model_load_no_generation"`
- `scope`: `"Released TRAIN360 actual learning and causal proxy diagnostics; no TEST efficacy or paper reproduction claim"`
- `methodology`: `"Descriptive cached-feature causal proxies only; no paper reproduction or target certificate. Thresholds use prior released TRAIN360; after-release outcomes are diagnostic."`
- `local_speedup_claim`: `false`
- `affects_gate`: `false`
- `evidence_class`: `"external_operation_mapping_only"`
- `affects_predictions`: `false`, `affects_updates`: `false`, `non_interfering`: `true`
- `noninterference`: `true`, `readback_exact`: `true`
- `all_prep_tensors_equal`: `true`
- `max_cross_process_prob_diff`: `0.0`
- `native_decision_parity_rate`: `1.0`
- `current_work_receipts`, `forward_calls_completed`: `200`, `forward_calls_failed`: `0`

## RECOMMENDATION
KEEP

## experiment_9937_v838_nlifever_rust_parity.json

**CLAIM_SUPPORTED**

## VERDICT
CLAIM_SUPPORTED

## THE HEADLINE CLAIM
A zero-unsafe native Rust float64 replay of all 19 frozen heads and calibration/decision procedures achieves complete numerical and decision parity with the independent Python reference implementation across all 900 admitted NLI FEVER items without accessing ground-truth labels (with timing explicitly descriptive only).

## WHAT WOULD REFUTE IT
Any decision disagreement (`decision_agreement_rate < 1.0`), any above-machine-precision divergence in predicted probabilities (`max_abs_prob_diff`) or DS-CP p-values (`max_abs_dscp_pvalue_diff`) on any of the 19 heads or 3 splits (`TRAIN360`, `CAL240`, `TEST300`), a non-zero `rust_unsafe_blocks_count`, a failed `rust_evaluation` binary execution, label leakage (`label_access_count > 0`), or evidence that both implementations echoed identical constants/files instead of performing independent float64 computation (which would show zero diff everywhere or trivial bypasses). Note also that this summary JSON does not inline per-item decision class distributions or separate per-rule agreement fields for FST-CP, HG-CRC, CSA, e-Closure, SAFER, SCoRE, and SCRC (those per-unit details are referenced in the external `per_unit_rows` file), nor does it state the numeric parity tolerance threshold inline.

## WAS THAT CHECKED
Yes. In `current_work_receipts`, the compiled Rust release binary (`contrastive_energy_9937`) executed against `operands.json` to emit `rust_predictions.json` and passed (`exit_code` 0). In `parity_breakdown`, all 19 heads across all 3 splits (`TRAIN360` with 360 items, `CAL240` with 240 items, and `TEST300` with 300 items; total 900 matching `item_count` and `per_unit_rows.row_count`) were checked for `decision_agreement_rate`, `max_abs_prob_diff`, and `max_abs_dscp_pvalue_diff`. Every head and split reached `1.0` decision agreement, while small non-zero IEEE-754 ULP-scale differences across heads and splits confirm genuine independent float64 execution in Rust vs. Python rather than verbatim output copying. Unsafe-block count (`0`), label access (`0`), and owned tests/coverage (`owned_pytest` passed, 100% statement coverage) were checked; the claim makes no accuracy, generalization, or speedup claim (`timing_scope` explicitly marks timing as descriptive only, and `verifier_is_oracle` is `false`). The repo-wide `health_run` failures/timeouts (`historical_workspace_fmt`, `historical_library_clippy`, `historical_cargo_test`, `repository_health`) are outside the parity claim (`affects_gate` is `false`).

## EVIDENCE
- `honest_verdict`: `"complete_positive_v838_nlifever_rust_parity"`, `verdict_class`: `"positive"`, `nlifever_rust_parity_ready_score`: `1`
- `verifier_is_oracle`: `false`, `label_access_count`: `0`, `rust_unsafe_blocks_count`: `0`, `target_model`: `"not_applicable_no_model_load"`
- `item_count`: `900`, `head_count`: `19`, `row_count`: `900` (with splits `CAL240`: `240`, `TEST300`: `300`, `TRAIN360`: `360` on every head in `parity_breakdown`)
- `decision_agreement_rate`: `1.0` globally and across all 19 heads and all 3 splits in `parity_breakdown`
- `max_abs_prob_diff_all_heads`: `8.881784197001252e-16` (matching `tool_localized_transfer` `TEST300` `max_abs_prob_diff`: `8.881784197001252e-16`; ranging down to `length_only` `max_abs_prob_diff`: `5.551115123125783e-17`)
- `max_abs_dscp_pvalue_diff` across all 19 heads and 3 splits stays at float64 ULP scale, peaking at `1.4432899320127035e-15` (`dialogue_transfer`, `CAL240`)
- `current_work_receipts`: `operation`: `"f64_nlifever_parity"`, `name`: `"rust_evaluation"`, `exit_code`: `0`, `passed`: `true`, `timed_out`: `false`
- `timing_scope`: `"one CPU float64 batch; excludes operand IO and process startup; descriptive only"`, `observed_speedup_ratio`: `1.014490896042522`
- `owned_statement_coverage`: `percent_covered`: `100.0`; `gate_check_summary`: `name`: `"owned_pytest"`, `passed`: `true`
- `health_run`: `affects_gate`: `false`

## RECOMMENDATION
KEEP

## experiment_9938_v838_capstone.json

**NOT_REVIEWED_BUDGET**
